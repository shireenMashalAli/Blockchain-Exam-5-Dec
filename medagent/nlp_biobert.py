"""
nlp_biobert.py - symptom extraction with the local BioBERT v1.1 model.

HOW BIOBERT IS USED
  BioBERT is BERT that was further trained on PubMed text. It turns each word piece
  into a 768-number vector that depends on the surrounding words. The supplied
  files contain only this encoder (config.json: "BertModel"); there is no trained
  named-entity layer. So this module adds a small one:

    text -> BioBERT (weights frozen) -> 768-d vector per word piece
         -> logistic regression that labels each piece B / I / O      (NER)
         -> spans -> nearest vocabulary term by BioBERT similarity    (normalisation)
         -> negation, severity and duration rules

  The NER layer is trained on sentences generated from templates and the symptom
  vocabulary. It is tested on synonyms it never saw in training and on separate
  hand-written sentences (see `evaluate`). An exact vocabulary search runs as a
  second pass; each entity records which method found it.
"""
import random
import re
from functools import lru_cache

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

import config
from medagent.lexicon import CONDITIONS, SYMPTOMS
from medagent.utils import get_logger, write_json

log = get_logger("nlp")
NER_FILE = config.MODELS / "biobert_ner_head.joblib"
NER_METRICS = config.MODELS / "biobert_ner_metrics.json"


# ---------------------------------------------------------------- encoder
@lru_cache
def load_biobert():
    """Load tokenizer and encoder strictly from the local folder (no download)."""
    from transformers import BertConfig, BertModel, BertTokenizerFast
    missing = [f for f in config.BIOBERT_FILES if not (config.BIOBERT_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(f"BioBERT files missing in {config.BIOBERT_DIR}: {missing}")
    path = str(config.BIOBERT_DIR)
    tok = BertTokenizerFast.from_pretrained(path, do_lower_case=False, local_files_only=True)
    model = BertModel(BertConfig.from_pretrained(path, local_files_only=True))
    # weights_only=True: read tensors only, never execute code stored in the file
    state = torch.load(config.BIOBERT_DIR / "pytorch_model.bin", map_location="cpu", weights_only=True)
    state = {k.removeprefix("bert."): v for k, v in state.items()}
    result = model.load_state_dict(state, strict=False)
    lost = [k for k in result.missing_keys if "position_ids" not in k]
    if lost:
        raise RuntimeError(f"BioBERT weights incomplete: {lost[:5]}")
    model.eval()
    return tok, model


@torch.no_grad()
def encode(texts):
    """Return [(token vectors, character offsets)] for each text, without [CLS]/[SEP]."""
    tok, model = load_biobert()
    out = []
    for i in range(0, len(texts), 32):
        enc = tok(texts[i:i + 32], return_tensors="pt", padding=True, truncation=True,
                  max_length=512, return_offsets_mapping=True)
        off = enc.pop("offset_mapping").numpy()
        hid = model(**enc).last_hidden_state.numpy()
        for h, o in zip(hid, off):
            keep = o[:, 1] > o[:, 0]
            out.append((h[keep], o[keep]))
    return out


# ---------------------------------------------------------------- NER training data
TEMPLATES = [
    "i have {}", "i have {} and {}", "i am experiencing {}, {} and {}", "i have been having {} since yesterday",
    "patient complains of {} for three days", "my main problem is {} with mild {}", "no {} but i do have {}",
    "since last week i feel {}", "severe {} and {} after eating", "the patient denies {} and reports {}",
    "i am suffering from {}, {}, {} and {}", "he has {} at night", "she noticed {} this morning",
    "i woke up with {} and it is getting worse", "{} for two days", "{} and {}", "i keep getting {} at work",
]
# Sentences without symptoms teach the tagger what is NOT an entity.
NEGATIVE = [
    "i am 45 years old and i live in lahore", "i went to the market yesterday with my brother",
    "i took a tablet last night", "my doctor asked me to come back on monday",
    "i work in an office and drink tea every day", "please tell me what to do",
    "i am a teacher and i have two children", "this started after dinner",
    "i have an appointment tomorrow morning", "can you help me with this",
    "i have diabetes and high blood pressure", "thank you for your help",
    "i have been working for three days", "my father had an operation last year",
    "i would like some advice about my health", "i am 30 years old", "i am a 60 year old man from karachi",
    "my hands are clean and my eyes are brown", "i eat meals with my family on the stairs",
    "i walk up the stairs every day", "he keeps his papers on the table", "when i go home i read a book",
    "i feel good and i am happy today", "she has two sisters and lives in a big house",
    "i visited my uncle and we had lunch", "i have a question about my medicine",
    "i have a car and a house", "i am experiencing delays and problems at work", "he has a meeting at night",
]
# Hand-written sentences: (text, present concepts, denied concepts).
# HAND_DEV was used to choose SIMILARITY and the ordinary sentences in NEGATIVE.
HAND_DEV = [
    ("I have nausea, vomiting, cough and fever.", {"nausea", "vomiting", "cough", "fever"}, set()),
    ("I am experiencing nausea, vomiting, fever, cough and chest pain.",
     {"nausea", "vomiting", "fever", "cough", "chest_pain"}, set()),
    ("I have been experiencing nausea and vomiting since yesterday, with a mild fever.",
     {"nausea", "vomiting", "fever"}, set()),
    ("My head hurts and I feel dizzy when I stand up.", {"headache", "dizziness"}, set()),
    ("I threw up twice last night and my stomach is cramping.", {"vomiting", "abdominal_pain"}, set()),
    ("No fever, but I do have a runny nose and a scratchy throat.", {"runny_nose", "sore_throat"}, {"fever"}),
    ("She denies chest pain and shortness of breath but reports palpitations.", {"palpitations"},
     {"chest_pain", "dyspnea"}),
    ("I can't sleep and I am always exhausted.", {"insomnia", "fatigue"}, set()),
    ("There is a burning sensation when I urinate.", {"dysuria"}, set()),
    ("My ankles are swollen and I get breathless on the stairs.", {"edema", "dyspnea"}, set()),
    ("I have loose motions and belly cramps after eating out.", {"diarrhea", "abdominal_pain"}, set()),
    ("I broke out in an itchy rash on both arms.", {"rash", "itching"}, set()),
    ("My lower back has been aching for two weeks.", {"back_pain"}, set()),
    ("I feel hot and I am shivering.", {"fever", "chills"}, set()),
    ("I went to work today and then visited my cousin.", set(), set()),
    ("I am 30 years old and I would like some advice.", set(), set()),
    ("I don't have a cough or a sore throat, only a headache.", {"headache"}, {"cough", "sore_throat"}),
    ("My skin and eyes have turned yellow.", {"jaundice"}, set()),
    ("I have acid coming up into my throat after meals.", {"heartburn"}, set()),
    ("My heart keeps pounding and my hands go numb.", {"palpitations", "numbness"}, set()),
]

# HAND_TEST was written after HAND_DEV and before any score on it was seen. It is only
# used for the final scores; nothing was adjusted because of its results.
HAND_TEST = [
    ("I have had a bad cough and a high temperature since Monday.", {"cough", "fever"}, set()),
    ("Feeling queasy all day and I vomited once.", {"nausea", "vomiting"}, set()),
    ("My throat is sore and my nose is blocked.", {"sore_throat", "runny_nose"}, set()),
    ("I have a pounding headache but no fever.", {"headache"}, {"fever"}),
    ("Every joint in my body hurts and I am very tired.", {"joint_pain", "fatigue"}, set()),
    ("I get short of breath when I walk and my legs are swollen.", {"dyspnea", "edema"}, set()),
    ("I haven't had any diarrhea, just stomach cramps.", {"abdominal_pain"}, {"diarrhea"}),
    ("I passed out in the kitchen this morning.", {"syncope"}, set()),
    ("It stings when I pass urine and I go very often.", {"dysuria", "urinary_frequency"}, set()),
    ("I am constipated and have no appetite.", {"constipation", "appetite_loss"}, set()),
    ("I noticed blood in my urine yesterday.", {"hematuria"}, set()),
    ("I have been coughing up blood for two days.", {"hemoptysis"}, set()),
    ("My chest feels tight and my left arm is tingling.", {"chest_pain", "numbness"}, set()),
    ("I have heartburn after spicy food.", {"heartburn"}, set()),
    ("I feel dizzy and weak.", {"dizziness", "weakness"}, set()),
    ("My skin is very itchy at night.", {"itching"}, set()),
    ("The patient reports fever and chills but denies cough.", {"fever", "chills"}, {"cough"}),
    ("I am a 52 year old man with diabetes and I have back pain.", {"back_pain"}, set()),
    ("I would like to book a check-up for next week.", set(), set()),
    ("My son starts school in September and I drive him there.", set(), set()),
    ("I drank some water and went to bed early.", set(), set()),
    ("I have lost a lot of weight and I sweat heavily at night.", {"weight_loss", "sweating"}, set()),
    ("My vision is blurry and I have a severe headache.", {"blurred_vision", "headache"}, set()),
    ("I feel anxious and I can't sleep.", {"anxiety", "insomnia"}, set()),
    ("I have nausea without vomiting.", {"nausea"}, {"vomiting"}),
]


def _split_synonyms():
    """Hold out one synonym of every concept that has at least three."""
    rng = random.Random(config.RANDOM_STATE)
    train, held = [], []
    for key, c in SYMPTOMS.items():
        syn = list(c[1])
        h = rng.choice(syn[1:]) if len(syn) >= 3 else None
        held += [(h, key)] if h else []
        train += [(s, key) for s in syn if s != h]
    return train, held


def _generate(terms, n, seed):
    """Fill templates with random terms and remember where each term was placed."""
    rng = random.Random(seed)
    data = []
    for _ in range(n):
        text, spans = "", []
        for i, part in enumerate(rng.choice(TEMPLATES).split("{}")):
            if i:
                term = rng.choice(terms)[0]
                spans.append((len(text), len(text) + len(term)))
                text += term
            text += part
        data.append((text, spans))
    return data


def _tokens(data):
    """BioBERT vector and B/I/O label of every word piece."""
    X, y = [], []
    for (vec, off), (_, spans) in zip(encode([d[0] for d in data]), data):
        for v, (a, b) in zip(vec, off):
            tag = "O"
            for s, e in spans:
                if s <= a and b <= e:
                    tag = "B" if a == s else "I"
            X.append(v)
            y.append(tag)
    return np.array(X), np.array(y)


def train_ner():
    """Train the B/I/O layer and store reference vectors for normalisation."""
    train, held = _split_synonyms()
    data = _generate(train, 1200, 1) + [(s, []) for s in NEGATIVE] * 8
    X, y = _tokens(data)
    clf = LogisticRegression(C=0.05, max_iter=400, class_weight="balanced").fit(X, y)

    # Reference vector of every synonym, plus the mean used to centre the space. Raw BERT
    # vectors all point in a similar direction; centring makes cosine similarity useful.
    terms = [(s, k) for k, c in SYMPTOMS.items() for s in c[1]]
    V = np.array([v.mean(0) for v, _ in encode([s for s, _ in terms])])
    joblib.dump({"clf": clf, "terms": terms, "vectors": V, "centre": V.mean(0)}, NER_FILE)
    load_head.cache_clear()
    metrics = evaluate(held)
    write_json(NER_METRICS, metrics)
    return metrics


@lru_cache
def load_head():
    if not NER_FILE.exists():
        raise FileNotFoundError("BioBERT NER layer not trained yet. Run: python main.py train-ner")
    return joblib.load(NER_FILE)


# ---------------------------------------------------------------- extraction
SIMILARITY = 0.80   # chosen on HAND_DEV; below this a span is reported as "unmapped" instead of guessed
NEG_CUE = re.compile(r"\b(no|not|without|denies|deny|denied|never|neither|nor|don't|do not|doesn't|does not"
                     r"|didn't|did not|haven't|have not|hasn't|has not)\b")
# Words that end the reach of a negation, e.g. "no fever BUT I have cough"
NEG_STOP = re.compile(r"[.;!?]|\b(but|however|although|except|only|reports?|complains?|i have|i do have"
                      r"|i am|i'm|i feel|and have|with)\b")
NEG_FALSE = re.compile(r"\b(not only|no doubt|not sure if|not getting better|no relief)\b")
SEVERITY = re.compile(r"\b(mild|slight|moderate|severe|intense|terrible|extreme|high|bad|strong|unbearable|low[- ]grade)\b")
DURATION = re.compile(
    r"\b(since (?:yesterday|today|this morning|last (?:night|week|month|year)"
    r"|monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
    r"|(?:for|since|from) (?:the )?(?:(?:last|past) )?(?:\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|several|a few|many)"
    r" (?:hour|day|week|month|year)s?"
    r"|(?:\d+|one|two|three|four|five|six|seven) (?:hour|day|week|month|year)s? ago)\b")
AGE = re.compile(r"\b(\d{1,3})[- ]?(?:years?[- ]old|yrs?[- ]old|y/?o)\b|\bage[d:]?\s*(?:is\s*)?(\d{1,3})\b"
                 r"|\bi(?:'m| am)\s+(\d{1,3})\b(?!\s*(?:%|kg|cm|days?|weeks?|months?|hours?|minutes?))")
CHILD = re.compile(r"\b(baby|infant|newborn|toddler|child|kid|\d+[- ](?:day|week|month)s?[- ]old)\b")


def find_age(text):
    """Age stated in a text ('I am 45', '45 years old', 'age is 45') or None."""
    m = AGE.search(text.lower().replace("\u2019", "'"))
    age = int(next(g for g in m.groups() if g)) if m else None
    return age if age is not None and age <= 120 else None


def _negated(text, start):
    """True when a negation cue appears before the entity with nothing ending its reach."""
    before = NEG_FALSE.sub(lambda m: " " * len(m.group()), text[:start])
    cues = list(NEG_CUE.finditer(before))
    return bool(cues) and not NEG_STOP.search(before[cues[-1].end():])


def _severity(text, start):
    """Adjective directly before the entity: 'mild fever', 'a severe dry cough'."""
    before = re.split(r"[,.;]|\band\b|\bor\b|\bbut\b", text[:start])[-1]
    m = list(SEVERITY.finditer(" ".join(before.split()[-3:])))
    return m[-1].group() if m else None


def _exact(text, group):
    """All vocabulary terms in the text as (start, end, concept), longest match first."""
    terms = sorted(((s, k) for k, c in group.items() for s in c[1]), key=lambda t: -len(t[0]))
    used, out = [], []
    for s, k in terms:
        for m in re.finditer(rf"\b{re.escape(s)}\b", text):
            if not any(m.start() < b and a < m.end() for a, b in used):
                used.append((m.start(), m.end()))
                out.append((m.start(), m.end(), k))
    return out


def extract_conditions(text):
    """Medical-history concepts in a text (vocabulary search with negation)."""
    text, out = text.lower().replace("\u2019", "'"), {}
    for a, b, k in _exact(text, CONDITIONS):
        item = {"concept": k, "name": CONDITIONS[k][0], "text": text[a:b], "negated": _negated(text, a),
                "method": "vocabulary only", "score": 1.0}
        if k not in out or (out[k]["negated"] and not item["negated"]):     # denied and stated: keep stated (safer)
            out[k] = item
    return list(out.values())


def ner_spans(text):
    """Character spans that the BioBERT NER layer labels as symptoms."""
    head = load_head()
    vec, off = encode([text])[0]
    if not len(vec):
        return []
    classes = list(head["clf"].classes_)
    proba = head["clf"].predict_proba(vec)
    tags = [classes[i] for i in proba.argmax(1)]
    spans = []
    for i, ((a, b), tag) in enumerate(zip(off, tags)):
        a, b = int(a), int(b)
        # Word pieces of one word stay together ("vomit" + "##ing").
        same_word = i > 0 and int(off[i - 1][1]) == a and text[a:b].isalnum() and text[a - 1].isalnum()
        touching = bool(spans) and spans[-1][1] == a
        if tag == "O" and not (same_word and touching):
            continue
        if spans and a - spans[-1][1] <= 1 and (tag == "I" or (same_word and touching)):
            spans[-1][1] = b
            spans[-1][2].append(i)
        else:
            spans.append([a, b, [i]])
    out = []
    for a, b, ix in spans:
        while b > a and not text[b - 1].isalnum():       # drop a trailing full stop or comma
            b -= 1
        if b > a:
            out.append((a, b, float(1 - proba[ix][:, classes.index("O")].mean())))
    return out


def normalise(span_text):
    """Nearest vocabulary concept for a phrase, by cosine similarity of BioBERT vectors."""
    head = load_head()
    v = encode([span_text])[0][0].mean(0) - head["centre"]
    R = head["vectors"] - head["centre"]
    sim = R @ v / (np.linalg.norm(R, axis=1) * np.linalg.norm(v) + 1e-9)
    i = int(sim.argmax())
    return head["terms"][i][1], float(sim[i])


def extract(user_text, age=None, gender=None, use_lexicon=True):
    """Full extraction for one message. Returns a JSON-ready dictionary."""
    text = user_text.lower().replace("’", "'")
    exact = _exact(text, SYMPTOMS) if use_lexicon else []
    found, unmapped, covered = {}, [], set()

    def add(concept, a, b, method, score):
        item = {"concept": concept, "name": SYMPTOMS[concept][0], "text": text[a:b], "negated": _negated(text, a),
                "severity": _severity(text, a), "method": method, "score": round(score, 3)}
        # A symptom that is both denied and stated somewhere is kept as stated (safer).
        if concept not in found or (found[concept]["negated"] and not item["negated"]):
            found[concept] = item

    conditions = _exact(text, CONDITIONS)
    for a, b, p in ner_spans(text):
        inside = [m for m in exact if m[0] < b and a < m[1]]
        if inside:                                       # BioBERT span confirmed by the vocabulary
            for m in inside:
                add(m[2], m[0], m[1], "BioBERT NER + vocabulary", p)
                covered.add(m)
        elif not any(m[0] < b and a < m[1] for m in conditions):
            concept, sim = normalise(text[a:b])
            if sim >= SIMILARITY:
                add(concept, a, b, "BioBERT NER + BioBERT similarity", sim)
            elif b - a > 2:
                unmapped.append({"text": text[a:b], "closest": SYMPTOMS[concept][0], "similarity": round(sim, 3)})
    for m in exact:                                      # second pass: anything NER missed
        if m not in covered:
            add(m[2], m[0], m[1], "vocabulary only", 1.0)

    if age is None:
        age = find_age(text)
    if gender is None:
        if re.search(r"\b(female|woman|girl)\b", text):
            gender = "F"
        elif re.search(r"\b(male|man|boy)\b", text):
            gender = "M"
    return {"symptoms": list(found.values()), "conditions": extract_conditions(text), "unmapped": unmapped,
            "duration": [m.group() for m in DURATION.finditer(text)],
            "age": age if age is not None and 0 <= age <= 120 else None, "gender": gender, "child_mentioned": bool(CHILD.search(text))}


# ---------------------------------------------------------------- evaluation
def _prf(pairs):
    tp = sum(len(g & p) for g, p in pairs)
    fp = sum(len(p - g) for g, p in pairs)
    fn = sum(len(g - p) for g, p in pairs)
    p, r = tp / ((tp + fp) or 1), tp / ((tp + fn) or 1)
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / ((p + r) or 1), 3),
            "tp": tp, "fp": fp, "fn": fn}


def _concepts(result, negated):
    return {s["concept"] for s in result["symptoms"] if s["negated"] == negated}


def evaluate(held=None):
    """NLP scores on text that was not used for training."""
    held = held or _split_synonyms()[1]
    hit = total = extra = 0
    for text, spans in _generate(held, 200, 99):
        got = ner_spans(text)
        hit += sum(any(a < e and s < b for a, b, _ in got) for s, e in spans)
        total += len(spans)
        extra += sum(not any(a < e and s < b for s, e in spans) for a, b, _ in got)
    res = {"unseen_synonyms_ner": {"entities": total, "found": hit, "recall": round(hit / total, 3), "false_spans": extra,
                                   "note": "same sentence templates as training, so this score is optimistic"}}
    for name, sents in (("dev", HAND_DEV), ("test", HAND_TEST)):
        block = {"sentences": len(sents)}
        for label, lex in (("biobert_only", False), ("full_system", True)):
            out = [extract(t, use_lexicon=lex) for t, _, _ in sents]
            block[label] = _prf([(g, _concepts(o, False)) for (_, g, _), o in zip(sents, out)])
        block["negation"] = _prf([(n, _concepts(o, True)) for (_, _, n), o in zip(sents, out)])
        block["errors"] = [{"text": t, "expected": sorted(g), "got": sorted(_concepts(o, False)), "unmapped": o["unmapped"]}
                           for (t, g, _), o in zip(sents, out) if g != _concepts(o, False)]
        res["handwritten_" + name] = block
    return res
