"""
pipeline.py - entry point used by the chat, the web page, the CLI and the HTTP API.

process() hands every request to the central orchestrator (orchestrator.py). The functions below are shared
building blocks the agents call (safety signals, allergies, advice text, storage).

Order of the architecture diagram (now executed by the orchestrator, partly in parallel):

  governance ON   User Agent -> Governance Agent -> BioBERT -> 517 features -> MIMIC mapping
                  -> ML models -> formulary chosen by the policy -> report
  governance OFF  User Agent -> BioBERT -> 517 features -> MIMIC mapping -> ML models
                  -> international formulary -> report

Both modes run exactly the same NLP, feature, mapping, prediction and safety code.
"""
import re

import config
from medagent import medicine_kb, ml_models, nlp_biobert
from medagent.utils import append_csv, get_logger, write_json

log = get_logger("pipeline")
DISCLAIMER = "AI-GENERATED EDUCATIONAL MEDICAL RECOMMENDATION — NOT A VALID CLINICAL PRESCRIPTION."
PREDICTIONS = config.PROCESSED / "model_predictions.csv"
RESULTS = {True: config.PROCESSED / "governance_enabled_results.csv", False: config.PROCESSED / "governance_disabled_results.csv"}
FINAL = config.PROCESSED / "final_medical_recommendations.csv"

# Safety net: plain patterns that work even when the NLP model misses an unusual wording.
URGENT = [
    (r"chest\b.{0,20}\b(tight|pain|pressure|heavy|hurt|squeez)|\b(tight|pressure|pain|heav|squeez)\w*.{0,15}\bchest", "Chest symptoms can be a sign of a heart attack."),
    (r"\b(can't|cannot|can not|hard to|struggling to|unable to) breathe?\b", "Difficulty breathing needs urgent assessment."),
    (r"\b(face|arm|leg|one side)\b.{0,20}\b(droop|weak|paraly)", "Weakness on one side can be a sign of a stroke."),
    (r"\bworst headache\b|\bthunderclap\b", "A sudden, extreme headache needs urgent assessment."),
    (r"\b(unconscious|unresponsive|collapsed)\b", "Loss of consciousness needs urgent assessment."),
    (r"\b(throat|tongue|lips?)\b.{0,15}\b(swell|swollen|clos)", "Swelling of the throat or tongue can block breathing."),
    (r"\boverdos|\bpoison", "Possible poisoning or overdose needs emergency care."),
    (r"\bsuicid|\bkill myself|\bend my life", "If you are thinking about ending your life, contact local emergency services or someone you trust right now. You do not have to face this alone."),
]


def find_alerts(text, extraction):
    low = text.lower().replace("’", "'")
    present = {s["concept"] for s in extraction["symptoms"] if not s["negated"]}
    alerts = medicine_kb.red_flags(present)
    for pattern, msg in URGENT:
        if any(not nlp_biobert._negated(low, m.start()) for m in re.finditer(pattern, low)):
            alerts.append(msg)
    if any("heart attack" in a for a in alerts[1:]) and "chest_pain" in present:
        alerts = [a for a in alerts if a != URGENT[0][1]]           # avoid saying the same thing twice
    return list(dict.fromkeys(alerts))


# Other names of the medicines in the knowledge bases, for allergies. The second group are related pain relievers (NSAIDs).
ALLERGY_NAMES = {"Paracetamol": "paracetamol|acetaminophen|panadol|tylenol|disprol",
                 "Acetaminophen": "paracetamol|acetaminophen|panadol|tylenol|disprol",
                 "Ibuprofen": "ibuprofen|brufen|advil|nsaids?|aspirin|disprin|naproxen|diclofenac|painkillers?"}


def find_allergies(text):
    """Words after 'allergic to' / 'allergy to' (or before 'allergy'); denied allergies are ignored."""
    low, out = text.lower().replace("’", "'"), []
    for m in re.finditer(r"\ballerg(?:ic|y|ies)\s+(?:to|is|are|:)\s*([^.;!?]+)|\b([a-z]+)\s+allergy\b", low):
        if not nlp_biobert._negated(low, m.start()):
            out += [w.strip() for w in re.split(r",|\band\b|\bor\b|\bbut\b|\bwith\b", m.group(1) or m.group(2)) if w.strip() not in ("", "an", "any", "my", "the")]
    return out


def withhold_allergies(meds, allergies):
    """Move a medicine to 'withheld' when the user is allergic to it, to one of its brands or to a related medicine."""
    said, keep = " ".join(allergies), []
    for o in meds["options"]:
        brands = "|".join(re.escape(p["brand"].lower().split()[0]) for p in o["products"] if len(p["brand"].split()[0]) > 3)
        names = "|".join(x for x in (ALLERGY_NAMES.get(o["generic_name"], ""), re.escape(o["generic_name"].lower()), brands) if x)
        if said and re.search(rf"\b(?:{names})\b", said):
            meds["withheld"].append({"generic_name": o["generic_name"], "reason": "You mentioned an allergy to this or a related medicine",
                                     "source": "user"})
        else:
            keep.append(o)
    covered = {s for o in keep for s in o["for_symptoms"]}
    meds["not_covered"] = sorted(set(meds["not_covered"]) | {s for o in meds["options"] for s in o["for_symptoms"] if s not in covered})
    meds["options"] = keep
    return meds


def process(request, governance_on=True, model="all", chain=None, save=True, session_id=None):
    """Run one request through the collaborating agents and return a JSON-ready result.

    request: text (required), age, gender ('F'/'M'), history, consent, purpose

    Since the collaborative-agent change this function no longer runs the steps itself: it hands the request to the
    central orchestrator (orchestrator.py), which coordinates the eight agents with structured JSON messages.
    The signature and the result format are unchanged, so the chat, the web page, the CLI and the HTTP API all use it.
    New in the result: `collaboration` (message log) and `cia` (controls applied); status can now also be "failed".
    """
    from medagent.orchestrator import Orchestrator
    return Orchestrator(chain).run(request, governance_on, model, save, session_id)


def _missing(ex):
    out = [label for label, v in (("age", ex["age"]), ("gender", ex["gender"]), ("duration of symptoms", ex["duration"])) if not v]
    if not ex["conditions"]:
        out.append("medical history")
    return out + ["allergies", "current medicines", "pregnancy status (if relevant)"]


def _advice(ex, alerts, meds):
    if alerts:
        return ("URGENT: " + " ".join(alerts) + " Call your local emergency number or go to the nearest emergency department now "
                "(in Pakistan: Rescue 1122 where available).")
    if not any(not s["negated"] for s in ex["symptoms"]):
        return "No symptom was recognised. Please describe the symptoms in other words or speak to a healthcare professional."
    txt = meds["blocked"] or ("The medicines listed are references from the selected formulary, not a prescription. "
                              "Ask a doctor or pharmacist whether any of them is suitable for you, and in what dose.")
    return txt + " See a doctor if symptoms are severe, last more than a few days, get worse or new symptoms appear."


def _store(r):
    """Append to the output CSV files. The user's free text is not written to any CSV."""
    sym = "; ".join(s["name"] for s in r["extraction"]["symptoms"] if not s["negated"])
    base = {"processing_id": r["processing_id"], "timestamp": r["timestamp"], "governance_enabled": r["governance_enabled"]}
    append_csv(PREDICTIONS, [base | {"model": p["model"], "prediction": p["prediction"],
                                     "confidence_uncalibrated": p["confidence_uncalibrated"]} for p in r["predictions"].values()])
    g, f, meds = r["governance"] or {}, r["final_prediction"], r["medicines"]
    append_csv(RESULTS[r["governance_enabled"]], [base | {
        "symptoms": sym, "model": f["model"], "predicted_group": f["prediction"], "confidence_uncalibrated": f["confidence_uncalibrated"],
        "jurisdiction": r["jurisdiction"], "knowledge_base": meds["formulary"], "policy_version": g.get("policy_version", ""),
        "policy_status": g["check"]["status"] if g else "not checked (governance off)", "policy_txid": g["check"]["txid"] if g else "",
        "audit_txid": g.get("audit_txid") or "", "generic_medicines": "; ".join(o["generic_name"] for o in meds["options"]),
        "brands": "; ".join(p["brand"] for o in meds["options"] for p in o["products"]),
        "emergency_alert": bool(r["emergency_alerts"])}])
    rows = [base | {"symptoms": sym, "for_symptoms": "; ".join(o["for_symptoms"]), "generic_name": o["generic_name"], "brand_name": p["brand"],
                    "category": o["category"], "company": p["company"], "country": p["country"], "registration_no": p["registration_no"],
                    "registration_status": p["registration_status"], "product_source": p["source_url"], "clinical_source": o["clinical_url"],
                    "recommendation": r["recommendation"], "disclaimer": DISCLAIMER} for o in meds["options"] for p in o["products"]]
    if not rows:
        blank = dict.fromkeys(("for_symptoms", "generic_name", "brand_name", "category", "company", "country", "registration_no",
                               "registration_status", "product_source", "clinical_source"), "")
        rows = [base | {"symptoms": sym} | blank | {"recommendation": r["recommendation"], "disclaimer": DISCLAIMER}]
    append_csv(FINAL, rows)
    from medagent.reports import report_html
    write_json(config.REPORTS / f"{r['processing_id']}.json", r)
    (config.REPORTS / f"{r['processing_id']}.html").write_text(report_html(r), encoding="utf-8")


def compare(request, model="all", chain=None, save=True):
    """Run the same request with governance on and off and list what differs."""
    on, off = process(request, True, model, chain, save), process(request, False, model, chain, save)
    if on["status"] == "blocked":
        return {"on": on, "off": off, "rows": [], "same_clinical_result": None,
                "summary": f"With governance the request was stopped ({on['block_reason']}). Without governance it was processed."}

    def brands(r):
        return "; ".join(f"{o['generic_name']}: " + ", ".join(p["brand"] for p in o["products"]) for o in r["medicines"]["options"]) or "none"

    def ids(r):
        return [(s["concept"], s["negated"]) for s in r["extraction"]["symptoms"]]

    def accuracy(r):
        """Measured accuracy of every model that was used, on patients it never saw, next to simple guessing."""
        m = ml_models.load_metrics()["models"]
        return ("; ".join(f"{m[k]['name']} {m[k]['test']['accuracy']:.0%}" for k in r["predictions"])
                + f"; always guessing the most frequent group {m['dummy']['test']['accuracy']:.0%}")
    g = on["governance"]
    same = (ids(on) == ids(off) and on["features"]["vector"] == off["features"]["vector"] and on["predictions"] == off["predictions"])
    pairs = [
        ("Extracted symptoms", *("; ".join(s["name"] for s in r["extraction"]["symptoms"] if not s["negated"]) for r in (on, off))),
        ("Predicted group", on["final_prediction"]["prediction"], off["final_prediction"]["prediction"]),
        ("Model used", on["final_prediction"]["model"], off["final_prediction"]["model"]),
        ("Confidence (uncalibrated)", *(f"{r['final_prediction']['confidence_uncalibrated']:.1%}" for r in (on, off))),
        ("Model accuracy on unseen patients", accuracy(on), accuracy(off)),
        ("Governance", f"ON - policy v{g['policy_version']}", "OFF"),
        ("Policy verification", g["check"]["status"], "not checked"),
        ("Consent and privacy rules", "enforced", "not enforced"),
        ("Audit record on blockchain", g["audit_txid"] or "node offline - not recorded", "none"),
        ("Jurisdiction", on["jurisdiction"], off["jurisdiction"]),
        ("Knowledge base", *(medicine_kb.load_kb(r["medicines"]["formulary"])["title"] for r in (on, off))),
        ("Medicine references", brands(on), brands(off)),
        ("Withheld", *("; ".join(f"{w['generic_name']} ({w['reason']})" for w in r["medicines"]["withheld"]) or "none" for r in (on, off))),
        ("Symptoms without a reference", *(", ".join(r["medicines"]["not_covered"]) or "none" for r in (on, off))),
    ]
    rows = [{"item": a, "governance_on": b, "governance_off": c, "different": b != c} for a, b, c in pairs]
    return {"on": on, "off": off, "rows": rows, "same_clinical_result": same,
            "summary": ("The extracted symptoms, the 517 features and all model predictions are identical in both modes. "
                        if same else "WARNING: the clinical part differs between the modes. ") +
                       "Governance changed the privacy checks, the policy verification, the audit record and the formulary."}
