"""Creates docs/Technical_Documentation.docx. All numbers are read from the saved results."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

import config
from medagent import governance, medicine_kb
from medagent.ml_models import load_metrics
from medagent.utils import read_json

M, N = load_metrics(), read_json(config.MODELS / "biobert_ner_metrics.json")
REP = pd.read_csv(config.PROCESSED / "feature_mapping_report.csv")
PAR = pd.read_csv(config.MODELS / "parameter_check.csv")
POL, LED = read_json(governance.CURRENT), read_json(governance.LEDGER)
KB = {k: medicine_kb.load_kb(k) for k in ("pakistan_drap", "international_openfda")}
T, GREEN = N["handwritten_test"], RGBColor(0x0F, 0x4C, 0x3A)
mod = M["models"]

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.3)
sec.top_margin = sec.bottom_margin = Cm(2.2)
for name, size, before, after in (("Normal", 11, 0, 6), ("Title", 26, 0, 6), ("Heading 1", 17, 20, 6), ("Heading 2", 13, 12, 4)):
    s = doc.styles[name]
    s.font.name, s.font.size = "Calibri", Pt(size)
    s.element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:asciiTheme"), "minorHAnsi")
    s.paragraph_format.space_before, s.paragraph_format.space_after = Pt(before), Pt(after)
    if name != "Normal":
        s.font.color.rgb, s.font.bold = GREEN, True
        s.paragraph_format.keep_with_next = True


def field(par, code):
    for kind, text in (("begin", None), (None, code), ("separate", None), ("end", None)):
        r = par.add_run()._r
        if kind:
            e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), kind)
        else:
            e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = text
        r.append(e)


def H(text, level=1): doc.add_heading(text, level)
def P(text): return doc.add_paragraph(text)


def B(items, style="List Bullet"):
    for i in items:
        p = doc.add_paragraph(style=style)
        p.paragraph_format.space_after = Pt(3)
        head, sep, rest = i.partition("::")
        if sep:
            p.add_run(head + ": ").bold = True
        p.add_run((rest if sep else head).strip())


def TABLE(head, rows, widths, size=9):
    t = doc.add_table(rows=1, cols=len(head), style="Table Grid")
    t.alignment, t.autofit = WD_TABLE_ALIGNMENT.CENTER, False
    for r_i, row in enumerate([head, *rows]):
        cells = t.rows[0].cells if r_i == 0 else t.add_row().cells
        for c, text, w in zip(cells, row, widths):
            c.width = Cm(w)
            p = c.paragraphs[0]
            p.paragraph_format.space_after = Pt(2)
            run = p.add_run(str(text))
            run.font.size = Pt(size)
            if r_i == 0:
                run.bold = True
                sh = OxmlElement("w:shd")
                for k, v in (("val", "clear"), ("color", "auto"), ("fill", "DCEBE4")):
                    sh.set(qn("w:" + k), v)
                c._tc.get_or_add_tcPr().append(sh)
    h = OxmlElement("w:tblHeader"); t.rows[0]._tr.get_or_add_trPr().append(h)
    for row in t.rows:
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def PIC(path, caption, width=15.5):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next = True
    shape = p.add_run().add_picture(str(path), width=Cm(width))
    shape._inline.docPr.set("descr", caption)
    c = doc.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = c.add_run(caption); r.italic = True; r.font.size = Pt(9)


def architecture():
    fig, ax = plt.subplots(figsize=(10, 4.6)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 4.6)
    boxes = {"User": (0.1, 3.3, "#EEF3F0"), "Local AI Agent\n(Streamlit / CMD)": (2.1, 3.3, "#DCEBE4"), "Governance Agent\n(Python rule engine)": (4.1, 3.3, "#F6D98B"),
             "MultiChain\npolicy + audit": (4.1, 1.75, "#F6D98B"), "BioBERT NLP\nAgent": (6.1, 3.3, "#DCEBE4"), "517 features": (8.1, 3.3, "#DCEBE4"),
             "MIMIC-IV Demo\n2.2 mapping": (8.1, 1.75, "#DCEBE4"), "RF + SVM + GB\n+ ensemble": (8.1, 0.2, "#DCEBE4"), "Medicine agent\nDRAP or openFDA": (5.1, 0.2, "#F6D98B"),
             "Report": (2.1, 0.2, "#DCEBE4")}
    for t, (x, y, c) in boxes.items():
        ax.add_patch(plt.Rectangle((x, y), 1.7, 1, fc=c, ec="#0F4C3A", lw=1)); ax.text(x + .85, y + .5, t, ha="center", va="center", fontsize=9)
    for a, b in (((1.8, 3.8), (2.1, 3.8)), ((3.8, 3.8), (4.1, 3.8)), ((5.8, 3.8), (6.1, 3.8)), ((7.8, 3.8), (8.1, 3.8)), ((8.95, 3.3), (8.95, 2.75)),
                 ((8.95, 1.75), (8.95, 1.2)), ((8.1, .7), (6.8, .7)), ((5.1, .7), (3.8, .7)), ((2.1, .9), (.95, 3.3))):
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="->", color="#0F4C3A", lw=1.4))
    ax.annotate("", (4.95, 2.75), (4.95, 3.3), arrowprops=dict(arrowstyle="<->", color="#A86B00", lw=1.4))
    ax.annotate("", (5.6, 1.2), (5.3, 1.75), arrowprops=dict(arrowstyle="->", color="#A86B00", lw=1.4, ls="--"))
    ax.text(5.6, 1.42, "policy selects formulary", fontsize=8, color="#7A4E00")
    f = ROOT / "docs/images/architecture.png"; fig.savefig(f, dpi=170, bbox_inches="tight"); plt.close(fig)
    return f


# ---------------------------------------------------------------- cover
doc.add_paragraph("AI Medical Agent with Blockchain Governance", style="Title")
P("Technical documentation: BioBERT v1.1, MIMIC-IV Demo 2.2, machine learning and MultiChain")
p = P(""); p.add_run("AI-generated educational medical recommendation system. Not a medical device and not a source of valid prescriptions.").bold = True
H("Summary")
P("The system reads symptoms in normal language, extracts them with BioBERT, represents them as 517 clinical features, predicts a body-system group with three "
  "machine learning models and lists medicine references. A governance layer checks consent and privacy rules and decides which country's medicine register is used. "
  "The rules are stored and verified on a MultiChain blockchain and executed in Python.")
B([f"Governance works as intended:: with the same input, governance ON gives Pakistani products from the DRAP register and OFF gives US products from openFDA. Symptoms, features and predictions stay identical.",
   f"Symptom extraction:: F1 {T['full_system']['f1']:.2f} on {T['sentences']} purpose-written sentences that were not used for development.",
   f"Prediction is weak:: Random Forest reaches {mod['rf']['test']['accuracy']:.0%} accuracy on unseen patients, the baseline {mod['dummy']['test']['accuracy']:.0%}. With only the information a chat user gives, "
   f"accuracy is {mod['rf']['test_user_style_input']['accuracy']:.0%}. 100 patients are too few, so the prediction is shown but never used to choose medicines."])
H("Contents")
field(doc.add_paragraph(), 'TOC \\o "1-1" \\h \\z \\u')
H("1. Introduction")
P("Language models can give medical information, but it is usually unclear which rules they follow, which country the information is valid for and whether the rules were changed. "
  "This project combines a biomedical language model, classical machine learning and a private blockchain to make these points visible and testable.")
H("2. Problem statement")
B(["A medicine name that is correct in one country may not be registered in another.", "Health data is sensitive: consent, data minimisation and removal of identifiers are needed before processing.",
   "Rules stored in an ordinary file can be changed without a trace.", "AI output often hides how unreliable it is."])
H("3. Objectives")
B(["Extract symptoms from free text with the local BioBERT v1.1 model.", "Build a documented representation with exactly 517 features and map it to MIMIC.",
   "Train and fairly evaluate Random Forest, SVM and Gradient Boosting.", "Store versioned policies on MultiChain and execute them at runtime.",
   "Compare governance ON and OFF while the clinical part stays the same."])

H("4. System architecture")
PIC(ROOT / "docs/images/reference_architecture.png", "Figure 1. Overall architecture: Local AI Agent, blockchain governance, BioBERT, MIMIC-IV Demo and ensemble learning.")
P("Figure 1 shows the overall idea. Figure 2 shows the same flow with the modules of this project, including the medicine step.")
PIC(architecture(), "Figure 2. Implemented modules. Yellow parts belong to the governance layer.")
TABLE(["Layer", "Technology", "File"], [["Interface", "Streamlit and command line, both with a chat", "app.py, main.py, chat.py"], ["Governance", "Python rule engine, MultiChain 2.3.3", "governance.py, multichain_client.py"],
      ["NLP", "BioBERT v1.1, PyTorch, scikit-learn", "nlp_biobert.py, lexicon.py"], ["Data", "pandas", "features.py, mimic_mapping.py"],
      ["Prediction", "scikit-learn", "ml_models.py"], ["Medicines", "DRAP register, openFDA, MHRA", "kb_builder.py, medicine_kb.py"]], [3, 6.5, 6.5])
P("The Local AI Agent is not a cloud service such as GPT-4. Questions are answered on this computer: the agents are Python modules, and the locally installed Ollama can optionally "
  "rewrite a finished result in simple language. Its text is rejected if it contains a dose or a medicine that is not in the result.")

H("5. Agent-based workflow")
TABLE(["Agent", "What happens for “I have nausea, vomiting, cough and fever.”"], [
    ["1. User Agent", "Accepts the text (3 to 2000 characters) with optional age, gender and history; creates a random processing id."],
    ["2. Governance Agent", "Reads the newest policy from MultiChain, checks its hash, executes seven rules and writes an audit entry. Without consent it stops here."],
    ["3. BioBERT NLP Agent", "Finds nausea, vomiting, cough and fever; none is negated."],
    ["4. Feature Agent", "Creates 517 values: 4 known, 513 not mentioned."],
    ["5. MIMIC Mapping Agent", "Nausea, vomiting and fever have ICD codes in the demo data, cough has none. The record is added to user_mapped_records.csv."],
    ["6. ML Agent", "Random Forest, SVM and Gradient Boosting predict; the ensemble averages their probabilities."],
    ["7. Medicine Agent", "Checks emergency signs, then lists medicines whose official label names the symptom, from the formulary selected by the policy."],
    ["8. Report Agent", "Writes the HTML report, the JSON file and the CSV rows."]], [4, 12])

P("The user can type normal sentences in a chat, in the browser or in CMD. Both use the same class in chat.py. It asks for consent, joins the messages of one case and sends them through the agents above, so a follow-up such as “I am allergic to Brufen” changes the answer. "
  "The chat is not a language model: every answer is built from the results of the agents.")
PIC(ROOT / "docs/images/ui_chat.png", "Figure 3. Prompt-based chat in the browser.")

H("6. BioBERT v1.1")
P("BioBERT is the BERT language model with additional training on biomedical articles from PubMed. It has 12 transformer layers and 12 attention heads. Attention lets each word piece look at all other "
  "word pieces, so its 768-number vector depends on the context. The model is loaded only from the local folder; nothing is downloaded.")
P("The supplied files contain the base encoder only. The configuration says “BertModel”, so there is no trained layer that marks symptoms. The project therefore adds one:")
B(["BioBERT, with frozen weights, gives one vector per word piece.", "A logistic regression labels each piece as beginning (B), inside (I) or outside (O) of a symptom. It is trained on 1,200 sentences generated from templates and the project vocabulary.",
   "Each marked phrase is linked to one of 50 standard symptoms, by exact term or by cosine similarity of BioBERT vectors. Below a similarity of 0.80 the phrase is reported as not mapped instead of guessed.",
   "A second pass searches the vocabulary directly. The result states which method found each symptom.", "Rules detect negation (“no fever but cough”), severity and duration."], "List Number")
H("Evaluation of the extraction", 2)
TABLE(["Test", "Precision", "Recall", "F1"], [[l, *(f"{T[k][m]:.2f}" for m in ("precision", "recall", "f1"))] for l, k in
      (("BioBERT only", "biobert_only"), ("BioBERT + vocabulary (used)", "full_system"), ("Negated symptoms", "negation"))], [7, 3, 3, 3])
P(f"These scores come from {T['sentences']} sentences that were written before any score on them was known. The threshold was chosen on {N['handwritten_dev']['sentences']} other sentences, where F1 is "
  f"{N['handwritten_dev']['full_system']['f1']:.2f}. The test set is small and was written for this project with the help of an AI assistant, so the score is only a rough indication. Typical errors are unusual wordings: “It stings when I pass urine” is not recognised.")

H("7. The 517-feature representation")
P("No source for the number 517 was found: the BioBERT and MIMIC folders contain no feature list, no count in the tables equals 517, and one web search found no matching schema. BioBERT itself produces 768 numbers per word piece, "
  "not 517 clinical features. The number is therefore a design requirement, and the schema was built from real data to have exactly this size.")
TABLE(["Block", "Features", "Source", "Can a chat user provide it?"], [["Demographics", "3", "age, female, male", "yes"], ["Symptoms", "50", "vocabulary mapped to ICD-9 and ICD-10", "yes"],
      ["Conditions", "27", "medical-history terms mapped to ICD-9 and ICD-10", "yes"], ["ICD categories", "437", "most frequent remaining 3-character categories, ranked by number of patients", "no"], ["Total", "517", "", ""]], [3.2, 2, 7.3, 3.5])
P("This is a multi-hot vector: 1 means recorded, 0 means not recorded. Every feature also has a status. “Not mentioned” and “denied” both have the value 0 for the model, but the JSON keeps them apart, so unknown is never reported as absent. "
  "A missing age is filled with the training median. Names, definitions and rules are in data/reference/feature_schema_517.csv.")

H("8. MIMIC dataset")
P("The project uses the MIMIC-IV Clinical Database Demo, version 2.2. The three files were compared with the SHA-256 checksums published by PhysioNet and match exactly. MIMIC-IV-ED, the emergency department data, is not used.")
TABLE(["Table", "Rows", "Use"], [["patients", "100", "age and gender"], ["diagnoses_icd", "4,506", "symptoms, conditions, ICD categories and the prediction target"], ["prescriptions", "18,087", "only to describe how often a drug occurs; not a model input"]], [4, 2.5, 9.5])
P("The data is de-identified. There are 275 admissions with diagnoses. Tables with symptoms in free text, vital signs or emergency visits were not supplied. The original files are only read; a test compares their hashes.")

H("9. Feature mapping methodology")
B(["ICD codes are read as text, so leading zeros are kept. For the 50 symptoms and 27 conditions, ICD-9 and ICD-10 codes of the same concept become one feature. The 437 ICD categories stay separate for each version, so the same disease can appear as two features.",
   "Official code titles were retrieved from the US National Library of Medicine to check the vocabulary. This check found an error: a first version of the fever rule also matched a hypothermia code.",
   "Patient and admission numbers are replaced by new neutral ids and are never features.", "Features use only secondary diagnoses. The primary diagnosis defines the target and is never an input.",
   "Prescriptions are not used as input, because drugs are ordered after a diagnosis is suspected."])
bad = REP[REP.mapping_successful == "no"]
P(f"{(REP.mapping_successful == 'yes').sum()} of 517 features occur in the data. {len(bad)} do not: " + ", ".join(bad.definition.str.lower()) +
  ". These features are constant in training, so they cannot influence a prediction. This includes cough from the demonstration sentence. The file feature_mapping_report.csv lists the source, method and result for all 517.")

H("10. Machine learning algorithms")
B(["Random Forest:: many decision trees, each trained on a random part of the data and features. The trees vote, which reduces the errors of single trees.",
   "Support Vector Machine:: looks for the border with the widest margin between classes. The RBF kernel allows curved borders.",
   "Gradient Boosting:: adds small trees one after another; each corrects errors of the previous ones.", "Ensemble:: the average of the three probability distributions (soft voting)."])
H("11. Parameter selection")
TABLE(["Model", "Parameters", "Reason"], [
    ["Random Forest", "200 trees, max_depth 15, balanced class weights", "as suggested; enough trees for a stable vote"],
    ["SVM", "RBF kernel, C = 10, gamma = scale, balanced class weights", "C changed from 1 to 10, see below"],
    ["Gradient Boosting", "150 trees, learning rate 0.1, depth 3, balanced sample weights", "as suggested; small trees limit overfitting"]], [3.5, 7, 5.5])
svm = PAR[PAR.model == "SVM"].set_index("parameters").f1_macro_mean
P("Alternatives were compared by cross-validation inside the training patients only. The rule was fixed beforehand: change a suggested value only if the macro F1 improves by more than one standard deviation. "
  f"Only the SVM met this rule (F1 {svm['brief']:.2f} with C = 1, {svm[str({'C': 10.0})]:.2f} with C = 10). On the test patients the SVM accuracy then fell from 0.41 to {mod['svm']['test']['accuracy']:.2f} while F1 rose from 0.22 to {mod['svm']['test']['f1_macro']:.2f}. "
  "The setting was kept, because choosing it by the test result would make the test unfair.")

H("12. Training methodology")
B([f"Target:: {M['target']}: {', '.join(M['classes'])}.", f"Split by patient:: {M['train_admissions']} admissions of {M['train_patients']} patients for training, {M['test_admissions']} admissions of {M['test_patients']} other patients for testing.",
   "Cross-validation:: five folds, also split by patient.", "Baseline:: a model that always answers the most frequent class.",
   "User-style test:: the 437 ICD features are hidden in the test set, because a chat user cannot provide them."])
H("13. Results")
TABLE(["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "CV accuracy", "User-style accuracy"],
      [[v["name"].replace(" (most frequent class)", ""), *(f"{v['test'][m]:.2f}" for m in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc_ovr_macro")),
        f"{v['cv5']['accuracy']['mean']:.2f} ± {v['cv5']['accuracy']['std']:.2f}", f"{v['test_user_style_input']['accuracy']:.2f}"] for v in mod.values()], [3.7, 1.7, 1.8, 1.5, 1.3, 1.8, 2.4, 2.2], 8.5)
P("Precision, recall and F1 are macro averages: every class counts equally.")
PIC(config.MODELS / "model_comparison.png", "Figure 4. Cross-validation results of all models and the baseline.")
PIC(config.MODELS / "confusion_matrices.png", "Figure 5. Confusion matrices on the held-out patients.", 14)
P("Random Forest is the best single model on the test patients. All models are better than the baseline, but the differences between folds are large. With user-style input the advantage over the baseline is small. "
  "The probabilities are not calibrated because there is too little data, so they are labelled “uncalibrated”. The result must not be read as a diagnosis.")

H("14. MultiChain architecture")
P("MultiChain is a platform for private blockchains. A stream is an append-only list of items on the chain. Each item has a key, data, a publisher, a time and a transaction id. Later changes to an item are not possible; a new version is a new item.")
TABLE(["Element", "Value"], [["Chain", f"{config.CHAIN_NAME}, one node, in the project folder blockchain"], ["Network", "listens on this computer only (127.0.0.1)"],
      [f"Stream {config.POLICY_STREAM}", f"policy versions under the key {config.POLICY_KEY}; closed: only permitted addresses can write"],
      [f"Stream {config.AUDIT_STREAM}", "one entry per request: random id, policy version, result of each rule; no health data"], ["Connection", "JSON-RPC over HTTP from Python; multichain-cli from CMD"]], [5, 11])
P("The project uses its own chain. Other MultiChain chains on the computer are not used or changed. With only one node the chain proves order and integrity on this computer. Protection against a dishonest owner would need nodes at independent organisations.")

H("15. Governance rule engine (smart contract)")
P("MultiChain does not execute Solidity contracts. In this project the “smart contract” is a versioned policy on the chain plus a Python engine that executes it. The engine has no fixed jurisdiction: it reads the rule type and parameters from the policy. An unknown rule type blocks the request.")
TABLE(["Rule", "Regulation", "Effect in the program"], [[r["rule_id"], r["regulation"], r["rule_description"]] for r in POL["rules"]], [4.3, 4.7, 7], 8.5)
H("Runtime update", 2)
B(["Download the official texts: HIPAA from the eCFR, GDPR from the EU Publications Office.", "Check that the expected wording is present and calculate a SHA-256 hash of each text.", "Build the policy JSON with version, dates, sources, status and the hash of the previous version.",
   "If something relevant changed, calculate the policy hash, publish the JSON and store the transaction id.", "For every request, read the newest policy from the chain and compare its hash before using it."], "List Number")
# Word continues the numbering of the first list, so this list gets its own counter that starts at 1
_np = doc.part.numbering_part.numbering_definitions._numbering
_old = doc.styles["List Number"].element.pPr.numPr.numId.val
_num = _np.add_num(_np.num_having_numId(_old).abstractNumId.val)
_num.add_lvlOverride(ilvl=0).add_startOverride(1)
for _p in doc.paragraphs[-5:]:
    _p._p.get_or_add_pPr().get_or_add_numPr().get_or_add_numId().val = _num.numId
TABLE(["Version", "Policy hash (start)", "Transaction id (start)", "Saved"], [[v["version"], v["policy_hash"][:20], v["txid"][:20], v["saved_at"][:16].replace("T", " ")] for v in LED["versions"]], [2, 5, 5, 4])
P("Version 2 was a live test: the jurisdiction rule was changed to US, and requests with governance ON then used the US register without any code change. Version 3 changed it back to Pakistan.")
H("What if something goes wrong", 2)
TABLE(["Situation", "Behaviour"], [["Node offline", "the last verified local copy is used and marked as not verified on chain"], ["Local file edited, node online", "the chain copy is used and a warning is shown"],
      ["Local file edited, node offline", "processing stops"], ["Official text changed", "a new version is marked “human review required” until a person confirms it"], ["Official site unreachable", "the last verified text stays valid and its date is shown"]], [5.5, 10.5])

H("16. HIPAA and GDPR rules")
P("HIPAA (USA) and GDPR (EU) protect health data. They do not say which medicine to use. The program therefore uses them only for consent, purpose, data minimisation, removal of identifiers, audit and human review. The choice of country is a separate project rule.")
pend = [x for r in POL["rules"] for x in r["pending_amendments"]]
if pend:
    P("The eCFR currently shows notices of amendments to two of the cited HIPAA sections (" + "; ".join(x.replace("Link to an amendment published at ", "").rstrip(".") for x in pend) + "). They are recorded in the policy. A person has to check whether the rules need to change.")
P("The executable parameters were written during development with the help of an AI assistant; they are not derived automatically from the law and no lawyer has reviewed them. The program demonstrates selected principles. It is not a complete implementation of these laws and does not make a system legally compliant.")

H("17. Medicine knowledge bases")
TABLE(["", "Pakistan (governance ON)", "International (governance OFF)"], [["Products", "DRAP register of registered products", "openFDA, United States"],
      ["Size", *(f"{len(k['medicines'])} medicines, {sum(len(m['products']) for m in k['medicines'])} products" for k in KB.values())],
      ["Identification", "DRAP registration number and status", "National Drug Code"], ["Clinical texts", "openFDA label of the same ingredient; MHRA (UK) for domperidone", "openFDA label"]], [3, 6.5, 6.5])
B(["Only single-ingredient, oral products for adults are included. Veterinary products are removed.", "DRAP publishes registrations but no clinical texts in this register. The clinical source is named for every medicine.",
   "With governance ON only products whose status contains the word “Active” are shown. The register lists, for example, Zofran 8 mg as De-Registered. Some well-known brands such as Panadol have the status “Reviewed” and are therefore not shown either.",
   "Every indication and caution used by the program was checked against keywords in the official text. Statements without support are removed.", "A registration does not prove that a product is in stock."])
H("Safety rules in both modes", 2)
B(["Emergency signs such as chest pain, breathing difficulty, stroke signs, bleeding or suicidal thoughts: no medicine is shown, only the advice to get help immediately.", "Age under 18 or pregnancy: no medicine is shown.",
   "Cautions in the label that match the user's history: the medicine is withheld and the reason is given, for example ibuprofen with a stomach ulcer.", "Allergy to a listed medicine, one of its brands or a related pain reliever: the medicine is withheld.", "A child is mentioned without an age: no medicine is shown.", "No dose is ever proposed."])

H("18. Governance ON compared with OFF")
doc.paragraphs[-1].paragraph_format.page_break_before = True      # keep the table on one page
TABLE(["Item", "ON", "OFF"], [["Symptoms, 517 features, predictions", "identical", "identical"], ["Consent and privacy rules", "enforced", "not enforced"], ["Policy", "read from MultiChain, hash verified", "none"],
      ["Audit entry", "yes", "no"], ["Formulary", "Pakistan (DRAP)", "international (openFDA)"], ["Reference for fever", "Paracetamol: Disprol; Ibuprofen: Brufen", "Acetaminophen: Tylenol; Ibuprofen: Advil"],
      ["Reference for nausea and vomiting", "Domperidone, Ondansetron", "Ondansetron (domperidone has no openFDA label)"]], [5, 5.5, 5.5])
PIC(ROOT / "docs/images/ui_comparison.png", "Figure 6. Streamlit interface: the same request with governance ON and OFF.")

H("19. Limitations")
B(["100 patients are far too few for reliable predictions. The models learned from hospital patients in one US hospital, not from people with mild symptoms in Pakistan.", "Twelve vocabulary features never occur in the data, and 437 features cannot come from a chat.",
   "Diagnosis codes are assigned at the end of a stay, so the models use information that is not available at the start of treatment.", "The NLP test is small and in English only.", "The allergy check only recognises the names in its list. Interactions with other medicines are not checked.", "The vocabulary, the emergency list and the medicine selection were not reviewed by a clinician.",
   "One blockchain node gives no protection against its owner.", "Software cannot translate new laws into rules; a person must review changes."])
H("20. Future improvements")
B(["Use the full MIMIC-IV and MIMIC-IV-ED datasets, which include reasons for emergency visits.", "Fine-tune BioBERT on a public symptom corpus and add Urdu.", "Run nodes at several organisations and require several approvals for a policy.",
   "Use MultiChain Smart Filters so that the chain itself rejects policies in a wrong format.", "Have clinicians and pharmacists review the knowledge base."])
H("Sources")
B(["DRAP register:: https://eapp.dra.gov.pk/WebProductIndex.php", "openFDA drug labels:: https://open.fda.gov/apis/drug/label/", "MHRA, domperidone:: https://www.gov.uk/drug-safety-update/domperidone-risks-of-cardiac-side-effects",
   "HIPAA, 45 CFR Part 164:: https://www.ecfr.gov/current/title-45/part-164", "GDPR:: https://eur-lex.europa.eu/eli/reg/2016/679/oj", "ICD titles, NLM Clinical Tables:: https://clinicaltables.nlm.nih.gov",
   "BioBERT:: Lee et al., BioBERT: a pre-trained biomedical language representation model, Bioinformatics, 2020", "MIMIC-IV Demo, version 2.2:: https://physionet.org/content/mimic-iv-demo/2.2/", "MultiChain:: https://www.multichain.com/developers/"])

foot = sec.footer.paragraphs[0]; foot.alignment = WD_ALIGN_PARAGRAPH.CENTER
foot.add_run("Educational demonstration, not medical advice. Page "); field(foot, "PAGE")
doc.core_properties.title = "AI Medical Agent with Blockchain Governance"; doc.core_properties.author = ""
out = ROOT / "docs/Technical_Documentation.docx"; doc.save(out); print(out)
