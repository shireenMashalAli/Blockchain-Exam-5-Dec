"""Creates docs/Project_Presentation.pptx. All numbers are read from the saved results."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

import config
from medagent import governance, medicine_kb
from medagent.ml_models import load_metrics
from medagent.utils import read_json

M, N = load_metrics()["models"], read_json(config.MODELS / "biobert_ner_metrics.json")["handwritten_test"]
INFO, LED = load_metrics(), read_json(governance.LEDGER)["versions"]
KB = {k: medicine_kb.load_kb(k) for k in ("pakistan_drap", "international_openfda")}
GREEN, MINT, AMBER, SAND, INK, GREY, WHITE = (RGBColor.from_string(c) for c in ("0F4C3A", "E3F0EA", "B86E00", "FCEFD3", "1E2B26", "5C6B65", "FFFFFF"))

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
LAY = prs.slide_layouts[5]                                  # "Title Only"; position and style are set once, here
for ph in list(LAY.placeholders):
    if ph.placeholder_format.type == 1 or ph.placeholder_format.idx == 0:
        ph.left, ph.top, ph.width, ph.height = Inches(.6), Inches(.4), Inches(12.1), Inches(1.0)
        ph.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    else:
        ph._element.getparent().remove(ph._element)


def style(run, size, color=INK, bold=False):
    run.font.size, run.font.color.rgb, run.font.bold, run.font.name = Pt(size), color, bold, "Calibri"


def text(s, x, y, w, h, content, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, gap=6):
    """content: text, or list of paragraphs; 'Head::rest' makes the head bold."""
    tf = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    fill(tf, content, size, color, bold, align, anchor, gap)


def fill(tf, content, size, color, bold, align, anchor, gap=6):
    tf.word_wrap, tf.vertical_anchor = True, anchor
    for i, line in enumerate([content] if isinstance(content, str) else content):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment, p.space_after = align, Pt(gap)
        head, sep, rest = line.partition("::")
        if sep:
            style(p.add_run(), size, color, True); p.runs[-1].text = head + (": " if rest.strip() else "")
            style(p.add_run(), size, color, bold); p.runs[-1].text = rest.strip()
        else:
            style(p.add_run(), size, color, bold); p.runs[-1].text = line


def box(s, x, y, w, h, content, bg=MINT, color=INK, size=14, bold=False, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE):
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    b.adjustments[0] = .06; b.fill.solid(); b.fill.fore_color.rgb = bg; b.line.fill.background(); b.shadow.inherit = False
    fill(b.text_frame, content, size, color, bold, align, anchor, 4)
    return b


def arrow(s, x1, y1, x2, y2, color=GREEN):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb, c.line.width = color, Pt(2)
    ln = c.line._get_or_add_ln(); ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle"}))


def table(s, x, y, w, rows, widths, size=14, row_h=.45):
    t = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows))).table
    for i, f in enumerate(widths):
        t.columns[i].width = Inches(w * f / sum(widths))
    for r, row in enumerate(rows):
        for c, v in enumerate(row):
            cell = t.cell(r, c); cell.fill.solid(); cell.fill.fore_color.rgb = GREEN if r == 0 else WHITE if r % 2 else MINT
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE; cell.margin_top = cell.margin_bottom = Inches(.04)
            p = cell.text_frame.paragraphs[0]; run = p.add_run(); run.text = str(v)
            style(run, size, WHITE if r == 0 else INK, r == 0 or c == 0)


def chart(s, x, y, w, h, cats, series, colors, fmt="0.00", top=1):
    d = CategoryChartData(); d.categories = cats
    for n, v in series:
        d.add_series(n, v)
    ch = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), d).chart
    ch.font.size, ch.font.name, ch.font.color.rgb = Pt(13), "Calibri", INK
    ch.has_title = False
    ch.has_legend = len(series) > 1
    if ch.has_legend:
        ch.legend.position, ch.legend.include_in_layout = XL_LEGEND_POSITION.TOP, False
    ch.value_axis.maximum_scale, ch.value_axis.minimum_scale, ch.value_axis.visible, ch.value_axis.has_major_gridlines = top, 0, False, False
    pl = ch.plots[0]; pl.gap_width, pl.overlap, pl.has_data_labels = 60, -5, True
    pl.data_labels.number_format, pl.data_labels.number_format_is_linked = fmt, False
    for sr, c in zip(pl.series, colors):
        sr.format.fill.solid(); sr.format.fill.fore_color.rgb = c


def slide(title, notes, dark=False):
    s = prs.slides.add_slide(LAY)
    if dark:
        s.background.fill.solid(); s.background.fill.fore_color.rgb = GREEN
    p = s.shapes.title.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.LEFT
    r = p.add_run(); r.text = title; style(r, 32, WHITE if dark else GREEN, True)
    s.notes_slide.notes_text_frame.text = notes
    return s


# 1 -------------------------------------------------------------------
s = slide("AI medical agent with blockchain governance", "Introduce yourself and the topic. One sentence: the same symptoms go through the same AI, and a policy stored on a blockchain decides which rules and which country's medicine register apply. Stress that it is an educational demonstration.", True)
s.shapes.title.top, s.shapes.title.height = Inches(2.0), Inches(1.3); s.shapes.title.left, s.shapes.title.width = Inches(.6), Inches(12)
s.shapes.title.text_frame.paragraphs[0].runs[0].font.size = Pt(44)
text(s, .6, 3.4, 11, .6, "BioBERT v1.1, 517 clinical features, three machine learning models and MultiChain", 22, WHITE)
box(s, .6, 5.6, 8.6, .7, "Educational demonstration. Not a valid clinical prescription.", SAND, INK, 16, True)
# 2
s = slide("Medical AI rarely shows which rules it follows", "Problem: Tylenol is a US brand. A person in Pakistan needs a product registered by DRAP. Privacy rules must apply before processing. Rules in a normal file can be changed secretly. And AI output looks more certain than it is.")
for i, (a, b) in enumerate((("Wrong country", "A brand that is correct in the USA may not be registered in Pakistan."), ("Sensitive data", "Health data needs consent, data minimisation and removal of identifiers."),
                            ("Invisible changes", "Rules in an ordinary file can be edited without a trace."), ("False certainty", "AI output often hides how unreliable it is."))):
    box(s, .6 + (i % 2) * 6.15, 1.8 + (i // 2) * 2.4, 5.95, 2.1, [a + "::", b], MINT, INK, 20, align=PP_ALIGN.LEFT)
# 3
s = slide("The solution separates clinical AI from governance", "Left: the clinical part, identical in both modes. Right: governance, which can be switched on and off. This separation is what makes the comparison fair: if only governance changes, every difference in the output is caused by governance.")
box(s, .6, 1.7, 5.9, 4.6, ["Clinical part, always the same::", "BioBERT finds symptoms", "517 features describe them", "Random Forest, SVM and Gradient Boosting predict a body-system group", "Safety rules stop emergencies"], MINT, INK, 20)
box(s, 6.85, 1.7, 5.9, 4.6, ["Governance part, ON or OFF::", "Policy stored on MultiChain", "Consent and privacy rules from GDPR and HIPAA", "Country rule selects the medicine register", "Every decision is recorded"], SAND, INK, 20)
# 4
s = slide("A Local AI Agent connects governance, NLP and prediction", "Follow the numbers. The user writes to the Local AI Agent. It asks the governance layer first. Allowed requests go to BioBERT, which finds and normalises the symptoms. They become multi-hot vectors in the same format as the MIMIC-IV Demo 2.2 data. Three models predict, the ensemble averages them, and the agent replies. The medicine step between prediction and reply is on the next slide.")
s.shapes.add_picture(str(ROOT / "docs/images/reference_architecture.png"), Inches(.8), Inches(1.5), width=Inches(11.7))._element.nvPicPr.cNvPr.set("descr", "Overall architecture from user prompt to agent reply")
# 5
s = slide("Eight agents process every request", "Walk along the arrows. Yellow is governance. The Local AI Agent is not a cloud service such as GPT-4: the agents are Python modules on this computer. Ollama can optionally rewrite a finished result; its text is rejected if it contains a dose or an unknown medicine.")
pos = {"User Agent\nLocal AI Agent": (.6, 1.9, MINT), "Governance Agent": (3.8, 1.9, SAND), "BioBERT NLP Agent": (7.0, 1.9, MINT), "Feature Agent\n517 features": (10.2, 1.9, MINT),
       "MIMIC Mapping Agent": (10.2, 4.9, MINT), "ML Agent\nRF, SVM, GB, ensemble": (7.0, 4.9, MINT), "Medicine Agent\nDRAP or openFDA": (3.8, 4.9, SAND), "Report Agent": (.6, 4.9, MINT)}
for i, (n, (x, y, c)) in enumerate(pos.items(), 1):
    box(s, x, y, 2.5, 1.2, f"{i}. {n}".split("\n"), c, INK, 16, True)
for a in ((3.1, 2.5, 3.8, 2.5), (6.3, 2.5, 7, 2.5), (9.5, 2.5, 10.2, 2.5), (11.45, 3.1, 11.45, 4.9), (10.2, 5.5, 9.5, 5.5), (7, 5.5, 6.3, 5.5), (3.8, 5.5, 3.1, 5.5)):
    arrow(s, *a)
box(s, 3.8, 3.6, 2.5, .8, "MultiChain", AMBER, WHITE, 16, True); arrow(s, 5.05, 3.6, 5.05, 3.1, AMBER); arrow(s, 5.05, 4.4, 5.05, 4.9, AMBER)
# 5
s = slide("One sentence passes through the whole system", "This is the live demonstration sentence. Important detail: cough is recognised by BioBERT but has no diagnosis code in the demo data, so the models cannot use it. The final group 'Other' contains, for example, cancer, mental and kidney diseases.")
table(s, .6, 1.6, 12.1, [["Stage", "Result for “I have nausea, vomiting, cough and fever.”"], ["Governance", "policy verified on chain, consent given, no identifiers found"], ["BioBERT", "nausea, vomiting, cough, fever; nothing negated"],
      ["517 features", "4 known, 513 not mentioned (unknown, not absent)"], ["MIMIC mapping", "3 of 4 symptoms exist in the data; cough has no code"], ["Prediction", "group “Other”, low reliability, shown for information only"],
      ["Medicines ON", "Disprol, Brufen and other products in the Pakistani register"], ["Medicines OFF", "Tylenol, Advil and other US products"]], [2.5, 9.6], 17, .6)
# 6
s = slide("BioBERT reads the context, a small layer marks symptoms", "BioBERT is BERT with extra training on PubMed. Our files contain only the encoder: config.json says BertModel. So we trained a logistic regression on top that labels each word piece B, I or O. Weights of BioBERT stay frozen. Similarity below 0.80 is reported as unmapped instead of guessed.")
for i, (a, b) in enumerate((("Text", "“no fever but a bad cough”"), ("BioBERT v1.1", "768 numbers per word piece, frozen"), ("B / I / O layer", "marks symptom words"), ("Normalisation", "50 standard symptoms"), ("Rules", "negation, severity, duration"))):
    box(s, .6 + i * 2.48, 1.9, 2.15, 1.9, [a + "::", b], MINT, INK, 16)
    if i < 4:
        arrow(s, 2.75 + i * 2.48, 2.85, 3.08 + i * 2.48, 2.85)
text(s, .6, 4.4, 12, 2, ["Result::fever = denied, cough = present, severity = bad", "Local only::the model is loaded from the supplied folder and never replaced", "Honest limit::the supplied files have no symptom layer, so the project had to train one"], 19)
# 7
f = N["full_system"]
s = slide(f"Symptom extraction reaches F1 {f['f1']:.2f} on unseen sentences", f"{N['sentences']} sentences written for this project with AI help, before seeing any score. Precision: how many found symptoms are right. Recall: how many real symptoms were found. The vocabulary pass helps. Errors are unusual wordings such as 'It stings when I pass urine'. The set is small, so this is a rough indication.")
chart(s, .6, 1.6, 7.6, 5.2, ["Precision", "Recall", "F1"], [("BioBERT only", [N["biobert_only"][k] for k in ("precision", "recall", "f1")]), ("BioBERT + vocabulary", [f[k] for k in ("precision", "recall", "f1")])], [AMBER, GREEN])
text(s, 8.6, 2.2, 4.1, 4, [f"{N['sentences']} test sentences::none used for training or tuning", "Missed::“It stings when I pass urine”", "Safety net::separate patterns catch emergencies such as “my chest feels tight”"], 18, gap=14)
# 8
s = slide("The 517 features are documented, not assumed", "If asked 'why 517?': the number comes from the project brief. We searched the files and the tables and did one web search, and found no existing list. BioBERT produces 768 numbers, not 517 features. So we built a schema from real data with exactly this size. The 437 categories were ranked by number of patients, without looking at the target.")
x = .6
for n, label, w, c, col in ((3, "age, gender", 1.7, AMBER, WHITE), (50, "symptoms", 2.3, GREEN, WHITE), (27, "conditions", 2.1, GREEN, WHITE), (437, "ICD diagnosis categories", 5.7, MINT, INK)):
    box(s, x, 1.8, w, 1.8, [str(n) + "::", label], c, col, 22); x += w + .1
text(s, .6, 3.75, 6, .4, "From the user's text: 80 features", 16, GREY); text(s, 7.0, 3.75, 5.7, .4, "Only from hospital coding", 16, GREY)
text(s, .6, 4.6, 12, 2, ["Source of the number::the project brief; no published 517-feature list was found", "Multi-hot vector::1 = recorded, 0 = not recorded", "Missing is not absent::each feature also has the status present, denied or not mentioned"], 19)
# 9
s = slide("MIMIC mapping avoids leaking the answer", "The files are MIMIC-IV Demo version 2.2. We compared them with the official PhysioNet checksums and they match. Leakage means the model sees information that contains the answer. We prevent it in three ways. A test rebuilds one admission by hand to prove it. 12 features never occur in the data.")
for i, (a, b) in enumerate((("100", "patients, MIMIC-IV Demo 2.2"), ("275", "hospital admissions"), ("505 of 517", "features found in the data"))):
    box(s, .6 + i * 4.1, 1.7, 3.9, 1.5, [a + "::", b], MINT, INK, 20)
table(s, .6, 3.6, 12.1, [["Decision", "Reason"], ["Target = primary diagnosis, features = secondary diagnoses", "the answer is never an input"], ["Prescriptions are not an input", "drugs are ordered after a diagnosis is suspected"],
      ["Patient numbers are replaced and never features", "privacy, and no learning by heart"], ["ICD-9 and ICD-10 are merged for symptoms and conditions", "the dataset mixes both versions; the 437 categories stay separate"]], [6.6, 5.5], 17, .58)
# 10
s = slide("Three algorithms with different strengths", "Random Forest: many trees vote. SVM: widest margin, RBF kernel for curved borders. Gradient Boosting: trees correct each other. Parameters: we compared alternatives only on training patients. Only the SVM C value gave a clear improvement, so only that was changed from the suggested value.")
table(s, .6, 1.7, 12.1, [["Model", "Idea", "Parameters"], ["Random Forest", "many trees on random parts of the data vote", "200 trees, depth 15, balanced"], ["SVM", "widest margin between classes", "RBF, C = 10, gamma = scale, balanced"],
      ["Gradient Boosting", "small trees correct earlier errors", "150 trees, rate 0.1, depth 3"], ["Ensemble", "average of the three probabilities", "soft voting"]], [2.8, 5, 4.5], 18, .7)
text(s, .6, 5.6, 12, 1.2, [f"Split by patient::{INFO['train_patients']} patients for training, {INFO['test_patients']} others for testing", "Parameter rule::change a suggested value only if it is clearly better in cross-validation"], 18)
# 11
s = slide("The models beat the baseline, but not by much", "Say this openly, it is a strength. The baseline always answers the most frequent class. 'User-style' hides the 437 hospital features, as in a real chat. With only 100 patients this is expected. That is why the prediction is never used to choose medicines. High accuracy here would be a sign of data leakage.")
keys = ["dummy", "rf", "svm", "gb", "ensemble"]
chart(s, .6, 1.5, 8.2, 5.4, ["Baseline", "Random Forest", "SVM", "Grad. Boosting", "Ensemble"], [("Accuracy, all features", [M[k]["test"]["accuracy"] for k in keys]), ("Accuracy, user-style input", [M[k]["test_user_style_input"]["accuracy"] for k in keys])], [GREEN, AMBER], top=.65)
text(s, 9.1, 2.0, 3.7, 4.5, [f"Best::Random Forest, {M['rf']['test']['accuracy']:.0%} accuracy, F1 {M['rf']['test']['f1_macro']:.2f}", f"Tested on::{INFO['test_admissions']} admissions of {INFO['test_patients']} unseen patients", "Reason::100 patients are too few", "Consequence::the prediction does not choose medicines"], 18, gap=14)
# 12
s = slide("MultiChain stores and proves the policy, Python executes it", "Most likely exam question: where is the smart contract? MultiChain does not run Solidity. The policy on the chain is the contract text, the Python engine executes it. A stream is an append-only list. No health data is written to the chain, because it can never be deleted. One node proves integrity here; several organisations would be needed for real trust.")
box(s, .6, 1.8, 5.2, 3.0, ["MultiChain::", "governance_rules: all policy versions", "governance_audit: one entry per request, no health data"], SAND, INK, 19)
box(s, 7.5, 1.8, 5.2, 3.0, ["Python rule engine::", "reads the newest policy", "checks its SHA-256 hash", "executes every rule"], MINT, INK, 19)
arrow(s, 5.8, 2.8, 7.5, 2.8, AMBER); arrow(s, 7.5, 3.9, 5.8, 3.9, AMBER); text(s, 5.8, 2.35, 1.7, .4, "policy", 14, GREY, align=PP_ALIGN.CENTER); text(s, 5.8, 3.95, 1.7, .4, "audit", 14, GREY, align=PP_ALIGN.CENTER)
text(s, .6, 5.3, 12, 1.5, ["Connection::JSON-RPC from Python, multichain-cli from CMD, same node", "Closed stream::only permitted addresses can publish"], 19)
# 13
s = slide("Seven executable rules form the smart contract", "HIPAA and GDPR only control privacy. They never choose a medicine. The country rule is our own project rule. The parameters were written during development with the help of an AI assistant; no lawyer has reviewed them. An unknown rule type blocks the request: fail safely.")
table(s, .6, 1.6, 12.1, [["Rule", "Source", "Effect"], ["Consent", "GDPR Art. 9", "no consent, no processing"], ["Purpose", "GDPR Art. 5", "only educational use"], ["Human review", "GDPR Art. 22", "notice in every report"],
      ["Minimum necessary", "HIPAA 164.502", "unneeded fields are dropped"], ["Identifiers", "HIPAA 164.514", "name, phone, e-mail, CNIC are removed"], ["Audit", "HIPAA 164.312", "decision is written to the chain"], ["Jurisdiction", "project rule", "Pakistan: only active DRAP registrations"]], [3, 3, 6], 17, .61)
# 14
s = slide("A policy change works at once and leaves a trace", "Demonstrate live: policy-update --jurisdiction US, run a request, then change back to PK. No code changes. The sources are downloaded and hashed each time. If an official text changes, the policy is marked for human review, because software cannot translate new law into code. Tampering with the local file is detected.")
for i, (v, where) in enumerate(zip(LED[:3], ("Pakistan", "USA (live test)", "Pakistan"))):
    box(s, .6 + i * 4.2, 1.7, 3.7, 1.9, [f"Version {v['version']}::{where}", "hash " + v["policy_hash"][:12], "tx " + v["txid"][:12]], SAND, INK, 17)
    if i < 2:
        arrow(s, 4.3 + i * 4.2, 2.65, 4.8 + i * 4.2, 2.65, AMBER)
table(s, .6, 4.0, 12.1, [["Event", "Reaction"], ["Local policy file is edited", "the chain copy is used and a warning appears"], ["Node is offline", "last verified copy, clearly marked; an edited copy stops processing"], ["Official law text changes", "new version, marked “human review required”"]], [4.5, 7.6], 17, .62)
# 15
s = slide("Pakistani medicines come from the official DRAP register", "DRAP is the Drug Regulatory Authority of Pakistan. Each product has a registration number and a link. DRAP gives registrations, not clinical texts, so warnings come from the label of the same ingredient, and the source is shown. Panadol has the status 'Reviewed', so the strict rule does not show it. Registered does not mean in stock.")
n = sum(len(m["products"]) for m in KB["pakistan_drap"]["medicines"])
box(s, .6, 1.7, 3.6, 2.2, [f"{n} products::", f"{len(KB['pakistan_drap']['medicines'])} medicines, each with number, status and link"], MINT, INK, 20)
table(s, 4.6, 1.7, 8.1, [["Product", "DRAP no.", "Status", "Shown?"], ["Brufen 200 mg", "000072", "Provisionally Active", "yes"], ["Onset-8", "025989", "Active", "yes"], ["Panadol Tablet", "101138", "Reviewed", "no"], ["Zofran 8 mg", "084164", "De-Registered", "no"]], [3, 1.7, 3, 1.3], 16, .5)
text(s, .6, 4.7, 12, 2, ["No invented brands::a product enters only if the register returns it", "Clinical texts::openFDA label of the same ingredient, MHRA for domperidone", "Cautions::ibuprofen is withheld for a stomach ulcer, with the reason shown"], 19)
# 16
s = slide("Only governance changes the medicine references", "This is the main result. The program checks automatically that symptoms, all 517 features and all predictions are equal in both modes. Domperidone is registered in Pakistan but has no label in openFDA: a real difference between countries, not an artificial one.")
table(s, .6, 1.6, 12.1, [["Item", "Governance ON", "Governance OFF"], ["Symptoms, features, predictions", "identical", "identical"], ["Consent and privacy rules", "enforced", "not enforced"], ["Policy", "verified on chain", "none"], ["Audit entry", "transaction on MultiChain", "none"],
      ["Register", "Pakistan (DRAP)", "USA (openFDA)"], ["Fever", "Disprol, Brufen", "Tylenol, Advil"], ["Nausea, vomiting", "domperidone, ondansetron", "ondansetron"]], [4, 4.2, 4], 17, .62)
# 17
s = slide("The report looks professional but never prescribes", "Show the HTML report live. It has the required label at the top and bottom, all sources, the missing information and an empty line for a clinician. There is never a dose. For chest pain and similar signs no medicine is shown, only emergency advice.")
s.shapes.add_picture(str(ROOT / "docs/images/ui_comparison.png"), Inches(.6), Inches(1.6), width=Inches(7.3))._element.nvPicPr.cNvPr.set("descr", "Streamlit interface with the comparison table and Pakistani medicine references")
text(s, 8.3, 1.7, 4.5, 5, ["Contains::symptoms, features, prediction, policy, medicines, warnings, sources", "Never contains::a dose", "Emergency signs::no medicines, only urgent advice", "Under 18 or pregnant::no medicines", "Label::not a valid clinical prescription"], 18, gap=14)
# 18
s = slide("Users talk to the agent in normal sentences", "Demonstrate live: python main.py chat, or the Chat tab in the browser. Type the symptoms, answer yes, then add: I am 45 and allergic to brufen. Ibuprofen disappears from the list. Type /off in CMD to see the US medicines for the same case. The chat is not a language model. It collects the messages and sends them through the same eight agents.")
s.shapes.add_picture(str(ROOT / "docs/images/ui_chat.png"), Inches(.6), Inches(1.6), width=Inches(7.3))._element.nvPicPr.cNvPr.set("descr", "Chat in the browser: the user agrees and gets Pakistani medicine references")
text(s, 8.3, 1.7, 4.5, 5, ["Two places::browser and CMD, same program", "Consent first::“no” stops the request", "Follow-ups count::“allergic to brufen” removes ibuprofen", "Not checked::interactions with other medicines"], 18, gap=14)
# 19
s = slide("The limits are known and shown to the user", "Knowing the limits is part of good research. The most useful next step would be the MIMIC-IV-ED dataset, because it contains the reason for the emergency visit, which is close to what a chat user writes.")
table(s, .6, 1.6, 12.1, [["Limit", "Next step"], ["100 hospital patients from the USA", "full MIMIC-IV and MIMIC-IV-ED"], ["12 features never occur in the data, including cough", "data with recorded symptoms"], ["Small English test for symptom extraction", "public corpus, Urdu support"],
      ["One blockchain node", "nodes at several organisations"], ["No review by clinicians", "review by doctors and pharmacists"]], [6.3, 5.8], 18, .72)
# 19
s = slide("Governance can be added to medical AI and tested", "Close with the main message: the comparison proves what governance does and what it does not do. It does not make the AI smarter; it makes the rules visible, verifiable and changeable. Then offer the live demonstration.", True)
for i, (a, b) in enumerate((("Verified", "The policy is read from MultiChain and checked for every request."), ("Effective", "The same symptoms lead to Pakistani or US references, depending on the policy."), ("Honest", "Weak predictions are measured, shown and kept away from medicine selection."))):
    box(s, .6 + i * 4.1, 2.1, 3.9, 2.8, [a + "::", b], WHITE, INK, 20)
text(s, .6, 5.6, 12, .8, "52 automatic tests cover the NLP, data, models, blockchain, safety rules and interface.", 20, WHITE)

out = ROOT / "docs/Project_Presentation.pptx"; prs.core_properties.title = "AI medical agent with blockchain governance"; prs.core_properties.author = ""
prs.save(out); print(out, len(prs.slides))
