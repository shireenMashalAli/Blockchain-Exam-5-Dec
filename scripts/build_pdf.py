"""
build_pdf.py - writes docs/Commands_and_Teacher_Questions.pdf

The model results, scores and the contract are read from the project when this script runs,
so the PDF shows what the programs really answer. Microsoft Edge turns the page into a PDF.
Run:  python scripts/build_pdf.py
"""
import json
import subprocess
import sys
import tempfile
from html import escape as e
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from medagent import governance, ml_models, pipeline  # noqa: E402

OUT = ROOT / "docs/Commands_and_Teacher_Questions.pdf"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
M = ml_models.load_metrics()["models"]
POLICY = json.loads(governance.CURRENT.read_text(encoding="utf-8"))
LEDGER = json.loads(governance.LEDGER.read_text(encoding="utf-8"))["versions"]
SOURCE = (ROOT / "medagent/governance.py").read_text(encoding="utf-8").splitlines()
LINE = next(i for i, x in enumerate(SOURCE, 1) if x.startswith("def apply_policy"))
KEYS = ("rf", "svm", "gb", "ensemble")

CSS = """
@page{size:A4;margin:17mm 16mm 18mm;@bottom-center{content:"Page " counter(page) " of " counter(pages);font:9pt Calibri;color:#555}}
body{font:11pt/1.42 Calibri,sans-serif;color:#1d2926;margin:0}
h1{font-size:25pt;line-height:1.1;color:#0F4C3A;margin:0 0 6px}h2{font-size:17pt;color:#0F4C3A;margin:24px 0 6px;break-after:avoid}
h3{font-size:12.5pt;color:#0F4C3A;margin:15px 0 4px;break-after:avoid}p{margin:5px 0}ul,ol{margin:5px 0;padding-left:20px}li{margin:2px 0}
table{border-collapse:collapse;width:100%;margin:7px 0 10px}th,td{border:1px solid #c6d3cd;padding:5px 7px;text-align:left;vertical-align:top}
th{background:#DCEBE4}tr{break-inside:avoid}thead{display:table-header-group}
code,pre{font-family:Consolas,monospace;font-size:9.3pt}pre{background:#f1f5f3;border:1px solid #d3ded8;padding:8px 10px;margin:6px 0 10px;white-space:pre-wrap}
td code{overflow-wrap:anywhere}.note{background:#FDF0D5;padding:8px 12px;margin:9px 0;break-inside:avoid}
.qa{break-inside:avoid;margin:0 0 10px}.qa b{display:block;color:#0F4C3A}"""


def code(x):
    return f"<code>{e(x)}</code>"


def table(head, rows, widths=()):
    cols = "".join(f"<col style='width:{w}%'>" for w in widths)
    return (f"<table><colgroup>{cols}</colgroup><thead><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr></thead>" +
            "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>")


def commands(rows):
    return table(["Command", "What it is for"], [[code(a), b] for a, b in rows], (60, 40))


def qa(rows):
    return "".join(f"<div class='qa'><b>{q}</b>{a}</div>" for q, a in rows)


def pct(x):
    return f"{x:.0%}"


# ------------------------------------------------------------------ real answers of every model
SENTENCES = ["I have nausea, vomiting, cough and fever.",
             "I am 70 years old and I have swollen legs, palpitations and high blood pressure",
             "I am 30 and I have a runny nose and headache"]
answers = []
for s in SENTENCES:
    r = pipeline.process({"text": s}, False, "all", save=False)
    answers.append([e(s)] + [f"{e(r['predictions'][k]['prediction'])}<br>{pct(r['predictions'][k]['confidence_uncalibrated'])}" for k in KEYS])

scores = [[M[k]["name"], pct(M[k]["test"]["accuracy"]), f"{M[k]['test']['f1_macro']:.2f}", f"{M[k]['cv5']['accuracy']['mean']:.0%} ± {M[k]['cv5']['accuracy']['std']:.0%}",
           pct(M[k]["test_user_style_input"]["accuracy"])] for k in (*KEYS, "dummy")]
rf, svm, gb, ens, base = (M[k]["test"]["accuracy"] for k in (*KEYS, "dummy"))

rule = {r["rule_id"]: r for r in POLICY["rules"]}
keep = ("rule_id", "regulation", "jurisdiction", "rule_description", "effective_date", "rule_type", "parameters", "verification_status")
excerpt = {k: POLICY[k] for k in ("policy_id", "policy_version", "effective_date", "previous_policy_hash")}
excerpt["rules"] = [{k: rule[i][k] for k in keep} for i in ("GDPR-CONSENT", "JURISDICTION-FORMULARY")]
excerpt["policy_hash"] = POLICY["policy_hash"]
DO = {"HIPAA-MIN-NECESSARY": "drops data fields that are not needed", "HIPAA-DEIDENTIFY": "removes name, phone, e-mail and CNIC from the text",
      "HIPAA-AUDIT": "writes every decision to the blockchain", "GDPR-CONSENT": "stops the request without consent",
      "GDPR-PRINCIPLES": "allows only the educational purpose", "GDPR-HUMAN-REVIEW": "adds “must be reviewed by a professional”",
      "JURISDICTION-FORMULARY": "chooses the medicine list: Pakistan or USA"}
DEMO = SENTENCES[0]

body = f"""
<h1>Commands and teacher questions</h1>
<p>AI Medical Agent with BioBERT, MIMIC-IV Demo 2.2, machine learning and MultiChain governance</p>
<div class="note"><b>The three answers to remember</b>
<ul><li><b>Which model is running?</b> By default all three run for every question, and the <b>ensemble</b> (their average) gives the final prediction.</li>
<li><b>Where is the contract?</b> In a JSON file, {code(r'data\governance\governance_rules.json')}, and the same JSON is stored on the MultiChain blockchain. Python executes it.</li>
<li><b>What does governance change?</b> Privacy checks and the medicine list. It does not change the symptoms or the prediction.</li></ul></div>

<h2>1. Start the project</h2>
<p>Open CMD (Win + R, type <code>cmd</code>, Enter). Type these first in <b>every</b> new CMD window:</p>
<pre>cd /d "C:\\Shireen\\Uni\\Exam Blockchain\\Imp_v2"
.venv\\Scripts\\activate</pre>
<p>Then start the blockchain, check everything and open the agent:</p>
<pre>python main.py chain-start
python main.py check
python main.py chat</pre>
<p>For the web page, run {code('streamlit run app.py')} instead of the last line. Stop it with Ctrl + C.</p>

<h2>2. The machine learning models</h2>
<h3>Which one is running now?</h3>
<p>No model runs all the time. The trained models are saved as files and are used when you ask a question. If you choose nothing, <b>Random Forest, SVM and Gradient Boosting all run</b> and the ensemble gives the final answer. The line <b>“6. ML Agent”</b> in the output names the model that gave it. In the chat, type {code('/details')} to see that line.</p>
<h3>Use one model at a time</h3>
{table(["Model", "Command", "In the chat"], [
  ["Random Forest", code(f'python main.py predict --model rf --consent --text "{DEMO}"'), code("/model rf")],
  ["SVM", code(f'python main.py predict --model svm --consent --text "{DEMO}"'), code("/model svm")],
  ["Gradient Boosting", code(f'python main.py predict --model gb --consent --text "{DEMO}"'), code("/model gb")],
  ["All three + ensemble", code(f'python main.py predict --model all --consent --text "{DEMO}"'), code("/model all")]], (21, 60, 19))}
<p>On the web page, choose the model on the left under “Machine learning model”.</p>
<h3>What each model answers</h3>
<p>These are real answers of the saved models. The percentage is the model’s own confidence. It is not calibrated, so it is not the chance of being right.</p>
{table(["Sentence", *[M[k]["name"] for k in KEYS]], answers, (32, 17, 17, 17, 17))}
<ul><li><b>Sentence 1:</b> all models agree. Use it for the main demonstration.</li>
<li><b>Sentence 2:</b> the models disagree. Use it to show why comparing them is useful.</li>
<li><b>Sentence 3:</b> “Injury or complication” makes no sense for a runny nose. It shows honestly how weak the prediction is with so little data.</li></ul>
<div class="note"><b>The medicines stay the same when you change the model.</b> They depend on the symptoms and the contract, not on the prediction. This is a safety decision, because the prediction is weak.</div>
<h3>How good is each model?</h3>
<p>Measured on {ml_models.load_metrics()['test_admissions']} hospital admissions of {ml_models.load_metrics()['test_patients']} patients that the models never saw in training. Show it with {code('python main.py evaluate --model all')}.</p>
{table(["Model", "Accuracy", "F1 (macro)", "Cross-validation accuracy", "Accuracy with chat-style input"], scores, (30, 14, 14, 21, 21))}
<ul><li><b>Random Forest</b> has the highest accuracy on the test patients ({pct(rf)}).</li>
<li><b>The ensemble</b> is the default because the project architecture uses ensemble learning. It was also slightly best in cross-validation.</li>
<li><b>Baseline</b> always guesses the most frequent group. A useful model must beat its {pct(base)}.</li></ul>
<h3>Which model when?</h3>
{table(["Model", "How it works", "Good to know"], [
  ["Random Forest", "200 decision trees vote", "Highest test accuracy here; works well with many yes/no features"],
  ["SVM", "looks for the widest border between the groups", f"Lowest F1 here; it often answers “Other”"],
  ["Gradient Boosting", "150 small trees, each corrects the one before", "Can be very confident even when it is wrong"],
  ["Ensemble", "average of the three probabilities", "Use it for the normal demonstration"]], (20, 38, 42))}

<h2>3. The contract</h2>
<p><b>Is it JSON? Yes.</b> The smart contract has two parts: the <b>rules</b> are a JSON document, and the <b>program that executes them</b> is Python. MultiChain does not run Solidity contracts. It stores the rules and proves that nobody changed them.</p>
<h3>Where it is saved</h3>
{table(["What", "Where"], [
  ["Current contract (JSON)", code(r"data\governance\governance_rules.json")],
  ["All old versions (JSON)", code(r"data\governance\history\policy_v0001.json") + " and so on"],
  ["Version, hash and transaction id of each version", code(r"data\governance\ledger.json")],
  ["Contract on the blockchain", "chain <b>medgovchain</b>, stream <b>governance_rules</b>, key <b>MEDGOV-POLICY</b>"],
  ["Blockchain files (not readable as text)", code(r"blockchain\medgovchain")],
  ["Program that executes the rules", code(r"medagent\governance.py") + f", function <b>apply_policy</b>, line {LINE}"]], (38, 62))}
<h3>Show it to your teacher</h3>
{commands([(r"notepad data\governance\governance_rules.json", "open the JSON file (close it without saving)"),
           ("python main.py json policy", "read the contract from the blockchain"),
           ("python main.py policy-show", "version, hash, transaction id and “VERIFIED ON CHAIN”"),
           ("python main.py policy-history", "all versions on the blockchain"),
           ("python main.py policy-diff", "only what changed in the newest version"),
           (r"notepad medagent\governance.py", f"the Python code; press Ctrl + G and type {LINE}")])}
<h3>What it looks like</h3>
<p>This is a shortened part of the current contract, with two of its {len(POLICY['rules'])} rules:</p>
<pre>{e(json.dumps(excerpt, indent=2, ensure_ascii=False))}</pre>
<h3>The {len(POLICY['rules'])} rules</h3>
{table(["Rule", "Based on", "What the program does"], [[r["rule_id"], e(r["regulation"]), DO[r["rule_id"]]] for r in POLICY["rules"]], (30, 34, 36))}
<h3>Versions on the blockchain when this PDF was made</h3>
{table(["Version", "Saved (UTC)", "Transaction id"], [[v["version"], v["saved_at"][:16].replace("T", " "), code(v["txid"])] for v in LEDGER], (10, 22, 68))}
<h3>Show that the contract really works</h3>
<ol><li><b>It can stop a request.</b> Without consent you get “REQUEST BLOCKED”:<pre>python main.py predict --text "I have a fever"</pre></li>
<li><b>A change works at once, without changing code.</b> Open a second CMD window with {code('python main.py watch')}, then type in the first:
<pre>python main.py policy-update --jurisdiction US
python main.py predict --consent --text "I have a fever"
python main.py policy-update --jurisdiction PK</pre>The answer in the middle shows US medicines although governance is ON. Always finish with PK. This adds two new versions.</li>
<li><b>A changed file is noticed.</b> Edit a word inside a rule in the JSON file and save it, then run {code('python main.py policy-show')}. It shows {code('"local_file_matches_chain": false')} and uses the blockchain copy. Undo your edit afterwards.</li></ol>

<h2>4. All commands</h2>
<h3>Ask the agent</h3>
{commands([("python main.py chat", "talk in normal sentences"),
           (f'python main.py predict --consent --text "{DEMO}"', "one question, governance ON (Pakistani medicines)"),
           (f'python main.py predict --governance off --text "{DEMO}"', "one question, governance OFF (US medicines)"),
           (f'python main.py compare --consent --text "{DEMO}"', "both together, with a comparison report"),
           ("python main.py kb-search paracetamol", "search both medicine lists"),
           ("streamlit run app.py", "open the web page")])}
<p>You can add {code('--age 45')}, {code('--gender F')} (or M), {code('--history "asthma"')} and, with predict, {code('--explain')} for a simple summary by Ollama.</p>
<h3>Inside the chat</h3>
{commands([("/on   /off   /compare", "governance ON, OFF or both; answers the same case again"), ("/model rf", "change the model (rf, svm, gb, all)"),
           ("/details", "every agent step of the last answer"), ("/explain", "simple summary (needs Ollama)"), ("/new", "forget this case"), ("/exit", "close the chat")])}
<h3>Blockchain and contract</h3>
{commands([("python main.py chain-start", "start the node; shows “Node ready”"), (r"scripts\start_node_window.bat", "the same in its own window (stop the node first)"),
           ("python main.py chain-status", "is the node ready?"), ("python main.py chain-stop", "stop the node"),
           ("python main.py policy-update", "check the official law texts; new version only if something changed"),
           ("python main.py policy-approve", "confirm the rules after reading a changed law text"),
           ("python main.py policy-diff 1 3", "compare two versions")])}
<h3>See the JSON</h3>
{commands([("python main.py json policy --version 1", "an older contract"), ("python main.py json ledger", "local list of versions and transaction ids"),
           ("python main.py json audit --last 5", "last 5 decisions on the blockchain"), ("python main.py json request", "full result of the last question (--full shows all 517 features)"),
           ("python main.py watch", "show new contract versions and decisions live")])}
<h3>Data, training and tests</h3>
{commands([("python main.py check", "are all files and programs there? Also proves MIMIC-IV Demo 2.2"), ("python main.py map", "build the 517-feature CSV from MIMIC"),
           ("python main.py train-ner", "train the symptom layer on BioBERT"), ("python main.py train", "train the three models"),
           ("python main.py evaluate --model rf", "scores and confusion matrix (rf, svm, gb, ensemble, all)"), ("python main.py check-parameters", "compare model settings"),
           ("python main.py build-kb", "download the medicine lists again (about 3 minutes)"), ("python -m pytest -v", "run all tests (the node must be running)")])}
<h3>Open the saved files</h3>
{commands([(r"start data\processed\mimic_biobert_517_mapped.csv", "MIMIC data: 275 admissions with 517 features"), (r"start data\processed\feature_mapping_report.csv", "how each feature was mapped"),
           (r"start data\processed\user_mapped_records.csv", "517 features of every question"), (r"start data\processed\model_predictions.csv", "every prediction of every model"),
           (r"start data\processed\governance_enabled_results.csv", "runs with governance ON"), (r"start data\processed\governance_disabled_results.csv", "runs with governance OFF"),
           (r"start data\processed\final_medical_recommendations.csv", "every medicine that was shown"), (r"start data\reports", "folder with the HTML reports and JSON results")])}
<p>Close the CSV files without saving before you use the agent again.</p>

<h2>5. Questions your teacher may ask</h2>
<h3>The project</h3>
{qa([("What does your project do?", "A user describes symptoms. BioBERT finds them, three models predict a body-system group, and the agent lists medicine references. A contract on a blockchain decides which privacy rules and which country’s medicine list apply."),
     ("Is it a doctor or a prescription?", "No. It is an educational demonstration. It gives no dose and no diagnosis, and every report says that it is not a valid prescription."),
     ("Why a Local AI Agent and not GPT-4?", "Health data stays on this computer, it needs no paid service, and a language model cannot invent medicines here. Ollama only rewrites a finished answer, and only if it is switched on."),
     ("Did you use AI help to build it?", "Answer this honestly and follow your course rules. The Word document says that the rule settings and the test sentences were written with the help of an AI assistant.")])}
<h3>BioBERT and the 517 features</h3>
{qa([("What is BioBERT?", "BERT is a language model that understands a word from its context. BioBERT is BERT with extra training on biomedical articles. Version 1.1 runs from a local folder."),
     ("Did BioBERT produce the 517 features?", "No. BioBERT gives 768 numbers per word piece. We use them to find symptoms. The 517 features are our own list: 3 basic details, 50 symptoms, 27 conditions and 437 diagnosis code groups."),
     ("Why 517?", "The number comes from the project brief. We found no published list, so we built one from the data and documented every feature in feature_schema_517.csv."),
     ("What is a multi-hot vector?", "A row of 0 and 1. A 1 means the symptom or code was recorded. Age is the only normal number."),
     ("Does 0 mean the patient does not have it?", "No, it means not recorded. The JSON result keeps “denied” and “not mentioned” apart.")])}
<h3>MIMIC and machine learning</h3>
{qa([("Which dataset did you use?", "MIMIC-IV Clinical Database Demo, version 2.2, with 100 patients and 275 admissions. The files match the official PhysioNet checksums."),
     ("What do the models predict?", "The body-system group of the main diagnosis: Circulatory, Digestive, Infectious or respiratory, Injury or complication, or Other."),
     ("Why is the accuracy low?", f"There are only 100 patients, and a chat user gives only a few of the 517 features. The best model reaches {pct(rf)}, simple guessing {pct(base)}. We report this honestly and do not use the prediction to choose medicines."),
     ("How did you avoid data leakage?", "All admissions of one patient are either in training or in the test. The main diagnosis is the answer, so only the other diagnoses are features. Patient numbers are never features."),
     ("Why did you change the SVM setting C from 1 to 10?", "In cross-validation on the training patients the F1 rose from 0.24 to 0.32. On the test patients the accuracy was slightly lower, but we kept it, because choosing settings by the test result would be unfair."),
     ("Why does cough not change the prediction?", "Cough is never recorded as a secondary diagnosis in this demo data, so the models could not learn from it. BioBERT still finds it, and it is used for the medicine references.")])}
<h3>Blockchain and contract</h3>
{qa([("Why use a blockchain and not a normal database?", "In a normal file, rules can be changed without a trace. On the chain every version stays, with its time, publisher and transaction id, and the program compares the hash before using the rules."),
     ("Is this a real smart contract?", "It is executable, versioned rules, but not Solidity. MultiChain stores and proves the JSON, and Python executes it."),
     ("What is a hash?", "A fingerprint of the JSON. If one letter changes, the fingerprint changes completely."),
     ("What is a transaction id?", "The unique number of one entry on the blockchain. With it, anyone who has access to the chain can find the entry."),
     ("Do you store patient data on the blockchain?", "No. Entries can never be deleted, so only a random id, the contract version and the result of each rule are stored."),
     ("When does the JSON change?", "When the country rule is changed, when an official law text or its amendment notice changes, or when a person approves a changed text. A normal question only adds one decision entry."),
     ("Does it update the law automatically?", "It downloads the official text and notices a change when you run policy-update. A person must decide what the new rule is."),
     ("What happens if the node is off?", "A command that needs the blockchain starts it again in the background. If that fails, the last verified copy is used and clearly marked. If that copy was edited, the program stops."),
     ("How many nodes do you have?", "One, on this computer. That proves order and integrity here. Real protection against a dishonest owner needs nodes at several organisations.")])}
<h3>Medicines and governance</h3>
{qa([("Do HIPAA and GDPR choose the medicine?", "No. They only protect data. A separate country rule chooses the medicine list."),
     ("Where do the Pakistani medicines come from?", "From the official register of DRAP, the Drug Regulatory Authority of Pakistan: 11 medicines with 88 products. Warnings come from official US or UK texts for the same ingredient."),
     ("Why is Panadol not shown?", "The register gives it the status “Reviewed”. The contract allows only products whose status is active."),
     ("What is different with governance OFF?", "No consent or privacy check, no blockchain entry, and US medicines from openFDA. Symptoms, features and predictions are identical."),
     ("What if somebody writes “chest pain”?", "The agent shows no medicines and tells the user to get emergency help."),
     ("What are the limits?", "Very little data, English only, one blockchain node, no check of interactions between medicines, and no review by a doctor or lawyer.")])}

<h2>6. A 10-minute demonstration</h2>
{table(["Step", "Do this", "Say this"], [
  ["1", code("python main.py check"), "All parts are ready, and the data is MIMIC-IV Demo 2.2."],
  ["2", code("python main.py chat") + f"<br>Type: {DEMO}<br>Answer: yes", "The agent asks for consent first, then BioBERT finds four symptoms."],
  ["3", code("/details"), "These are the eight agents and the answers of all three models."],
  ["4", code("/off") + " then " + code("/on"), "Same symptoms and prediction, different medicine list."],
  ["5", "Type: I am allergic to brufen", "The follow-up counts. Ibuprofen is withheld."],
  ["6", code("/new") + "<br>Type: I have a fever<br>Answer: no", "Without consent the contract stops the request."],
  ["7", code("/exit") + "<br>" + code("python main.py policy-show") + "<br>" + code("python main.py policy-diff"), "This is the JSON contract, verified on the chain, and its last change."],
  ["8", code("python main.py evaluate --model all"), "These are the honest scores and why they are low."]], (8, 46, 46))}
<h3>If something goes wrong</h3>
{table(["Message", "Solution"], [["MultiChain node is not running", code("python main.py chain-start")], ["“python” or “streamlit” is not recognised, or a module is missing", "run the two lines of section 1 again"],
  ["Permission denied on a CSV file", "close the file in Excel"], ["No internet", "everything works except policy-update and build-kb"]], (50, 50))}
"""

if __name__ == "__main__":
    page = f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>Commands and teacher questions</title><style>{CSS}</style></head><body>{body}</body></html>"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        f = Path(d) / "guide.html"
        f.write_text(page, encoding="utf-8")
        OUT.unlink(missing_ok=True)
        subprocess.run([EDGE, "--headless=new", "--disable-gpu", f"--user-data-dir={d}/profile", "--no-pdf-header-footer", f"--print-to-pdf={OUT}", f.as_uri()],
                       capture_output=True, timeout=120)
    print(OUT if OUT.exists() else "ERROR: the PDF was not written")
