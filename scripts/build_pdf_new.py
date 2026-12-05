"""
build_pdf_new.py - writes docs/New_Commands_and_Teacher_Questions.pdf

Covers only what is new in Imp_v2: collaborative agents, orchestrator, CIA controls, policy verification,
the HTTPS API and the new tests. The example outputs are real captures from 2026-12-05 (ids and hashes differ per run).
The agent contracts are read from the code when this script runs. Microsoft Edge turns the page into a PDF.
Run:  python scripts/build_pdf_new.py
"""
import subprocess
import sys
import tempfile
from html import escape as e
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from medagent.agents import AGENTS  # noqa: E402

OUT = ROOT / "docs/New_Commands_and_Teacher_Questions.pdf"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
DIAGRAM = ROOT / "documentation/images/agent_collaboration_workflow.png"
DEMO = "I have nausea, vomiting, cough and fever."

CSS = """
@page{size:A4;margin:17mm 16mm 18mm}
body{font:11pt/1.42 Calibri,sans-serif;color:#1d2926;margin:0}
h1{font-size:25pt;line-height:1.1;color:#0F4C3A;margin:0 0 6px}h2{font-size:17pt;color:#0F4C3A;margin:24px 0 6px;break-after:avoid}
h3{font-size:12.5pt;color:#0F4C3A;margin:15px 0 4px;break-after:avoid}p{margin:5px 0}ul,ol{margin:5px 0;padding-left:20px}li{margin:2px 0}
table{border-collapse:collapse;width:100%;margin:7px 0 10px}th,td{border:1px solid #c6d3cd;padding:5px 7px;text-align:left;vertical-align:top}
th{background:#DCEBE4}tr{break-inside:avoid}thead{display:table-header-group}
code,pre{font-family:Consolas,monospace;font-size:9.1pt}pre{background:#f1f5f3;border:1px solid #d3ded8;padding:8px 10px;margin:6px 0 10px;white-space:pre-wrap;break-inside:avoid}
td code{overflow-wrap:anywhere}.note{background:#FDF0D5;padding:8px 12px;margin:9px 0;break-inside:avoid}
.qa{break-inside:avoid;margin:0 0 10px}.qa b{display:block;color:#0F4C3A}img{width:100%;margin:6px 0}"""


def code(x):
    return f"<code>{e(x)}</code>"


def pre(x):
    return f"<pre>{e(x.strip())}</pre>"


def table(head, rows, widths=()):
    cols = "".join(f"<col style='width:{w}%'>" for w in widths)
    return (f"<table><colgroup>{cols}</colgroup><thead><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr></thead>" +
            "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>")


def qa(rows):
    return "".join(f"<div class='qa'><b>{e(q)}</b>{e(a)}</div>" for q, a in rows)


contracts = [[e(a.TITLE), f"{'critical' if a.CRITICAL else 'not critical'}, {a.TIMEOUT} s",
              "<br>".join(f"{code(t)} from {e(', '.join(c['from']) if isinstance(c['from'], list) else str(c['from']))}"
                          for t, c in a.RECEIVES.items())] for a in AGENTS.values()]

body = f"""
<h1>New commands and teacher questions</h1>
<p>Imp_v2: collaborative AI agents, central orchestrator, CIA controls, MultiChain policy verification and HTTPS API</p>
<div class="note"><b>The four answers to remember</b>
<ul><li><b>What is new?</b> The 8 agents are now separate objects with contracts. A central <b>orchestrator</b> sends each one a sealed JSON message, checks the answer and runs independent agents at the same time.</li>
<li><b>Where is the proof?</b> Every request has a <b>collaboration log</b>. Its SHA-256 hash is written into the audit entry on MultiChain, so a later edit of the log is detected.</li>
<li><b>What is CIA here?</b> Confidentiality: consent, redaction, roles, TLS, no health data on chain. Integrity: SHA-256 of policy, messages and files. Availability: health checks, retries, timeouts, marked fallback.</li>
<li><b>Does it work?</b> 89 automated tests passed (52 earlier + 37 new) on 2026-12-05.</li></ul></div>

<h2>1. Start</h2>
<p>In <b>every</b> new CMD window:</p>
{pre('cd /d "C:\\Shireen\\Uni\\Exam Blockchain\\Imp_v2"' + chr(10) + '.venv\\Scripts\\activate')}
{pre('python main.py chain-start' + chr(10) + 'python main.py cia-check')}
<p>Imp_v2 has its own node (RPC port 4382) and web page (port 8502), so the original <code>Imp</code> can run at the same time.</p>

<h2>2. All new commands</h2>
{table(["Command", "What it shows"], [
  [code(f'python main.py run --text "{DEMO}" --consent'), "the collaborative workflow: every agent, its result, predictions, medicines"],
  [code(f'python main.py run --text "{DEMO}" --governance off --model rf'), "same request without governance: policy, governance and audit are skipped"],
  [code("python main.py agents"), "what each agent receives, from whom, and what it returns to whom"],
  [code("python main.py collab-log"), "the message log of the newest request (who sent what, when, status)"],
  [code("python main.py collab-log --verify"), "compares the log with the hash sealed on the blockchain"],
  [code("python main.py collab-log PROC-... --json"), "the log of one given request as JSON"],
  [code("python main.py chain-info"), "node details: chain name, version, blocks, ports, best block"],
  [code("python main.py streams"), "all streams with number of items and keys"],
  [code("python main.py policy-verify"), "the 10-step policy verification (hash, version, txid, history)"],
  [code("python main.py policy-verify --publish --jurisdiction PK"), "checks the official sources and publishes a new version only if something changed"],
  [code("python main.py cia-check"), "readiness of node, policy, BioBERT, models, knowledge bases, and SHA-256 of 10 protected files"],
  [code("python main.py cia-matrix"), r"writes documentation\CIA_mapping_matrix.csv and prints C, I, A per agent"],
  [code("python main.py demo-tamper"), "edits the policy file, shows the detection, then restores it"],
  [code("python main.py integrity-baseline"), "records new file hashes; only after a deliberate rebuild (map, train, build-kb)"],
  [code("python main.py api-cert"), "creates the self-signed TLS certificate (once)"],
  [code("python main.py api-keys"), r"creates the API keys in secrets\api_keys.txt; .env gets only their hashes (once)"],
  [code("python main.py api"), "starts the HTTPS API on https://127.0.0.1:8443 (own CMD window)"],
  [code("python main.py api-call GET /api/v1/health/ready --role none"), "calls the API with the key of a role: clinician, auditor, admin or none"]], (55, 45))}

<h2>3. What you will see</h2>
<h3>Collaborative run, governance ON</h3>
{pre('''
=== COLLABORATIVE AGENTS - GOVERNANCE ENABLED - MODEL ALL ==========
1. User Interaction Agent           request validated, session PROC-3D7C48B88D89
6. Blockchain Agent                 policy v3 - VERIFIED ON CHAIN
5. Governance Agent                 policy v3: allowed; formulary 'pakistan_drap'
2. Biomedical NLP Agent             BioBERT v1.1 and NER layer loaded
2. Biomedical NLP Agent             symptoms: Nausea, Vomiting, Cough, Fever; 517 features, 4 known
3. Clinical Feature Mapping Agent   3 of 4 entities in MIMIC-IV demo; 513 features not mentioned;
                                    record saved; 1 failure(s) reported
7. Medical Knowledge Base Agent     5 medicine(s) from 'pakistan_drap', 0 withheld
4. Machine Learning Agent           Ensemble (soft voting): Other (52%, uncalibrated; test accuracy 46%)
5. Governance Agent                 release approved: 3 of 3 checks passed; audit entry prepared
6. Blockchain Agent                 audit entry f28e730c10419fc9... read back: True
8. Final Reporting Agent            report prepared (completed)
1. User Interaction Agent           result returned to the user
''')}
<p>The order is the order in which agents <b>finished</b>. The Knowledge Base Agent finished before the ML Agent because they ran at the same time.
The “1 failure” is the entity with no ICD code in the MIMIC-IV demo table: it is reported, not invented.</p>
<h3>Governance OFF</h3>
{pre('''
6. Blockchain Agent                 skipped - governance is switched off
5. Governance Agent                 skipped - governance is switched off
7. Medical Knowledge Base Agent     5 medicine(s) from 'international_openfda', 0 withheld
4. Machine Learning Agent           Random Forest: Other (35%, uncalibrated; test accuracy 51%)
''')}
<h3>Collaboration log checked against the chain</h3>
{pre('''
{
  "processing_id": "PROC-3D7C48B88D89",
  "entries_sealed": 16,
  "local_sha256": "9748d9795f960cb4...",
  "onchain_sha256": "9748d9795f960cb4...",
  "match": true
}
''')}
<p>16 entries are sealed because the log is hashed when the release-check message is built; the later messages do not exist yet.</p>
<h3>Policy verification (10 steps)</h3>
{pre('''
 1. read governance JSON                OK
 2. validate structure                  OK    policy and all rules have the required fields
 3. calculate SHA-256                   OK    computed cc921dcd54ceafe0... stored cc921dcd54ceafe0...
 4. publish policy record               OK    not requested (add --publish)
 5. retrieve latest published record    OK    stream governance_rules, key MEDGOV-POLICY, 3 version(s)
 6. verify retrieved hash               OK    chain = recomputed = local file
 7. check policy version                OK    chain v3, ledger v3, local file v3
 8. return results to the orchestrator  OK    all checks passed
 9. record transaction id               OK    txid 6c5c4ef5ab5355fc... matches the ledger
10. auditable history                   OK    3 versions, each linked to the previous hash
RESULT: VERIFIED
''')}
<h3>Tamper demonstration</h3>
{pre('''
1. File edited  GDPR-CONSENT turned into a harmless notice; the stored policy_hash was NOT updated
2. Hash check   stored cc921dcd54ceafe0... computed d012ed8f4ff80473... -> MISMATCH
3. Node online  VERIFIED ON CHAIN; local_file_matches_chain=False;
                rule used: GDPR-CONSENT = require_consent (blockchain copy)
4. Node offline PROCESSING STOPPED: The local policy file does not match its recorded hash
                and the node is offline. Processing stopped.
5. Restored     original governance_rules.json written back; hash check MATCH
''')}
<h3>CIA check</h3>
{pre('''
[OK] multichain_node     Node ready - chain medgovchain, block 418, RPC port 4382
[OK] governance_policy   v3 - VERIFIED ON CHAIN
[OK] biobert_files       BioBERT v1.1 files present
[OK] ml_models           rf, svm, gb present
[OK] knowledge_bases     pakistan_drap: ready, international_openfda: ready
[OK] file_integrity      all protected files match the manifest
Overall status: READY
''')}

<h2>4. The HTTPS API</h2>
<p>Start the server in its own CMD window with {code("python main.py api")}. In a second window:</p>
{table(["Command", "Expected"], [
  [code("python main.py api-call GET /api/v1/health/live --role none"), "200 alive (no key needed)"],
  [code('python main.py api-call POST /api/v1/process --role none --data "{\\"text\\": \\"I have a fever\\", \\"consent\\": true}"'), "401 authentication_required"],
  [code('python main.py api-call POST /api/v1/process --role auditor --data "{\\"text\\": \\"I have a fever\\", \\"consent\\": true}"'), "403 forbidden: auditors may not process"],
  [code(f'python main.py api-call POST /api/v1/process --role clinician --data "{{\\"text\\": \\"{DEMO}\\", \\"consent\\": true}}"'), "200 completed, VERIFIED ON CHAIN"],
  [code('python main.py api-call POST /api/v1/process --role clinician --data "{\\"text\\": \\"I have a fever\\"}"'), "200 blocked: explicit consent missing"],
  [code('python main.py api-call POST /api/v1/process --role clinician --data "{\\"text\\": \\"hi\\", \\"consent\\": \\"yes\\", \\"name\\": \\"Ali\\"}"'), "400 invalid_request (3 reasons listed)"],
  [code('python main.py api-call GET "/api/v1/audit?last=2" --role auditor'), "200 the last 2 audit entries from the chain"],
  [code("python main.py api-call POST /api/v1/policy/verify --role auditor"), "200 the 10 steps"],
  [code("python main.py api-call POST /api/v1/policy/publish --role auditor"), "403: only admin may publish"],
  [code("python main.py api-call GET /api/v1/cia/check --role auditor"), "200 ready, files OK, tls true"]], (68, 32))}
{table(["Role", "May use"], [["clinician", "process, compare, chat, agents"],
  ["auditor", "agents, policy, policy history, policy verify, audit, collaboration log, CIA check"],
  ["admin", "everything the auditor may, plus policy publish"],
  ["none (no key)", "health/live and health/ready only"]], (22, 78))}

<h2>5. The agents and the workflow</h2>
<img src="{DIAGRAM.as_uri()}">
{table(["Agent", "Critical, timeout", "Receives"], contracts, (30, 17, 53))}
<p>Blocked-or-continue rules: invalid input, a changed message, a bad answer, BioBERT failure, a changed data file or a timeout <b>stop</b> the request.
No trustworthy policy <b>blocks</b> it (fail-closed). A failed audit write or a locked user CSV <b>continues</b> and says so.</p>

<h2>6. Teacher questions</h2>
<h3>Agents and orchestration</h3>
{qa([
 ("What is a collaborative agent system here?", "Eight agents with one job each. They never call each other. The orchestrator plans which agent needs which result, sends each one a message when its inputs are ready and checks every answer."),
 ("What did you have before?", "The eight agents were only labels in one Python function that ran the steps one after another. There were no messages, no validation between steps, no retries, no timeouts and no HTTP API."),
 ("Which agents run at the same time?", "Policy verification runs while BioBERT is loading. After NLP, mapping and ML run while the knowledge base is searched. The log shows kb.search sent before mapping finished."),
 ("Why must the policy be verified before NLP?", "Consent and data minimisation must be decided before health text is processed. So NLP depends on the governance pre-check, which depends on the verified policy."),
 ("What is in a message?", "message_id, processing_id, sender, receiver, message_type, time, schema version, the payload and the SHA-256 of the payload. The receiver checks the envelope, that it is the addressee, the hash and its input schema."),
 ("What if an agent gives a wrong answer?", "The answer is checked against the agent's output schema. A wrong one becomes invalid_response, the request status is failed and nothing is built from it."),
 ("What if an agent hangs?", "Each agent has a timeout (30 s, BioBERT 180 s, blockchain 40 s). A slow agent becomes timeout, HTTP 504."),
 ("Is this multi-process or microservices?", "No. The agents are objects in one Python process and run in a thread pool of 4. The message protocol would allow separating them later, but that is not implemented."),
 ("Why does the Knowledge Base Agent not get the prediction?", "Medicines must depend on symptoms and policy, not on a weak prediction. Its input schema refuses extra fields, and the governance release check confirms it did not receive it."),
])}
<h3>MultiChain</h3>
{qa([
 ("Does MultiChain execute the contract?", "No. MultiChain does not run Solidity. It stores every policy version and every audit entry, time-stamped and immutable. Python executes the rules after checking the hash against the chain."),
 ("What is written to the chain for one request?", "Only ids, policy version and hash, the result of each rule, the formulary, the stage, the agents that completed and the hash of the collaboration log. A guard refuses anything else."),
 ("How do you know the audit entry really was written?", "The Blockchain Agent reads it back with getstreamitem and compares its hash. The output says read back: True."),
 ("What are the 10 steps of policy verification?", "Read the JSON, validate it, compute SHA-256, publish (only when asked), retrieve the latest record, compare hashes, compare versions, return to the orchestrator, check the txid against the ledger, check the history chain of hashes."),
 ("What happens when the node is down?", "The Blockchain Agent tries 3 times. Then the last verified local copy is used and marked NOT verified on chain. If fallback is switched off, or the local copy was edited, the request is blocked."),
 ("Are the two chains of Imp and Imp_v2 the same?", "No. Imp_v2 has its own node on other ports with 0 connections, so the original stays unchanged."),
])}
<h3>Confidentiality, integrity, availability</h3>
{qa([
 ("How is the API protected?", "HTTPS with a certificate, an API key in the X-API-Key header, and roles. The server stores only the SHA-256 of each key and compares in constant time. Bodies are limited to 16 KB and validated; unknown fields are refused."),
 ("Where are the keys?", "Only in secrets\\api_keys.txt, which is excluded from Git. .env holds only their hashes. The keys are never printed in documents or logs."),
 ("How do you detect a changed data file?", "A manifest holds the SHA-256 of 10 protected files: mapped MIMIC CSV, mapping report, feature schema, metrics, NER head, the three models and the two knowledge bases. Agents check their files before use."),
 ("And the user records CSV?", "It is append-only. Its hash is sealed after every append and checked before the next. An edited file is not appended to and the failure is reported."),
 ("What does degraded mean in cia-check?", "A non-critical part failed, for example the node is down but a verified policy copy exists. The agents still answer and say so. not_ready means a critical part such as BioBERT or a model is missing."),
 ("Is the certificate secure?", "It is self-signed for localhost. That encrypts the traffic on this computer but is not trusted by other clients. A CA certificate, mutual TLS and rate limiting are proposed, not implemented."),
])}
<h3>Tests and honesty</h3>
{qa([
 ("How did you test it?", "89 automated tests with pytest: 52 earlier and 37 new. They cover communication, dependencies, BioBERT, 517 features, MIMIC mapping, each ML model, policy and audit on chain, and the CIA controls."),
 ("Which negative cases?", "Changed and invalid governance JSON, no consent, changed message, invalid agent answer, impossible feature values, changed MIMIC CSV, edited user CSV, node down, BioBERT failure, missing MIMIC columns, timeout, invalid input, health data sent to the chain, wrong API key and role."),
 ("Do tests change the real files?", "No. Tamper tests use temporary copies, and the manifest and collaboration folder are replaced by temporary ones during tests."),
 ("What is not tested?", "Load and performance, a real network attack on TLS, and the web page, which was checked by hand."),
 ("Did the architecture change the model results?", "No. The same trained models and features are used. The ML test checks that the agent gives exactly the same answer as calling the model directly."),
])}

<h2>7. A 10-minute demonstration</h2>
{table(["Step", "Do this", "Say this"], [
  ["1", code("python main.py cia-check"), "Every resource is ready and every protected file matches its hash."],
  ["2", code("python main.py agents"), "These are the 8 agents and what each one receives and returns."],
  ["3", code(f'python main.py run --text "{DEMO}" --consent'), "The orchestrator runs the agents; policy first, some in parallel."],
  ["4", code("python main.py collab-log --verify"), "Every message is logged, and the log hash on the chain matches."],
  ["5", code("python main.py policy-verify"), "The 10 steps: the policy used equals the one on the chain."],
  ["6", code("python main.py demo-tamper"), "An edited policy is detected; offline it stops processing."],
  ["7", code("python main.py api") + " (second window)<br>" + code("python main.py api-call POST /api/v1/process --role auditor ..."), "The API needs a key and the right role: 401 and 403."],
  ["8", code("python -m pytest -v"), "89 tests pass, including the negative cases."]], (8, 50, 42))}
<h3>If something goes wrong</h3>
{table(["Message", "Solution"], [
  ["MultiChain node is not running", code("python main.py chain-start")],
  ["api-call: connection refused", "start the server first: " + code("python main.py api")],
  ["port 8443 already in use", "an API server is already running; use it, or stop the old one"],
  ["401 with a key you typed yourself", "run " + code("python main.py api-keys") + " again and restart the API"],
  ["file_integrity MODIFIED in cia-check", "a protected file was changed; restore it, or run integrity-baseline only after a deliberate rebuild"]], (45, 55))}
"""

if __name__ == "__main__":
    page = f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>New commands and teacher questions</title><style>{CSS}</style></head><body>{body}</body></html>"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        f = Path(d) / "guide.html"
        f.write_text(page, encoding="utf-8")
        OUT.unlink(missing_ok=True)
        subprocess.run([EDGE, "--headless=new", "--disable-gpu", f"--user-data-dir={d}/profile", "--no-pdf-header-footer",
                        "--allow-file-access-from-files", f"--print-to-pdf={OUT}", f.as_uri()], capture_output=True, timeout=120)
    print(OUT if OUT.exists() else "ERROR: the PDF was not written")
