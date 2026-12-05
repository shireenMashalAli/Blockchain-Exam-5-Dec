# Windows CMD demonstration guide

Every command in sections 1 and 3 to 7 was run on this computer. Section 2 is for a new computer; there only the `pip install` step was repeated. Your block numbers, times, processing ids and transaction ids will be different. The outputs shown are shortened.

**Already done for you:** the Python environment, the mapped dataset, the trained models, the knowledge bases and policy versions 1 to 3 exist. For a live demonstration you only need **sections 1, 3, 5 and 6**. Sections 2 and 4 rebuild everything from zero.

## 1. Open the project

Press `Win + R`, type `cmd`, press Enter. Then:

```bat
cd /d "C:\Shireen\Uni\Exam Blockchain\Imp_v2"
.venv\Scripts\activate
python main.py check
```

Expected:

```
[OK] BioBERT directory    C:\Shireen\Uni\Exam Blockchain\Biobert
[OK] BioBERT files        weights, config and vocabulary present
[OK] MIMIC directory      C:\Shireen\Uni\Exam Blockchain\MiMic
[OK] MIMIC files          patients, diagnoses_icd, prescriptions present
[OK] MIMIC version        MIMIC-IV Demo 2.2, official checksums match
[OK] MultiChain programs  C:\Users\user\Downloads\multichain-windows-2.3.3
[!!] MultiChain node      MultiChain node is not running. Run: python main.py chain-start
```

The last line turns to `[OK]` after section 3.

## 2. First installation (only on a new computer)

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
notepad .env
```

In `.env`, set `BIOBERT_DIR`, `MIMIC_DIR` and `MULTICHAIN_DIR` if your folders are somewhere else.

## 3. MultiChain

### 3.1 Start the node in its own window

```bat
scripts\start_node_window.bat
```

A second window opens. Keep it open. It ends with:

```
Listening for API requests on port 4372 (local only - see rpcallowip setting)

Node ready.
```

Check from the first window:

```bat
python main.py chain-status
```

```
Node ready - chain medgovchain, block 57, RPC port 4372
```

`python main.py chain-start` does the same without a second window.

### 3.2 Talk to the node by hand

```bat
cd /d C:\Users\user\Downloads\multichain-windows-2.3.3
set "DD=C:\Shireen\Uni\Exam Blockchain\Imp_v2\blockchain"
```

| Step | Command | What you see |
|---|---|---|
| Blockchain information | `.\multichain-cli medgovchain -datadir="%DD%" getinfo` | name, port 4373, block count |
| Create a stream | `.\multichain-cli medgovchain -datadir="%DD%" create stream governance_demo2 false` | a 64-character transaction id |
| Subscribe | `.\multichain-cli medgovchain -datadir="%DD%" subscribe governance_demo2` | no result value means success |
| Publish JSON | see below | the transaction id of your item |
| Read it back | `.\multichain-cli medgovchain -datadir="%DD%" liststreamkeyitems governance_demo2 rule1` | your JSON, the same `txid`, `confirmations` |
| The real policy stream | `.\multichain-cli medgovchain -datadir="%DD%" liststreamkeys governance_rules` | key `MEDGOV-POLICY`, number of versions |

Publish (one line; CMD needs `\"` inside the JSON):

```bat
.\multichain-cli medgovchain -datadir="%DD%" publish governance_demo2 rule1 "{\"json\":{\"rule\":\"GDPR-CONSENT\",\"version\":1,\"jurisdiction\":\"EU\"}}"
```

**Verify the transaction id:** the id printed by `publish` is the same as `"txid"` in the output of `liststreamkeyitems`. When `confirmations` is 1 or more, the item is inside a block.

- `governance_demo` already exists from testing, which is why the table uses `governance_demo2`. Choose a new name each time you repeat this.
- Please do not publish by hand under the key `MEDGOV-POLICY`. The program would find an item with a wrong hash and stop, as it should.

### 3.3 The project's own policy

```bat
cd /d "C:\Shireen\Uni\Exam Blockchain\Imp_v2"
python main.py policy-update
python main.py policy-show
python main.py policy-history
```

`policy-update` downloads the official HIPAA and GDPR texts. It answers `No change: the current version stays valid.` or `NEW VERSION PUBLISHED TO MULTICHAIN`. `policy-show` ends with `"status": "VERIFIED ON CHAIN"`. Add `--json` to print the whole policy.

## 4. Rebuild data and models

```bat
python main.py map
python main.py train-ner
python main.py train
python main.py evaluate --model rf
python main.py check-parameters
python main.py build-kb
```

| Command | Time | Result |
|---|---|---|
| `map` | seconds | `mimic_biobert_517_mapped.csv`, `feature_mapping_report.csv` |
| `train-ner` | 1-2 min | symptom layer on top of BioBERT, with scores |
| `train` | under 1 min | the three models, metrics and plots |
| `evaluate` | instant | classification report and confusion matrix (`rf`, `svm`, `gb`, `ensemble`, `all`) |
| `check-parameters` | about 1 min | comparison of parameter settings |
| `build-kb` | about 3 min | Pakistani and international knowledge bases (needs internet) |

Expected end of `train`:

```
Model                            Accuracy Precision  Recall     F1  ROC-AUC     CV accuracy  User-style
Random Forest                       0.507     0.444   0.427  0.427    0.745    0.459 ±0.077       0.406
SVM                                 0.391     0.272   0.275  0.255    0.716    0.426 ±0.092       0.435
Gradient Boosting                   0.406     0.380   0.339  0.349    0.703    0.422 ±0.091       0.377
Baseline (most frequent class)      0.362     0.072   0.200  0.106    0.500    0.364 ±0.005       0.362
Ensemble (soft voting)              0.464     0.442   0.371  0.382    0.740    0.466 ±0.090       0.435
```

## 5. The main demonstration

### 5.0 Prompt-based chat in CMD (the easiest way)

```bat
python main.py chat
```

Type normal sentences. The agent first asks for your consent, then answers in text:

```
You [ON] > I have nausea, vomiting, cough and fever.
Agent > Before I read this, do you agree that your health information is processed ...? Please answer yes or no.
You [ON] > yes
Agent > I understood: nausea, vomiting, cough, fever.
Medicine references (Pakistan - DRAP register of registered products)
- Paracetamol for fever: Disprol Susp (000484); ...
You [ON] > I am 45 and allergic to brufen
Agent > I understood: nausea, vomiting, cough, fever; age: 45; allergy: brufen.
...
- Not suggested: Ibuprofen. You mentioned an allergy to this or a related medicine
```

| Type | What happens |
|---|---|
| `/off`, `/on`, `/compare` | changes the governance mode and answers the same case again |
| `/model rf` (`svm`, `gb`, `all`) | changes the machine learning model |
| `/details` | shows all agent steps of the last answer |
| `/explain` | summary in simple words (needs Ollama) |
| `/new` | forgets the case, including the consent |
| `/exit` | closes the chat |

Answer `no` to the consent question to show that the governance rules stop the request.

Sections 5.1 to 5.5 do the same with single commands, without a conversation.

### 5.1 Governance ON

```bat
python main.py predict --governance on --consent --text "I have nausea, vomiting, cough and fever."
```

```
1. User Agent               received 41 characters
2. Governance Agent         policy v3 - VERIFIED ON CHAIN; formulary 'pakistan_drap'
3. BioBERT NLP Agent        symptoms: Nausea, Vomiting, Cough, Fever
4. Feature Agent            517 features, 4 known from the user, the rest not mentioned
5. MIMIC Mapping Agent      3 of 4 entities exist in the MIMIC-IV demo
...
  Ibuprofen [Fever]
      BRUFEN 200MG TAB        Pakistan       000072     Provisionally Active
```

### 5.2 Governance OFF

```bat
python main.py predict --governance off --text "I have nausea, vomiting, cough and fever."
```

Same symptoms, features and predictions, but US references such as Tylenol and Advil.

### 5.3 Both together with a comparison report

```bat
python main.py compare --consent --text "I have nausea, vomiting, cough and fever."
```

Lines with `*` differ. The last line shows where the HTML report was saved.

### 5.4 One model only, with optional Ollama summary

```bat
python main.py predict --model rf --consent --text "I have a runny nose and a headache"
python main.py predict --model svm --consent --text "I have a runny nose and a headache"
python main.py predict --model gb --consent --explain --text "I have a runny nose and a headache"
```

### 5.5 Four short demonstrations that show the governance really works

**The rules can stop a request** (no `--consent`):

```bat
python main.py predict --text "I have a fever"
```

```
REQUEST BLOCKED: GDPR Article 9(2)(a): explicit consent missing
```

**A policy change takes effect without changing code:**

```bat
python main.py policy-update --jurisdiction US
python main.py predict --consent --text "I have a fever"
python main.py policy-update --jurisdiction PK
python main.py policy-history
```

The middle command now uses `international_openfda` although governance is ON. Always finish with `PK`. `policy-history` lists every version, because nothing is overwritten.

**Tampering is detected.** Open `data\governance\governance_rules.json`, change any word in a rule, save, then run `python main.py policy-show`. The output contains `"local_file_matches_chain": false` and a warning that the blockchain copy was used. Undo your change afterwards.

**Emergencies stop medicine suggestions:**

```bat
python main.py predict --consent --text "I have nausea, fever and chest pain"
```

### 5.6 See the JSON and how it changes

| Command | What you see |
|---|---|
| `python main.py json policy` | newest policy JSON from the blockchain |
| `python main.py json policy --version 1` | an older version |
| `python main.py policy-diff` | only what changed in the newest version (`-` old, `+` new) |
| `python main.py policy-diff 1 3` | changes between two versions |
| `python main.py policy-history` | all versions with hash and transaction id |
| `python main.py json ledger` | local list of versions, hashes and transaction ids |
| `python main.py json audit --last 5` | the last 5 audit entries on the blockchain |
| `python main.py json request` | full result of the last request (add `--full` for all 517 features) |
| `python main.py watch` | shows every new policy and audit JSON live; stop with `Ctrl + C` |

**Live demonstration with two CMD windows.** In both windows, first open the project as in section 1.

1. Window 1: `python main.py watch`
2. Window 2: `python main.py policy-update --jurisdiction US`. Window 1 shows the new version and what changed.
3. Window 2: `python main.py policy-update --jurisdiction PK` to go back to Pakistan.
4. Window 2: `python main.py chat`. Window 1 shows a new audit entry for every answer with governance ON.

When the policy JSON gets a new version: the country rule is changed, an official law text or its amendment notice changes, or a person approves a changed text. `policy-update` without a change only updates the date of the last check. A normal question never changes the policy; it creates one audit entry and one request file.

## 6. Web interface

```bat
streamlit run app.py
```

The browser opens `http://127.0.0.1:8501`. The settings are in `.streamlit\config.toml`. 

- **Chat** (first tab): type a sentence, answer `yes`, then add follow-ups. The governance mode and the model are chosen on the left and count from the next message.
- **Form** (second tab): choose **Compare ON and OFF** on the left, type the sentence, tick the consent box and press **Submit**. The form shows more detail, such as all 517 features.

 Stop with `Ctrl + C` in CMD.

## 6A. Collaborative agents, CIA and the HTTPS API (new in Imp_v2)

All outputs below were captured from real runs on 2026-12-05. Ids, hashes and block numbers will be different on your run.

### 6A.1 Node and streams

```bat
python main.py chain-start
python main.py chain-status
python main.py chain-info
python main.py streams
```

Expected:

```text
Node ready - chain medgovchain, block 418, RPC port 4382

=== MULTICHAIN NODE =======================================================
chainname       medgovchain
version         2.3.3
nodeaddress     medgovchain@127.0.0.1:4383
connections     0
rpc port        4382

=== STREAMS ===============================================================
governance_rules    items 3     keys 1     subscribed True  open False ...
governance_audit    items 216   keys 216   subscribed True  open False ...
```

### 6A.2 Policy verification (10 steps)

```bat
python main.py policy-verify
python main.py json policy
```

Expected:

```text
=== GOVERNANCE AGENT + BLOCKCHAIN AGENT: POLICY VERIFICATION ==============
 1. read governance JSON                OK    ...\Imp_v2\data\governance\governance_rules.json
 2. validate structure                  OK    policy and all rules have the required fields
 3. calculate SHA-256                   OK    computed cc921dcd54ceafe0... stored cc921dcd54ceafe0...
 4. publish policy record               OK    not requested (add --publish)
 5. retrieve latest published record    OK    stream governance_rules, key MEDGOV-POLICY, 3 version(s), confirmations 358
 6. verify retrieved hash               OK    chain cc921dcd54ceafe0... = recomputed cc921dcd54ceafe0... = local file
 7. check policy version                OK    chain v3, ledger v3, local file v3
 8. return results to the orchestrator  OK    all checks passed
 9. record transaction id               OK    txid 6c5c4ef5ab5355fc... matches the ledger
10. auditable history                   OK    3 versions, each linked to the previous hash

RESULT: VERIFIED
```

`python main.py policy-verify --publish` (optionally `--jurisdiction PK`) checks the official sources first and
publishes a new version only if something changed.

### 6A.3 The agents and their contracts

```bat
python main.py agents
```

Expected (start):

```text
1. User Interaction Agent  (critical, timeout 30 s)
  user.request               FROM USER (CLI, web chat, HTTP API)
                             GETS text, age, gender, history, consent, purpose, session_id
                             GIVES validated request, redacted copy for storage, session id
                             TO   governance (ON), nlp (OFF)
```

### 6A.4 Collaborative run, governance ON

```bat
python main.py run --text "I have nausea, vomiting, cough and fever." --consent
```

Expected:

```text
=== COLLABORATIVE AGENTS - GOVERNANCE ENABLED - MODEL ALL =================
1. User Interaction Agent           request validated, session PROC-3D7C48B88D89
6. Blockchain Agent                 policy v3 - VERIFIED ON CHAIN
5. Governance Agent                 policy v3: allowed; formulary 'pakistan_drap'
2. Biomedical NLP Agent             BioBERT v1.1 and NER layer loaded
2. Biomedical NLP Agent             symptoms: Nausea, Vomiting, Cough, Fever; 517 features, 4 known
3. Clinical Feature Mapping Agent   3 of 4 entities in MIMIC-IV demo; 513 features not mentioned; record saved; 1 failure(s) reported
7. Medical Knowledge Base Agent     5 medicine(s) from 'pakistan_drap', 0 withheld
4. Machine Learning Agent           Ensemble (soft voting): Other (52%, uncalibrated; test accuracy 46%)
5. Governance Agent                 release approved: 3 of 3 checks passed; audit entry prepared
6. Blockchain Agent                 audit entry f28e730c10419fc9... read back: True
8. Final Reporting Agent            report prepared (completed)
1. User Interaction Agent           result returned to the user

Predictions (uncalibrated):
  Random Forest             Other                       35.0%
  SVM                       Other                       48.6%
  Gradient Boosting         Other                       72.6%
  Ensemble (soft voting)    Other                       52.0%

Medicine references:
  Paracetamol [Fever]
      Disprol Susp                            Pakistan       000484          Provisionally Active
  ...
```

The "1 failure" is an entity that has no ICD code in the MIMIC-IV demo `diagnoses_icd` table; the agent reports it instead of inventing a match.
Without `--consent` the run stops at the Governance Agent with `GDPR Article 9(2)(a): explicit consent missing`.

### 6A.5 Collaborative run, governance OFF

```bat
python main.py run --text "I have nausea, vomiting, cough and fever." --governance off --model rf
```

Expected:

```text
=== COLLABORATIVE AGENTS - GOVERNANCE DISABLED - MODEL RF =================
6. Blockchain Agent                 skipped - governance is switched off
1. User Interaction Agent           request validated, session PROC-8189ACE3B439
5. Governance Agent                 skipped - governance is switched off
...
7. Medical Knowledge Base Agent     5 medicine(s) from 'international_openfda', 0 withheld
4. Machine Learning Agent           Random Forest: Other (35%, uncalibrated; test accuracy 51%)
```

### 6A.6 Collaboration log and its on-chain seal

```bat
python main.py collab-log
python main.py collab-log --verify
```

Expected (end):

```text
 25  22782  user_interaction USER             final_result                      completed

=== INTEGRITY OF THIS LOG AGAINST THE BLOCKCHAIN ==========================
{
  "processing_id": "PROC-3D7C48B88D89",
  "entries_sealed": 16,
  "local_sha256": "9748d9795f960cb4...",
  "onchain_sha256": "9748d9795f960cb4...",
  "match": true
}
```

Only the first 16 entries are sealed: the orchestrator hashes the log when it builds the release-check message for the Governance Agent, so the later messages (release check, audit, report, delivery) are not yet in it.

### 6A.7 CIA check, matrix and tamper demonstration

```bat
python main.py cia-check
python main.py cia-matrix
python main.py demo-tamper
```

Expected:

```text
[OK] multichain_node     Node ready - chain medgovchain, block 418, RPC port 4382
[OK] governance_policy   v3 - VERIFIED ON CHAIN
[OK] biobert_files       BioBERT v1.1 files present
[OK] ml_models           rf, svm, gb present
[OK] knowledge_bases     pakistan_drap: ready, international_openfda: ready
[OK] file_integrity      all protected files match the manifest

Overall status: READY

Saved: ...\Imp_v2\documentation\CIA_mapping_matrix.csv

=== DEMONSTRATION: governance_rules.json EDITED WITHOUT A NEW VERIFIED HASH ===
1. File edited  GDPR-CONSENT turned into a harmless notice; the stored policy_hash was NOT updated
2. Hash check   stored cc921dcd54ceafe0... computed d012ed8f4ff80473... -> MISMATCH
3. Node online  VERIFIED ON CHAIN; local_file_matches_chain=False; rule used: GDPR-CONSENT = require_consent (blockchain copy)
4. Node offline PROCESSING STOPPED: The local policy file does not match its recorded hash and the node is offline. Processing stopped.
5. Restored     original governance_rules.json written back; hash check MATCH
```

`python main.py integrity-baseline` records new file hashes. Run it **only** after a deliberate rebuild (`map`, `train`, `build-kb`).

### 6A.8 HTTPS API

Once:

```bat
python main.py api-cert
python main.py api-keys
```

Expected:

```text
Certificate: ...\Imp_v2\certs\cert.pem (self-signed for localhost, valid 365 days)
New keys for clinician, auditor and admin written to ...\Imp_v2\secrets\api_keys.txt
Only their SHA-256 hashes are in .env. Restart the API so it reads the new hashes.
```

Start the server in **its own CMD window** (it keeps running):

```bat
cd "C:\Shireen\Uni\Exam Blockchain\Imp_v2"
.venv\Scripts\activate
python main.py api
```

In a second CMD window:

```bat
python main.py api-call GET /api/v1/health/live --role none
python main.py api-call POST /api/v1/process --role none --data "{\"text\": \"I have a fever\", \"consent\": true}"
python main.py api-call POST /api/v1/process --role auditor --data "{\"text\": \"I have a fever\", \"consent\": true}"
python main.py api-call POST /api/v1/process --role clinician --data "{\"text\": \"I have nausea, vomiting, cough and fever.\", \"consent\": true}"
python main.py api-call POST /api/v1/process --role clinician --data "{\"text\": \"hi\", \"consent\": \"yes\", \"name\": \"Ali\"}"
python main.py api-call GET "/api/v1/audit?last=2" --role auditor
python main.py api-call POST /api/v1/policy/verify --role auditor
python main.py api-call GET /api/v1/cia/check --role auditor
```

Expected status codes, in order: **200, 401, 403, 200, 400, 200, 200, 200**. For example:

```text
POST https://localhost:8443/api/v1/process   role: auditor
HTTP 403
{"error": {"code": "forbidden", "message": "Role 'auditor' may not use 'process'."}}
```

All endpoints and the full answers: `documentation\API_REFERENCE.md` and `documentation\api_examples\`. Stop the server with Ctrl+C.

### 6A.9 How the diagnosis group follows from the symptoms

```bat
python main.py why --consent --text "I am 70 years old and I have swollen legs, palpitations and high blood pressure"
python scripts\show_main_diagnosis.py MIMIC-0005
```

In the chat (CMD or web page), describe the symptoms first, then type `/why`.

Expected (real output, shortened):

```text
Step 1 - Starting point (nothing known), learned from the 275 MIMIC-IV admissions:
   Other                       52%
   Circulatory                 26%
   ...
Step 2 - Your symptoms and what the same features meant in MIMIC-IV Demo 2.2:
   Palpitations  [sym_palpitations, from ICD: ICD-9 prefix 7851; ICD-10 prefix R002]
      4 admission(s) had it; their main diagnosis group: Other 2, Infectious or respiratory 1, Circulatory 1
      e.g. main ICD-10 I308 Other forms of acute pericarditis (1x)
   Hypertension  [cond_hypertension, from ICD: ICD-9 prefix 401/402/403/404; ICD-10 prefix I10/I11/I12/I13]
      178 admission(s) had it; their main diagnosis group: Other 66, Circulatory 47, ...
Step 3 - Effect of each item on the probability of 'Other' (removed one at a time):
   sym_palpitations         +6%   (49% without it -> 55% with it)
   age                      -4%   (59% without it -> 55% with it)
Result - probabilities with your information:
   Other                       55%   <- predicted
   Your information moved 'Other' from 52% (starting point) to 55%.  It barely changed: ...
```

Step 2 is the evidence: MIMIC admissions whose secondary ICD codes include the same symptom, and their main (seq_num 1)
diagnosis. Step 3 runs the same saved model again without one item at a time. It shows association, not cause.
`show_main_diagnosis.py` prints the main ICD code behind any row of the training CSV (the CSV itself stores only the group).

## 7. Tests and closing

```bat
python -m pytest -v
python main.py chain-stop
```

Expected: `90 passed` (52 earlier tests + 38 new agent, CIA, API and explanation tests). The node must be running, otherwise the blockchain tests are skipped.

## 8. Where the files are

| File | Content |
|---|---|
| `data\processed\mimic_biobert_517_mapped.csv` | 275 admissions x 517 features + target |
| `data\processed\feature_mapping_report.csv` | source and method of every feature |
| `data\processed\user_mapped_records.csv` | 517 features of every new user input |
| `data\processed\model_predictions.csv` | every prediction of every model |
| `data\processed\governance_enabled_results.csv` / `governance_disabled_results.csv` | one line per run |
| `data\processed\final_medical_recommendations.csv` | one line per medicine product shown |
| `data\reports\` | HTML reports and full JSON files |
| `data\governance\` | current policy, all versions, transaction ids |

## 9. Problems

| Message | Solution |
|---|---|
| `MultiChain node is not running` | `python main.py chain-start`. Commands that need the blockchain also start the node themselves. |
| `'multichain-cli' is not recognized` | write `.\multichain-cli`, inside the MultiChain folder |
| Stream already exists | use a new stream name |
| `columns changed; move the old file away first` | a CSV was edited or opened and saved in Excel; move it to another folder |
| `Permission denied` on a CSV | close the file in Excel |
| No internet during the demonstration | everything works except `policy-update` (keeps the last verified texts) and `build-kb` |
