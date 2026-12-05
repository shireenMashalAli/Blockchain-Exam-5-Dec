# AI medical agent with BioBERT, machine learning and MultiChain governance

> **Working copy (Imp_v2), made 2026-12-05 from `..\Imp`.** The original stays unchanged and ready for the demonstration. This copy has its own blockchain node (RPC port 4382, network port 4383) and its web page on port 8502, so both can run at the same time. Install new packages with `python -m pip install ...`.

Academic research demonstration. **Not a medical device and not a prescription system.**

![Agent collaboration workflow](documentation/images/agent_collaboration_workflow.png)

## What is new in Imp_v2 (compared with `..\Imp`)

| Before (Imp) | Now (Imp_v2) |
|---|---|
| the 8 "agents" were labels in one function that ran the steps in order | 8 agent classes with declared input/output contracts, run by a **central orchestrator** |
| no messages between steps | sealed JSON messages (SHA-256), validated by the receiver and against the output schema |
| one step after another | dependency graph; policy check runs with BioBERT loading, mapping/ML run with the knowledge base |
| no explanation of the prediction | `python main.py why` and chat `/why`: MIMIC evidence per symptom and the effect of each symptom |
| no trace of who sent what | collaboration log per request; its SHA-256 is sealed in the audit entry on chain |
| errors raised exceptions | error codes, status `failed`, retries, timeouts, marked fallback, fail-closed block |
| no HTTP API | HTTPS API with API keys and roles (clinician, auditor, admin) and health endpoints |
| "no health data on chain" by convention | enforced by `cia.on_chain_guard` |
| no file integrity checks | SHA-256 manifest of 10 files, append-only seal of the user CSV, tamper demonstration |
| 52 tests | 90 tests (38 new), all passing |

Unchanged: BioBERT v1.1, the 517 features, MIMIC-IV Demo 2.2 mapping, the trained RF/SVM/GB models, the knowledge bases,
the governance rules and the MultiChain chain `medgovchain`. All earlier commands still work.

## Quick start (CMD)

```bat
cd /d "C:\Shireen\Uni\Exam Blockchain\Imp_v2"
.venv\Scripts\activate
python main.py chain-start
python main.py chat
```

For the browser version, run `streamlit run app.py` instead of the last line. Both are prompt-based: type a sentence and read the answer.

All commands with expected output: [docs/CMD_DEMO_GUIDE.md](docs/CMD_DEMO_GUIDE.md) (new commands in section 6A).

New commands:

```bat
python main.py run --text "I have nausea, vomiting, cough and fever." --consent
python main.py agents
python main.py why --consent --text "I have a fever and diarrhoea"
python main.py collab-log --verify
python main.py policy-verify
python main.py cia-check
python main.py cia-matrix
python main.py demo-tamper
python main.py chain-info
python main.py streams
python main.py api-cert
python main.py api-keys
python main.py api
python main.py api-call GET /api/v1/health/ready --role none
```

## Documentation

| File | Content |
|---|---|
| [documentation/EXISTING_AUDIT.md](documentation/EXISTING_AUDIT.md) | audit of the project before the change |
| [documentation/AGENT_COLLABORATION.md](documentation/AGENT_COLLABORATION.md) | orchestrator, contracts, messages, real log, failure rules, Python vs MultiChain |
| [documentation/CIA_MAPPING.md](documentation/CIA_MAPPING.md) + [CIA_mapping_matrix.csv](documentation/CIA_mapping_matrix.csv) | CIA controls per agent and how they are tested |
| [documentation/API_REFERENCE.md](documentation/API_REFERENCE.md) | all endpoints, request/response formats, status codes |
| [documentation/API_CHANGELOG.md](documentation/API_CHANGELOG.md) | verified changes and proposed (not implemented) ideas |
| [documentation/API_BEFORE_AFTER.md](documentation/API_BEFORE_AFTER.md) | each change: before, after, compatibility, tests |
| [documentation/TEST_RESULTS.md](documentation/TEST_RESULTS.md) | real test run (89 passed) |
| `documentation/api_examples/` | 17 real API calls (no keys) |

## Modules

| File | Task |
|---|---|
| `config.py` | all paths and settings, environment check |
| `main.py` / `app.py` | command line / Streamlit interface |
| `medagent/lexicon.py` | symptom and condition vocabulary with ICD codes, emergency signs |
| `medagent/nlp_biobert.py` | BioBERT loading, symptom recognition, normalisation, negation |
| `medagent/features.py` | definition of the 517 features |
| `medagent/mimic_mapping.py` | MIMIC tables to 517 features, mapping report, target |
| `medagent/ml_models.py` | training, evaluation, prediction |
| `medagent/multichain_client.py` | node start, JSON-RPC, streams |
| `medagent/governance.py` | policy retrieval, versions, hashes, rule engine, audit |
| `medagent/kb_builder.py` / `medicine_kb.py` | build / search the medicine knowledge bases |
| `medagent/pipeline.py` | entry point `process()` (hands over to the orchestrator), ON/OFF comparison, CSV output |
| `medagent/agents.py` | **new**: the 8 agents with contracts, and the 10-step policy verification |
| `medagent/orchestrator.py` | **new**: dependency graph, parallel tasks, collaboration log |
| `medagent/messages.py` | **new**: JSON message envelope, SHA-256 seal, validation |
| `medagent/cia.py` | **new**: integrity manifest, on-chain guard, retry, readiness, CIA matrix |
| `medagent/api.py` | **new**: HTTPS API with roles |
| `medagent/chat.py` | prompt-based conversation for CMD and browser |
| `medagent/json_view.py` | shows the JSON data, the changes between versions, and new entries live |
| `medagent/reports.py` | HTML reports |
| `medagent/ollama_client.py` | optional plain-language summary |
| `tests/test_system.py` | 52 earlier tests |
| `medagent/explain.py` | **new**: how the predicted group follows from the symptoms |
| `tests/test_agents_cia.py` | **new**: 38 agent, CIA, API and explanation tests (incl. negative cases) |

## Facts to know before presenting

1. **The data is MIMIC-IV Demo, version 2.2, not MIMIC-III.** The files match the official PhysioNet checksums. The columns `anchor_age` and `icd_version` exist only in MIMIC-IV.
2. **517 is a design choice.** No source defines 517 features. The schema is built from real data and documented in `data/reference/feature_schema_517.csv`.
3. **The supplied BioBERT has no symptom layer.** The project trains a small one on top of the frozen model.
4. **The predictions are weak.** 100 patients are too few. They are shown with a baseline and are not used to choose medicines.
5. **Cough has no matching code in the demo dataset**, so it cannot influence the prediction.
6. **MultiChain stores and proves the policy; Python executes it.** MultiChain does not run Solidity contracts.
7. **API keys are secrets.** They are only in `secrets/api_keys.txt`; `.env` holds only their SHA-256 hashes.
