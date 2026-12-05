# Collaborative AI agent architecture

![Agent collaboration workflow](images/agent_collaboration_workflow.png)

*Redraw with `python scripts/build_diagram.py`. The boxes follow the task graph in `medagent/orchestrator.py`.*

## 1. What "collaborative agents" means here

Before this change the eight "agents" were labels in one Python function (see EXISTING_AUDIT.md).
Now each agent is an object (`medagent/agents.py`) with a **declared contract**. The agents never call each other.
A **central orchestrator** (`medagent/orchestrator.py`) does three things for every request:

1. **Plans** a dependency graph of tasks (which agent, which message, which inputs it needs).
2. **Sends** each agent one sealed JSON message as soon as its dependencies are finished. Independent tasks run at the same time.
3. **Checks** every answer against the agent's output schema and forwards the result to the next agents.

Every message, answer, skip, retry, timeout and error goes into the **collaboration log**.

| Requirement | Where it is implemented |
|---|---|
| Central orchestration | `Orchestrator.run()` |
| Inter-agent communication | `Orchestrator._execute()`: seal the message, the receiver validates it, the agent works, the answer is validated |
| Structured JSON messages | `medagent/messages.py`: envelope, SHA-256 seal, receiver check, JSON-schema validation |
| Shared request context | `RequestContext`: processing id, settings, outputs, log, CIA events (thread-safe). Agents receive only their message, never the whole context. |
| Agent response validation | each agent's `RETURNS[...]["schema"]`, checked in `_execute()` |
| Error handling | `AgentError(code, message, transient)`, plus the failure rules *stop*, *block* and *continue* |
| Execution status | task states `done`, `skipped`, `blocked`, `failed`, `failed_continue`, `cancelled` in `result["collaboration"]["tasks"]` |
| Dependency management | `Task.depends` and `Task.when`, in `Orchestrator.plan()` |
| Logging and traceability | `result["collaboration"]["log"]`, `data/collaboration/<id>.json`, `logs/medagent.log`; the log hash is sealed on chain |
| Timeouts and retries | `Agent.TIMEOUT`, `Agent.RETRIES`, `cia.with_retry()` |

## 2. The agents and their contracts

`python main.py agents` prints this table from the code itself.

| Agent | Receives (from) | Does | Returns (to) |
|---|---|---|---|
| 1 User Interaction | request + session id (USER: CLI, web chat, API); final status (reporting) | validates text, age and gender; redacted copy for storage; session id | validated request (governance when ON, NLP when OFF); delivery confirmation (USER) |
| 2 Biomedical NLP | nothing (prepare, orchestrator); cleaned text, age, gender, history (governance when ON) | BioBERT v1.1 NER, normalisation, negation, severity, duration, allergies, emergency signs, **517 features** | entities, 517 vector, safety signals (feature mapping, knowledge base) |
| 3 Clinical Feature Mapping | extraction + 517 vector (NLP) | validates all 517 features; SHA-256 of the MIMIC files; looks up each entity in MIMIC-IV Demo 2.2 `diagnoses_icd`; appends to `user_mapped_records.csv`; reports failures and missing features | validated names and values (ML) |
| 4 Machine Learning | 517 names and values + model choice (feature mapping) | RF, SVM and/or GB (+ soft-voting ensemble); measured test accuracy and baseline | predictions (governance release check, reporting) |
| 5 Governance | request + verified policy (user, blockchain); prediction summary + formulary used (ML, KB) | **pre-check**: consent, purpose, minimisation, redaction, jurisdiction and formulary. **Release check**: formulary consistency, prediction not used for medicines, human-review notice | decision (NLP, KB); audit entry (blockchain) |
| 6 Blockchain | verify request (governance); audit entry (governance) | readiness with retry; policy hash, version and txid; publishes the audit entry and reads it back | verified policy (governance); audit txid (reporting) |
| 7 Medical Knowledge Base | concepts, safety signals, formulary decision; **no text, no prediction** (NLP, governance) | DRAP (PK, active registrations) or openFDA (OFF) with registration numbers and source URLs | medicines (governance release check, reporting) |
| 8 Final Reporting | outputs of all agents | final result, CSV, HTML and JSON report | result (user agent) |

## 3. One message (real format)

```json
{
  "message_id": "MSG-3F0A9C1D22B84E71",
  "processing_id": "PROC-3D7C48B88D89",
  "sender": "nlp",
  "receiver": "feature_mapping",
  "message_type": "mapping.map",
  "created_at": "2026-12-05T05:31:02+00:00",
  "schema_version": "1.0",
  "payload": {"extraction": {"symptoms": ["..."]}, "vector": ["517 entries"], "save": true},
  "payload_sha256": "<SHA-256 of the canonical JSON of payload>"
}
```

The receiver checks four things in this order: the envelope, that it is the addressee, the payload hash, and its own input schema.
Any failure becomes `invalid_message` and is reported. The agent's answer is sealed the same way and checked against
its output schema; a failure there becomes `invalid_response`. The test `test_invalid_agent_response_is_reported` shows this.

## 4. Order, dependencies and parallel work

| Task | Agent | Depends on | Runs only when |
|---|---|---|---|
| user | user_interaction | none | always |
| policy | blockchain | none | governance ON |
| nlp_prepare | nlp | none (loads BioBERT; no data) | always |
| governance_pre | governance | user, policy | governance ON and a policy is available |
| nlp | nlp | user, governance_pre, nlp_prepare | the request is allowed |
| mapping | feature_mapping | nlp | the request is allowed |
| ml | ml | mapping | the request is allowed |
| kb | knowledge_base | nlp, governance_pre | the request is allowed |
| governance_release | governance | ml, kb | governance ON and allowed |
| audit | blockchain | governance_pre, governance_release | governance ON and there is a decision |
| report | reporting | everything above | always |
| deliver | user_interaction | report | always |

**The policy is verified before clinical data is processed.** The blockchain agent verifies the policy and the
governance agent decides on consent and minimisation before BioBERT receives the text.

**Parallel work.** Policy verification runs at the same time as BioBERT loading. Mapping and ML run at the same time as the
knowledge-base search.

The real log below (`python main.py collab-log`) shows the parallel work. `kb.search` (row 11) was sent before
`mapping.map` finished (row 13). `nlp.prepare` (row 4) was still running while the policy was verified (row 5) and the
governance decision was taken (row 7).

```text
  #     ms  from             to               message                           status    result
  1      2  USER             user_interaction user.request                      sent
  2      7  governance       blockchain       blockchain.verify_policy          sent
  3      9  user_interaction orchestrator     user.request.result               completed request validated, session PROC-3D7C48B88D89
  4      9  orchestrator     nlp              nlp.prepare                       sent
  5     39  blockchain       orchestrator     blockchain.verify_policy.result   completed policy v3 - VERIFIED ON CHAIN
  6     40  user_interaction governance       governance.pre_check              sent
  7     45  governance       orchestrator     governance.pre_check.result       completed policy v3: allowed; formulary 'pakistan_drap'
  8  20501  nlp              orchestrator     nlp.prepare.result                completed BioBERT v1.1 and NER layer loaded
  9  20502  governance       nlp              nlp.extract                       sent
 10  20791  nlp              orchestrator     nlp.extract.result                completed symptoms: Nausea, Vomiting, Cough, Fever; 517 features, 4 known
 11  20799  governance       knowledge_base   kb.search                         sent
 12  20800  nlp              feature_mapping  mapping.map                       sent
 13  21744  feature_mapping  orchestrator     mapping.map.result                completed 3 of 4 entities in MIMIC-IV demo; 513 features not mentioned; record saved; 1 failure(s) reported
 14  21747  feature_mapping  ml               ml.predict                        sent
 15  21761  knowledge_base   orchestrator     kb.search.result                  completed 5 medicine(s) from 'pakistan_drap', 0 withheld
 16  22552  ml               orchestrator     ml.predict.result                 completed Ensemble (soft voting): Other (52%, uncalibrated; test accuracy 46%)
 17  22553  ml               governance       governance.release_check          sent
 18  22556  governance       orchestrator     governance.release_check.result   completed release approved: 3 of 3 checks passed; audit entry prepared
 19  22557  governance       blockchain       blockchain.record_audit           sent
 20  22620  blockchain       orchestrator     blockchain.record_audit.result    completed audit entry f28e730c10419fc9... read back: True
 21  22633  orchestrator     reporting        report.build                      sent
 22  22779  reporting        orchestrator     report.build.result               completed report prepared (completed)
 23  22780  reporting        user_interaction user.deliver                      sent
 24  22782  user_interaction orchestrator     user.deliver.result               completed result returned to the user
 25  22782  user_interaction USER             final_result                      completed
```

The 20-second gap is BioBERT loading for the first time in a new CMD process. In the web page and the API, BioBERT is
loaded once at start-up.

## 5. What happens when something goes wrong

| Problem | Agent reports | Orchestrator decides | User sees |
|---|---|---|---|
| Text too short, age 300 | `invalid_input` | stop | `ValueError` (CLI and chat message), HTTP 400 |
| Message changed after sealing, wrong receiver, schema broken | `invalid_message` | stop | status `failed` |
| Agent answer breaks its schema | `invalid_response` | stop (nothing is built from it) | status `failed` |
| No trustworthy policy (edited file and node off, empty stream) | `policy_unavailable` | **block** (fail-closed) | status `blocked`, HTTP 503 |
| Node down, last verified copy is valid | none (retried 3 times) | continue with the copy, marked **NOT verified on chain** | status `completed` with that warning |
| Audit entry cannot be written | none | **continue** | "audit NOT recorded" |
| BioBERT cannot load | `biobert_unavailable` | stop | status `failed`, HTTP 503 |
| Mapped MIMIC CSV, schema, model or knowledge-base file changed | `integrity_violation` | stop | status `failed` |
| `diagnoses_icd` lacks a column | `missing_mimic_columns` | stop | status `failed` |
| Feature value impossible (for example 7 for a yes/no feature) | `invalid_features` | stop | status `failed` |
| `user_mapped_records.csv` edited by hand, or locked | none (failure reported) | continue, record not appended | `mapping_failures` lists it |
| Agent too slow | `timeout` | stop | status `failed`, HTTP 504 |

## 6. Python rule execution compared with MultiChain's role

| | Python (`governance.apply_policy`, the governance and blockchain agents) | MultiChain (`medgovchain`) |
|---|---|---|
| Role | **executes** the rules: consent, minimisation, redaction, formulary | **stores and proves**: every policy version, every audit entry, time-stamped, immutable, signed by the publishing address |
| Contract | the JSON rules *plus* the Python code that interprets them | the JSON is stored in stream `governance_rules`, key `MEDGOV-POLICY` |
| Trust | the code checks the policy hash before using it | the chain gives the reference copy to compare against |
| Solidity | not used | MultiChain does not run Solidity contracts; it is a permissioned ledger with streams |
| Health data | processed in memory only | **never**: `cia.on_chain_guard` lets through only ids, hashes, versions and rule results |

The release audit entry contains `collaboration_log_sha256`. If someone later edits the local collaboration log,
`python main.py collab-log --verify` shows `"match": false`. The test `test_collaboration_log_hash_is_sealed_on_chain` checks this.
