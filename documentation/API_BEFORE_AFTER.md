# API before and after

"Before" = the saved copy `Imp` (audited in `EXISTING_AUDIT.md`). "After" = `Imp_v2`. Only verified changes are listed.
Each change answers the same nine questions:

1. What changed? 2. Why? 3. Where in the code? 4. Before (real)? 5. After (real)? 6. Who is affected?
7. Is it backward compatible? 8. How was it tested? 9. Limitations / what is not done?

---

## Change 1 - new HTTPS API

1. **What:** an HTTP API with 13 endpoints under `/api/v1/`.
2. **Why:** the spec asks that agents can be used by other systems with authentication, access control and health checks.
3. **Where:** `medagent/api.py`; CLI `api`, `api-cert`, `api-keys`, `api-call` in `main.py`.
4. **Before:** no HTTP API. Only Python: `from medagent import pipeline; pipeline.process({"text": ..., "consent": True})`, and the CLI.
5. **After:**
   ```text
   POST https://localhost:8443/api/v1/process   role: clinician
   request body: {"text": "I have nausea, vomiting, cough and fever.", "consent": true}
   HTTP 200  {"api_version": "1.0", "processing_id": "PROC-CEF76E24606D", "status": "completed", ...}
   ```
6. **Affected:** new clients only. CLI and web page keep working unchanged.
7. **Compatible:** yes, purely added.
8. **Tested:** `test_api_health_needs_no_key`, `test_api_role_based_access`, `test_api_process_validates_and_answers`,
   `test_api_policy_verification`, `test_api_uses_tls`; 17 real calls in `api_examples/`.
9. **Limits:** static API keys, self-signed certificate, 127.0.0.1 only, no rate limiting (see the proposed list in `API_CHANGELOG.md`).

## Change 2 - `pipeline.process` runs through the orchestrator

1. **What:** the same function now hands the request to `Orchestrator.run`; agents exchange sealed JSON messages.
2. **Why:** collaborative agents with validation, traceability, parallel work, retries and timeouts.
3. **Where:** `medagent/pipeline.py`, `medagent/orchestrator.py`, `medagent/agents.py`, `medagent/messages.py`.
4. **Before:** `process(request, governance_on=True, model="all", chain=None, save=True)`; the steps ran one after another in one function;
   status `completed` or `blocked`; an unexpected error raised an exception.
5. **After:** `process(request, governance_on=True, model="all", chain=None, save=True, session_id=None)`; new result fields
   `session_id`, `collaboration` {log, log_sha256, tasks, audit_log_entries}, `cia` {confidentiality, integrity, availability},
   `mapping_failures`, `release_checks`, `governance.audit_verified_on_chain`; new status `failed` with `error` {agent, code, message}.
6. **Affected:** CLI, web chat, web page, tests (all updated and passing).
7. **Compatible:** yes for callers: same arguments (one optional added), all old fields kept. Changed: trace labels
   (e.g. "3. BioBERT NLP Agent" → "2. Biomedical NLP Agent") and skipped agents now appear in the trace.
8. **Tested:** `test_complete_collaborative_execution`, `test_orchestrator_respects_dependencies_and_runs_in_parallel` and all 52 earlier tests.
9. **Limits:** threads in one process, not separate services; the first CLI run loads BioBERT (about 20 s).

## Change 3 - audit entry on chain

1. **What:** optional fields `stage`, `agents_completed`, `collaboration_log_sha256`; a second entry at release.
2. **Why:** prove afterwards which agents ran and that the local log was not edited.
3. **Where:** `GovernanceAgent.on_release_check`, `BlockchainAgent.on_record_audit`, `cia.AUDIT_ENTRY_SCHEMA`.
4. **Before:** one entry: processing_id, time, policy_version, policy_hash, allowed, rules, formulary.
5. **After** (`api_examples/10_audit.txt`): the same fields plus `"stage": "release"`, `"agents_completed": [...]`,
   `"collaboration_log_sha256": "..."`; every entry is read back with `getstreamitem`.
6. **Affected:** `python main.py audit`, `json audit`, `/api/v1/audit`.
7. **Compatible:** yes, old entries remain readable; new fields are optional.
8. **Tested:** `test_blockchain_agent_verifies_and_reads_back`, `test_collaboration_log_hash_is_sealed_on_chain`.
9. **Limits:** blocked requests have no release entry (only the pre-processing entry).

## Change 4 - on-chain guard

1. **What:** every audit entry is checked against an allow-list schema before publishing.
2. **Why:** a blockchain entry cannot be deleted, so health data must never reach it.
3. **Where:** `cia.on_chain_guard`, called by `BlockchainAgent`.
4. **Before:** the entry was built without health data, but nothing checked it.
5. **After:** an entry with e.g. `"symptoms"` raises "Refused to publish on the blockchain (possible health data)".
6. **Affected:** only code that tries to publish extra fields.
7. **Compatible:** yes, existing entries pass.
8. **Tested:** `test_guard_refuses_health_data_on_chain`.
9. **Limits:** the guard checks structure; a free-text value in an allowed field is limited by type and pattern, not by meaning.

## Change 5 - MIMIC mapping split

1. **What:** `entity_matches(extraction)` and `append_user_record(processing_id, vector)` separated.
2. **Why:** the lookup now always runs (also with `save=False`), and the append is checked and sealed.
3. **Where:** `medagent/mimic_mapping.py`, `FeatureMappingAgent`.
4. **Before:** `map_user_record(pid, vec, ex)` did both; with `save=False` the mapping was empty.
5. **After:** `map_user_record` still exists and calls both; mapping is filled with `save=False` too.
6. **Affected:** `pipeline.process` with `save=False`.
7. **Compatible:** yes.
8. **Tested:** `test_mapping_agent_maps_to_mimic_and_reports_failures`, `test_edited_user_csv_is_not_appended`.
9. **Limits:** one MIMIC table (`diagnoses_icd`) is used for lookup, as before.

## Change 6 - new CLI commands

1. **What:** 14 new commands (`run`, `agents`, `collab-log`, `chain-info`, `streams`, `policy-verify`, `cia-check`, `cia-matrix`,
   `integrity-baseline`, `demo-tamper`, `api`, `api-cert`, `api-keys`, `api-call`).
2. **Why:** show every new feature from Windows CMD.
3. **Where:** `main.py`.
4. **Before:** 21 commands (listed in `EXISTING_AUDIT.md`).
5. **After:** the same 21 plus the 14 above. Real outputs in `docs/CMD_DEMO_GUIDE.md`.
6. **Affected:** CLI users.
7. **Compatible:** yes, nothing renamed or removed.
8. **Tested:** run by hand with the outputs captured; the functions behind them are covered by tests.
9. **Limits:** `api-call` is a demo client, not a full HTTP tool.
