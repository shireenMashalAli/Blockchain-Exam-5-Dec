# CIA mapping: Confidentiality, Integrity, Availability

The full matrix per agent is in **`CIA_mapping_matrix.csv`**. It is generated from the code: each agent class declares a
`CIA` dictionary, and `python main.py cia-matrix` exports it. The CSV therefore always matches the running system.

Only implemented controls are listed below. Each one names its code and the test or command that shows it working.
Ideas that are **not implemented** are listed separately in section 5.

## 1. Matrix per agent (summary of the CSV)

| Agent | Confidentiality | Integrity | Availability | MultiChain |
|---|---|---|---|---|
| 1 User Interaction | redacted copy for storage, random ids | input validation (3–2000 chars, age 0–120, gender) | rejects bad input early | none |
| 2 Biomedical NLP | gets text only after consent and redaction | exactly 517 features in schema order | BioBERT loads in parallel; `biobert_unavailable` | none |
| 3 Feature Mapping | writes only the id and 517 numbers | validates 517 features; SHA-256 of MIMIC files; append-only seal | locked or edited CSV degrades, does not stop | log hash on chain |
| 4 Machine Learning | receives 517 numbers only | feature-name check; model file hashes; real accuracy | models cached; `models_unavailable` | none |
| 5 Governance | consent, purpose, minimisation, redaction | recomputes the policy hash; release checks | last verified copy (marked), else block | uses the verified policy |
| 6 Blockchain | `on_chain_guard`: ids, hashes, versions, rule results only | hash = ledger = chain; audit read-back | 3 attempts with back-off; fallback copy | reads `governance_rules`, writes `governance_audit` |
| 7 Knowledge Base | no text, no prediction | formulary from policy; KB file hashes; source URLs | runs in parallel; missing KB is reported, never invented | formulary from verified policy |
| 8 Final Reporting | redacted text only; disclaimer | honest status (never "verified" when not) | report even when audit failed | policy and audit txids |

## 2. Confidentiality controls

| Control | Implementation | Shown by |
|---|---|---|
| Authentication | API key in header `X-API-Key`; only the SHA-256 of each key is stored (`.env`, `API_KEY_SHA256_<ROLE>`); compared with `hmac.compare_digest` | `test_api_role_based_access`; `api_examples/03_nokey.txt` (401) |
| Role-based access (RBAC) | `api.PERMISSIONS`: clinician processes; auditor reads policy, audit, collaboration log, CIA; admin also publishes the policy | `api_examples/04`, `09`, `12`, `17` (403) |
| Secret handling | keys created by `python main.py api-keys`, written only to `secrets/api_keys.txt`; `secrets/`, `certs/`, `.env` are in `.gitignore`; keys never logged | file permissions are Windows defaults (see section 5) |
| Encryption in transit | HTTPS (TLS) with `certs/cert.pem` and `certs/key.pem` (`python main.py api-cert`); HSTS header; plain HTTP only with `--insecure` for local tests | `test_api_uses_tls` |
| Data minimisation | governance drops fields not allowed by the policy; NLP returns concepts, not text; ML gets 517 numbers; KB gets no text and no prediction; chat sessions expire after 30 minutes | `test_kb_agent_never_receives_text_or_prediction` |
| Identifier redaction | `utils.redact` (called by the user and governance agents) before storage and before NLP when governance is ON | collaboration log `governance.pre_check` |
| Consent gate | `GDPR-CONSENT` blocks before any clinical agent runs | `test_consent_missing_blocks_before_clinical_agents`; `api_examples/06` |
| No health data on chain | `cia.on_chain_guard` with an allow-list schema (`AUDIT_ENTRY_SCHEMA`, no extra fields) | `test_guard_refuses_health_data_on_chain` |
| Safe logging | the API log line holds method, path, role, status and time, never the body | `medagent/api.py` middleware `Security` |
| Security headers | `Cache-Control: no-store`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY` | every API response |

## 3. Integrity controls

| Control | Implementation | Shown by |
|---|---|---|
| Policy hash | SHA-256 of the canonical policy JSON; compared with the stored hash, the ledger and the chain | `python main.py policy-verify` (10 steps); `test_governance_policy_retrieved_and_verified_on_chain` |
| Tamper detection | an edited `governance_rules.json` is detected; with the node online the chain copy is used, offline processing stops | `python main.py demo-tamper`; `test_modified_governance_json_is_detected` |
| Invalid policy | a broken structure fails step 2 of the verification | `test_invalid_governance_json_fails_verification` |
| Message validation | envelope schema, receiver check, payload SHA-256, input schema; answer checked against output schema | `test_altered_message_is_rejected`, `test_invalid_agent_response_is_reported` |
| Feature validation | 517 names in order, allowed statuses, 0/1 values, age 0–120 | `test_mapping_rejects_bad_features`, `test_invalid_feature_values_stop_the_request` |
| CSV / model / KB file integrity | SHA-256 manifest `data/integrity/manifest.json` (10 files) | `test_modified_mapped_csv_is_detected`; `python main.py cia-check` |
| Append-only user CSV | checked before each append, re-sealed after | `test_edited_user_csv_is_not_appended` |
| Transaction verification | every audit entry is read back with `getstreamitem` and its hash compared | `test_blockchain_agent_verifies_and_reads_back` |
| Collaboration log seal | SHA-256 of the log goes into the release audit entry on chain | `python main.py collab-log --verify`; `test_collaboration_log_hash_is_sealed_on_chain` |
| Policy history | each version links to the hash of the previous one (step 10 of `policy-verify`) | `python main.py policy-verify` |

## 4. Availability controls

| Control | Implementation | Shown by |
|---|---|---|
| Health endpoints | `/api/v1/health/live` (no key), `/api/v1/health/ready` (503 when not ready) | `api_examples/01`, `02`; `test_api_health_needs_no_key` |
| Readiness report | `cia.readiness`: node, policy, BioBERT, models, KBs, file integrity → ready / degraded / not_ready | `python main.py cia-check`; `test_readiness_report` |
| Retries | `cia.with_retry`: 3 attempts, waits 0.5 s and 1 s | `test_temporary_node_failure_is_retried` |
| Timeouts | `Agent.TIMEOUT` per agent (NLP 180 s); a slow agent becomes `timeout` (HTTP 504) | `test_slow_agent_times_out` |
| Fallback | last verified local policy when the node is down, clearly marked NOT verified on chain; block when fallback is off (`ALLOW_POLICY_FALLBACK=false`) | `test_node_unavailable_uses_marked_fallback` |
| Graceful degradation | audit failure → continue and say so; user CSV problem → continue, record not saved | collaboration log, `mapping_failures` |
| Error reporting | `AgentError` codes mapped to HTTP 400 / 503 / 504 / 500 | `test_biobert_failure_is_reported`, `test_missing_mimic_columns_are_reported` |
| Status reporting | task states per agent in `result["collaboration"]["tasks"]` | `python main.py collab-log` |
| Background node | the MultiChain node is started detached so it keeps running | `python main.py chain-status` |

## 5. Proposed, NOT implemented

These would strengthen the system but are **not** in the code and were **not** tested:

- OAuth 2.0 / OpenID Connect instead of static API keys
- key rotation and expiry
- mutual TLS (client certificates) and a certificate from a real CA instead of the self-signed one
- rate limiting and lock-out after repeated failed keys
- encryption at rest for `data/` and Windows ACLs restricting `secrets/`
- several MultiChain nodes (the demo uses one node, so there is no fault tolerance at chain level)
- a separate signing address per role on the chain
