# API changelog

**Source of truth:** the saved copy `Imp` (before) compared with `Imp_v2` (after). There is no Git history, so
**no earlier history is claimed**: the only "before" is the state recorded in `EXISTING_AUDIT.md`.
Everything under "Verified changes" was compared file by file and tested (`TEST_RESULTS.md`: 89 passed).
Everything under "Proposed" is **not implemented**.

## [1.0] - 2026-12-05 - collaborative agents (Imp_v2)

### Added (verified)

- **HTTP API** `medagent/api.py`: 13 endpoints under `/api/v1/`, HTTPS, API keys with roles, schema validation, 16 KB body limit,
  security headers, health endpoints. See `API_REFERENCE.md`. *Before: no HTTP API at all.*
- **Agent message protocol** `medagent/messages.py`: JSON envelope with `message_id`, `processing_id`, `sender`, `receiver`,
  `message_type`, `created_at`, `schema_version` "1.0", `payload`, `payload_sha256`.
- **Agent contracts** `medagent/agents.py`: 8 agent classes, each with input/output schemas, timeout, retries, CIA description.
- **Orchestrator** `medagent/orchestrator.py`: dependency graph, parallel tasks, collaboration log, `data/collaboration/<id>.json`.
- **CIA module** `medagent/cia.py`: integrity manifest, append-only seal, on-chain guard, retry, readiness, CIA matrix, tamper demo.
- **CLI commands (14 new)**: `run`, `agents`, `collab-log`, `chain-info`, `streams`, `policy-verify`, `cia-check`, `cia-matrix`,
  `integrity-baseline`, `demo-tamper`, `api`, `api-cert`, `api-keys`, `api-call` (plus options `--verify`, `--json`, `--publish`,
  `--jurisdiction`, `--role`, `--data`, `--insecure`, `--max-chars`).
- **MultiChain RPC calls used**: `getstreamitem` (audit read-back), `getblockchaininfo` (`chain-info`).
- **Config** `config.py`: `ALLOW_POLICY_FALLBACK`, `RETRY_WAIT`, `API_HOST`, `API_PORT`, `CERT_DIR`, `OPENSSL`.

### Changed (verified)

- `pipeline.process(request, governance_on=True, model="all", chain=None, save=True, session_id=None)`:
  new optional `session_id`; now runs through the orchestrator. Result gains `session_id`, `collaboration`, `cia`,
  `mapping_failures`, `release_checks`; `governance` gains `audit_verified_on_chain`; new status `failed` with `error`;
  trace labels renamed (e.g. "2. Biomedical NLP Agent") and skipped agents listed.
- Audit entry on chain gains optional `stage`, `agents_completed`, `collaboration_log_sha256`.
- `mimic_mapping`: lookup split into `entity_matches()` and `append_user_record()`; `map_user_record()` kept and calls both.
- `chat.py`: handles the `failed` status. `app.py`: shows the collaboration log and CIA controls.
- `main.py`: `_print_result` shows failed results.

### Removed

- Nothing. All earlier CLI commands, functions and result fields still exist.

### Security

- No patient data on chain is now **enforced** by `cia.on_chain_guard` (before: by convention only).
- Policy verification now always runs before clinical processing, also when called from the API.

## Proposed, NOT implemented

| Idea | Why it is not done |
|---|---|
| OAuth 2.0 / OpenID Connect | needs an identity provider; static keys are enough for a local demo |
| API key rotation and expiry | not needed for the exam demo |
| mutual TLS, CA-signed certificate | self-signed is used on 127.0.0.1 |
| rate limiting | single local user |
| encryption at rest | Windows disk encryption is outside the project |
| several MultiChain nodes | one node; no chain-level fault tolerance |
| API version 2 / pagination of `/audit` beyond 100 | not needed yet |
