# API reference (HTTPS, version 1.0)

The HTTP API is **new** in `Imp_v2` (before, there was only the Python function `pipeline.process` and the CLI).
Code: `medagent/api.py`. All examples below are real calls; the full answers are in `api_examples/`.
API keys are never shown here.

## Start

```bat
python main.py api-cert          :: once: self-signed certificate in certs\
python main.py api-keys          :: once: keys in secrets\api_keys.txt, only their SHA-256 in .env
python main.py api               :: https://127.0.0.1:8443
python main.py api-call GET /api/v1/health/ready --role none
python main.py api-call POST /api/v1/process --role clinician --data "{\"text\": \"I have a fever\", \"consent\": true}"
```

`api-call` reads the key for the role from `secrets/api_keys.txt` and trusts `certs/cert.pem`, so the key never has to be typed.
With another client: header `X-API-Key: <key>`, body `Content-Type: application/json`.

## Security of every call

| Item | Value |
|---|---|
| Transport | HTTPS (TLS) on 127.0.0.1:8443; plain HTTP only with `python main.py api --insecure` |
| Authentication | `X-API-Key`; the server keeps only SHA-256 hashes and compares in constant time |
| Roles | `clinician`, `auditor`, `admin` (table below) |
| Body | JSON, at most 16 000 bytes, validated against a schema; unknown fields are refused |
| Headers | `Cache-Control: no-store`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, HSTS over HTTPS |
| Log | method, path, role, status, time; never the body |

## Endpoints

| Method | Path | Roles | Purpose |
|---|---|---|---|
| GET | `/api/v1/health/live` | none (no key) | the API process is running |
| GET | `/api/v1/health/ready` | none (no key) | node, policy, BioBERT, models, KBs, file integrity; 503 when not ready |
| GET | `/api/v1/agents` | clinician, auditor, admin | the 8 agent contracts |
| POST | `/api/v1/process` | clinician | one request through all agents |
| POST | `/api/v1/compare` | clinician | same request with governance ON and OFF |
| POST | `/api/v1/chat` | clinician | one chat turn (session kept 30 minutes) |
| GET | `/api/v1/policy` | auditor, admin | current verified policy |
| GET | `/api/v1/policy/history` | auditor, admin | all versions with hash, previous hash, txid |
| POST | `/api/v1/policy/verify` | auditor, admin | the 10-step verification (no publication) |
| POST | `/api/v1/policy/publish` | admin | check sources, publish a new version if something changed |
| GET | `/api/v1/audit?last=N` | auditor, admin | last N audit entries from the chain (1–100, default 5) |
| GET | `/api/v1/collaboration/{processing_id}` | auditor, admin | message log of one request + on-chain hash check |
| GET | `/api/v1/cia/check` | auditor, admin | readiness + per-file integrity + whether TLS is used |

## Status codes

| Code | When | Example file |
|---|---|---|
| 200 | success, also for `blocked` by a rule (the answer says why) | `05_process.txt`, `06_process_noconsent.txt` |
| 400 | bad JSON, schema error, invalid input, bad processing id | `07_process_badbody.txt` |
| 401 | no key or unknown key | `03_nokey.txt` |
| 403 | role not allowed | `04_auditor_process.txt`, `09`, `12`, `17` |
| 404 | unknown collaboration log or expired chat session | |
| 409 | policy verification failed | |
| 413 | body larger than 16 000 bytes | |
| 503 | not ready, BioBERT/models unavailable, no trustworthy policy (blocked fail-closed) | |
| 504 | an agent timed out | |
| 500 | an agent failed with another error code (JSON `error`), or an unexpected server error (Starlette's plain "Internal Server Error", no internals shown) | |

Errors always look like:

```json
{"error": {"code": "forbidden", "message": "Role 'auditor' may not use 'process'."}}
```

## POST /api/v1/process

**Request** (only `text` is required):

| Field | Type | Rule |
|---|---|---|
| `text` | string | 3–2000 characters |
| `age` | integer or null | 0–120 |
| `gender` | `"F"`, `"M"` or null | |
| `history` | string or null | up to 1000 characters |
| `consent` | boolean | default false → blocked when governance is ON |
| `governance` | `"on"` / `"off"` | default on |
| `model` | `"rf"`, `"svm"`, `"gb"`, `"all"` | default all (soft-voting ensemble) |
| `session_id` | string or null | up to 64 characters |

Add `?view=full` for the full internal result (517-feature vector, trace, collaboration log).

**Response (summary view)**: `api_version`, `processing_id`, `status` (`completed` / `blocked` / `failed`), `governance_enabled`,
`disclaimer`, `governance` {policy_version, policy_hash, verification, policy_txid, audit_txid, audit_verified_on_chain, rules},
then for completed: `symptoms`, `features` {dimension 517, known, not_mentioned}, `mimic_mapping`, `mapping_failures`,
`prediction` {model, group, confidence_uncalibrated, test_accuracy, baseline_accuracy, reliability}, `per_model`,
`jurisdiction`, `medicines` (with registration number and source URL), `withheld`, `emergency_alerts`, `recommendation`;
for blocked: `block_reason`; for failed: `error`. Always: `agents` (status per agent), `collaboration_log_sha256`, `cia` (event counts).

Real example (`api_examples/05_process.txt`, shortened):

```text
POST https://localhost:8443/api/v1/process   role: clinician
request body: {"text": "I have nausea, vomiting, cough and fever.", "consent": true}
HTTP 200
{
  "api_version": "1.0",
  "processing_id": "PROC-CEF76E24606D",
  "status": "completed",
  "governance_enabled": true,
  "disclaimer": "AI-GENERATED EDUCATIONAL MEDICAL RECOMMENDATION — NOT A VALID CLINICAL PRESCRIPTION.",
  "governance": {
    "policy_version": 3,
    "verification": "VERIFIED ON CHAIN",
    "audit_verified_on_chain": true,
    "rules": {"HIPAA-MIN-NECESSARY": "pass", "GDPR-CONSENT": "pass", ...}
  },
  ...
}
```

Without consent (`06_process_noconsent.txt`): HTTP 200, `"status": "blocked"`,
`"block_reason": "GDPR Article 9(2)(a): explicit consent missing"`. The audit entry is still written to the chain.

Invalid body (`07_process_badbody.txt`):

```text
request body: {"text": "hi", "consent": "yes", "name": "Ali"}
HTTP 400
{"error": {"code": "invalid_request", "message": "(root): Additional properties are not allowed ('name' was unexpected); text: 'hi' is too short; consent: 'yes' is not of type 'boolean'"}}
```

## POST /api/v1/compare

Same body as `/process`. Answer: `on`, `off` (both summary views), `rows` (what differs), `same_clinical_result`, `summary`.

## POST /api/v1/chat

Body: `message` (1–2000 chars, required), `session_id`, `governance` (`on` / `off` / `compare`), `model`.
Answer: `session_id`, `reply`, `mode`, `processing_id`, `status` (`waiting_for_input` until a request was processed).
Real conversation: `14_chat1.txt` (asks for consent), `15_chat2.txt` ("yes" → processed, DRAP medicines).

## Policy, audit, collaboration, CIA

- `/policy/verify` (`11_policy_verify.txt`): `{"ok": true, "steps": [10 steps with name, ok, detail]}`. Steps: read governance JSON, validate structure, calculate SHA-256, publish policy record (only with publish), retrieve latest published record, verify retrieved hash, check policy version, return results to the orchestrator, record transaction id, auditable history.
- `/audit?last=2` (`10_audit.txt`): entries with processing_id, time, policy version and hash, allowed, rules, formulary, stage, agents_completed, collaboration_log_sha256, txid. No health data.
- `/collaboration/{id}` (`16_collab.txt`): the log (seq, t_ms, from, to, message_type, message_id, payload_sha256, status, attempt) plus `onchain_check`.
- `/cia/check` (`13_cia.txt`): readiness checks, `files` (OK / MODIFIED / MISSING / NO BASELINE), `tls`.
