"""
api.py - HTTP API of the collaborative agents (NEW: the project had no HTTP API before this change).

Start:  python main.py api          (HTTPS on https://127.0.0.1:8443, see documentation/API_REFERENCE.md)

CONFIDENTIALITY
  * Role-based access control. Every request needs the header  X-API-Key: <key>.  A key belongs to one role:
        clinician  may send health data (process, compare, chat) - nothing else
        auditor    may read policy, audit trail, collaboration logs, CIA checks - never sends or reads health data
        admin      everything an auditor may do, plus publishing a new policy version
  * Only the SHA-256 hashes of the keys are stored (in .env); the keys themselves are shown once by
    `python main.py api-keys` and kept in secrets/api_keys.txt on this computer.
  * Encryption in transit: TLS with a local self-signed certificate (`python main.py api-cert`).
  * The server listens on 127.0.0.1 only. Responses carry Cache-Control: no-store.
  * Request bodies are never written to the log; the log line holds method, path, role, status and processing id.
INTEGRITY
  * Request bodies are validated (size, JSON, schema) before any agent sees them; every agent message is sealed.
AVAILABILITY
  * /api/v1/health/live and /api/v1/health/ready (no key needed, no data returned).
  * Agent errors are mapped to clear status codes: 503 service unavailable, 504 timeout, 500 integrity/other.
"""
import hmac
import json
import os
import secrets
import time
from functools import partial

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

import config
from medagent.messages import errors, json_safe
from medagent.utils import get_logger, read_json, sha256

log = get_logger("api")
API_VERSION = "1.0"
MAX_BODY = 16_000                          # bytes; a symptom description needs far less
ROLES = ("clinician", "auditor", "admin")
PERMISSIONS = {
    "process": {"clinician"}, "compare": {"clinician"}, "chat": {"clinician"},
    "agents": {"clinician", "auditor", "admin"},
    "read_policy": {"auditor", "admin"}, "verify_policy": {"auditor", "admin"}, "publish_policy": {"admin"},
    "read_audit": {"auditor", "admin"}, "read_collaboration": {"auditor", "admin"}, "cia_check": {"auditor", "admin"},
}
SECRETS_DIR = config.ROOT / "secrets"
KEY_FILE = SECRETS_DIR / "api_keys.txt"
PROCESS_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["text"], "properties": {
    "text": {"type": "string", "minLength": 3, "maxLength": 2000}, "age": {"type": ["integer", "null"], "minimum": 0, "maximum": 120},
    "gender": {"enum": ["F", "M", None]}, "history": {"type": ["string", "null"], "maxLength": 1000}, "consent": {"type": "boolean"},
    "governance": {"enum": ["on", "off"]}, "model": {"enum": ["rf", "svm", "gb", "all"]}, "session_id": {"type": ["string", "null"], "maxLength": 64}}}
CHAT_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["message"], "properties": {
    "message": {"type": "string", "minLength": 1, "maxLength": 2000}, "session_id": {"type": ["string", "null"], "maxLength": 64},
    "governance": {"enum": ["on", "off", "compare"]}, "model": {"enum": ["rf", "svm", "gb", "all"]}}}
PUBLISH_SCHEMA = {"type": "object", "additionalProperties": False, "properties": {"jurisdiction": {"enum": ["PK", "US", None]}}}
STATUS_OF = {"invalid_input": 400, "invalid_message": 400, "biobert_unavailable": 503, "models_unavailable": 503, "policy_unavailable": 503,
             "timeout": 504}
SESSIONS, SESSION_TTL = {}, 1800


class ApiError(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status, self.code = status, code


# ------------------------------------------------------------------ keys and roles
def key_hashes():
    """Role -> SHA-256 of its key, read from the environment / .env (never the key itself)."""
    from dotenv import dotenv_values
    values = dotenv_values(config.ROOT / ".env") | dict(os.environ)
    return {r: values.get(f"API_KEY_SHA256_{r.upper()}") for r in ROLES if values.get(f"API_KEY_SHA256_{r.upper()}")}


def create_keys():
    """Generate one random key per role. The hashes go to .env, the keys to secrets/api_keys.txt (local only).

    Output: path of the key file. Running it again replaces all keys (old keys stop working).
    """
    keys = {r: secrets.token_urlsafe(32) for r in ROLES}
    env = config.ROOT / ".env"
    lines = [x for x in (env.read_text(encoding="utf-8").splitlines() if env.exists() else []) if not x.startswith("API_KEY_SHA256_")]
    lines += [f"API_KEY_SHA256_{r.upper()}={sha256(k)}" for r, k in keys.items()]
    env.write_text("\n".join(lines) + "\n", encoding="utf-8")
    SECRETS_DIR.mkdir(exist_ok=True)
    KEY_FILE.write_text("# API keys of this computer. Do not share, do not commit. Regenerate: python main.py api-keys\n"
                        + "".join(f"{r}={k}\n" for r, k in keys.items()), encoding="utf-8")
    return KEY_FILE


def read_key(role):
    """The local key of a role (used by `python main.py api-call` and the tests)."""
    for line in KEY_FILE.read_text(encoding="utf-8").splitlines() if KEY_FILE.exists() else []:
        if line.startswith(role + "="):
            return line.split("=", 1)[1]
    raise FileNotFoundError("No API keys yet. Run: python main.py api-keys")


def authorise(request, permission):
    """Return the caller's role if the key is valid and the role holds the permission.

    401: no key or unknown key.  403: valid key, but the role may not do this.
    The key is compared as a hash with a constant-time comparison.
    """
    key = request.headers.get("x-api-key", "")
    if not key:
        raise ApiError(401, "authentication_required", "Send your API key in the X-API-Key header.")
    digest = sha256(key)
    role = next((r for r, h in key_hashes().items() if hmac.compare_digest(h, digest)), None)
    if not role:
        raise ApiError(401, "invalid_api_key", "The API key is not valid.")
    if role not in PERMISSIONS[permission]:
        raise ApiError(403, "forbidden", f"Role '{role}' may not use '{permission}'.")
    request.state.role = role
    return role


async def body(request, schema):
    """Read and validate a JSON body: size limit, valid JSON, schema. 413/400 on failure."""
    raw = await request.body()
    if len(raw) > MAX_BODY:
        raise ApiError(413, "body_too_large", f"Request body larger than {MAX_BODY} bytes.")
    try:
        data = json.loads(raw or b"{}")
    except ValueError as e:
        raise ApiError(400, "invalid_json", f"Body is not valid JSON: {e}") from e
    found = errors(schema, data)
    if found:
        raise ApiError(400, "invalid_request", "; ".join(found[:5]))
    return data


def reply(data, status=200):
    return JSONResponse(json_safe(data), status_code=status)


# ------------------------------------------------------------------ result views
def summary(r):
    """Short view of a result for API clients (the full result is available with ?view=full)."""
    out = {"api_version": API_VERSION, "processing_id": r["processing_id"], "status": r["status"], "governance_enabled": r["governance_enabled"],
           "disclaimer": r["disclaimer"]}
    g = r.get("governance")
    if g:
        out["governance"] = {"policy_version": g["policy_version"], "policy_hash": g["policy_hash"], "verification": g["check"]["status"],
                             "policy_txid": g["check"].get("txid"), "audit_txid": g.get("audit_txid"),
                             "audit_verified_on_chain": g.get("audit_verified_on_chain", False),
                             "rules": {s["rule_id"]: s["result"] for s in g["rules"]}}
    if r["status"] == "blocked":
        out["block_reason"] = r["block_reason"]
    elif r["status"] == "failed":
        out["error"] = r["error"]
    else:
        f = r["final_prediction"]
        out |= {"symptoms": [s["name"] for s in r["extraction"]["symptoms"] if not s["negated"]],
                "features": {k: r["features"][k] for k in ("dimension", "known", "not_mentioned")},
                "mimic_mapping": r["mimic_mapping"], "mapping_failures": r.get("mapping_failures", []),
                "prediction": {"model": f["model"], "group": f["prediction"], "confidence_uncalibrated": f["confidence_uncalibrated"],
                               "test_accuracy": f["test_accuracy"], "baseline_accuracy": f["baseline_accuracy"], "reliability": f["reliability"]},
                "per_model": {k: {"group": p["prediction"], "confidence_uncalibrated": p["confidence_uncalibrated"]} for k, p in r["predictions"].items()},
                "jurisdiction": r["jurisdiction"], "medicines": [{"generic_name": o["generic_name"], "for_symptoms": o["for_symptoms"],
                                                                  "products": [{k: p[k] for k in ("brand", "registration_no", "registration_status", "source_url")}
                                                                               for p in o["products"]]} for o in r["medicines"]["options"]],
                "withheld": r["medicines"]["withheld"], "emergency_alerts": r["emergency_alerts"], "recommendation": r["recommendation"]}
    out["agents"] = [{"agent": t["agent"], "status": t["status"], "detail": t["detail"], "ms": t["milliseconds"]} for t in r["trace"]]
    out["collaboration_log_sha256"] = r["collaboration"]["log_sha256"]
    out["cia"] = {k: len(v) for k, v in r["cia"].items()}
    return out


def http_status(r):
    if r["status"] == "failed":
        return STATUS_OF.get(r["error"]["code"], 500)
    if r["status"] == "blocked" and not r.get("governance"):
        return 503                                      # no trustworthy policy: governance unavailable (fail-closed)
    return 200


# ------------------------------------------------------------------ endpoints
async def health_live(request):
    """Is the API process running? No key needed, no data returned."""
    return reply({"status": "alive", "api_version": API_VERSION})


async def health_ready(request):
    """Can the agents work? Node, policy, BioBERT, models, knowledge bases, file integrity. 503 when not ready."""
    from medagent import cia
    r = await run_in_threadpool(cia.readiness)
    return reply(r, 503 if r["status"] == "not_ready" else 200)


async def agents(request):
    authorise(request, "agents")
    from medagent.orchestrator import contracts
    return reply({"agents": contracts()})


async def process(request):
    """POST /api/v1/process - one request through the collaborating agents."""
    authorise(request, "process")
    d = await body(request, PROCESS_SCHEMA)
    from medagent import pipeline
    req = {k: d.get(k) for k in ("text", "age", "gender", "history")} | {"consent": d.get("consent", False)}
    try:
        r = await run_in_threadpool(partial(pipeline.process, req, d.get("governance", "on") == "on", d.get("model", "all"),
                                            session_id=d.get("session_id")))
    except ValueError as e:
        raise ApiError(400, "invalid_input", str(e)) from e
    request.state.pid = r["processing_id"]
    return reply(r if request.query_params.get("view") == "full" else summary(r), http_status(r))


async def compare(request):
    """POST /api/v1/compare - the same request with governance ON and OFF."""
    authorise(request, "compare")
    d = await body(request, PROCESS_SCHEMA)
    from medagent import pipeline
    req = {k: d.get(k) for k in ("text", "age", "gender", "history")} | {"consent": d.get("consent", False)}
    try:
        c = await run_in_threadpool(partial(pipeline.compare, req, d.get("model", "all")))
    except ValueError as e:
        raise ApiError(400, "invalid_input", str(e)) from e
    return reply({"api_version": API_VERSION, "on": summary(c["on"]), "off": summary(c["off"]), "rows": c["rows"],
                  "same_clinical_result": c["same_clinical_result"], "summary": c["summary"]})


async def chat(request):
    """POST /api/v1/chat - one chat turn; send the returned session_id with the next message."""
    authorise(request, "chat")
    d = await body(request, CHAT_SCHEMA)
    from medagent.chat import ChatSession
    now_t = time.time()
    for sid in [s for s, (_, t) in SESSIONS.items() if now_t - t > SESSION_TTL]:   # forget idle sessions (data minimisation)
        SESSIONS.pop(sid, None)
    sid = d.get("session_id")
    if sid and sid not in SESSIONS:
        raise ApiError(404, "unknown_session", "Session expired or unknown; send the message without session_id.")
    if not sid:
        sid = "SES-" + secrets.token_hex(8).upper()
        SESSIONS[sid] = (ChatSession(d.get("governance", "on"), d.get("model", "all")), now_t)
    session = SESSIONS[sid][0]
    text = await run_in_threadpool(session.reply, d["message"])
    SESSIONS[sid] = (session, now_t)
    last = session.results[0] if session.results else None
    return reply({"api_version": API_VERSION, "session_id": sid, "reply": text, "mode": session.mode,
                  "processing_id": last["processing_id"] if last else None, "status": last["status"] if last else "waiting_for_input"})


async def policy(request):
    authorise(request, "read_policy")
    from medagent import governance
    try:
        p, check = await run_in_threadpool(governance.load_policy)
    except governance.PolicyError as e:
        raise ApiError(503, "policy_unavailable", str(e)) from e
    return reply({"policy": p, "verification": check})


async def policy_history(request):
    authorise(request, "read_policy")
    from medagent import json_view
    items = await run_in_threadpool(json_view.policies)
    return reply({"versions": [{"version": p["policy_version"], "effective_date": p["effective_date"], "policy_hash": p["policy_hash"],
                                "previous_policy_hash": p["previous_policy_hash"], "txid": t} for p, t in items]})


async def policy_verify(request):
    """POST /api/v1/policy/verify - the 10-step governance/blockchain verification (no publication)."""
    authorise(request, "verify_policy")
    from medagent.agents import policy_lifecycle
    r = await run_in_threadpool(policy_lifecycle)
    return reply(r, 200 if r["ok"] else 409)


async def policy_publish(request):
    """POST /api/v1/policy/publish - check the official sources and publish a new version when something changed (admin)."""
    authorise(request, "publish_policy")
    d = await body(request, PUBLISH_SCHEMA)
    from medagent.agents import policy_lifecycle
    r = await run_in_threadpool(partial(policy_lifecycle, publish=True, jurisdiction=d.get("jurisdiction")))
    return reply(r, 200 if r["ok"] else 409)


async def audit(request):
    authorise(request, "read_audit")
    from medagent import json_view
    try:
        n = min(max(int(request.query_params.get("last", "5")), 1), 100)
    except ValueError as e:
        raise ApiError(400, "invalid_request", "last must be a number") from e
    rows = await run_in_threadpool(partial(json_view.audits, count=n))
    return reply({"entries": [e | {"txid": t} for e, t in rows]})


async def collaboration(request):
    """GET /api/v1/collaboration/{processing_id} - the message log of one request and its on-chain hash check."""
    authorise(request, "read_collaboration")
    from medagent import orchestrator
    pid = request.path_params["processing_id"]
    if not pid.startswith("PROC-") or len(pid) != 17:
        raise ApiError(400, "invalid_request", "processing_id looks like PROC-XXXXXXXXXXXX")
    data = read_json(orchestrator.COLLAB_DIR / f"{pid}.json")
    if not data:
        raise ApiError(404, "not_found", f"No collaboration log for {pid}")
    data["onchain_check"] = await run_in_threadpool(orchestrator.verify_collaboration, pid)
    return reply(data)


async def cia_check(request):
    authorise(request, "cia_check")
    from medagent import cia
    r = await run_in_threadpool(cia.readiness)
    return reply(r | {"files": cia.verify_files(), "tls": request.url.scheme == "https"})


# ------------------------------------------------------------------ middleware and app
class Security(BaseHTTPMiddleware):
    """Error mapping, security headers and a log line without any request body."""

    async def dispatch(self, request, call_next):
        t = time.perf_counter()
        try:
            response = await call_next(request)
        except ApiError as e:
            response = reply({"error": {"code": e.code, "message": str(e)}}, e.status)
        except Exception as e:                           # never leak a stack trace to the client
            log.exception("API error")
            response = reply({"error": {"code": "internal_error", "message": f"{type(e).__name__}"}}, 500)
        response.headers.update({"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY"})
        if request.url.scheme == "https":
            response.headers["Strict-Transport-Security"] = "max-age=31536000"
        log.info("API %s %s role=%s status=%s pid=%s %d ms", request.method, request.url.path, getattr(request.state, "role", "-"),
                 response.status_code, getattr(request.state, "pid", "-"), (time.perf_counter() - t) * 1000)
        return response


def _wrap(fn):
    async def endpoint(request):
        try:
            return await fn(request)
        except ApiError as e:
            return reply({"error": {"code": e.code, "message": str(e)}}, e.status)
    return endpoint


ROUTES = [Route("/api/v1/health/live", _wrap(health_live)), Route("/api/v1/health/ready", _wrap(health_ready)),
          Route("/api/v1/agents", _wrap(agents)),
          Route("/api/v1/process", _wrap(process), methods=["POST"]), Route("/api/v1/compare", _wrap(compare), methods=["POST"]),
          Route("/api/v1/chat", _wrap(chat), methods=["POST"]),
          Route("/api/v1/policy", _wrap(policy)), Route("/api/v1/policy/history", _wrap(policy_history)),
          Route("/api/v1/policy/verify", _wrap(policy_verify), methods=["POST"]),
          Route("/api/v1/policy/publish", _wrap(policy_publish), methods=["POST"]),
          Route("/api/v1/audit", _wrap(audit)), Route("/api/v1/collaboration/{processing_id}", _wrap(collaboration)),
          Route("/api/v1/cia/check", _wrap(cia_check))]
def _build_app():
    """One FastAPI server: the unchanged v1 routes plus the v2 agent router; Swagger UI at /docs."""
    from fastapi import FastAPI
    from fastapi.openapi.utils import get_openapi
    from medagent.api_v2 import router
    fa = FastAPI(title="AI Medical Agent API", version="2.0", routes=list(ROUTES), middleware=[Middleware(Security)],
                 description="v1: collaborative agents (unchanged). v2: disease-prediction workflow - 10 agents that call each "
                             "other's endpoints. Click Authorize and paste a key from secrets/api_keys.txt.")
    fa.include_router(router)

    def openapi():
        if not fa.openapi_schema:
            sch = get_openapi(title=fa.title, version=fa.version, description=fa.description, routes=fa.routes)
            sch.setdefault("components", {})["securitySchemes"] = {"ApiKey": {"type": "apiKey", "in": "header", "name": "X-API-Key"}}
            sch["security"] = [{"ApiKey": []}]
            fa.openapi_schema = sch
        return fa.openapi_schema
    fa.openapi = openapi
    return fa


app = _build_app()


def tls_files():
    return config.CERT_DIR / "cert.pem", config.CERT_DIR / "key.pem"


def create_certificate():
    """Create a self-signed certificate for localhost with OpenSSL (from Git for Windows). Valid 365 days."""
    import subprocess
    cert, key = tls_files()
    config.CERT_DIR.mkdir(exist_ok=True)
    if not os.path.exists(config.OPENSSL):
        raise FileNotFoundError(f"OpenSSL not found at {config.OPENSSL}. Set OPENSSL in .env")
    r = subprocess.run([config.OPENSSL, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-sha256", "-days", "365",
                        "-keyout", str(key), "-out", str(cert), "-subj", "/CN=localhost",
                        "-addext", "subjectAltName=DNS:localhost,IP:127.0.0.1"], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"OpenSSL failed: {r.stderr[-400:]}")
    return cert


def serve(insecure=False):
    """Start the API (HTTPS unless insecure=True). Loads BioBERT and the models first, so the first request is fast."""
    import uvicorn
    from medagent import ml_models, nlp_biobert
    cert, key = tls_files()
    if not insecure and not cert.exists():
        raise FileNotFoundError("No TLS certificate. Run: python main.py api-cert  (or start with --insecure for plain HTTP on 127.0.0.1)")
    if not key_hashes():
        raise FileNotFoundError("No API keys. Run: python main.py api-keys")
    from medagent import disease_models
    from medagent.api_v2 import shared_secret
    shared_secret()                                          # agent signing secret in .env (created once)
    print("Loading BioBERT and the models ...", flush=True)
    nlp_biobert.load_biobert(), nlp_biobert.load_head(), ml_models.load_models()
    try:
        disease_models.load()
    except FileNotFoundError as e:
        print(f"WARNING: {e} (api/v2 disease prediction unavailable)", flush=True)
    scheme = "http" if insecure else "https"
    print(f"API ready on {scheme}://{config.API_HOST}:{config.API_PORT}/api/v1/health/ready  (stop with Ctrl+C)", flush=True)
    print(f"Swagger UI:  {scheme}://localhost:{config.API_PORT}/docs", flush=True)
    uvicorn.run(app, host=config.API_HOST, port=config.API_PORT, log_level="warning",
                ssl_certfile=None if insecure else str(cert), ssl_keyfile=None if insecure else str(key))
