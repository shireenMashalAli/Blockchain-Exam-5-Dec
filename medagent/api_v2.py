"""
api_v2.py - collaborative disease-prediction agents over HTTP (FastAPI router, NEW in Imp_v2). Swagger: /docs

Flow (every arrow is a real HTTPS call to another endpoint of this server):
  client --X-API-Key--> /patient/submit  (User Interaction Agent = orchestrator)
     -> /nlp/extract -> /governance/verify [-> /blockchain/verify-policy, /blockchain/record-audit]
     -> /features/map -> /disease/predict -> /models/select -> /medical/map [-> /drap/search] -> /report/generate

Agent-to-agent security: every call carries X-Agent-Id, X-Agent-Timestamp and X-Agent-Signature
= HMAC-SHA256(per-agent key, agent|timestamp|SHA-256(body)); per-agent keys are derived from AGENT_SHARED_SECRET in .env.
The receiving endpoint checks the signature, the age of the timestamp (60 s), the caller allow-list, the envelope,
the payload SHA-256 and the payload schema, then runs the agent with a timeout. An admin API key may call agent
endpoints directly (for testing in Swagger).
"""
import asyncio
import hashlib
import hmac
import json
import re
import secrets
import threading
import time
from typing import Literal

import requests
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

import config
from medagent import agents_v2 as A
from medagent.messages import errors, json_safe, payload_hash
from medagent.utils import get_logger, now, read_json, write_json

log = get_logger("api_v2")
router = APIRouter(prefix="/api/v2")
STORE_DIR = config.DATA / "v2_requests"
NAMES = list(A.AGENTS)
ALLOWED_CALLERS = {"biomedical_nlp": {"user_interaction"}, "governance": {"user_interaction"}, "blockchain": {"governance"},
                   "feature_mapping": {"user_interaction"}, "disease_prediction": {"user_interaction"},
                   "model_selection": {"user_interaction"}, "medical_knowledge": {"user_interaction"}, "drap": {"medical_knowledge"},
                   "reporting": {"user_interaction"}}
ID = {"request_id": r"^REQ-[0-9A-F]{12}$", "session_id": r"^SESSION-[0-9A-F]{12}$"}
OBJ = {"type": "object"}
ARR = {"type": "array"}


def _s(required, props, extra=False):
    return {"type": "object", "required": required, "properties": props, "additionalProperties": extra}


EXTRACTION = _s(["symptoms", "conditions"], {"symptoms": ARR, "conditions": ARR, "age": {}, "gender": {}, "child_mentioned": {}})
PAYLOAD = {   # allow-lists: anything not listed is refused (data minimisation)
    "biomedical_nlp": _s(["text"], {"text": {"type": "string", "minLength": 1, "maxLength": 2000}, "history": {}, "age": {}, "gender": {}}),
    "governance": _s(["governance", "consent", "purpose", "identifiers_removed"],
                     {"governance": {"enum": ["on", "off"]}, "consent": {"type": "boolean"}, "purpose": {"type": "string"},
                      "identifiers_removed": ARR, "age": {}, "gender": {}}),
    "blockchain": _s(["action"], {"action": {"enum": ["verify-policy", "record-audit"]}, "entry": OBJ}),
    "feature_mapping": _s(["extraction"], {"extraction": EXTRACTION}),
    "disease_prediction": _s(["feature_names_sha256", "values", "vector_sha256"],
                             {"feature_names_sha256": {"type": "string"}, "values": {"type": "array", "minItems": 517, "maxItems": 517},
                              "vector_sha256": {"type": "string"}}),
    "model_selection": _s(["predictions"], {"predictions": OBJ, "thresholds": {"type": ["object", "null"]}}),
    "medical_knowledge": _s(["extraction", "emergency_alerts", "allergies"],
                            {"extraction": EXTRACTION, "emergency_alerts": ARR, "allergies": ARR, "disease": {"type": ["object", "null"]},
                             "registration_filter": {"type": ["string", "null"]}}),
    "drap": _s(["generics", "registration_filter"], {"generics": ARR, "registration_filter": {"type": "string"}}),
    "reporting": _s(["trace", "outputs", "cia", "input_redacted"], {"trace": ARR, "outputs": OBJ, "cia": ARR, "input_redacted": {"type": "string"},
                                                                     "age": {}, "gender": {}}),
}
REQUIRED_OUT = {"biomedical_nlp": ["symptoms", "negated_symptoms", "extraction"], "governance": ["mode", "allowed"],
                "blockchain": [], "feature_mapping": ["values", "vector_sha256"], "disease_prediction": ["predictions", "model_versions"],
                "model_selection": ["decision", "models"], "medical_knowledge": ["disease_mapping", "drap"], "drap": ["results", "not_found"],
                "reporting": ["A_patient", "G_safety", "report_sha256"]}


# ------------------------------------------------------------------ envelope (the spec's message format + payload hash)
class Envelope(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "request_id": "REQ-001122334455", "session_id": "SESSION-001122334455", "source_agent": "user_interaction",
        "target_agent": "biomedical_nlp", "timestamp": "2026-12-05T10:00:00+00:00", "status": "request",
        "payload": {"text": "I have headache, fever, nausea and body pain."}, "payload_sha256": "<sha256 of payload>"}})
    request_id: str = Field(pattern=ID["request_id"])
    session_id: str = Field(pattern=ID["session_id"])
    source_agent: Literal[tuple(NAMES)]
    target_agent: Literal[tuple(NAMES)]
    timestamp: str
    status: Literal["request", "success", "error"]
    payload: dict
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class PatientSubmit(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "text": "I have headache, fever, nausea and body pain.", "age": 30, "consent": True, "governance": "on"}})
    text: str = Field(min_length=3, max_length=2000, description="symptoms in the patient's own words")
    age: int | None = Field(default=None, ge=0, le=120)
    gender: Literal["F", "M"] | None = None
    history: str | None = Field(default=None, max_length=1000)
    consent: bool = False
    governance: Literal["on", "off"] = "on"
    session_id: str | None = Field(default=None, pattern=ID["session_id"])
    thresholds: dict | None = Field(default=None, description="optional overrides of data/reference/model_thresholds.json")


class AuthError(Exception):
    """Authentication or authorisation failure at an agent boundary: (http_status, code, message)."""


# ------------------------------------------------------------------ agent keys and signatures
def shared_secret():
    """AGENT_SHARED_SECRET from .env; created once if missing (never printed, never logged)."""
    from dotenv import dotenv_values
    env = config.ROOT / ".env"
    value = dotenv_values(env).get("AGENT_SHARED_SECRET") if env.exists() else None
    if not value:
        value = secrets.token_hex(32)
        with open(env, "a", encoding="utf-8") as f:
            f.write(f"\nAGENT_SHARED_SECRET={value}\n")
    return value


def _agent_key(agent):
    return hmac.new(shared_secret().encode(), agent.encode(), hashlib.sha256).digest()


def sign(agent, body):
    ts = str(int(time.time()))
    sig = hmac.new(_agent_key(agent), f"{agent}|{ts}|{hashlib.sha256(body).hexdigest()}".encode(), hashlib.sha256).hexdigest()
    return {"X-Agent-Id": agent, "X-Agent-Timestamp": ts, "X-Agent-Signature": sig, "Content-Type": "application/json"}


def verify_agent(request, body):
    """Return the authenticated caller agent, or 'admin' for an admin API key. Raises (status, code, message)."""
    agent, ts, sig = (request.headers.get(h, "") for h in ("x-agent-id", "x-agent-timestamp", "x-agent-signature"))
    if not agent:
        from medagent.api import ApiError, authorise
        try:
            authorise(request, "publish_policy")              # admin only
            return "admin"
        except ApiError as e:
            raise AuthError(401 if e.status == 401 else 403, "agent_authentication_required",
                                  "Agent endpoints need an agent signature (or an admin API key for testing).") from e
    if agent not in NAMES or not ts.isdigit() or abs(time.time() - int(ts)) > 60:
        raise AuthError(401, "invalid_agent_signature", "Unknown agent or expired timestamp.")
    good = hmac.new(_agent_key(agent), f"{agent}|{ts}|{hashlib.sha256(body).hexdigest()}".encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(good, sig):
        raise AuthError(401, "invalid_agent_signature", "The agent signature does not match the request.")
    return agent


# ------------------------------------------------------------------ request store and agent statistics
class Store:
    def __init__(self):
        self.lock, self.stats = threading.Lock(), {n: {"calls": 0, "errors": 0, "last_status": None, "last_ms": None, "last_error": None} for n in NAMES}

    def count(self, agent, status, ms, error=None):
        with self.lock:
            s = self.stats[agent]
            s["calls"] += 1
            s["errors"] += status != "success"
            s["last_status"], s["last_ms"], s["last_error"] = status, ms, error

    def save(self, rid, data):
        STORE_DIR.mkdir(parents=True, exist_ok=True)
        with self.lock:
            write_json(STORE_DIR / f"{rid}.json", data)

    def get(self, rid):
        return read_json(STORE_DIR / f"{rid}.json", None)


STORE = Store()


def _envelope(rid, sid, source, target, status, payload):
    return {"request_id": rid, "session_id": sid, "source_agent": source, "target_agent": target, "timestamp": now(),
            "status": status, "payload": payload, "payload_sha256": payload_hash(payload)}


def _json(data, status=200):
    return JSONResponse(json_safe(data), status_code=status)


# ------------------------------------------------------------------ one generic agent endpoint
async def agent_endpoint(name, request: Request):
    """Boundary of every agent: authenticate, authorise, validate, run with timeout, answer with a sealed envelope."""
    t0, raw = time.perf_counter(), await request.body()
    sec = A.AgentSecurity(name)
    rid = sid = None
    caller, ctx = "?", None

    def fail(status, code, message):
        sec.a("error reported to caller", True, f"HTTP {status} {code}", "api_v2.agent_endpoint")
        STORE.count(name, "error", round((time.perf_counter() - t0) * 1000), code)
        log.info("v2 agent=%s caller=%s request=%s status=%s code=%s", name, caller, rid, status, code)
        env = _envelope(rid or "REQ-000000000000", sid or "SESSION-000000000000", name, caller if caller in NAMES else name, "error",
                        {"error": {"code": code, "message": message}})
        sub = {"sub_calls": {"trace": ctx.trace, "cia": ctx.cia_list}} if ctx else {}
        return _json(env | {"cia": sec.summary()} | sub, status)

    try:
        caller = verify_agent(request, raw)
        sec.c("caller authentication", True, f"{caller} ({'HMAC agent signature' if caller != 'admin' else 'admin API key'})", "api_v2.verify_agent")
    except AuthError as e:
        status, code, msg = e.args
        sec.c("caller authentication", False, msg, "api_v2.verify_agent")
        return fail(status, code, msg)
    sec.c("encryption in transit (TLS)", True if request.url.scheme == "https" else None, request.url.scheme, "api.serve (uvicorn TLS)")
    try:
        env = Envelope.model_validate_json(raw)
    except ValueError as e:
        sec.i("envelope schema", False, str(e)[:200], "Envelope (pydantic)")
        return fail(400, "invalid_envelope", str(e)[:400])
    rid, sid = env.request_id, env.session_id
    sec.i("envelope schema", True, "request_id, session_id, agents, timestamp, status, payload", "Envelope (pydantic)")
    if caller != "admin" and (env.source_agent != caller or caller not in ALLOWED_CALLERS[name]):
        sec.c("caller allow-list", False, f"{caller} may not call {name}", "api_v2.ALLOWED_CALLERS")
        return fail(403, "agent_not_allowed", f"Agent '{caller}' may not call '{name}'.")
    sec.c("caller allow-list", True, f"{env.source_agent} -> {name} allowed", "api_v2.ALLOWED_CALLERS")
    if env.target_agent != name:
        sec.i("target agent", False, f"message addressed to {env.target_agent}", "api_v2.agent_endpoint")
        return fail(400, "wrong_target", f"Message addressed to {env.target_agent}, not {name}.")
    if payload_hash(env.payload) != env.payload_sha256:
        sec.i("payload SHA-256", False, "payload changed after it was sealed", "messages.payload_hash")
        return fail(400, "payload_hash_mismatch", "The payload does not match its SHA-256.")
    sec.i("payload SHA-256", True, env.payload_sha256[:16] + "...", "messages.payload_hash")
    found = errors(PAYLOAD[name], env.payload)
    if found:
        sec.c("data minimisation (payload allow-list)", False, "; ".join(found[:3]), "api_v2.PAYLOAD")
        return fail(400, "invalid_payload", "; ".join(found[:5]))
    sec.c("data minimisation (payload allow-list)", True, f"fields: {', '.join(sorted(env.payload))}", "api_v2.PAYLOAD")

    ctx = Ctx(rid, sid, name, str(request.base_url), sec)
    limit = A.TIMEOUT.get(name, 30)
    try:
        out = await asyncio.wait_for(run_in_threadpool(A.RUNNERS[name], env.payload, ctx), timeout=limit)
    except asyncio.TimeoutError:
        sec.a("timeout", False, f"no answer within {limit} s", "asyncio.wait_for")
        return fail(504, "timeout", f"{name} did not answer within {limit} s.")
    except A.AgentFailure as e:
        return fail(e.http_status, e.code, str(e))
    except AgentCallError as e:
        return fail(e.http_status, e.code, str(e))
    ms = round((time.perf_counter() - t0) * 1000)
    sec.a("timeout", True, f"{ms} ms of {limit * 1000} ms", "asyncio.wait_for")
    line = f"v2 agent={name} caller={caller} request={rid} status=200 ms={ms}"      # metadata only, never the payload
    leaked = any(isinstance(v, str) and len(v) > 3 and v in line for v in env.payload.values())
    sec.c("log redaction", not leaked, "log line holds agent, caller, request id, status and time only", "api_v2.agent_endpoint")
    log.info(line)
    STORE.count(name, "success", ms)
    return _json(_envelope(rid, sid, name, caller if caller in NAMES else name, "success", out) | {"cia": sec.summary(), "ms": ms,
                                                                                            "sub_calls": {"trace": ctx.trace, "cia": ctx.cia_list}})


# ------------------------------------------------------------------ client side: one agent calls another agent's API
class AgentCallError(Exception):
    def __init__(self, code, message, http_status=502):
        super().__init__(message)
        self.code, self.http_status = code, http_status


class Ctx:
    """What an agent function may use: its ids, its CIA recorder and `call` to reach another agent's endpoint."""

    def __init__(self, rid, sid, agent, base, sec, trace=None, cia=None):
        self.request_id, self.session_id, self.agent, self.base, self.sec = rid, sid, agent, base.rstrip("/"), sec
        self.trace, self.cia_list = trace if trace is not None else [], cia if cia is not None else []

    def call(self, target, payload, endpoint=None, retries=1):
        return call_agent(self, target, payload, endpoint, retries)


def call_agent(ctx, target, payload, endpoint=None, retries=1):
    """POST a signed envelope to another agent; validate its answer. Retries only connection errors (idempotent calls)."""
    endpoint = endpoint or A.AGENTS[target][1]
    env = _envelope(ctx.request_id, ctx.session_id, ctx.agent, target, "request", payload)
    body = json.dumps(json_safe(env)).encode()
    cert = config.CERT_DIR / "cert.pem"
    verify = str(cert) if ctx.base.startswith("https") and cert.exists() else True
    t0, attempt, resp = time.perf_counter(), 0, None
    while True:
        attempt += 1
        try:
            resp = requests.post(ctx.base + endpoint, data=body, headers=sign(ctx.agent, body), verify=verify,
                                 timeout=A.TIMEOUT.get(target, 30) + 5)
            break
        except (requests.ConnectionError, requests.Timeout) as e:
            if attempt > retries:
                _trace(ctx, target, endpoint, None, "error", t0, attempt, f"unreachable: {type(e).__name__}", False)
                raise AgentCallError("agent_unavailable", f"{target} is unavailable ({type(e).__name__}).", 503) from e
            time.sleep(config.RETRY_WAIT)
    try:
        data = resp.json()
    except ValueError:
        data = {}
    ok = (data.get("request_id") == ctx.request_id and data.get("source_agent") == target and isinstance(data.get("payload"), dict)
          and payload_hash(data["payload"]) == data.get("payload_sha256"))
    if data.get("cia"):
        ctx.cia_list.append(data["cia"] | {"endpoint": endpoint, "caller": ctx.agent})
    sub = data.get("sub_calls") or {}                  # calls the target made to other agents (e.g. governance -> blockchain)
    for t in sub.get("trace", []):
        ctx.trace.append(t | {"seq": len(ctx.trace) + 1})
    ctx.cia_list.extend(sub.get("cia", []))
    if resp.status_code != 200 or data.get("status") != "success":
        err = (data.get("payload") or {}).get("error") or {"code": "agent_error", "message": resp.text[:200]}
        _trace(ctx, target, endpoint, resp.status_code, "error", t0, attempt, f"{err['code']}: {err['message']}", ok)
        raise AgentCallError(err["code"], f"{target}: {err['message']}", resp.status_code)
    missing = [k for k in REQUIRED_OUT[target] if k not in data["payload"]]
    if not ok or missing:
        _trace(ctx, target, endpoint, resp.status_code, "error", t0, attempt, "response failed validation", False)
        raise AgentCallError("invalid_response", f"{target} returned an invalid response {missing or ''}", 502)
    _trace(ctx, target, endpoint, resp.status_code, "success", t0, attempt, _short(target, data["payload"]), True)
    return data["payload"]


def _trace(ctx, target, endpoint, http, status, t0, attempt, result, validated):
    ctx.trace.append({"seq": len(ctx.trace) + 1, "request_id": ctx.request_id, "caller": ctx.agent, "agent": target,
                      "endpoint": "POST " + endpoint, "http_status": http, "status": status, "attempts": attempt,
                      "ms": round((time.perf_counter() - t0) * 1000), "result": result, "response_validated": validated})


def _short(target, p):
    if target == "biomedical_nlp":
        return f"symptoms: {', '.join(p['symptoms']) or 'none'}; negated: {', '.join(p['negated_symptoms']) or 'none'}"
    if target == "governance":
        return "skipped (governance OFF)" if p["mode"] == "off" else (
            f"policy v{p['policy']['version']} {p['policy']['verification']}; " + ("allowed" if p["allowed"] else "BLOCKED: " + p.get("block_reason", "")))
    if target == "blockchain":
        return (f"policy v{p['policy']['policy_version']} {p['check']['status']}" if "policy" in p else
                f"audit txid {(p['txid'] or 'none')[:16]}... read back {p['verified_on_chain']}" if p.get("recorded") else "audit NOT recorded")
    if target == "feature_mapping":
        return f"517 features, {p['known_features']} known, {p['unknown_features']} not mentioned"
    if target == "disease_prediction":
        top = p["predictions"]["ensemble"]["ranked"][0]
        return f"ensemble top: {top['disease']} ({top['score_uncalibrated']:.0%}, uncalibrated); body-system group {p['body_system_group']['group']}"
    if target == "model_selection":
        return f"{p['decision']}" + (f": {p['prediction']['disease']} by {p['selected_model']}" if p.get("prediction") else f" - {p.get('reason', '')}")
    if target == "medical_knowledge":
        return f"disease mapping: {p['disease_mapping']['status']}; {len(p['symptom_relief_mapping'])} symptom-relief generic(s)"
    if target == "drap":
        return f"{p['included']} active DRAP record(s), {p['excluded']} excluded, not found: {p['not_found'] or 'none'}"
    return "report generated"


# ------------------------------------------------------------------ the orchestration (User Interaction Agent)
def orchestrate(body, base):
    """Run the 10 agents in order through their APIs. Returns the stored request record."""
    rid = "REQ-" + secrets.token_hex(6).upper()
    sid = body.get("session_id") or "SESSION-" + secrets.token_hex(6).upper()
    sec = A.AgentSecurity("user_interaction")
    sec.c("caller authentication", True, "clinician API key (role clinician)", "api.authorise")
    sec.c("encryption in transit (TLS)", True if base.startswith("https") else None, base.split(":")[0], "api.serve (uvicorn TLS)")
    ctx = Ctx(rid, sid, "user_interaction", base, sec)
    t0, outputs, stopped = time.perf_counter(), {}, None
    try:
        req = A.user_input(body, sec)
    except A.AgentFailure as e:
        return {"request_id": rid, "status": "rejected", "error": {"code": e.code, "message": str(e)}, "http_status": e.http_status}
    try:
        nlp = outputs["biomedical_nlp"] = ctx.call("biomedical_nlp", {k: req[k] for k in ("text", "history", "age", "gender")})
        if not nlp["symptoms"] and not nlp["medical_history"]:
            stopped = ("no_symptoms", "No symptom was recognised. Describe the symptoms in other words (for example 'stomach pain' instead of 'pain').")
        if not stopped:
            gov = outputs["governance"] = ctx.call("governance", {"governance": body["governance"], "consent": body["consent"],
                                                                  "purpose": "educational_demonstration", "age": req["age"],
                                                                  "gender": req["gender"], "identifiers_removed": req["identifiers_removed"]})
            if not gov["allowed"]:
                stopped = ("governance_blocked", gov.get("block_reason", "blocked by the policy"))
        if not stopped:
            fm = outputs["feature_mapping"] = ctx.call("feature_mapping", {"extraction": nlp["extraction"]})
            dp = outputs["disease_prediction"] = ctx.call("disease_prediction", {k: fm[k] for k in ("feature_names_sha256", "values", "vector_sha256")})
            sel = outputs["model_selection"] = ctx.call("model_selection", {"predictions": dp["predictions"], "thresholds": body.get("thresholds")})
            outputs["medical_knowledge"] = ctx.call("medical_knowledge", {
                "extraction": nlp["extraction"], "emergency_alerts": nlp["emergency_alerts"], "allergies": nlp["allergies"],
                "disease": sel.get("prediction"), "registration_filter": outputs["governance"].get("registration_filter")})
    except AgentCallError as e:
        stopped = (e.code, str(e))
    sec.a("stage results", True if not stopped else None, f"stopped: {stopped[0]}" if stopped else "all stages completed", "api_v2.orchestrate")
    sec.i("every response validated", all(t["response_validated"] for t in ctx.trace if t["status"] == "success"),
          f"{len(ctx.trace)} API calls", "api_v2.call_agent")
    cia_all = [sec.summary() | {"endpoint": "/api/v2/patient/submit", "caller": "client"}] + ctx.cia_list
    report = None
    try:
        report = ctx.call("reporting", {"trace": ctx.trace, "outputs": outputs, "cia": cia_all, "input_redacted": req["text"],
                                        "age": req["age"], "gender": req["gender"]})
        cia_all = [sec.summary() | {"endpoint": "/api/v2/patient/submit", "caller": "client"}] + ctx.cia_list
        report["B_agent_execution"] = [{k: t[k] for k in ("seq", "caller", "agent", "endpoint", "request_id", "http_status", "status", "ms", "result")}
                                       for t in ctx.trace]
        report["D_cia"] = cia_all
    except AgentCallError as e:
        stopped = stopped or (e.code, str(e))
    status = "completed" if not stopped else "stopped"
    record = {"request_id": rid, "session_id": sid, "status": status, "governance": body["governance"],
              "stopped": {"code": stopped[0], "message": stopped[1]} if stopped else None,
              "ms": round((time.perf_counter() - t0) * 1000), "trace": ctx.trace, "cia": cia_all, "report": report}
    STORE.save(rid, record)
    STORE.count("user_interaction", "success" if report else "error", record["ms"], stopped[0] if stopped else None)
    return record


# ------------------------------------------------------------------ routes
def _role(request, permission):
    from medagent.api import ApiError, authorise
    try:
        return authorise(request, permission), None
    except ApiError as e:
        return None, _json({"error": {"code": e.code, "message": str(e)}}, e.status)


@router.post("/patient/submit", tags=["1 User Interaction Agent"], summary="Submit symptoms; runs all 10 agents through their APIs")
async def patient_submit(body: PatientSubmit, request: Request):
    role, err = _role(request, "process")
    if err:
        return err
    record = await run_in_threadpool(orchestrate, body.model_dump(), str(request.base_url))
    return _json(record, record.pop("http_status", 200))


def _agent_route(name, path, summary):
    async def endpoint(request: Request):          # the body is validated inside agent_endpoint, so failures show as CIA evidence
        return await agent_endpoint(name, request)
    endpoint.__name__ = f"agent_{name}_{path.split('/')[-1]}".replace("-", "_")
    body = {"required": True, "content": {"application/json": {"schema": Envelope.model_json_schema()}}}
    router.post(path, tags=[A.AGENTS[name][0]], summary=summary, openapi_extra={"requestBody": body},
                description="Agent-to-agent endpoint. Needs X-Agent-Id/X-Agent-Timestamp/X-Agent-Signature, or an admin X-API-Key for manual tests.")(endpoint)


for _n, _p, _s2 in [("biomedical_nlp", "/nlp/extract", "BioBERT symptom extraction"),
                    ("governance", "/governance/verify", "Consent and policy rules (calls the Blockchain Agent)"),
                    ("blockchain", "/blockchain/verify-policy", "Retrieve and verify the policy on MultiChain"),
                    ("blockchain", "/blockchain/record-audit", "Publish an audit entry and read it back"),
                    ("feature_mapping", "/features/map", "517-feature vector and MIMIC-IV mapping"),
                    ("disease_prediction", "/disease/predict", "RF, SVM, GB and ensemble disease scores"),
                    ("model_selection", "/models/select", "Eligibility and confidence thresholds"),
                    ("medical_knowledge", "/medical/map", "Disease/symptom to generic medicine (calls the DRAP Agent)"),
                    ("drap", "/drap/search", "DRAP registration search and filter"),
                    ("reporting", "/report/generate", "Final report")]:
    _agent_route(_n, _p, _s2)


@router.get("/agents/status", tags=["Status"], summary="Health and call statistics of all 10 agents")
async def agents_status(request: Request):
    role, err = _role(request, "agents")
    if err:
        return err

    def check():
        from medagent import cia, disease_models, nlp_biobert
        rows = []
        node = cia.readiness(A.chain_client())
        dep = {c["name"]: c for c in node["checks"]}
        for n, (title, ep) in A.AGENTS.items():
            if n == "biomedical_nlp":
                ok, detail = dep["biobert_files"]["ok"], dep["biobert_files"]["detail"] + ("; loaded" if nlp_biobert.load_biobert.cache_info().currsize else "; not loaded yet")
            elif n == "blockchain":
                ok, detail = dep["multichain_node"]["ok"], dep["multichain_node"]["detail"]
            elif n == "governance":
                ok, detail = dep["governance_policy"]["ok"], dep["governance_policy"]["detail"]
            elif n in ("disease_prediction", "model_selection"):
                try:
                    disease_models.load()
                    ok, detail = True, "disease models and metrics present"
                except FileNotFoundError as e:
                    ok, detail = False, str(e)
            elif n in ("medical_knowledge", "drap"):
                ok, detail = dep["knowledge_bases"]["ok"], dep["knowledge_bases"]["detail"]
            elif n == "feature_mapping":
                ok, detail = dep["file_integrity"]["ok"], dep["file_integrity"]["detail"]
            else:
                ok, detail = True, "running in this API process"
            rows.append({"agent": n, "title": title, "endpoint": "POST " + ep, "available": ok,
                         "status": "AVAILABLE" if ok else ("DEGRADED" if n in ("blockchain", "governance") else "UNAVAILABLE"),
                         "detail": detail, "statistics": STORE.stats[n]})
        return {"checked_at": now(), "agents": rows}
    return _json(await run_in_threadpool(check))


@router.get("/requests/{request_id}", tags=["Status"], summary="Stored result of one request (report, trace, CIA)")
async def get_request(request_id: str, request: Request):
    role, err = _role(request, "agents")
    if err:
        return err
    if not re.fullmatch(ID["request_id"], request_id):
        return _json({"error": {"code": "invalid_request_id", "message": "Format REQ-XXXXXXXXXXXX"}}, 400)
    data = await run_in_threadpool(STORE.get, request_id)
    return _json(data) if data else _json({"error": {"code": "not_found", "message": request_id}}, 404)


@router.get("/cia/mapping", tags=["Status"], summary="CIA mapping of every agent (receives, processes, risks, controls)")
async def cia_mapping(request: Request):
    role, err = _role(request, "agents")
    return err or _json({"agents": [{"agent": n, "title": A.AGENTS[n][0]} | m for n, m in A.CIA_MAPPING.items()]})


@router.get("/api-changes", tags=["Status"], summary="Existing, new and modified endpoints")
async def api_changes(request: Request):
    role, err = _role(request, "agents")
    v1 = ["GET /api/v1/health/live", "GET /api/v1/health/ready", "GET /api/v1/agents", "POST /api/v1/process", "POST /api/v1/compare",
          "POST /api/v1/chat", "GET /api/v1/policy", "GET /api/v1/policy/history", "POST /api/v1/policy/verify", "POST /api/v1/policy/publish",
          "GET /api/v1/audit", "GET /api/v1/collaboration/{processing_id}", "GET /api/v1/cia/check"]
    new = [f"POST {ep}" for _, ep in A.AGENTS.values()] + ["POST /api/v2/blockchain/record-audit", "GET /api/v2/agents/status",
                                                           "GET /api/v2/requests/{request_id}", "GET /api/v2/cia/mapping", "GET /api/v2/api-changes",
                                                           "GET /docs (Swagger UI)", "GET /openapi.json"]
    return err or _json({"existing_v1_unchanged": v1, "new_v2": new,
                         "modified": ["server: Starlette app -> FastAPI app hosting the same v1 routes plus v2 (same port, same TLS, same API keys)",
                                      "python main.py api-keys also creates AGENT_SHARED_SECRET for agent signatures"]})
