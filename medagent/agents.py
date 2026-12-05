"""
agents.py - the eight collaborating agents.

HOW THE AGENTS COLLABORATE
  No agent calls another agent directly. Every agent:
    1. receives ONE sealed JSON message (messages.py) from the orchestrator,
    2. checks it (receiver, SHA-256, input schema) before doing anything,
    3. does its own job with the existing project code (BioBERT, MIMIC mapping, models, governance, MultiChain ...),
    4. returns a JSON payload that the orchestrator checks against the agent's OUTPUT schema and forwards,
       as a new sealed message, to the agent(s) that depend on it.
  An agent never fails silently: it raises AgentError(code, message), and the orchestrator decides
  (stop, degrade, retry) and writes the decision into the collaboration log.

  Each class declares its CONTRACT: what it receives and from whom, what it does, what it returns and to whom,
  plus its CIA requirements. orchestrator.py, the CIA matrix (CSV) and the documentation read these declarations,
  so the documentation cannot drift away from the code.

CONFIDENTIALITY BY DESIGN
  Each agent receives only the fields it needs: the ML agent gets 517 numbers and never the text; the knowledge
  base agent gets symptom concepts, never the text and never the prediction; the blockchain agent gets ids,
  hashes and rule results only (cia.on_chain_guard enforces that).
"""
import math

import pandas as pd

import config
from medagent import cia
from medagent.utils import get_logger, now, redact

log = get_logger("agents")


class AgentError(RuntimeError):
    """An error an agent reports to the orchestrator.

    code: short machine-readable reason (invalid_input, policy_unavailable, biobert_unavailable, integrity_violation, ...)
    transient: True when trying again may help (a node that is restarting); the orchestrator then retries.
    """

    def __init__(self, agent, code, message, transient=False):
        super().__init__(message)
        self.agent, self.code, self.transient = agent, code, transient

    def as_dict(self):
        return {"agent": self.agent, "code": self.code, "message": str(self)}


# ------------------------------------------------------------------ small schema helpers
def obj(required=(), props=None, extra=True):
    return {"type": "object", "required": list(required), "properties": props or {}, "additionalProperties": extra}


STR, BOOL, INT, NUM = {"type": "string"}, {"type": "boolean"}, {"type": "integer"}, {"type": "number"}
NULLABLE = lambda t: {"type": [t["type"], "null"]} | {k: v for k, v in t.items() if k != "type"}   # noqa: E731
ARR = lambda items=None: {"type": "array", "items": items or {}}                                     # noqa: E731
FEATURE_VECTOR = {"type": "array", "minItems": config.FEATURE_COUNT, "maxItems": config.FEATURE_COUNT}
REQUEST = obj(["text"], {"text": STR, "age": NULLABLE(INT), "gender": {"enum": ["F", "M", None]},
                                    "history": NULLABLE(STR), "consent": BOOL, "purpose": STR})
POLICY = obj(["policy_id", "policy_version", "policy_hash", "rules", "effective_date"],
             {"policy_version": INT, "policy_hash": {"type": "string", "pattern": "^[0-9a-f]{64}$"}, "rules": ARR(obj(["rule_id", "rule_type"]))})
EXTRACTION = obj(["symptoms", "conditions", "duration", "age", "gender"], {"symptoms": ARR(obj(["concept", "name", "negated"])),
                                                                           "conditions": ARR(obj(["concept", "name", "negated"]))})


class Agent:
    """Base class: the contract every agent declares, and the dispatch of a message to its handler."""
    NAME = ""                 # machine name, used in messages
    TITLE = ""                # name shown in logs and reports
    RESPONSIBILITY = ""
    RECEIVES = {}             # message_type -> {"from": [...], "input": "...", "schema": {...}}
    RETURNS = {}              # message_type -> {"to": [...], "output": "...", "schema": {...}}
    CRITICAL = True           # does a failure stop the request?
    TIMEOUT = 30              # seconds the orchestrator waits for this agent
    RETRIES = 1               # attempts for a transient error (1 = no retry)
    CIA = {}

    def handle(self, message_type, payload, ctx):
        """Run the handler for one message type, e.g. 'nlp.extract' -> self.on_extract(payload, ctx)."""
        return getattr(self, "on_" + message_type.split(".", 1)[1])(payload, ctx)

    def summary(self, message_type, out):
        """One line for the collaboration log. It never contains the user's text."""
        return ""

    @classmethod
    def contract(cls):
        return {"agent": cls.NAME, "title": cls.TITLE, "responsibility": cls.RESPONSIBILITY, "critical": cls.CRITICAL,
                "timeout_seconds": cls.TIMEOUT, "attempts": cls.RETRIES,
                "receives": {k: {"from": v["from"], "input": v["input"]} for k, v in cls.RECEIVES.items()},
                "returns": {k: {"to": v["to"], "output": v["output"]} for k, v in cls.RETURNS.items()}}


# ================================================================== Agent 1
class UserInteractionAgent(Agent):
    NAME, TITLE = "user_interaction", "1. User Interaction Agent"
    RESPONSIBILITY = "Receives the natural-language request, validates it, keeps the session id and returns the final result."
    RECEIVES = {
        "user.request": {"from": ["USER (CLI, web chat, HTTP API)"], "input": "text, age, gender, history, consent, purpose, session_id",
                         "schema": obj(["request"], {"request": REQUEST, "session_id": NULLABLE(STR)})},
        "user.deliver": {"from": ["reporting"], "input": "processing id, final status", "schema": obj(["processing_id", "status"])},
    }
    RETURNS = {
        "user.request": {"to": ["governance (ON)", "nlp (OFF)"], "output": "validated request, redacted copy for storage, session id",
                         "schema": obj(["request", "input_text_redacted", "session_id"], {"request": REQUEST})},
        "user.deliver": {"to": ["USER"], "output": "delivery confirmation", "schema": obj(["delivered"])},
    }
    CIA = {"C": "Free text stays in memory; only a redacted copy (no name, phone, e-mail, CNIC) is passed on for storage.",
           "I": "Validates type, length (3-2000 characters), age range and gender before anything else runs.",
           "A": "Rejects bad input at once with a clear message instead of failing later inside BioBERT.",
           "controls": "input validation; identifier redaction; random processing id; session id",
           "rules": "GDPR Art. 5(1) data minimisation (prepares it); HIPAA 164.514(b) (redacted copy)",
           "chain": "none", "evidence": "tests: test_invalid_input_is_rejected_by_the_user_agent; collaboration log entry 'user.request'"}

    def on_request(self, p, ctx):
        """Validate the request. Error: AgentError('invalid_input') which the caller sees as ValueError."""
        req = dict(p["request"])
        text = (req.get("text") or "").strip()
        if not 3 <= len(text) <= 2000:
            raise AgentError(self.NAME, "invalid_input", "Please describe the symptoms in 3 to 2000 characters.")
        if req.get("age") is not None and not 0 <= req["age"] <= 120:
            raise AgentError(self.NAME, "invalid_input", "Age must be between 0 and 120.")
        # A missing consent counts as "no consent" (as before the change); the governance agent decides what that means.
        req = {"purpose": "educational_demonstration", "consent": False} | req | {"text": text}
        clean, found = redact(text)
        ctx.cia("C", self.NAME, "identifier redaction for storage", "removed: " + ", ".join(found) if found else "no identifiers found")
        ctx.cia("I", self.NAME, "input validation", "passed")
        return {"request": req, "input_text_redacted": clean, "session_id": p.get("session_id") or ctx.processing_id}

    def on_deliver(self, p, ctx):
        return {"delivered": True, "processing_id": p["processing_id"], "status": p["status"], "delivered_at": now()}

    def summary(self, kind, out):
        return "result returned to the user" if kind == "user.deliver" else f"request validated, session {out['session_id']}"


# ================================================================== Agent 6 (used early, so declared before Agent 2)
class BlockchainAgent(Agent):
    NAME, TITLE = "blockchain", "6. Blockchain Agent"
    RESPONSIBILITY = ("Talks to the MultiChain node: reads and verifies the newest policy (hash, version, transaction), "
                      "publishes audit entries and checks that they were really written.")
    RECEIVES = {
        "blockchain.verify_policy": {"from": ["governance"], "input": "request to verify the current policy (no clinical data)", "schema": obj()},
        "blockchain.record_audit": {"from": ["governance"], "input": "audit entry: ids, hashes, versions, rule results",
                                    "schema": obj(["entry"], {"entry": cia.AUDIT_ENTRY_SCHEMA})},
    }
    RETURNS = {
        "blockchain.verify_policy": {"to": ["governance"], "output": "policy JSON, verification status, txid, confirmations, attempts",
                                     "schema": obj(["policy", "check"], {"policy": POLICY, "check": obj(["status", "chain_verified"])})},
        "blockchain.record_audit": {"to": ["reporting"], "output": "audit txid, read-back verification",
                                    "schema": obj(["txid", "recorded", "verified_on_chain"])},
    }
    CRITICAL, TIMEOUT, RETRIES = True, 40, 1
    CIA = {"C": "Publishes only ids, hashes, versions and rule results; on_chain_guard refuses anything else. RPC only on 127.0.0.1 with the node's own password.",
           "I": "Recomputes the SHA-256 of the policy, compares it with the ledger and the chain, and reads every audit entry back to compare its hash.",
           "A": "Checks node readiness with 3 attempts (0.5 s, 1 s waits); if the node stays down, the last verified local copy is used and clearly marked NOT verified on chain.",
           "controls": "allow-list schema for on-chain data; SHA-256; read-back verification; retry with back-off; fallback copy",
           "rules": "HIPAA 164.312(b) audit controls; GDPR Art. 17 (nothing erasable put on chain)",
           "chain": "reads stream governance_rules, writes stream governance_audit (getinfo, liststreamkeyitems, publish, getstreamitem)",
           "evidence": "python main.py policy-verify; tests: test_blockchain_agent_verifies_and_reads_back, test_guard_refuses_health_data"}

    def on_verify_policy(self, p, ctx):
        """Read the newest policy from the chain and verify it (fail-closed).

        Processing: node readiness with retry -> governance.load_policy (hash, ledger, local copy comparison).
        Error handling: PolicyError -> AgentError('policy_unavailable'); the orchestrator then blocks the request.
        """
        from medagent import governance
        from medagent.multichain_client import ChainError
        chain = ctx.chain

        def ready():
            ok, msg = chain.status()
            if not ok:
                raise ChainError(msg)
            return msg
        try:
            _, attempts = cia.with_retry(ready, attempts=3, first_wait=ctx.retry_wait,
                                         on_retry=lambda n, e: ctx.cia("A", self.NAME, f"node readiness attempt {n} failed", "retrying"))
            ctx.cia("A", self.NAME, "node readiness", f"ready after {attempts} attempt(s)")
        except ChainError as e:
            ctx.cia("A", self.NAME, "node readiness", f"NOT READY after 3 attempts ({str(e)[:80]}) - fallback rules apply")
        try:
            policy, check = governance.load_policy(chain)
        except governance.PolicyError as e:
            ctx.cia("I", self.NAME, "policy verification", f"FAILED: {e}")
            raise AgentError(self.NAME, "policy_unavailable", str(e)) from e
        if not check["chain_verified"] and not config.ALLOW_POLICY_FALLBACK:
            raise AgentError(self.NAME, "policy_unavailable", "Node unavailable and the fallback to the local copy is switched off.")
        ctx.cia("I", self.NAME, "policy SHA-256 and version check",
                f"v{policy['policy_version']} {check['status']}" + ("; LOCAL FILE DIFFERS - chain copy used" if check.get("warning") else ""))
        return {"policy": policy, "check": check}

    def on_record_audit(self, p, ctx):
        """Publish one audit entry and read it back. Never raises for an unavailable node: the answer says 'not recorded'."""
        from medagent.multichain_client import ChainError
        from medagent.messages import payload_hash
        entry = p["entry"]
        try:
            cia.on_chain_guard(entry)
        except ValueError as e:
            ctx.cia("C", self.NAME, "on-chain data guard", f"REFUSED: {e}")
            raise AgentError(self.NAME, "confidentiality_violation", str(e)) from e
        ctx.cia("C", self.NAME, "on-chain data guard", "only ids, hashes, versions and rule results")
        try:
            txid, attempts = cia.with_retry(lambda: ctx.chain.publish_json(config.AUDIT_STREAM, entry["processing_id"], entry),
                                            attempts=3, first_wait=ctx.retry_wait)
        except ChainError as e:
            ctx.cia("A", self.NAME, "audit publication", f"NOT RECORDED after 3 attempts: {str(e)[:80]}")
            return {"txid": None, "recorded": False, "verified_on_chain": False, "reason": str(e)}
        try:
            item = ctx.chain.rpc("getstreamitem", config.AUDIT_STREAM, txid)
            back = item["data"].get("json") if isinstance(item.get("data"), dict) else None
            same = back is not None and payload_hash(back) == payload_hash(entry)
        except ChainError:
            same = False
        ctx.cia("I", self.NAME, "audit read-back", f"txid {txid[:16]}... hash {'matches' if same else 'DOES NOT MATCH'}")
        return {"txid": txid, "recorded": True, "verified_on_chain": same, "attempts": attempts}

    def summary(self, kind, out):
        if kind == "blockchain.verify_policy":
            return f"policy v{out['policy']['policy_version']} - {out['check']['status']}"
        return f"audit entry {out['txid'][:16]}... read back: {out['verified_on_chain']}" if out["recorded"] else "audit NOT recorded (node unavailable)"


# ================================================================== Agent 5
class GovernanceAgent(Agent):
    NAME, TITLE = "governance", "5. Governance Agent"
    RESPONSIBILITY = ("Executes the policy rules (the Python 'smart contract'): consent, purpose, data minimisation, identifier removal, "
                      "jurisdiction and formulary; before processing, and again before release.")
    RECEIVES = {
        "governance.pre_check": {"from": ["user_interaction", "blockchain"], "input": "validated request + verified policy",
                                 "schema": obj(["request", "policy", "check"], {"request": REQUEST, "policy": POLICY})},
        "governance.release_check": {"from": ["ml", "knowledge_base"], "input": "final prediction (model and group only), formulary used, agents completed",
                                     "schema": obj(["pre", "final_prediction", "kb_formulary", "kb_received_prediction", "agents_completed",
                                                    "collaboration_log_sha256"])},
    }
    RETURNS = {
        "governance.pre_check": {"to": ["nlp", "knowledge_base", "blockchain (audit if blocked)"],
                                 "output": "allowed/blocked, rule results, cleaned request, formulary decision",
                                 "schema": obj(["allowed", "rules", "request", "policy_meta"], {"allowed": BOOL, "rules": ARR(obj(["rule_id", "result"]))})},
        "governance.release_check": {"to": ["blockchain", "reporting"], "output": "release decision, consistency checks, audit entry",
                                     "schema": obj(["decision", "checks", "audit_entry"])},
    }
    CIA = {"C": "Enforces consent, purpose limitation, data minimisation (drops fields) and identifier removal before any clinical processing.",
           "I": "Re-computes the hash of the policy it received; at release checks that the medicine list came from the formulary it decided and that the prediction was not used to choose medicines.",
           "A": "Works with the last verified policy when the node is down (marked), and blocks (fail-closed) when no trustworthy policy exists.",
           "controls": "rule engine apply_policy; consent gate; field allow-list; redaction; release check",
           "rules": "GDPR Art. 9(2)(a), 5(1), 22; HIPAA 164.502(b), 164.514(b), 164.312(b); JURISDICTION-FORMULARY",
           "chain": "uses the policy read by the blockchain agent; asks it to publish the audit entry",
           "evidence": "collaboration log entries governance.pre_check / release_check; tests: test_consent_missing_blocks_before_clinical_agents"}

    def on_pre_check(self, p, ctx):
        """Run every rule against the request BEFORE any clinical agent sees it."""
        from medagent import governance
        policy = p["policy"]
        if governance.policy_hash(policy) != policy["policy_hash"]:          # integrity of what we received
            raise AgentError(self.NAME, "integrity_violation", "The policy received from the blockchain agent does not match its hash.")
        d = governance.apply_policy(policy, p["request"])
        for s in d["steps"]:
            prop = "C" if s["rule_id"] in ("GDPR-CONSENT", "GDPR-PRINCIPLES", "HIPAA-MIN-NECESSARY", "HIPAA-DEIDENTIFY") else "I"
            ctx.cia(prop, self.NAME, f"{s['rule_id']} ({s['regulation']})", f"{s['result']}: {s['detail']}")
        meta = {"policy_id": policy["policy_id"], "policy_version": policy["policy_version"], "policy_hash": policy["policy_hash"],
                "policy_effective_date": policy["effective_date"]}
        out = {"allowed": d["allowed"], "rules": d["steps"], "notices": d["notices"], "formulary": d["formulary"],
               "request": d["request"], "policy_meta": meta, "check": p["check"]}
        if not d["allowed"]:
            out["block_reason"] = "; ".join(f"{s['regulation']}: {s['detail']}" for s in d["steps"] if s["result"] == "BLOCK")
            out["audit_entry"] = self._entry(ctx, meta, d["allowed"], d["steps"], d["formulary"], "pre-processing")
        return out

    def on_release_check(self, p, ctx):
        """Second look after the clinical agents: is the result consistent with what the policy decided?"""
        pre = p["pre"]
        decided = (pre.get("formulary") or {}).get("formulary")
        checks = [{"check": "medicine list comes from the formulary chosen by the policy", "ok": p["kb_formulary"] == decided,
                   "detail": f"decided {decided}, used {p['kb_formulary']}"},
                  {"check": "prediction was not used to choose medicines", "ok": not p["kb_received_prediction"],
                   "detail": "the knowledge base agent received no prediction"},
                  {"check": "human review notice attached (GDPR Art. 22)", "ok": bool(pre.get("notices")), "detail": "; ".join(pre.get("notices") or [])}]
        for c in checks:
            ctx.cia("I", self.NAME, c["check"], "pass" if c["ok"] else "FAIL")
        if not all(c["ok"] for c in checks):
            raise AgentError(self.NAME, "release_refused", "Release check failed: " + "; ".join(c["check"] for c in checks if not c["ok"]))
        entry = self._entry(ctx, pre["policy_meta"], True, pre["rules"], pre.get("formulary"), "release",
                            p["agents_completed"], p["collaboration_log_sha256"])
        return {"decision": "release", "checks": checks, "audit_entry": entry}

    @staticmethod
    def _entry(ctx, meta, allowed, steps, formulary, stage, agents=None, log_hash=None):
        """The audit entry: ids, hashes and rule results only (checked again by the blockchain agent)."""
        e = {"processing_id": ctx.processing_id, "time": now(), "policy_version": meta["policy_version"], "policy_hash": meta["policy_hash"],
             "allowed": allowed, "rules": {s["rule_id"]: s["result"] for s in steps}, "formulary": (formulary or {}).get("formulary"), "stage": stage}
        if agents is not None:
            e |= {"agents_completed": agents, "collaboration_log_sha256": log_hash}
        return e

    def summary(self, kind, out):
        if kind == "governance.pre_check":
            f = (out.get("formulary") or {}).get("formulary")
            return (f"policy v{out['policy_meta']['policy_version']}: allowed; formulary '{f}'" if out["allowed"]
                    else f"BLOCKED: {out['block_reason']}")
        return f"release approved: {sum(c['ok'] for c in out['checks'])} of {len(out['checks'])} checks passed; audit entry prepared"


# ================================================================== Agent 2
class NLPAgent(Agent):
    NAME, TITLE = "nlp", "2. Biomedical NLP Agent"
    RESPONSIBILITY = ("BioBERT v1.1: finds symptoms and conditions, normalises them, detects negation, severity, duration, allergies and "
                      "emergency signs, and builds the 517-feature representation.")
    RECEIVES = {
        "nlp.prepare": {"from": ["orchestrator"], "input": "no data - load BioBERT and the NER layer", "schema": obj()},
        "nlp.extract": {"from": ["governance (ON, cleaned request)", "user_interaction (OFF)"], "input": "text, age, gender, history",
                        "schema": obj(["text"], {"text": STR, "age": NULLABLE(INT), "history": NULLABLE(STR)})},
    }
    RETURNS = {
        "nlp.prepare": {"to": ["orchestrator"], "output": "model loaded", "schema": obj(["loaded"])},
        "nlp.extract": {"to": ["feature_mapping", "knowledge_base"], "output": "entities, 517-feature vector, safety signals",
                        "schema": obj(["extraction", "features", "safety"], {
                            "extraction": EXTRACTION,
                            "features": obj(["dimension", "vector"], {"dimension": {"const": config.FEATURE_COUNT}, "vector": FEATURE_VECTOR}),
                            "safety": obj(["emergency_alerts", "allergies"])})},
    }
    TIMEOUT = 180            # the first load of BioBERT can take a while
    CIA = {"C": "Receives the text only after governance removed identifiers and checked consent; returns concepts and numbers, not the text.",
           "I": "Output must have exactly 517 features in schema order; 'denied' and 'not mentioned' are kept apart.",
           "A": "BioBERT is loaded in parallel with the policy check; a loading failure is reported as biobert_unavailable instead of a crash.",
           "controls": "consent-gated input; weights_only model loading; output schema",
           "rules": "GDPR Art. 9(2)(a) (runs only after consent); HIPAA 164.514(b) (receives redacted text)",
           "chain": "none", "evidence": "tests: test_nlp_agent_builds_517_features, test_biobert_failure_is_reported"}

    def on_prepare(self, p, ctx):
        from medagent import nlp_biobert
        try:
            nlp_biobert.load_biobert()
            nlp_biobert.load_head()
        except (FileNotFoundError, RuntimeError, OSError) as e:
            raise AgentError(self.NAME, "biobert_unavailable", f"BioBERT could not be loaded: {e}") from e
        return {"loaded": True}

    def on_extract(self, p, ctx):
        """Text -> entities -> 517 vector. Reuses nlp_biobert.extract and features.vector_from_extraction unchanged."""
        from medagent import nlp_biobert, pipeline
        from medagent.features import load_schema, vector_from_extraction
        try:
            ex = nlp_biobert.extract(p["text"], p.get("age"), p.get("gender"))
        except (FileNotFoundError, RuntimeError, OSError) as e:
            raise AgentError(self.NAME, "biobert_unavailable", f"BioBERT could not be used: {e}") from e
        if p.get("history"):
            known = {c["concept"] for c in ex["conditions"]}
            ex["conditions"] += [c for c in nlp_biobert.extract_conditions(p["history"]) if c["concept"] not in known]
        vec, status = vector_from_extraction(ex)
        schema = load_schema()
        known_n = sum(s != "not_mentioned" for s in status.values())
        features = {"dimension": vec.shape[1], "known": known_n, "not_mentioned": vec.shape[1] - known_n, "vector": [
            {"id": i, "name": n, "value": None if math.isnan(v) else float(v), "status": status[n]}
            for i, n, v in zip(schema.feature_id, schema.feature_name, vec.iloc[0])]}
        safety = {"emergency_alerts": pipeline.find_alerts(p["text"], ex),
                  "allergies": pipeline.find_allergies(f"{p['text']}. {p.get('history') or ''}")}
        return {"extraction": ex, "features": features, "safety": safety}

    def summary(self, kind, out):
        if kind == "nlp.prepare":
            return "BioBERT v1.1 and NER layer loaded"
        found = [s["name"] for s in out["extraction"]["symptoms"] if not s["negated"]]
        return f"symptoms: {', '.join(found) or 'none found'}; {out['features']['dimension']} features, {out['features']['known']} known"


# ================================================================== Agent 3
STATUSES = {"present", "denied", "not_mentioned"}


class FeatureMappingAgent(Agent):
    NAME, TITLE = "feature_mapping", "3. Clinical Feature Mapping Agent"
    RESPONSIBILITY = ("Validates the 517 features, checks the integrity of the MIMIC files, maps the entities to MIMIC-IV Demo 2.2 "
                      "(diagnoses_icd), appends the record to user_mapped_records.csv and reports failures and missing features.")
    RECEIVES = {"mapping.map": {"from": ["nlp"], "input": "extraction (concepts), 517-feature vector, save flag",
                                "schema": obj(["extraction", "vector", "save"], {"extraction": EXTRACTION, "vector": FEATURE_VECTOR, "save": BOOL})}}
    RETURNS = {"mapping.map": {"to": ["ml"], "output": "validated feature names and values, MIMIC matches, failures, missing count",
                               "schema": obj(["mimic_mapping", "mapping_failures", "missing_features", "record_saved", "ml_input"], {
                                   "ml_input": obj(["feature_names", "values"], {"feature_names": FEATURE_VECTOR, "values": FEATURE_VECTOR})})}}
    CIA = {"C": "Writes only the processing id and 517 numbers to user_mapped_records.csv - no text, no identifiers; the training file is never mixed with user rows.",
           "I": "Validates names, order, values (0/1, age 0-120) and statuses of all 517 features; checks SHA-256 of the mapped MIMIC CSV, the schema and the report; verifies the append-only CSV was not edited since the last append.",
           "A": "A locked or edited user CSV does not stop the answer: the record is not saved and the failure is reported.",
           "controls": "feature validation; file manifest (SHA-256); append-only seal",
           "rules": "HIPAA 164.502(b) minimum necessary (numbers only)",
           "chain": "none (the hash of the collaboration log, which lists this step, goes on chain)",
           "evidence": "python main.py cia-check; tests: test_mapping_rejects_bad_features, test_modified_mapped_csv_is_detected"}

    def on_map(self, p, ctx):
        from medagent import mimic_mapping as mm
        from medagent.features import load_schema
        names = list(load_schema().feature_name)
        problems = self.validate(p["vector"], names)
        if problems:
            ctx.cia("I", self.NAME, "517-feature validation", "FAILED: " + "; ".join(problems[:3]))
            raise AgentError(self.NAME, "invalid_features", "Feature validation failed: " + "; ".join(problems[:5]))
        ctx.cia("I", self.NAME, "517-feature validation", "517 names in schema order, values and statuses valid")
        files = cia.verify_files(["mimic_biobert_517_mapped.csv", "feature_schema_517.csv", "feature_mapping_report.csv"])
        bad = [f for f in files if f["status"] in ("MODIFIED", "MISSING")]
        if bad:
            ctx.cia("I", self.NAME, "MIMIC file integrity", "FAILED: " + ", ".join(f"{f['file']} {f['status']}" for f in bad))
            raise AgentError(self.NAME, "integrity_violation", "Protected MIMIC files changed: " + ", ".join(f"{f['file']} {f['status']}" for f in bad))
        ctx.cia("I", self.NAME, "MIMIC file integrity", ", ".join(f"{f['file']} {f['status']}" for f in files))
        values = [v["value"] for v in p["vector"]]
        vec = pd.DataFrame([[float("nan") if v is None else v for v in values]], columns=names)
        failures, saved = [], False
        need = {"hadm_id", "icd_code", "icd_version"}         # columns the mapping rules use
        missing_cols = need - set(mm.load_tables()["diagnoses"].columns)
        if missing_cols:
            raise AgentError(self.NAME, "missing_mimic_columns", f"diagnoses_icd lacks the column(s) {sorted(missing_cols)}; mapping impossible")
        mapping = mm.entity_matches(p["extraction"])          # look-up in MIMIC-IV diagnoses_icd (always)
        if p["save"]:
            ok, msg = cia.check_append_only(mm.USER_MAPPED)
            if not ok:
                ctx.cia("I", self.NAME, "append-only CSV seal", f"FAILED: {msg} - record NOT appended")
                failures.append({"entity": None, "reason": f"integrity: {msg}; record not saved"})
            else:
                try:
                    mm.append_user_record(ctx.processing_id, vec)
                    cia.seal_append_only(mm.USER_MAPPED)
                    saved = True
                    ctx.cia("I", self.NAME, "append-only CSV seal", "checked before, re-sealed after the append")
                except OSError as e:                       # for example the CSV is open in Excel
                    ctx.cia("A", self.NAME, "user CSV append", f"DEGRADED: {e}")
                    failures.append({"entity": None, "reason": f"record not saved: {e}"})
        failures += [{"entity": m["entity"], "reason": m["status"]} for m in mapping if m["status"] != "mapped"]
        missing = sum(v["status"] == "not_mentioned" for v in p["vector"])
        return {"mimic_mapping": mapping, "mapping_failures": failures, "missing_features": missing, "record_saved": saved,
                "ml_input": {"feature_names": names, "values": values}}

    @staticmethod
    def validate(vector, names):
        """Data validation before mapping. Output: list of problems (empty = valid)."""
        out = []
        if len(vector) != len(names):
            return [f"{len(vector)} features instead of {len(names)}"]
        for i, (v, n) in enumerate(zip(vector, names)):
            if v.get("name") != n:
                out.append(f"feature {i} is '{v.get('name')}', expected '{n}'")
            elif v.get("status") not in STATUSES:
                out.append(f"{n}: unknown status '{v.get('status')}'")
            elif n == "age":
                if v["value"] is not None and not (isinstance(v["value"], (int, float)) and 0 <= v["value"] <= 120):
                    out.append(f"age value {v['value']} outside 0-120")
            elif v["value"] not in (0, 1, 0.0, 1.0):
                out.append(f"{n}: value {v['value']} is not 0 or 1")
            elif (v["status"] == "present") != (v["value"] == 1):
                out.append(f"{n}: value {v['value']} contradicts status '{v['status']}'")
        return out

    def summary(self, kind, out):
        mapped = sum(m["status"] == "mapped" for m in out["mimic_mapping"])
        return (f"{mapped} of {len(out['mimic_mapping'])} entities in MIMIC-IV demo; {out['missing_features']} features not mentioned; "
                f"record {'saved' if out['record_saved'] else 'not saved'}; {len(out['mapping_failures'])} failure(s) reported")


# ================================================================== Agent 4
class MLAgent(Agent):
    NAME, TITLE = "ml", "4. Machine Learning Agent"
    RESPONSIBILITY = "Runs Random Forest, SVM and/or Gradient Boosting (and the soft-voting ensemble) on the 517 features and attaches the measured evaluation."
    RECEIVES = {"ml.predict": {"from": ["feature_mapping"], "input": "517 feature names and values, model choice",
                               "schema": obj(["feature_names", "values", "model"], {"model": {"enum": ["rf", "svm", "gb", "all"]},
                                                                                     "feature_names": FEATURE_VECTOR, "values": FEATURE_VECTOR})}}
    RETURNS = {"ml.predict": {"to": ["governance (release check)", "reporting"], "output": "prediction per model, final prediction, confidence (uncalibrated), test accuracy",
                              "schema": obj(["predictions", "final_prediction"], {"final_prediction": obj(["model", "prediction", "confidence_uncalibrated",
                                                                                                         "test_accuracy", "baseline_accuracy"])})}}
    CIA = {"C": "Receives 517 numbers only - never the text, never an identifier.",
           "I": "Checks the feature names again; models are covered by the SHA-256 file manifest; reports measured test accuracy next to the baseline, not invented numbers.",
           "A": "Models are loaded once and cached; a missing model file is reported as models_unavailable.",
           "controls": "minimal input; model file hashes; honest evaluation",
           "rules": "GDPR Art. 22 (prediction marked as not a decision)",
           "chain": "none", "evidence": "python main.py evaluate --model all; tests: test_ml_agent_runs_each_model"}

    def on_predict(self, p, ctx):
        from medagent import ml_models
        from medagent.features import load_schema
        if p["feature_names"] != list(load_schema().feature_name):
            raise AgentError(self.NAME, "invalid_features", "Feature names differ from the 517-feature schema.")
        files = [f for f in cia.verify_files([f"{k}.joblib" for k in ("rf", "svm", "gb")]) if f["status"] in ("MODIFIED", "MISSING")]
        if files:
            raise AgentError(self.NAME, "integrity_violation", "Model files changed: " + ", ".join(f"{f['file']} {f['status']}" for f in files))
        vec = pd.DataFrame([[float("nan") if v is None else v for v in p["values"]]], columns=p["feature_names"])
        try:
            preds = ml_models.predict(vec, p["model"])
        except FileNotFoundError as e:
            raise AgentError(self.NAME, "models_unavailable", str(e)) from e
        key = "ensemble" if p["model"] == "all" else p["model"]
        metrics = ml_models.load_metrics()["models"]
        final = preds[key] | {
            "meaning": "Most likely body-system group of the main diagnosis among hospital patients. It is not a diagnosis.",
            "test_accuracy": metrics[key]["test"]["accuracy"], "test_accuracy_user_style_input": metrics[key]["test_user_style_input"]["accuracy"],
            "baseline_accuracy": metrics["dummy"]["test"]["accuracy"],
            "reliability": "LOW - the model has only a few of its 517 inputs and was trained on 275 hospital admissions"}
        return {"predictions": preds, "final_prediction": final}

    def summary(self, kind, out):
        f = out["final_prediction"]
        return f"{f['model']}: {f['prediction']} ({f['confidence_uncalibrated']:.0%}, uncalibrated; test accuracy {f['test_accuracy']:.0%})"


# ================================================================== Agent 7
class KnowledgeBaseAgent(Agent):
    NAME, TITLE = "knowledge_base", "7. Medical Knowledge Base Agent"
    RESPONSIBILITY = ("Searches the formulary chosen by the governance agent (DRAP Pakistan: active registrations only; "
                      "or international openFDA when governance is off) and returns medicine references with sources.")
    RECEIVES = {"kb.search": {"from": ["nlp", "governance"], "input": "symptom concepts, safety signals, formulary decision (no prediction, no text)",
                              # extra=False: a message that also carries the text or a prediction is REJECTED (least data)
                              "schema": obj(["extraction", "emergency_alerts", "allergies", "formulary", "jurisdiction"],
                                            {"extraction": EXTRACTION, "emergency_alerts": ARR(), "allergies": ARR(),
                                             "formulary": {"enum": ["pakistan_drap", "international_openfda"]}, "jurisdiction": STR,
                                             "require_registration_status": NULLABLE(STR)}, extra=False)}}
    RETURNS = {"kb.search": {"to": ["governance (release check)", "reporting"], "output": "medicine options with registration numbers and source URLs, withheld medicines",
                             "schema": obj(["medicines", "jurisdiction"], {"medicines": obj(["formulary", "options", "withheld", "not_covered"])})}}
    CIA = {"C": "Receives concepts and the formulary decision only; does not receive the text or the prediction.",
           "I": "Uses only the formulary decided by the policy; knowledge-base files are in the SHA-256 manifest; every product carries its registration number and source URL.",
           "A": "Runs in parallel with mapping and ML; a missing knowledge base is reported, never replaced with invented data.",
           "controls": "least data; formulary from policy; source references; file hashes",
           "rules": "JURISDICTION-FORMULARY (DRAP active status)",
           "chain": "the formulary comes from the policy verified on chain",
           "evidence": "governance release check 'medicine list comes from the formulary chosen by the policy'; test_kb_agent_never_receives_prediction"}

    def on_search(self, p, ctx):
        from medagent import medicine_kb, pipeline
        from medagent.mimic_mapping import cohort_use
        bad = [f for f in cia.verify_files([f"{p['formulary']}.json"]) if f["status"] in ("MODIFIED", "MISSING")]
        if bad:
            raise AgentError(self.NAME, "integrity_violation", f"Knowledge base {p['formulary']} {bad[0]['status']}")
        meds = pipeline.withhold_allergies(medicine_kb.select(p["extraction"], p["formulary"], p.get("require_registration_status"),
                                                              p["emergency_alerts"]), p["allergies"])
        for o in meds["options"]:
            names = {o["generic_name"]} | ({"Paracetamol", "Acetaminophen"} if o["generic_name"] in ("Paracetamol", "Acetaminophen") else set())
            o["mimic_demo_admissions_with_drug"] = cohort_use(names)
        ctx.cia("C", self.NAME, "least data", "received concepts and formulary only (no text, no prediction)")
        return {"medicines": meds, "jurisdiction": p["jurisdiction"]}

    def summary(self, kind, out):
        m = out["medicines"]
        return m["blocked"] or f"{len(m['options'])} medicine(s) from '{m['formulary']}', {len(m['withheld'])} withheld"


# ================================================================== Agent 8
class ReportingAgent(Agent):
    NAME, TITLE = "reporting", "8. Final Reporting Agent"
    RESPONSIBILITY = "Combines prediction, governance decision, audit record, medicine references and safety warnings into the final report and the CSV/HTML/JSON outputs."
    RECEIVES = {"report.build": {"from": ["user_interaction", "governance", "blockchain", "nlp", "feature_mapping", "ml", "knowledge_base"],
                                 "input": "outputs of all agents (or the block reason)", "schema": obj(["status", "input_text_redacted"])}}
    RETURNS = {"report.build": {"to": ["user_interaction"], "output": "final result JSON (same format as before the change)",
                                "schema": obj(["result"], {"result": obj(["processing_id", "status", "disclaimer"])})}}
    CIA = {"C": "Stores only the redacted text; CSV files hold no free text; the report is labelled educational.",
           "I": "Adds the disclaimer, the governance status as verified (never claims 'verified' when it was not) and the measured accuracy.",
           "A": "Produces a report even when the audit could not be written, and says so.",
           "controls": "redacted storage; disclaimer; honest status", "rules": "GDPR Art. 22 notice; HIPAA 164.514(b)",
           "chain": "includes the policy txid and the audit txid", "evidence": "data/reports/<processing_id>.json and .html"}

    def on_build(self, p, ctx):
        from medagent import pipeline
        r = {"processing_id": ctx.processing_id, "timestamp": now(), "disclaimer": pipeline.DISCLAIMER, "governance_enabled": ctx.governance_on,
             "status": p["status"], "input_text": p["input_text_redacted"]}
        pre = p.get("governance")
        if pre:
            r["governance"] = pre["policy_meta"] | {"check": pre["check"], "rules": pre["rules"], "notices": pre["notices"],
                                                    "audit_txid": (p.get("audit") or {}).get("txid"),
                                                    "audit_verified_on_chain": (p.get("audit") or {}).get("verified_on_chain", False)}
        elif ctx.governance_on is False:
            r["governance"] = None
        if p["status"] == "blocked":
            return {"result": r | {"block_reason": p["block_reason"]}}
        ex, meds, safety = p["nlp"]["extraction"], p["kb"]["medicines"], p["nlp"]["safety"]
        r |= {"extraction": ex, "features": p["nlp"]["features"], "mimic_mapping": p["mapping"]["mimic_mapping"],
              "mapping_failures": p["mapping"]["mapping_failures"], "predictions": p["ml"]["predictions"],
              "final_prediction": p["ml"]["final_prediction"], "emergency_alerts": safety["emergency_alerts"], "allergies": safety["allergies"],
              "jurisdiction": p["kb"]["jurisdiction"], "medicines": meds,
              "missing_information": [x for x in pipeline._missing(ex) if x != "allergies" or not safety["allergies"]],
              "recommendation": pipeline._advice(ex, safety["emergency_alerts"], meds)}
        if pre and p.get("release"):
            r["governance"]["release_checks"] = p["release"]["checks"]
        if ctx.save:
            try:
                pipeline._store(r)
            except OSError as e:
                ctx.cia("A", self.NAME, "CSV/report storage", f"DEGRADED: {e}")
                r["storage_warning"] = f"Result not saved: {e}"
        return {"result": r}

    def summary(self, kind, out):
        return f"report prepared ({out['result']['status']})"


AGENTS = {a.NAME: a for a in (UserInteractionAgent(), NLPAgent(), FeatureMappingAgent(), MLAgent(), GovernanceAgent(),
                              BlockchainAgent(), KnowledgeBaseAgent(), ReportingAgent())}


# ================================================================== governance <-> blockchain: the 10 policy steps
def policy_lifecycle(chain=None, publish=False, jurisdiction=None):
    """The blockchain agent's policy cycle, run together with the governance agent (used by the CLI and the API).

      1 read governance JSON      2 validate its structure        3 calculate SHA-256
      4 publish to the stream     5 retrieve the latest record    6 verify the retrieved hash
      7 check the version         8 return the results            9 record the transaction id
      10 auditable history (hash chain over all versions)

    Inputs: a MultiChain client, publish=True to run policy-update first (a new version is written only when a rule
    or an official text changed), and an optional jurisdiction (PK or US). Output: {"ok", "steps": [...], "policy_version", "txid"}.
    Nothing here contains health data. Errors are reported as failed steps, not raised (except an invalid jurisdiction).
    """
    from medagent import governance
    from medagent.messages import errors
    from medagent.multichain_client import ChainError, MultiChainClient
    from medagent.utils import read_json
    chain, steps = chain or MultiChainClient(), []

    def step(n, name, ok, detail):
        steps.append({"step": n, "name": name, "ok": ok, "detail": detail})
        return ok

    local = read_json(governance.CURRENT)
    step(1, "read governance JSON", local is not None, str(governance.CURRENT) if local else "governance_rules.json missing")
    rules = (local or {}).get("rules")
    problems = errors(POLICY, local or {}) + [f"rule {r.get('rule_id')}: missing {k}" for r in (rules if isinstance(rules, list) else [])
                                              if isinstance(r, dict) for k in ("regulation", "parameters", "verification_status") if k not in r]
    step(2, "validate structure", not problems, "policy and all rules have the required fields" if not problems else "; ".join(problems[:4]))
    computed = governance.policy_hash(local) if isinstance(local, dict) else None
    step(3, "calculate SHA-256", bool(local) and computed == local.get("policy_hash"),
         f"computed {computed[:16]}... stored {str((local or {}).get('policy_hash'))[:16]}..." if local else "no file")
    txid = None
    try:
        if publish:
            u = governance.update_policy(jurisdiction, chain=chain)
            txid = u["txid"]
            step(4, "publish policy record", True, (f"NEW version {u['policy']['policy_version']} published, txid {txid[:16]}..." if u["changed"]
                                                    else f"no relevant change - version {u['policy']['policy_version']} stays valid (nothing published)"))
        else:
            step(4, "publish policy record", True, "not requested (add --publish)")
        items = chain.items(config.POLICY_STREAM, config.POLICY_KEY, 1000)
        latest = items[-1] if items else None
        step(5, "retrieve latest published record", latest is not None,
             f"stream {config.POLICY_STREAM}, key {config.POLICY_KEY}, {len(items)} version(s), confirmations {latest['confirmations']}" if latest else "stream empty")
        p = latest["json"]
        step(6, "verify retrieved hash", governance.policy_hash(p) == p["policy_hash"] == (read_json(governance.CURRENT) or {}).get("policy_hash"),
             f"chain {p['policy_hash'][:16]}... = recomputed {governance.policy_hash(p)[:16]}... = local file")
        ledger = read_json(governance.LEDGER, {"versions": []})
        newest = max((v["version"] for v in ledger["versions"]), default=None)
        step(7, "check policy version", p["policy_version"] == newest == (read_json(governance.CURRENT) or {}).get("policy_version"),
             f"chain v{p['policy_version']}, ledger v{newest}, local file v{(read_json(governance.CURRENT) or {}).get('policy_version')}")
        record = next((v for v in ledger["versions"] if v["version"] == p["policy_version"]), {})
        txid = latest["txid"]
        step(9, "record transaction id", record.get("txid") == txid, f"txid {txid[:16]}... {'matches' if record.get('txid') == txid else 'DIFFERS FROM'} the ledger")
        broken = [f"v{b['json']['policy_version']}" for a, b in zip(items, items[1:]) if b["json"]["previous_policy_hash"] != a["json"]["policy_hash"]]
        step(10, "auditable history", not broken, f"{len(items)} versions, each linked to the previous hash" if not broken
             else "hash chain broken at " + ", ".join(broken))
    except (ChainError, governance.PolicyError, KeyError, TypeError) as e:
        step(5, "retrieve latest published record", False, f"MultiChain unavailable or record unreadable: {e}")
    ok = all(s["ok"] for s in steps)
    step(8, "return results to the orchestrator", True, "all checks passed" if ok else "at least one check FAILED")
    steps.sort(key=lambda s: s["step"])
    return {"ok": ok, "steps": steps, "policy_version": (local or {}).get("policy_version"), "txid": txid, "checked_at": now()}
