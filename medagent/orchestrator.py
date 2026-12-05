"""
orchestrator.py - the central AI Agent Orchestrator.

WHAT IT DOES
  The orchestrator owns the request. It knows the dependency graph of the tasks below, starts every task whose
  dependencies are finished (several at the same time when they are independent), seals the input of each task
  as a JSON message, checks the agent's answer against the agent's output schema, and forwards the result to the
  next agents. Every message, retry, skip, timeout and error is written to the collaboration log.

DEPENDENCY GRAPH (governance ON)
                 +--> blockchain.verify_policy --+            (policy checked BEFORE any clinical data is touched)
  USER -> user --+                               +--> governance.pre_check --> nlp.extract --+--> mapping --> ml --+
                 +--> nlp.prepare (load BioBERT, no data) ----------------------^             |                    +--> governance.release_check
                                                                                              +--> knowledge_base -+          |
                                                                       reporting <-- blockchain.record_audit <----------------+
                                                                           |
                                                                       user.deliver --> USER
  Parallel: policy verification || BioBERT loading;   mapping -> ML || knowledge base search.
  Governance OFF: the policy, governance and audit tasks are skipped (and logged as skipped).

FAILURE RULES (per task)
  stop      a critical agent failed: the request ends with status "failed" and a clear error (never a made-up answer)
  block     no trustworthy policy: the request ends with status "blocked" (fail-closed governance)
  continue  the audit could not be written: the answer is given and says "not recorded"
  Invalid user input is raised as ValueError, exactly as before the change.
"""
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import config
from medagent import messages
from medagent.agents import AGENTS, AgentError
from medagent.utils import canonical_json, get_logger, new_processing_id, now, read_json, sha256, write_json

log = get_logger("orchestrator")
COLLAB_DIR = config.DATA / "collaboration"
COLLAB_DIR.mkdir(parents=True, exist_ok=True)
RESOLVED = {"done", "skipped", "blocked", "failed_continue"}


class RequestContext:
    """Shared, thread-safe context of ONE request: ids, settings, agent outputs, collaboration log and CIA events.

    Agents never read each other's outputs from here; they get only what the orchestrator puts into their message.
    """

    def __init__(self, request, governance_on, model, save, chain, session_id):
        from medagent.multichain_client import MultiChainClient
        self.processing_id, self.request, self.session_id = new_processing_id(), request, session_id
        self.governance_on, self.model, self.save = governance_on, model, save
        self.chain = chain or MultiChainClient()
        self.retry_wait = config.RETRY_WAIT
        self.outputs, self.state, self.sent_keys = {}, {}, {}
        self.log, self.events, self.block_reason = [], [], None
        self._lock, self._t0 = threading.Lock(), time.perf_counter()

    def cia(self, prop, agent, control, result):
        """Record that a Confidentiality (C), Integrity (I) or Availability (A) control was applied, and its outcome."""
        with self._lock:
            self.events.append({"property": prop, "agent": agent, "control": control, "result": result})

    def record(self, **entry):
        """Append one line to the collaboration log (no free text, no identifiers)."""
        with self._lock:
            entry = {"seq": len(self.log) + 1, "t_ms": round((time.perf_counter() - self._t0) * 1000)} | entry
            self.log.append(entry)
        log.info("%s %s -> %s %s %s %s", self.processing_id, entry.get("from"), entry.get("to"), entry.get("message_type"),
                 entry.get("status"), entry.get("summary") or entry.get("detail") or "")
        return entry

    def log_hash(self):
        """SHA-256 of the collaboration log so far, and its length (this hash goes on chain with the audit entry)."""
        with self._lock:
            return sha256(canonical_json(self.log)), len(self.log)


class Task:
    """One step of the graph: which agent, which message type, who is the sender of the information, what it needs."""

    def __init__(self, name, agent, kind, sender, depends, build, when=None, on_fail="stop"):
        self.name, self.agent, self.kind, self.sender, self.depends = name, agent, kind, sender, depends
        self.build, self.when, self.on_fail = build, when, on_fail


class Orchestrator:
    def __init__(self, chain=None, max_workers=4):
        self.chain, self.max_workers = chain, max_workers

    # ------------------------------------------------------------ the graph
    def plan(self, ctx):
        """Build the task graph for one request. Each `build` decides exactly which fields an agent receives."""
        on, out = ctx.governance_on, ctx.outputs

        def gov(reason="governance is switched off"):
            return True if on else reason

        def allowed():
            if not on:
                return True
            if ctx.state.get("governance_pre") != "done":
                return "no governance decision (policy unavailable)"
            return True if out["governance_pre"]["allowed"] else "request blocked by the governance rules"

        def pre_policy():
            return gov() if gov() is not True else (True if ctx.state.get("policy") == "done" else "policy unavailable")

        def nlp_input():
            req = out["governance_pre"]["request"] if on else out["user"]["request"]      # ON: the CLEANED request
            return {k: req.get(k) for k in ("text", "age", "gender", "history")}

        def kb_input():
            # Least data: concepts, safety signals and the formulary decision. No text, no prediction.
            if on:
                f = out["governance_pre"]["formulary"]
                formulary, jurisdiction, need = f["formulary"], f["jurisdiction"], f["require_registration_status"]
            else:
                formulary, jurisdiction, need = "international_openfda", "none (international reference)", None
            s = out["nlp"]["safety"]
            return {"extraction": out["nlp"]["extraction"], "emergency_alerts": s["emergency_alerts"], "allergies": s["allergies"],
                    "formulary": formulary, "jurisdiction": jurisdiction, "require_registration_status": need}

        def pre_summary():
            p = out["governance_pre"]
            return {k: p[k] for k in ("policy_meta", "rules", "formulary", "notices", "check")}

        def release_input():
            log_hash, n = ctx.log_hash()
            ctx.audit_log_entries = n
            f = out["ml"]["final_prediction"]
            return {"pre": pre_summary(), "final_prediction": {"model": f["model"], "prediction": f["prediction"]},
                    "kb_formulary": out["kb"]["medicines"]["formulary"],
                    "kb_received_prediction": bool({"predictions", "final_prediction"} & set(ctx.sent_keys.get("kb", ()))),
                    "agents_completed": sorted({a for t, a in ctx.agent_of.items() if ctx.state.get(t) == "done"}),
                    "collaboration_log_sha256": log_hash}

        def audit_when():
            if not on:
                return "governance is switched off"
            if ctx.state.get("governance_release") == "done" or (ctx.state.get("governance_pre") == "done" and not out["governance_pre"]["allowed"]):
                return True
            return "nothing to audit (no governance decision)"

        def audit_input():
            src = out["governance_release"] if ctx.state.get("governance_release") == "done" else out["governance_pre"]
            return {"entry": src["audit_entry"]}

        def report_input():
            blocked = ctx.block_reason or (on and ctx.state.get("governance_pre") == "done" and not out["governance_pre"]["allowed"])
            p = {"status": "blocked" if blocked else "completed", "input_text_redacted": out["user"]["input_text_redacted"],
                 "governance": pre_summary() if ctx.state.get("governance_pre") == "done" else None, "audit": out.get("audit")}
            if blocked:
                return p | {"block_reason": ctx.block_reason or out["governance_pre"]["block_reason"]}
            return p | {k: out.get(t) for k, t in (("nlp", "nlp"), ("mapping", "mapping"), ("ml", "ml"), ("kb", "kb"), ("release", "governance_release"))}

        tasks = [
            Task("user", "user_interaction", "user.request", "USER", [], lambda: {"request": ctx.request, "session_id": ctx.session_id}),
            Task("policy", "blockchain", "blockchain.verify_policy", "governance", [], lambda: {}, gov, on_fail="block"),
            Task("nlp_prepare", "nlp", "nlp.prepare", "orchestrator", [], lambda: {}),
            Task("governance_pre", "governance", "governance.pre_check", "user_interaction", ["user", "policy"],
                 lambda: {"request": out["user"]["request"], "policy": out["policy"]["policy"], "check": out["policy"]["check"]}, pre_policy),
            Task("nlp", "nlp", "nlp.extract", "governance" if on else "user_interaction", ["user", "governance_pre", "nlp_prepare"], nlp_input, allowed),
            Task("mapping", "feature_mapping", "mapping.map", "nlp", ["nlp"],
                 lambda: {"extraction": out["nlp"]["extraction"], "vector": out["nlp"]["features"]["vector"], "save": ctx.save}, allowed),
            Task("ml", "ml", "ml.predict", "feature_mapping", ["mapping"], lambda: out["mapping"]["ml_input"] | {"model": ctx.model}, allowed),
            Task("kb", "knowledge_base", "kb.search", "governance" if on else "nlp", ["nlp", "governance_pre"], kb_input, allowed),
            Task("governance_release", "governance", "governance.release_check", "ml", ["ml", "kb"], release_input,
                 lambda: gov() if gov() is not True else allowed()),
            Task("audit", "blockchain", "blockchain.record_audit", "governance", ["governance_pre", "governance_release"], audit_input,
                 audit_when, on_fail="continue"),
            Task("report", "reporting", "report.build", "orchestrator", ["user", "audit", "kb", "ml", "mapping", "governance_pre", "policy"], report_input),
            Task("deliver", "user_interaction", "user.deliver", "reporting", ["report"],
                 lambda: {"processing_id": ctx.processing_id, "status": out["report"]["result"]["status"]}),
        ]
        ctx.agent_of = {t.name: t.agent for t in tasks}
        return tasks

    # ------------------------------------------------------------ one message to one agent
    def _execute(self, task, payload, ctx, attempt):
        """Runs in a worker thread: seal -> verify -> agent -> verify the answer. Returns (reply message, milliseconds)."""
        agent = AGENTS[task.agent]
        msg = messages.make(ctx.processing_id, task.sender, agent.NAME, task.kind, payload)
        ctx.sent_keys[task.name] = list(msg["payload"])
        ctx.record(**{"from": task.sender, "to": agent.NAME, "message_type": task.kind, "message_id": msg["message_id"],
                      "payload_sha256": msg["payload_sha256"], "status": "sent", "attempt": attempt, "routed_by": "orchestrator"})
        try:
            body = messages.verify(msg, agent.NAME, agent.RECEIVES[task.kind]["schema"])   # receiver-side validation
        except messages.MessageError as e:
            raise AgentError(agent.NAME, "invalid_message", str(e)) from e
        t = time.perf_counter()
        result = agent.handle(task.kind, body, ctx)
        reply = messages.make(ctx.processing_id, agent.NAME, "orchestrator", task.kind + ".result", result)
        try:
            messages.verify(reply, "orchestrator", agent.RETURNS[task.kind]["schema"])     # response validation
        except messages.MessageError as e:
            raise AgentError(agent.NAME, "invalid_response", str(e)) from e
        return reply, round((time.perf_counter() - t) * 1000)

    # ------------------------------------------------------------ run the graph
    def run(self, request, governance_on=True, model="all", save=True, session_id=None):
        """Process one request with the collaborating agents.

        Inputs: request {text, age, gender, history, consent, purpose}, governance on/off, model rf|svm|gb|all,
        save (write CSV/report files), optional session id.
        Output: the same result dictionary as before the change, plus `collaboration` (log, its hash, task states)
        and `cia` (the controls applied, grouped by C, I and A). Status: completed, blocked or failed.
        Errors: ValueError for invalid input (as before); every agent error is reported inside the result.
        """
        from medagent import ml_models
        if model not in (*ml_models.NAMES, "all"):
            raise ValueError(f"Unknown model '{model}'")
        ctx = RequestContext(dict(request), governance_on, model, save, self.chain, session_id)
        tasks = {t.name: t for t in self.plan(ctx)}
        pending, running, trace, failure = dict(tasks), {}, [], None
        pool = ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix=ctx.processing_id)
        try:
            while (pending or running) and not failure:
                for name, t in list(pending.items()):                 # start everything whose dependencies are resolved
                    if not all(ctx.state.get(d) in RESOLVED for d in t.depends):
                        continue
                    del pending[name]
                    reason = t.when() if t.when else True
                    if reason is not True:
                        ctx.state[name] = "skipped"
                        ctx.record(**{"from": "orchestrator", "to": t.agent, "message_type": t.kind, "status": "skipped", "detail": reason})
                        trace.append({"agent": AGENTS[t.agent].TITLE, "detail": f"skipped - {reason}", "milliseconds": 0, "status": "skipped"})
                        continue
                    running[pool.submit(self._execute, t, t.build(), ctx, 1)] = (t, time.perf_counter(), 1)
                if not running:
                    if pending:                                      # cannot happen with a correct graph; never hang
                        failure = AgentError("orchestrator", "dependency_error", f"unresolvable tasks: {', '.join(pending)}")
                    break
                done, _ = wait(list(running), timeout=0.25, return_when=FIRST_COMPLETED)
                for fut in done:
                    t, started, attempt = running.pop(fut)
                    try:
                        reply, ms = fut.result()
                    except Exception as e:                           # every error is reported, none is swallowed
                        failure = self._failed(ctx, t, e, attempt, pool, running, trace)
                        continue
                    ctx.outputs[t.name], ctx.state[t.name] = reply["payload"], "done"
                    summary = AGENTS[t.agent].summary(t.kind, reply["payload"])
                    ctx.record(**{"from": t.agent, "to": "orchestrator", "message_type": reply["message_type"], "message_id": reply["message_id"],
                                  "payload_sha256": reply["payload_sha256"], "status": "completed", "ms": ms, "summary": summary})
                    trace.append({"agent": AGENTS[t.agent].TITLE, "detail": summary, "milliseconds": ms, "status": "completed"})
                for fut, (t, started, attempt) in list(running.items()):   # time limits
                    if time.perf_counter() - started > AGENTS[t.agent].TIMEOUT:
                        running.pop(fut)
                        fut.cancel()
                        failure = failure or self._failed(ctx, t, AgentError(t.agent, "timeout", f"no answer within {AGENTS[t.agent].TIMEOUT} s",
                                                                             transient=True), attempt, pool, running, trace)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        if isinstance(failure, AgentError) and failure.agent == "user_interaction" and failure.code in ("invalid_input", "invalid_message"):
            raise ValueError(str(failure))
        for name, t in pending.items():
            ctx.state[name] = "cancelled"
            ctx.record(**{"from": "orchestrator", "to": t.agent, "message_type": t.kind, "status": "cancelled",
                          "detail": "not started because an earlier agent failed"})
        return self._finish(ctx, trace, failure)

    def _failed(self, ctx, t, error, attempt, pool, running, trace):
        """Decide what an agent error means for the request: retry, block, continue or stop. Returns the stopping error or None."""
        agent = AGENTS[t.agent]
        err = error if isinstance(error, AgentError) else AgentError(t.agent, "agent_exception", f"{type(error).__name__}: {error}")
        ctx.record(**{"from": t.agent, "to": "orchestrator", "message_type": t.kind + ".error", "status": "failed",
                      "error": err.as_dict(), "attempt": attempt})
        if err.transient and attempt < agent.RETRIES:
            ctx.cia("A", t.agent, "orchestrator retry", f"attempt {attempt} failed ({err.code}); retrying")
            running[pool.submit(self._execute, t, t.build(), ctx, attempt + 1)] = (t, time.perf_counter(), attempt + 1)
            return None
        trace.append({"agent": agent.TITLE, "detail": f"ERROR {err.code}: {err}", "milliseconds": 0, "status": "failed"})
        if t.on_fail == "block":
            ctx.state[t.name], ctx.block_reason = "blocked", str(err)
            ctx.cia("A", t.agent, "fail-closed governance", f"request blocked: {err}")
            return None
        if t.on_fail == "continue":
            ctx.state[t.name] = "failed_continue"
            ctx.cia("A", t.agent, "graceful degradation", f"{err.code}: answer continues without this step")
            return None
        ctx.state[t.name] = "failed"
        return err

    # ------------------------------------------------------------ result and log
    def _finish(self, ctx, trace, failure):
        out = ctx.outputs
        if failure:
            result = {"processing_id": ctx.processing_id, "timestamp": now(), "disclaimer": _disclaimer(), "governance_enabled": ctx.governance_on,
                      "status": "failed", "input_text": (out.get("user") or {}).get("input_text_redacted", ""), "error": failure.as_dict()}
            ctx.record(**{"from": "orchestrator", "to": "USER", "message_type": "error", "status": "failed", "error": failure.as_dict()})
        else:
            result = out["report"]["result"]
            ctx.record(**{"from": "user_interaction", "to": "USER", "message_type": "final_result", "status": result["status"]})
        log_hash, _ = ctx.log_hash()
        result["trace"] = trace
        result["collaboration"] = {"log": ctx.log, "log_sha256": log_hash, "tasks": dict(ctx.state),
                                   "audit_log_entries": getattr(ctx, "audit_log_entries", None)}
        result["cia"] = {p: [e for e in ctx.events if e["property"] == k] for k, p in (("C", "confidentiality"), ("I", "integrity"), ("A", "availability"))}
        if ctx.save:
            write_json(COLLAB_DIR / f"{ctx.processing_id}.json", {"processing_id": ctx.processing_id, "session_id": ctx.session_id,
                                                                   "governance_enabled": ctx.governance_on, "status": result["status"],
                                                                   **result["collaboration"], "cia": result["cia"]})
            if result["status"] == "completed" and (config.REPORTS / f"{ctx.processing_id}.json").exists():
                write_json(config.REPORTS / f"{ctx.processing_id}.json", result)
        return result


def _disclaimer():
    from medagent.pipeline import DISCLAIMER
    return DISCLAIMER


def contracts():
    """The contract of every agent (for `python main.py agents`, the API and the documentation)."""
    return [a.contract() for a in AGENTS.values()]


def latest_log():
    """Path of the newest collaboration log, or None."""
    files = sorted(COLLAB_DIR.glob("PROC-*.json"), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def verify_collaboration(processing_id, chain=None):
    """Integrity of an off-chain collaboration log: recompute the SHA-256 of the part that was sealed in the
    on-chain audit entry and compare. Output: dict with both hashes and 'match'."""
    from medagent.multichain_client import MultiChainClient
    data = read_json(COLLAB_DIR / f"{processing_id}.json")
    if not data:
        raise FileNotFoundError(f"No collaboration log for {processing_id}")
    n = data.get("audit_log_entries")
    if not n:
        return {"processing_id": processing_id, "match": None, "detail": "this request has no release audit entry (governance off or blocked)"}
    local = sha256(canonical_json(data["log"][:n]))
    items = (chain or MultiChainClient()).rpc("liststreamkeyitems", config.AUDIT_STREAM, processing_id, False, 10)
    onchain = next((i["data"]["json"].get("collaboration_log_sha256") for i in reversed(items)
                    if isinstance(i.get("data"), dict) and i["data"].get("json", {}).get("stage") == "release"), None)
    return {"processing_id": processing_id, "entries_sealed": n, "local_sha256": local, "onchain_sha256": onchain,
            "match": onchain is not None and onchain == local}
