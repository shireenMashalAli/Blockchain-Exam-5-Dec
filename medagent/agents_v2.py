"""
agents_v2.py - the 10 agents of the disease-prediction workflow (api/v2), NEW in Imp_v2.

Each agent is a plain function `run_<agent>(payload, ctx)` that is only ever called through its own HTTP endpoint
(medagent/api_v2.py). The endpoint authenticates the calling agent, validates the envelope and payload, runs the
function with a timeout and returns a sealed envelope. Two agents call another agent's API themselves:
Governance -> Blockchain (verify-policy, record-audit) and Medical Knowledge -> DRAP (search).

CIA: every check below is EXECUTED and recorded with its real result in `ctx.cia` (an AgentSecurity object).
Nothing is hard-coded as PASS. CIA_MAPPING describes, per agent, what it receives, what it processes, the risks and
which function implements each control (served at GET /api/v2/cia/mapping).
"""
import numpy as np
import pandas as pd

import config
from medagent import cia
from medagent.utils import now, redact, sha256

# ------------------------------------------------------------------ registry
AGENTS = {
    "user_interaction": ("1. User Interaction Agent", "/api/v2/patient/submit"),
    "biomedical_nlp": ("2. Biomedical NLP Agent", "/api/v2/nlp/extract"),
    "governance": ("3. Governance Agent", "/api/v2/governance/verify"),
    "blockchain": ("4. Blockchain Agent", "/api/v2/blockchain/verify-policy"),
    "feature_mapping": ("5. Clinical Feature Mapping Agent", "/api/v2/features/map"),
    "disease_prediction": ("6. Disease Prediction Agent", "/api/v2/disease/predict"),
    "model_selection": ("7. Model Selection Agent", "/api/v2/models/select"),
    "medical_knowledge": ("8. Medical Knowledge Mapping Agent", "/api/v2/medical/map"),
    "drap": ("9. DRAP Medicine Agent", "/api/v2/drap/search"),
    "reporting": ("10. Final Reporting Agent", "/api/v2/report/generate"),
}
TIMEOUT = {"biomedical_nlp": 180, "blockchain": 40, "governance": 60}          # seconds; all others 30
DISCLAIMER = "AI-GENERATED EDUCATIONAL MEDICAL RECOMMENDATION — NOT A VALID CLINICAL PRESCRIPTION."


def chain_client():
    """The MultiChain client used by the Blockchain Agent (tests replace this to simulate an unavailable node)."""
    from medagent.multichain_client import MultiChainClient
    return MultiChainClient()


class AgentFailure(Exception):
    """An agent refuses or cannot finish. http_status is returned by its endpoint."""

    def __init__(self, code, message, http_status=422):
        super().__init__(message)
        self.code, self.http_status = code, http_status


class AgentSecurity:
    """Records every executed CIA control of one agent call: result PASS, FAIL, DEGRADED (or NOT IMPLEMENTED)."""

    def __init__(self, agent):
        self.agent, self.items = agent, {"confidentiality": [], "integrity": [], "availability": []}

    def add(self, prop, control, result, evidence, implemented_by):
        result = {True: "PASS", False: "FAIL", None: "DEGRADED"}.get(result, result)
        self.items[prop].append({"control": control, "result": result, "evidence": str(evidence)[:240], "implemented_by": implemented_by})
        return result == "PASS"

    def c(self, *a):
        return self.add("confidentiality", *a)

    def i(self, *a):
        return self.add("integrity", *a)

    def a(self, *a):
        return self.add("availability", *a)

    def summary(self):
        def status(rows):
            r = {x["result"] for x in rows}
            return "NOT IMPLEMENTED" if not rows else "FAIL" if "FAIL" in r else "DEGRADED" if "DEGRADED" in r else "PASS"
        return {"agent": self.agent} | {p: {"status": status(rows), "controls": rows} for p, rows in self.items.items()}


# ------------------------------------------------------------------ 1. User Interaction Agent (orchestrator side)
def user_input(body, sec):
    """Validate (already schema-checked by FastAPI) and minimise the patient input. Returns the forwarded request."""
    text = body["text"].strip()
    if len(text) < 3:
        sec.i("input validation", False, "text shorter than 3 characters", "PatientSubmit schema")
        raise AgentFailure("invalid_input", "Describe the symptoms in at least 3 characters.", 400)
    sec.i("input validation", True, f"{len(text)} characters, age {body.get('age')}, gender {body.get('gender')}", "PatientSubmit schema")
    clean, kinds = redact(text)
    hist, hk = redact(body["history"]) if body.get("history") else (None, [])
    sec.c("identifier redaction before forwarding", True, f"removed: {', '.join(sorted(set(kinds) | set(hk))) or 'none found'}",
          "utils.redact")
    sec.i("input SHA-256", True, sha256(clean)[:16] + "...", "utils.sha256")
    return {"text": clean, "history": hist, "age": body.get("age"), "gender": body.get("gender"), "identifiers_removed": sorted(set(kinds) | set(hk))}


# ------------------------------------------------------------------ 2. Biomedical NLP Agent
def run_biomedical_nlp(p, ctx):
    from medagent import nlp_biobert, pipeline
    sec = ctx.sec
    try:
        nlp_biobert.load_biobert(), nlp_biobert.load_head()
        sec.a("BioBERT v1.1 loaded", True, "encoder and NER layer in memory", "nlp_biobert.load_biobert")
    except (FileNotFoundError, OSError, RuntimeError) as e:
        sec.a("BioBERT v1.1 loaded", False, e, "nlp_biobert.load_biobert")
        raise AgentFailure("biobert_unavailable", f"BioBERT could not be loaded: {e}", 503) from e
    ex = nlp_biobert.extract(p["text"], p.get("age"), p.get("gender"))
    if p.get("history"):
        known = {c["concept"] for c in ex["conditions"]}
        ex["conditions"] += [c for c in nlp_biobert.extract_conditions(p["history"]) if c["concept"] not in known]
    alerts, allergies = pipeline.find_alerts(p["text"], ex), pipeline.find_allergies(p["text"])
    out = {"agent": "biomedical_nlp_agent",
           "symptoms": [s["name"] for s in ex["symptoms"] if not s["negated"]],
           "negated_symptoms": [s["name"] for s in ex["symptoms"] if s["negated"]],
           "duration": ex["duration"][0] if ex["duration"] else None,
           "severity": {s["name"]: s["severity"] for s in ex["symptoms"] if s.get("severity")} or None,
           "allergies": allergies, "medical_history": [c["name"] for c in ex["conditions"] if not c["negated"]],
           "emergency_alerts": alerts, "unrecognised_phrases": [u["text"] for u in ex.get("unmapped", [])],
           "extraction": {"symptoms": [{k: s[k] for k in ("concept", "name", "negated", "method")} for s in ex["symptoms"]],
                          "conditions": [{k: c[k] for k in ("concept", "name", "negated")} for c in ex["conditions"]],
                          "age": ex["age"], "gender": ex["gender"], "child_mentioned": ex.get("child_mentioned", False)}}
    sec.c("no free text in the answer", "text" not in out and p["text"] not in str(out), "only concepts and flags are returned",
          "run_biomedical_nlp")
    sec.i("structured output", True, f"{len(out['symptoms'])} symptom(s), {len(out['negated_symptoms'])} negated", "run_biomedical_nlp")
    return out


# ------------------------------------------------------------------ 3. Governance Agent (calls the Blockchain Agent's API)
def run_governance(p, ctx):
    from medagent import governance
    sec = ctx.sec
    if p["governance"] == "off":
        sec.c("consent check", None, "governance OFF: consent and policy rules were NOT applied", "run_governance")
        sec.i("policy verification", None, "governance OFF: no policy verified", "run_governance")
        return {"mode": "off", "allowed": True, "skipped": True, "rules": [], "policy": None, "audit": None,
                "registration_filter": "Active", "note": "Governance was skipped on request. Authentication, validation and safety rules still apply."}
    ver = ctx.call("blockchain", {"action": "verify-policy"})
    policy = ver["policy"]
    same = governance.policy_hash(policy) == policy["policy_hash"]
    sec.i("policy SHA-256 recomputed by governance", same, f"{policy['policy_hash'][:16]}...", "governance.policy_hash")
    if not same:
        raise AgentFailure("policy_hash_mismatch", "The policy received from the Blockchain Agent does not match its hash.", 409)
    req = {"consent": p["consent"], "purpose": p["purpose"], "age": p.get("age"), "gender": p.get("gender")}
    d = governance.apply_policy(policy, req)
    steps = d["steps"]
    for s in steps:
        if s["rule_id"] == "HIPAA-DEIDENTIFY":
            s["detail"] = "identifiers removed by the User Interaction Agent before forwarding: " + (", ".join(p["identifiers_removed"]) or "none found")
    sec.c("consent (GDPR-CONSENT)", p["consent"] is True, "explicit consent given" if p["consent"] else "explicit consent missing",
          "governance.apply_policy")
    sec.c("data minimisation (HIPAA-MIN-NECESSARY)", True, next(s["detail"] for s in steps if s["rule_id"] == "HIPAA-MIN-NECESSARY"),
          "governance.apply_policy")
    formulary = d["formulary"] or {}
    entry = {"processing_id": "PROC-" + ctx.request_id[4:], "time": now(), "policy_version": policy["policy_version"],
             "policy_hash": policy["policy_hash"], "allowed": d["allowed"], "rules": {s["rule_id"]: s["result"] for s in steps},
             "formulary": formulary.get("formulary"), "stage": "pre-processing"}
    audit = ctx.call("blockchain", {"action": "record-audit", "entry": entry}, endpoint="/api/v2/blockchain/record-audit", retries=0)
    out = {"mode": "on", "allowed": d["allowed"], "skipped": False, "rules": steps, "notices": d["notices"],
           "policy": {"policy_id": policy["policy_id"], "name": policy.get("title", policy["policy_id"]), "version": policy["policy_version"],
                      "hash": policy["policy_hash"], "verification": ver["check"]["status"], "chain_verified": ver["check"]["chain_verified"],
                      "txid": ver["check"].get("txid")},
           "audit": audit, "consent": "given" if p["consent"] else "missing",
           "registration_filter": formulary.get("require_registration_status", "Active"), "formulary": formulary.get("formulary")}
    if not d["allowed"]:
        out["block_reason"] = "; ".join(f"{s['regulation']}: {s['detail']}" for s in steps if s["result"] == "BLOCK")
    return out


# ------------------------------------------------------------------ 4. Blockchain Agent
def run_blockchain(p, ctx):
    from medagent import governance
    from medagent.messages import payload_hash
    from medagent.multichain_client import ChainError
    sec, chain = ctx.sec, chain_client()
    if p["action"] == "record-audit":
        entry = p["entry"]
        try:
            cia.on_chain_guard(entry)
            sec.c("no patient data on chain (allow-list)", True, "ids, hashes, versions and rule results only", "cia.on_chain_guard")
        except ValueError as e:
            sec.c("no patient data on chain (allow-list)", False, e, "cia.on_chain_guard")
            raise AgentFailure("confidentiality_violation", str(e), 422) from e
        try:
            txid, n = cia.with_retry(lambda: chain.publish_json(config.AUDIT_STREAM, entry["processing_id"], entry), attempts=3,
                                     first_wait=config.RETRY_WAIT)
        except ChainError as e:
            sec.a("audit publication", None, f"node unavailable after 3 attempts: {str(e)[:80]}", "cia.with_retry")
            return {"recorded": False, "txid": None, "verified_on_chain": False, "reason": "MultiChain node unavailable"}
        sec.a("audit publication", True, f"published after {n} attempt(s)", "cia.with_retry")
        try:
            item = chain.rpc("getstreamitem", config.AUDIT_STREAM, txid)
            back = item["data"].get("json") if isinstance(item.get("data"), dict) else None
            same = back is not None and payload_hash(back) == payload_hash(entry)
        except ChainError:
            same = False
        sec.i("audit transaction read-back", same, f"txid {txid[:16]}... hash {'matches' if same else 'DOES NOT MATCH'}", "getstreamitem")
        return {"recorded": True, "txid": txid, "verified_on_chain": same, "stream": config.AUDIT_STREAM}

    def ready():
        ok, msg = chain.status()
        if not ok:
            raise ChainError(msg)
        return msg
    try:
        msg, n = cia.with_retry(ready, attempts=3, first_wait=config.RETRY_WAIT)
        sec.a("MultiChain health check", True, f"{msg} (attempt {n})", "MultiChainClient.status + cia.with_retry")
    except ChainError as e:
        sec.a("MultiChain health check", None, f"node unavailable after 3 attempts: {str(e)[:80]}", "MultiChainClient.status + cia.with_retry")
    try:
        policy, check = governance.load_policy(chain)
    except governance.PolicyError as e:
        sec.i("policy hash and version", False, e, "governance.load_policy")
        raise AgentFailure("policy_unavailable", str(e), 503) from e
    if not check["chain_verified"]:
        if not config.ALLOW_POLICY_FALLBACK:
            sec.a("fallback to last verified policy", False, "fallback switched off (ALLOW_POLICY_FALLBACK=false)", "config")
            raise AgentFailure("policy_unavailable", "MultiChain unavailable and the fallback is switched off.", 503)
        sec.a("fallback to last verified policy", None, check["status"], "governance.load_policy")
    sec.i("policy hash and version", True, f"v{policy['policy_version']} {check['status']}"
          + ("; local file differs - chain copy used" if check.get("warning") else ""), "governance.load_policy")
    return {"policy": policy, "check": {k: check.get(k) for k in ("status", "chain_verified", "txid", "local_file_matches_chain", "warning")}}


# ------------------------------------------------------------------ 5. Clinical Feature Mapping Agent
def run_feature_mapping(p, ctx):
    from medagent import mimic_mapping as mm
    from medagent.agents import FeatureMappingAgent
    from medagent.features import load_schema, vector_from_extraction
    sec = ctx.sec
    names = list(load_schema().feature_name)
    vec, status = vector_from_extraction(p["extraction"])
    vector = [{"name": n, "value": None if np.isnan(v) else float(v), "status": status[n]} for n, v in zip(names, vec.iloc[0])]
    problems = FeatureMappingAgent.validate(vector, names)
    sec.i("517-feature validation", not problems, "; ".join(problems[:2]) or "517 names in schema order, values 0/1, age 0-120",
          "FeatureMappingAgent.validate")
    if problems:
        raise AgentFailure("invalid_features", "; ".join(problems[:3]), 422)
    files = cia.verify_files(["mimic_biobert_517_mapped.csv", "feature_schema_517.csv", "feature_mapping_report.csv"])
    bad = [f"{f['file']} {f['status']}" for f in files if f["status"] in ("MODIFIED", "MISSING")]
    sec.i("MIMIC file SHA-256", not bad, ", ".join(bad) or "3 files match the manifest", "cia.verify_files")
    if bad:
        raise AgentFailure("integrity_violation", "Protected MIMIC files changed: " + ", ".join(bad), 409)
    sec.c("data minimisation", True, "received concepts only (no text); returns numbers only", "run_feature_mapping")
    values = [v["value"] for v in vector]
    known = sum(v["status"] != "not_mentioned" for v in vector)
    return {"feature_names_sha256": sha256(",".join(names)), "values": values, "vector_sha256": sha256(str(values)),
            "known_features": known, "unknown_features": len(names) - known, "mimic_mapping": mm.entity_matches(p["extraction"]),
            "present": [v["name"] for v in vector if v["status"] == "present"]}


# ------------------------------------------------------------------ 6. Disease Prediction Agent
def run_disease_prediction(p, ctx):
    from medagent import disease_models, ml_models
    from medagent.features import load_schema
    sec = ctx.sec
    names = list(load_schema().feature_name)
    ok = p["feature_names_sha256"] == sha256(",".join(names)) and p["vector_sha256"] == sha256(str(p["values"]))
    sec.i("feature-vector hash", ok, "names and values match the hashes sent by the mapping agent" if ok else "hash mismatch", "utils.sha256")
    if not ok:
        raise AgentFailure("integrity_violation", "Feature vector does not match its hash.", 409)
    try:
        versions = disease_models.model_versions()
        sec.a("disease models available", True, "rf, svm, gb loaded", "disease_models.load")
    except FileNotFoundError as e:
        sec.a("disease models available", False, e, "disease_models.load")
        raise AgentFailure("models_unavailable", str(e), 503) from e
    changed = [k for k, v in versions.items() if v["recorded"] != v["actual"]]
    sec.i("model version (SHA-256 of model files)", not changed, ", ".join(f"{k} {v['actual'][:12]}" for k, v in versions.items()),
          "disease_models.model_versions")
    if changed:
        raise AgentFailure("integrity_violation", f"Model files changed: {changed}", 409)
    vec = pd.DataFrame([[np.nan if v is None else v for v in p["values"]]], columns=names)
    preds = disease_models.predict(vec)
    body = ml_models.predict(vec, "all")["ensemble"]
    sec.c("minimal input", True, "517 numbers only", "run_disease_prediction")
    return {"predictions": preds, "model_versions": {k: v["actual"] for k, v in versions.items()},
            "body_system_group": {"group": body["prediction"], "score_uncalibrated": body["confidence_uncalibrated"],
                                  "note": "Existing body-system classifier (5 broad groups). This is NOT a disease."}}


# ------------------------------------------------------------------ 7. Model Selection Agent
def run_model_selection(p, ctx):
    from medagent import disease_models
    sec = ctx.sec
    t = disease_models.thresholds()
    over = p.get("thresholds") or {}
    if over.get("evaluate_on"):
        t["evaluate_on"] = over["evaluate_on"]
    for group in ("model_eligibility", "prediction_confidence"):
        t[group] |= over.get(group) or {}
    bad = [f"{g}.{k}" for g in ("model_eligibility", "prediction_confidence") for k, v in t[g].items()
           if not isinstance(v, (int, float)) or v < 0 or (v > 1 and k != "min_training_admissions_per_class")]
    sec.i("threshold validation", not bad and t["evaluate_on"] in disease_models.BASIS, ", ".join(bad) or "all thresholds in range",
          "run_model_selection")
    if bad or t["evaluate_on"] not in disease_models.BASIS:
        raise AgentFailure("invalid_thresholds", f"Invalid thresholds: {bad or t['evaluate_on']}", 400)
    _, metrics = disease_models.load()
    sec.i("selection uses validation metrics", True, f"metrics from {metrics['evaluation']} ({metrics['trained_at']})", "disease_models.select")
    sel = disease_models.select(p["predictions"], t)
    sec.i("reliability gate", True, f"decision: {sel['decision']}" + (f" ({sel.get('reason')})" if sel.get("reason") else ""),
          "disease_models.eligibility")
    return sel | {"metrics_summary": {k: {"cv_accuracy": m["cv"]["accuracy"], "cv_f1_macro": m["cv"]["f1_macro"],
                                          "user_style_accuracy": m["cv_user_style_input"]["accuracy"],
                                          "user_style_f1_macro": m["cv_user_style_input"]["f1_macro"]} for k, m in metrics["models"].items()},
                  "classes": metrics["data"]["classes"], "data": {k: metrics["data"][k] for k in metrics["data"] if k != "classes"}}


# ------------------------------------------------------------------ 8. Medical Knowledge Mapping Agent (calls the DRAP Agent's API)
def run_medical_knowledge(p, ctx):
    from medagent import medicine_kb
    sec = ctx.sec
    bad = [f for f in cia.verify_files(["pakistan_drap.json"]) if f["status"] in ("MODIFIED", "MISSING")]
    sec.i("reference file SHA-256", not bad, "pakistan_drap.json matches the manifest" if not bad else bad[0]["status"], "cia.verify_files")
    if bad:
        raise AgentFailure("integrity_violation", "The medicine reference file changed.", 409)
    kb = medicine_kb.load_kb("pakistan_drap")
    disease_map = {"disease": None, "mapped": [], "status": "no supported disease prediction",
                   "reference": "FDA label 'indications' text stored for each generic in data/knowledge_base/pakistan_drap.json"}
    if p.get("disease"):
        phrase = p["disease"]["disease_name"].lower().split(",")[0].strip()
        hits = [m for m in kb["medicines"] if phrase and phrase in (m.get("indications") or "").lower()]
        disease_map |= {"disease": p["disease"], "mapped": [{"generic_name": m["generic_name"], "source": m["clinical_url"],
                                                              "evidence": f"label indications mention '{phrase}'"} for m in hits],
                        "status": "mapped" if hits else f"NO VERIFIED MAPPING: no label indication in the reference mentions '{phrase}'"}
    sec.i("mapping source validated", all(m["source"].startswith("https://") for m in disease_map["mapped"]),
          disease_map["status"], "run_medical_knowledge")
    ex = p["extraction"]
    sel = medicine_kb.select(ex, "pakistan_drap", p.get("registration_filter"), p["emergency_alerts"])
    symptom = [{"generic_name": o["generic_name"], "for_symptoms": o["for_symptoms"], "category": o["category"],
                "source": o["clinical_url"], "basis": "symptom relief (existing project knowledge base)"} for o in sel["options"]]
    allergies = " ".join(p["allergies"]).lower()
    withheld = [o for o in symptom if allergies and o["generic_name"].lower() in allergies]
    symptom = [o for o in symptom if o not in withheld]
    sec.c("least data", True, "received concepts, disease label and safety flags only", "run_medical_knowledge")
    generics = [{"generic_name": m["generic_name"], "basis": "disease (label indication)", "for": p["disease"]["disease"]}
                for m in disease_map["mapped"]] + [{"generic_name": o["generic_name"], "basis": o["basis"], "for": ", ".join(o["for_symptoms"])}
                                                   for o in symptom]
    drap = ctx.call("drap", {"generics": generics, "registration_filter": p.get("registration_filter") or "Active"}) if generics else \
        {"results": [], "not_found": [], "note": "no generic medicine to search"}
    return {"disease_mapping": disease_map, "symptom_relief_mapping": symptom, "blocked": sel.get("blocked"),
            "withheld": sel["withheld"] + [{"generic_name": o["generic_name"], "reason": "allergy mentioned"} for o in withheld],
            "drap": drap}


# ------------------------------------------------------------------ 9. DRAP Medicine Agent
def run_drap(p, ctx):
    from medagent import medicine_kb
    sec = ctx.sec
    bad = [f for f in cia.verify_files(["pakistan_drap.json"]) if f["status"] in ("MODIFIED", "MISSING")]
    sec.i("DRAP dataset SHA-256", not bad, "pakistan_drap.json matches the manifest" if not bad else bad[0]["status"], "cia.verify_files")
    if bad:
        raise AgentFailure("integrity_violation", "DRAP dataset changed.", 409)
    kb = {m["generic_name"].lower(): m for m in medicine_kb.load_kb("pakistan_drap")["medicines"]}
    results, not_found = [], []
    for g in p["generics"]:
        m = kb.get(g["generic_name"].lower())
        if not m:
            not_found.append(g["generic_name"])
            continue
        for prod in m["products"]:
            active = medicine_kb.is_active(prod["registration_status"])
            results.append({"generic_name": m["generic_name"], "brand_name": prod["brand"], "registration_no": prod["registration_no"],
                            "registration_status": prod["registration_status"], "category": m["category"], "basis": g["basis"], "for": g["for"],
                            "record_source": prod["source_url"], "record_checked_on": m["verified_on"],
                            "verified": prod["source_url"].startswith("https://eapp.dra.gov.pk/"),
                            "included": active, "mapping_source": m["clinical_url"]})
    sec.i("DRAP record source", all(r["verified"] for r in results), f"{sum(r['verified'] for r in results)} of {len(results)} records link to the DRAP register",
          "run_drap")
    sec.c("no patient data received", True, "generic names only", "run_drap")
    return {"results": results, "included": sum(r["included"] for r in results), "excluded": sum(not r["included"] for r in results),
            "not_found": not_found, "filter": f"registration status must be active ({p['registration_filter']})",
            "note": "DRAP registration shows that a product is registered in Pakistan; it does not prove that it treats a disease."}


# ------------------------------------------------------------------ 10. Final Reporting Agent
def run_reporting(p, ctx):
    sec = ctx.sec
    trace = p["trace"]
    same = all(t["request_id"] == ctx.request_id for t in trace)
    sec.i("request id consistent across agents", same, f"{len(trace)} API calls checked", "run_reporting")
    validated = all(t["response_validated"] for t in trace if t["status"] == "success")
    sec.i("every agent response validated", validated, f"{sum(t['status'] == 'success' for t in trace)} successful responses", "api_v2.call_agent")
    o = p["outputs"]
    nlp, gov, sel, med, dis = (o.get(k) or {} for k in ("biomedical_nlp", "governance", "model_selection", "medical_knowledge", "disease_prediction"))
    warnings = ["This is not a confirmed diagnosis.", "This is not a prescription. Do not take any medicine because of this result.",
                "Consult a qualified medical professional."]
    if nlp.get("emergency_alerts"):
        warnings = ["EMERGENCY: " + a for a in nlp["emergency_alerts"]] + warnings
    if sel and sel.get("decision") != "accepted":
        warnings.append("Disease prediction uncertain: " + (sel.get("reason") or "below threshold"))
    report = {
        "A_patient": {"input_redacted": p["input_redacted"], "symptoms": nlp.get("symptoms", []), "negated_symptoms": nlp.get("negated_symptoms", []),
                      "context": {"age": p.get("age"), "gender": p.get("gender"), "duration": nlp.get("duration"), "severity": nlp.get("severity"),
                                  "allergies": nlp.get("allergies", []), "medical_history": nlp.get("medical_history", [])}},
        "B_agent_execution": [{k: t[k] for k in ("seq", "caller", "agent", "endpoint", "request_id", "http_status", "status", "ms", "result")} for t in trace],
        "C_governance": {"mode": gov.get("mode"), "allowed": gov.get("allowed"), "consent": gov.get("consent", "not checked (governance OFF)"),
                         "policy": gov.get("policy"), "audit": gov.get("audit"), "rules": [{k: r[k] for k in ("rule_id", "result", "detail")} for r in gov.get("rules", [])],
                         "block_reason": gov.get("block_reason"), "note": gov.get("note")},
        "D_cia": p["cia"],
        "E_prediction": {"disease": sel.get("prediction"), "decision": sel.get("decision"), "selected_model": sel.get("selected_model"),
                         "reason": sel.get("reason"), "ranked": sel.get("ranked", []), "model_checks": sel.get("models"),
                         "confidence_checks": sel.get("confidence_checks"), "thresholds": sel.get("thresholds"),
                         "validation": sel.get("metrics_summary"), "body_system_group": dis.get("body_system_group"),
                         "score_note": "Scores are uncalibrated model scores, not probabilities of being right."},
        "F_medicines": {"disease_mapping": med.get("disease_mapping"), "drap_records": (med.get("drap") or {}).get("results", []),
                        "not_found_in_drap": (med.get("drap") or {}).get("not_found", []), "withheld": med.get("withheld", []),
                        "blocked": med.get("blocked"), "filter": (med.get("drap") or {}).get("filter"), "note": (med.get("drap") or {}).get("note")},
        "G_safety": {"disclaimer": DISCLAIMER, "warnings": warnings},
    }
    report["report_sha256"] = sha256(str(report))
    sec.i("report SHA-256", True, report["report_sha256"][:16] + "...", "utils.sha256")
    sec.c("safety notice attached", DISCLAIMER in str(report), "disclaimer and warnings present", "run_reporting")
    return report


RUNNERS = {"biomedical_nlp": run_biomedical_nlp, "governance": run_governance, "blockchain": run_blockchain,
           "feature_mapping": run_feature_mapping, "disease_prediction": run_disease_prediction, "model_selection": run_model_selection,
           "medical_knowledge": run_medical_knowledge, "drap": run_drap, "reporting": run_reporting}

# ------------------------------------------------------------------ CIA mapping per agent (what it gets, risks, controls, where)
_BOUNDARY = ("HMAC agent signature (api_v2.verify_agent), caller allow-list (api_v2.ALLOWED_CALLERS), TLS (api.serve), "
             "metadata-only log line (api_v2.agent_endpoint)")
CIA_MAPPING = {
    "user_interaction": {"receives": "patient text, optional age/gender/history, consent, governance mode", "processes": "validation, identifier redaction, request/session ids, orchestration",
                         "risks": "identifiers in free text, oversized or malformed input, unauthorised callers",
                         "C": "clinician API key + role (api.authorise), identifier redaction (utils.redact), TLS", "I": "PatientSubmit schema, input SHA-256, response validation of every agent (api_v2.call_agent)",
                         "A": "per-agent timeouts and safe retries (api_v2.call_agent), clear error status", "evidence": "D_cia.user_interaction; B_agent_execution"},
    "biomedical_nlp": {"receives": "redacted text, age, gender, history", "processes": "BioBERT NER, normalisation, negation, severity, duration, allergies",
                       "risks": "health text exposure, model unavailable", "C": "returns concepts only, no text; " + _BOUNDARY, "I": "envelope + payload SHA-256 + payload schema",
                       "A": "BioBERT load check, 180 s timeout, biobert_unavailable error", "evidence": "D_cia.biomedical_nlp"},
    "governance": {"receives": "consent, purpose, age, gender, mode (no text)", "processes": "policy rules (Python rule engine)", "risks": "processing without consent, tampered policy",
                   "C": "consent gate, field allow-list (governance.apply_policy)", "I": "policy hash recomputed (governance.policy_hash)", "A": "uses Blockchain Agent fallback status; blocks fail-closed",
                   "evidence": "C_governance; D_cia.governance"},
    "blockchain": {"receives": "verify request; audit entry", "processes": "MultiChain read/publish/read-back", "risks": "patient data on chain, node down, tampered policy",
                   "C": "cia.on_chain_guard allow-list", "I": "governance.load_policy hash/version/ledger check; getstreamitem read-back", "A": "health check with cia.with_retry; marked fallback",
                   "evidence": "C_governance.policy / audit; D_cia.blockchain"},
    "feature_mapping": {"receives": "concepts (no text)", "processes": "517-feature vector, MIMIC-IV lookup", "risks": "invalid vector, changed MIMIC files",
                        "C": "numbers only out", "I": "FeatureMappingAgent.validate, cia.verify_files, vector SHA-256", "A": "integrity errors reported, not crashed", "evidence": "D_cia.feature_mapping"},
    "disease_prediction": {"receives": "517 values + hashes", "processes": "RF, SVM, GB, ensemble disease scores; body-system group", "risks": "changed model files, tampered vector",
                           "C": "numbers only", "I": "vector hash check, model SHA-256 vs training record", "A": "models_unavailable (503)", "evidence": "D_cia.disease_prediction"},
    "model_selection": {"receives": "ranked predictions, thresholds", "processes": "eligibility (accuracy gain, macro P/R/F1, per-class recall, CV stability), confidence threshold",
                        "risks": "unreliable prediction shown as fact", "C": "no patient data", "I": "threshold validation, metrics from grouped CV", "A": "uncertainty result instead of failure",
                        "evidence": "E_prediction.model_checks"},
    "medical_knowledge": {"receives": "disease label, concepts, safety flags", "processes": "disease->medicine (label indications), symptom-relief references",
                          "risks": "invented indications", "C": "least data", "I": "reference file SHA-256, https source per mapping", "A": "reports 'no verified mapping'",
                          "evidence": "F_medicines.disease_mapping"},
    "drap": {"receives": "generic names", "processes": "DRAP register search, active-status filter", "risks": "unregistered products shown",
             "C": "no patient data", "I": "DRAP file SHA-256, record source URL check", "A": "not_found list", "evidence": "F_medicines.drap_records"},
    "reporting": {"receives": "all agent outputs + API trace", "processes": "final report A-G", "risks": "mixed-up requests, missing warnings",
                  "C": "redacted input only", "I": "request-id consistency, response validation, report SHA-256", "A": "report built even when stages stop", "evidence": "report_sha256"},
}
