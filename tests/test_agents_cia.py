"""
Tests of the collaborative agents, the CIA controls and the HTTP API.   Run:  python -m pytest -v tests/test_agents_cia.py

They use the real BioBERT files, MIMIC-IV demo data, trained models and the running MultiChain node of Imp_v2.
Every file a test writes goes to a temporary folder (see conftest.py and the fixture below); the real policy is
only read. Negative tests replace one part (node, file, agent answer) with a broken one and check that the
orchestrator REPORTS the problem instead of failing silently or inventing a result.
"""
import json
import shutil
import threading
import time

import pandas as pd
import pytest
import requests

import config
from medagent import agents, api, cia, governance as gov, messages, mimic_mapping as mm, ml_models, nlp_biobert, orchestrator, pipeline
from medagent.multichain_client import ChainError, MultiChainClient
from medagent.utils import sha256

DEMO = {"text": "I have nausea, vomiting, cough and fever.", "consent": True}
ALL_AGENTS = {"user_interaction", "nlp", "feature_mapping", "ml", "governance", "blockchain", "knowledge_base", "reporting"}


class OfflineChain:
    """A node that is switched off."""
    def __getattr__(self, _):
        def fail(*a, **k):
            raise ChainError("MultiChain node is not running")
        return fail


@pytest.fixture(scope="module")
def chain():
    c = MultiChainClient()
    if not c.status()[0]:
        pytest.skip("MultiChain node not running: python main.py chain-start")
    return c


@pytest.fixture(autouse=True)
def private_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(mm, "USER_MAPPED", tmp_path / "user.csv")
    monkeypatch.setattr(pipeline, "PREDICTIONS", tmp_path / "pred.csv")
    monkeypatch.setattr(pipeline, "RESULTS", {True: tmp_path / "on.csv", False: tmp_path / "off.csv"})
    monkeypatch.setattr(pipeline, "FINAL", tmp_path / "final.csv")
    monkeypatch.setattr(config, "REPORTS", tmp_path)
    monkeypatch.setattr(config, "RETRY_WAIT", 0.01)
    return tmp_path


@pytest.fixture(scope="module")
def demo(chain):
    """One complete governed run, shared by the read-only tests below."""
    return pipeline.process(DEMO, True, "all", chain=chain, save=False)


def seq(r, frm, kind, status):
    return next(e["seq"] for e in r["collaboration"]["log"] if e["from"] == frm and e["message_type"].startswith(kind) and e["status"] == status)


# ================================================================== 1. communication between agents
def test_agents_communicate_with_sealed_messages(demo):
    log = demo["collaboration"]["log"]
    sent = [e for e in log if e["status"] == "sent"]
    assert {e["to"] for e in sent} == ALL_AGENTS
    assert all(len(e["payload_sha256"]) == 64 and e["message_id"].startswith("MSG-") for e in sent)
    replies = [e for e in log if e["status"] == "completed" and e["to"] == "orchestrator"]
    assert len(replies) == len(sent)                               # every message was answered and validated
    assert log[0]["from"] == "USER" and log[-1]["to"] == "USER"


def test_orchestrator_respects_dependencies_and_runs_in_parallel(demo):
    # the policy is verified and the governance decision taken BEFORE BioBERT sees clinical data
    assert seq(demo, "blockchain", "blockchain.verify_policy", "completed") < seq(demo, "governance", "nlp.extract", "sent")
    assert seq(demo, "governance", "governance.pre_check", "completed") < seq(demo, "governance", "nlp.extract", "sent")
    # knowledge base search starts before the ML prediction is finished: independent tasks run in parallel
    assert seq(demo, "governance", "kb.search", "sent") < seq(demo, "ml", "ml.predict", "completed")
    assert seq(demo, "ml", "governance.release_check", "sent") > seq(demo, "knowledge_base", "kb.search", "completed")


# ================================================================== 2-5. BioBERT, 517 features, MIMIC mapping, ML
def test_nlp_agent_extracts_symptoms_with_biobert(demo):
    found = {s["concept"] for s in demo["extraction"]["symptoms"] if not s["negated"]}
    assert found == {"nausea", "vomiting", "cough", "fever"}
    assert any("BioBERT" in s["method"] for s in demo["extraction"]["symptoms"])


def test_nlp_agent_builds_517_features(demo):
    f = demo["features"]
    assert f["dimension"] == len(f["vector"]) == 517 and f["known"] == 4
    assert {v["status"] for v in f["vector"]} <= {"present", "denied", "not_mentioned"}


def test_mapping_agent_maps_to_mimic_and_reports_failures(demo):
    status = {m["entity"]: m["status"] for m in demo["mimic_mapping"]}
    assert len(status) == 4 and sum(s == "mapped" for s in status.values()) == 3
    assert [f["entity"] for f in demo["mapping_failures"]] == ["Cough"]      # cough has no ICD equivalent in the demo data


@pytest.mark.parametrize("which", ["rf", "svm", "gb", "all"])
def test_ml_agent_runs_each_model_and_matches_direct_call(chain, which):
    r = pipeline.process(DEMO, False, which, chain=chain, save=False)
    vec = pd.DataFrame([[float("nan") if v["value"] is None else v["value"] for v in r["features"]["vector"]]],
                       columns=[v["name"] for v in r["features"]["vector"]])
    direct = ml_models.predict(vec, which)
    assert {k: p["prediction"] for k, p in r["predictions"].items()} == {k: p["prediction"] for k, p in direct.items()}
    assert r["final_prediction"]["test_accuracy"] == ml_models.load_metrics()["models"]["ensemble" if which == "all" else which]["test"]["accuracy"]


# ================================================================== 6-7. governance policy and MultiChain verification
def test_governance_policy_retrieved_and_verified_on_chain(demo):
    g = demo["governance"]
    assert g["check"]["status"] == "VERIFIED ON CHAIN" and g["policy_hash"] == gov.load_policy()[0]["policy_hash"]
    assert {s["rule_id"] for s in g["rules"]} >= {"GDPR-CONSENT", "HIPAA-DEIDENTIFY", "JURISDICTION-FORMULARY"}


def test_blockchain_agent_verifies_and_reads_back(chain, demo):
    assert demo["governance"]["audit_txid"] and demo["governance"]["audit_verified_on_chain"] is True
    r = agents.policy_lifecycle(chain)
    assert r["ok"] and [s["step"] for s in r["steps"]] == list(range(1, 11))


def test_collaboration_log_hash_is_sealed_on_chain(chain, tmp_path):
    r = pipeline.process(DEMO, True, chain=chain, save=True)
    v = orchestrator.verify_collaboration(r["processing_id"], chain)
    assert v["match"] is True and v["entries_sealed"] > 10
    data = json.loads((orchestrator.COLLAB_DIR / f"{r['processing_id']}.json").read_text(encoding="utf-8"))
    data["log"][3]["summary"] = "edited afterwards"                     # someone edits the local log ...
    (orchestrator.COLLAB_DIR / f"{r['processing_id']}.json").write_text(json.dumps(data), encoding="utf-8")
    assert orchestrator.verify_collaboration(r["processing_id"], chain)["match"] is False   # ... and it is detected


# ================================================================== 8. modified governance JSON
def test_modified_governance_json_is_detected(monkeypatch, tmp_path):
    copy = tmp_path / "governance_rules.json"
    shutil.copy(gov.CURRENT, copy)
    monkeypatch.setattr(gov, "CURRENT", copy)
    steps = dict(cia.tamper_demo())
    assert "MISMATCH" in steps["2. Hash check"]
    assert "local_file_matches_chain=False" in steps["3. Node online"] and "require_consent" in steps["3. Node online"]
    assert steps["4. Node offline"].startswith("PROCESSING STOPPED")
    assert gov.policy_hash(json.loads(copy.read_text(encoding="utf-8"))) == json.loads(copy.read_text(encoding="utf-8"))["policy_hash"]


def test_invalid_governance_json_fails_verification(chain, monkeypatch, tmp_path):
    bad = tmp_path / "governance_rules.json"
    bad.write_text(json.dumps({"policy_id": "MEDGOV-POLICY", "policy_version": "three", "rules": "none"}), encoding="utf-8")
    monkeypatch.setattr(gov, "CURRENT", bad)
    r = agents.policy_lifecycle(chain)
    steps = {s["step"]: s for s in r["steps"]}
    assert not r["ok"] and not steps[2]["ok"] and not steps[3]["ok"]


# ================================================================== 9. confidentiality
def test_consent_missing_blocks_before_clinical_agents(chain):
    r = pipeline.process({"text": "My name is Ali Khan, I have a fever", "consent": False}, True, chain=chain, save=False)
    assert r["status"] == "blocked" and "consent" in r["block_reason"]
    assert {t: s for t, s in r["collaboration"]["tasks"].items() if t in ("nlp", "mapping", "ml", "kb")} == dict.fromkeys(("nlp", "mapping", "ml", "kb"), "skipped")
    assert "Ali" not in r["input_text"] and "Ali" not in json.dumps(r["collaboration"])


def test_guard_refuses_health_data_on_chain():
    entry = {"processing_id": "PROC-0123456789AB", "time": "t", "policy_version": 3, "policy_hash": "a" * 64, "allowed": True,
             "rules": {"GDPR-CONSENT": "pass"}, "formulary": "pakistan_drap"}
    assert cia.on_chain_guard(entry)
    with pytest.raises(ValueError, match="health data"):
        cia.on_chain_guard(entry | {"symptoms": ["fever"]})
    with pytest.raises(ValueError):
        cia.on_chain_guard(entry | {"rules": {"GDPR-CONSENT": "fever, cough"}})


def test_kb_agent_never_receives_text_or_prediction(demo):
    schema = agents.AGENTS["knowledge_base"].RECEIVES["kb.search"]["schema"]
    good = {"extraction": demo["extraction"], "emergency_alerts": [], "allergies": [], "formulary": "pakistan_drap", "jurisdiction": "PK"}
    messages.verify(messages.make(demo["processing_id"], "governance", "knowledge_base", "kb.search", good), "knowledge_base", schema)
    for extra in ({"text": "I have a fever"}, {"final_prediction": {"prediction": "Other"}}):
        with pytest.raises(messages.MessageError, match="Additional properties"):
            messages.verify(messages.make(demo["processing_id"], "governance", "knowledge_base", "kb.search", good | extra), "knowledge_base", schema)
    assert all(c["ok"] for c in demo["governance"]["release_checks"])


# ================================================================== 10. integrity
def test_altered_message_is_rejected():
    m = messages.make("PROC-0123456789AB", "nlp", "feature_mapping", "mapping.map", {"save": False})
    m["payload"]["save"] = True                                          # changed after sealing
    with pytest.raises(messages.MessageError, match="SHA-256"):
        messages.verify(m, "feature_mapping")
    with pytest.raises(messages.MessageError, match="addressed"):
        messages.verify(messages.make("PROC-0123456789AB", "nlp", "ml", "x", {}), "feature_mapping")


def test_invalid_agent_response_is_reported(chain, monkeypatch):
    monkeypatch.setattr(agents.MLAgent, "on_predict", lambda self, p, ctx: {"answer": "probably fine"})
    r = pipeline.process(DEMO, True, chain=chain, save=False)
    assert r["status"] == "failed" and r["error"]["agent"] == "ml" and r["error"]["code"] == "invalid_response"
    assert r["collaboration"]["tasks"]["report"] == "cancelled"          # nothing is reported from an invalid answer


def test_mapping_rejects_bad_features():
    names = list(pd.read_csv(config.REFERENCE / "feature_schema_517.csv").feature_name)
    good = [{"name": n, "value": 0.0, "status": "not_mentioned"} for n in names]
    good[0] = {"name": "age", "value": None, "status": "not_mentioned"}
    assert agents.FeatureMappingAgent.validate(good, names) == []
    bad = [dict(v) for v in good]
    bad[5]["value"], bad[6]["status"], bad[7]["name"] = 2, "maybe", "something_else"
    problems = agents.FeatureMappingAgent.validate(bad, names)
    assert len(problems) == 3 and "not 0 or 1" in problems[0]
    assert agents.FeatureMappingAgent.validate(good[:-1], names) == ["516 features instead of 517"]


def test_invalid_feature_values_stop_the_request(chain, monkeypatch):
    real = agents.NLPAgent.on_extract

    def broken(self, p, ctx):
        out = real(self, p, ctx)
        out["features"]["vector"][10]["value"] = 7.0                     # an impossible value for a yes/no feature
        return out
    monkeypatch.setattr(agents.NLPAgent, "on_extract", broken)
    r = pipeline.process(DEMO, True, chain=chain, save=False)
    assert r["status"] == "failed" and r["error"]["code"] == "invalid_features" and r["error"]["agent"] == "feature_mapping"


def test_modified_mapped_csv_is_detected(chain, monkeypatch, tmp_path):
    copy = tmp_path / "mapped.csv"
    shutil.copy(mm.MAPPED, copy)
    files = cia.protected_files() | {"mimic_biobert_517_mapped.csv": copy}
    monkeypatch.setattr(cia, "protected_files", lambda: files)
    cia.create_baseline()
    assert all(f["status"] == "OK" for f in cia.verify_files())
    with open(copy, "a", encoding="utf-8") as f:
        f.write("tampered row\n")
    assert next(f for f in cia.verify_files() if f["file"] == "mimic_biobert_517_mapped.csv")["status"] == "MODIFIED"
    r = pipeline.process(DEMO, True, chain=chain, save=False)
    assert r["status"] == "failed" and r["error"]["code"] == "integrity_violation"


def test_edited_user_csv_is_not_appended(chain, private_outputs):
    first = pipeline.process(DEMO, False, chain=chain, save=True)
    assert "record saved" in next(t["detail"] for t in first["trace"] if "Mapping" in t["agent"])
    with open(mm.USER_MAPPED, "a", encoding="utf-8") as f:
        f.write("edited by hand\n")
    r = pipeline.process(DEMO, False, chain=chain, save=True)
    assert r["status"] == "completed" and any("integrity" in f["reason"] for f in r["mapping_failures"])
    assert any("FAILED" in e["result"] for e in r["cia"]["integrity"])


# ================================================================== 11. availability and failure recovery
def test_node_unavailable_uses_marked_fallback(monkeypatch):
    r = pipeline.process(DEMO, True, chain=OfflineChain(), save=False)
    assert r["status"] == "completed"
    assert "NOT verified on chain" in r["governance"]["check"]["status"]             # never claims verification
    assert r["governance"]["audit_txid"] is None and r["collaboration"]["tasks"]["audit"] == "done"
    assert any("NOT READY after 3 attempts" in e["result"] for e in r["cia"]["availability"])
    monkeypatch.setattr(config, "ALLOW_POLICY_FALLBACK", False)
    blocked = pipeline.process(DEMO, True, chain=OfflineChain(), save=False)
    assert blocked["status"] == "blocked" and "fallback" in blocked["block_reason"]


def test_temporary_node_failure_is_retried(chain):
    class Flaky:
        calls = 0

        def status(self):
            Flaky.calls += 1
            return (False, "starting") if Flaky.calls == 1 else chain.status()

        def __getattr__(self, name):
            return getattr(chain, name)
    r = pipeline.process(DEMO, True, chain=Flaky(), save=False)
    assert r["governance"]["check"]["status"] == "VERIFIED ON CHAIN"
    assert any("attempt 1 failed" in e["control"] for e in r["cia"]["availability"])
    assert any("ready after 2 attempt" in e["result"] for e in r["cia"]["availability"])


def test_biobert_failure_is_reported(chain, monkeypatch):
    def fail():
        raise FileNotFoundError("pytorch_model.bin missing")
    monkeypatch.setattr(nlp_biobert, "load_biobert", fail)
    r = pipeline.process(DEMO, True, chain=chain, save=False)
    assert r["status"] == "failed" and r["error"] == {"agent": "nlp", "code": "biobert_unavailable",
                                                      "message": "BioBERT could not be loaded: pytorch_model.bin missing"}
    assert "final_prediction" not in r                                    # no made-up answer


def test_missing_mimic_columns_are_reported(chain, monkeypatch):
    real = mm.load_tables()
    monkeypatch.setattr(mm, "load_tables", lambda: real | {"diagnoses": real["diagnoses"].drop(columns=["icd_code"])})
    r = pipeline.process(DEMO, True, chain=chain, save=False)
    assert r["status"] == "failed" and r["error"]["code"] == "missing_mimic_columns" and "icd_code" in r["error"]["message"]


def test_slow_agent_times_out(chain, monkeypatch):
    monkeypatch.setattr(agents.MLAgent, "TIMEOUT", 0.5)
    monkeypatch.setattr(agents.MLAgent, "on_predict", lambda self, p, ctx: time.sleep(3) or {})
    r = pipeline.process(DEMO, True, chain=chain, save=False)
    assert r["status"] == "failed" and r["error"]["code"] == "timeout"


def test_invalid_input_is_rejected_by_the_user_agent():
    for bad in ({"text": "x"}, {"text": None}, {"text": "I have a fever", "age": 300}):
        with pytest.raises(ValueError):
            pipeline.process(bad, False, save=False)


def test_readiness_report(chain):
    r = cia.readiness(chain)
    assert r["status"] == "ready" and {c["name"] for c in r["checks"]} >= {"multichain_node", "governance_policy", "file_integrity"}
    assert cia.readiness(OfflineChain())["status"] == "degraded"


# ================================================================== 12. complete collaborative execution
def test_complete_collaborative_execution(demo):
    assert demo["status"] == "completed"
    assert set(demo["collaboration"]["tasks"].values()) == {"done"}
    assert [t["agent"][:2] for t in demo["trace"]][-2:] == ["8.", "1."]          # reporting, then back to the user
    assert demo["medicines"]["formulary"] == "pakistan_drap" and demo["final_prediction"]["prediction"] == "Other"
    assert {"confidentiality", "integrity", "availability"} == set(demo["cia"]) and all(demo["cia"].values())


def test_why_explains_prediction_from_symptoms_and_mimic(demo):
    from medagent import explain
    main = explain.main_diagnoses()                         # rebuilt main ICD codes must match the stored targets
    assert len(main) == 275 and not {"subject_id", "hadm_id"} & set(main.columns)
    x = explain.explain(demo)
    assert x["predicted"] == demo["final_prediction"]["prediction"]
    assert x["probabilities"] == demo["predictions"]["ensemble"]["probabilities"]
    ev = {e["feature"]: e for e in x["evidence"]}
    assert set(ev) == {"sym_nausea", "sym_vomiting", "sym_cough", "sym_fever"}
    data = mm.load_mapped()
    assert ev["sym_fever"]["admissions"] == int(data.sym_fever.sum()) and ev["sym_cough"]["admissions"] == 0
    assert sum(ev["sym_fever"]["groups"].values()) == ev["sym_fever"]["admissions"]
    assert {e["feature"] for e in x["effects"]} == set(ev)
    assert "not cause" in explain.format(x)


def test_cia_matrix_covers_every_agent(tmp_path):
    rows = pd.read_csv(cia.export_matrix(tmp_path / "m.csv"))
    assert len(rows) == 8 and not rows.isna().any().any()


# ================================================================== API: authentication, roles, TLS, status codes
KEYS = {"clinician": "test-clinician-key", "auditor": "test-auditor-key", "admin": "test-admin-key"}


def _serve(port, **ssl):
    import uvicorn
    server = uvicorn.Server(uvicorn.Config(api.app, host="127.0.0.1", port=port, log_level="error", **ssl))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            return server, thread
        time.sleep(0.1)
    raise RuntimeError("test server did not start")


@pytest.fixture(scope="module")
def http_api(chain):
    old = api.key_hashes
    api.key_hashes = lambda: {r: sha256(k) for r, k in KEYS.items()}
    server, thread = _serve(8599)
    yield "http://127.0.0.1:8599"
    server.should_exit = True
    thread.join(10)
    api.key_hashes = old


def call(base, method, path, role=None, **kw):
    return requests.request(method, base + path, headers={"X-API-Key": KEYS[role]} if role else {}, timeout=300, **kw)


def test_api_health_needs_no_key(http_api):
    assert call(http_api, "GET", "/api/v1/health/live").json()["status"] == "alive"
    assert call(http_api, "GET", "/api/v1/health/ready").json()["status"] == "ready"


def test_api_role_based_access(http_api):
    body = {"text": "I have a fever", "consent": True}
    assert call(http_api, "POST", "/api/v1/process", json=body).status_code == 401
    assert requests.post(http_api + "/api/v1/process", json=body, headers={"X-API-Key": "guess"}).status_code == 401
    assert call(http_api, "POST", "/api/v1/process", "auditor", json=body).status_code == 403     # auditors never send health data
    assert call(http_api, "GET", "/api/v1/audit", "clinician").status_code == 403               # clinicians cannot read the audit trail
    assert call(http_api, "POST", "/api/v1/policy/publish", "auditor", json={}).status_code == 403
    assert call(http_api, "GET", "/api/v1/audit?last=1", "auditor").status_code == 200


def test_api_process_validates_and_answers(http_api):
    bad = call(http_api, "POST", "/api/v1/process", "clinician", json={"text": "hi", "name": "Ali"})
    assert bad.status_code == 400 and "name" in bad.json()["error"]["message"]
    r = call(http_api, "POST", "/api/v1/process", "clinician", json=DEMO)
    d = r.json()
    assert r.status_code == 200 and d["status"] == "completed" and d["prediction"]["group"] == "Other"
    assert d["governance"]["verification"] == "VERIFIED ON CHAIN" and len(d["agents"]) >= 12
    assert r.headers["cache-control"] == "no-store"
    log = call(http_api, "GET", f"/api/v1/collaboration/{d['processing_id']}", "auditor").json()
    assert log["onchain_check"]["match"] is True
    assert call(http_api, "POST", "/api/v1/process", "clinician", json={"text": "I have a fever"}).json()["status"] == "blocked"


def test_api_policy_verification(http_api):
    r = call(http_api, "POST", "/api/v1/policy/verify", "auditor")
    assert r.status_code == 200 and r.json()["ok"] is True


def test_api_uses_tls(chain):
    cert, key = api.tls_files()
    if not cert.exists():
        pytest.skip("no certificate: python main.py api-cert")
    server, thread = _serve(8598, ssl_certfile=str(cert), ssl_keyfile=str(key))
    try:
        assert requests.get("https://localhost:8598/api/v1/health/live", verify=str(cert), timeout=10).status_code == 200
        with pytest.raises(requests.ConnectionError):
            requests.get("http://localhost:8598/api/v1/health/live", timeout=5)      # plain HTTP is not accepted
    finally:
        server.should_exit = True
        thread.join(10)
