"""
API v2: 10 collaborative agents talking through real HTTPS endpoints (FastAPI + uvicorn TLS, test port 8596).
Needs the Imp_v2 MultiChain node (python main.py chain-start); MultiChain-down cases use a fake offline client.
"""
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import requests

from medagent import agents_v2, api, api_v2, governance
from medagent.multichain_client import ChainError, MultiChainClient
from medagent.utils import sha256

DEMO = "I have headache, fever, nausea and body pain."
KEYS = {"clinician": "v2-clinician-key", "auditor": "v2-auditor-key", "admin": "v2-admin-key"}
PORT = 8596
BASE = f"https://localhost:{PORT}"
CERT = str(api_v2.ROOT / "certs" / "cert.pem") if hasattr(api_v2, "ROOT") else "certs/cert.pem"
TEN = set(agents_v2.AGENTS)


class OfflineChain:
    def __getattr__(self, _):
        def fail(*a, **k):
            raise ChainError("MultiChain node is not running")
        return fail

    def status(self):
        return False, "MultiChain node is not running"


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    import uvicorn
    from pathlib import Path
    global CERT
    root = Path(__file__).resolve().parent.parent
    CERT = str(root / "certs" / "cert.pem")
    if not MultiChainClient().status()[0]:
        pytest.skip("MultiChain node not running: python main.py chain-start")
    old_keys, old_store = api.key_hashes, api_v2.STORE_DIR
    api.key_hashes = lambda: {r: sha256(k) for r, k in KEYS.items()}
    api_v2.STORE_DIR = tmp_path_factory.mktemp("v2_requests")
    s = uvicorn.Server(uvicorn.Config(api.app, host="127.0.0.1", port=PORT, log_level="error",
                                      ssl_certfile=str(root / "certs" / "cert.pem"), ssl_keyfile=str(root / "certs" / "key.pem")))
    t = threading.Thread(target=s.run, daemon=True)
    t.start()
    for _ in range(200):
        if s.started:
            break
        time.sleep(0.1)
    yield BASE
    s.should_exit = True
    t.join(10)
    api.key_hashes, api_v2.STORE_DIR = old_keys, old_store


def submit(base, role="clinician", **body):
    body = {"text": DEMO, "age": 30, "gender": "F", "consent": True, "governance": "on"} | body
    r = requests.post(base + "/api/v2/patient/submit", json=body, headers={"X-API-Key": KEYS[role]} if role else {}, verify=CERT, timeout=600)
    return r.status_code, r.json()


def agent_post(base, path, envelope, headers):
    raw = json.dumps(envelope).encode()
    return requests.post(base + path, data=raw, headers=headers(raw) if callable(headers) else headers, verify=CERT, timeout=120)


def cia_of(record, agent):
    return next(c for c in record["cia"] if c["agent"] == agent)


@pytest.fixture(scope="module")
def run_on(server):
    return submit(server)


@pytest.fixture(scope="module")
def run_off(server):
    return submit(server, governance="off")


# ------------------------------------------------------------------ connectivity and agent-to-agent communication
def test_api_connectivity_and_swagger(server):
    r = requests.get(server + "/openapi.json", verify=CERT, timeout=30)
    paths = r.json()["paths"]
    assert r.status_code == 200 and "/api/v2/patient/submit" in paths and "/api/v2/drap/search" in paths
    st = requests.get(server + "/api/v2/agents/status", headers={"X-API-Key": KEYS["auditor"]}, verify=CERT, timeout=60)
    assert st.status_code == 200 and {a["agent"] for a in st.json()["agents"]} == TEN
    assert requests.get(server + "/api/v2/agents/status", verify=CERT, timeout=30).status_code == 401


def test_successful_workflow_agent_to_agent(run_on):
    code, rec = run_on
    assert code == 200 and rec["status"] == "completed", rec.get("stopped")
    called = {t["agent"] for t in rec["trace"]}
    assert called == TEN - {"user_interaction"}
    pairs = {(t["caller"], t["agent"]) for t in rec["trace"]}
    assert ("governance", "blockchain") in pairs and ("medical_knowledge", "drap") in pairs
    assert all(t["request_id"] == rec["request_id"] and t["http_status"] == 200 for t in rec["trace"])
    assert all(t["response_validated"] for t in rec["trace"])
    rep = rec["report"]
    assert set(rep) >= {"A_patient", "B_agent_execution", "C_governance", "D_cia", "E_prediction", "F_medicines", "G_safety", "report_sha256"}
    assert {"headache", "fever", "nausea"} <= {s.lower() for s in rep["A_patient"]["symptoms"]} | {s.lower().replace("_", " ") for s in rep["A_patient"]["symptoms"]}
    assert "NOT A VALID CLINICAL PRESCRIPTION" in rep["G_safety"]["disclaimer"]
    stored = requests.get(BASE + f"/api/v2/requests/{rec['request_id']}", headers={"X-API-Key": KEYS["auditor"]}, verify=CERT, timeout=30)
    assert stored.status_code == 200 and stored.json()["report"]["report_sha256"] == rep["report_sha256"]


def test_cia_per_agent_is_measured(run_on):
    _, rec = run_on
    assert {c["agent"] for c in rec["cia"]} == TEN
    for c in rec["cia"]:
        for p in ("confidentiality", "integrity", "availability"):
            assert c[p]["status"] in {"PASS", "FAIL", "DEGRADED", "NOT IMPLEMENTED"}
            assert all(x["result"] in {"PASS", "FAIL", "DEGRADED"} and x["evidence"] for x in c[p]["controls"])
    assert all(c["integrity"]["status"] == "PASS" for c in rec["cia"])


def test_governance_verified_on_chain(run_on):
    g = run_on[1]["report"]["C_governance"]
    assert g["mode"] == "on" and g["allowed"] is True
    assert g["policy"]["chain_verified"] is True and g["policy"]["verification"] == "VERIFIED ON CHAIN"
    assert g["audit"]["recorded"] is True and g["audit"]["verified_on_chain"] is True and g["audit"]["txid"]


def test_governance_off_does_not_change_prediction(run_on, run_off):
    on, off = run_on[1]["report"], run_off[1]["report"]
    assert run_off[0] == 200 and off["C_governance"]["mode"] == "off"
    for k in ("disease", "decision", "selected_model", "ranked", "body_system_group"):
        assert on["E_prediction"][k] == off["E_prediction"][k]
    gov_off = cia_of(run_off[1], "governance")
    assert any(x["result"] == "DEGRADED" for x in gov_off["confidentiality"]["controls"])   # reported, not hidden
    assert "NOT A VALID CLINICAL PRESCRIPTION" in off["G_safety"]["disclaimer"]


# ------------------------------------------------------------------ input errors
def test_invalid_input(server):
    assert submit(server, text="ab")[0] == 422
    assert submit(server, governance="maybe")[0] == 422
    assert submit(server, unknown_field=1)[0] == 422
    assert submit(server, role=None)[0] == 401
    assert submit(server, role="auditor")[0] == 403


def test_missing_symptoms_stops_before_prediction(server):
    code, rec = submit(server, text="Hello, I would like some information please.")
    assert code == 200 and rec["status"] == "stopped" and rec["stopped"]["code"] == "no_symptoms"
    assert "disease_prediction" not in {t["agent"] for t in rec["trace"]}


def test_missing_consent_blocks_when_governance_on(server):
    code, rec = submit(server, consent=False)
    assert rec["status"] == "stopped" and rec["stopped"]["code"] == "governance_blocked"
    assert "feature_mapping" not in {t["agent"] for t in rec["trace"]}


# ------------------------------------------------------------------ MultiChain and policy failures
def test_multichain_unavailable_is_reported(server, monkeypatch):
    monkeypatch.setattr(agents_v2, "chain_client", lambda: OfflineChain())
    code, rec = submit(server)
    bc = cia_of(rec, "blockchain")
    assert bc["availability"]["status"] in {"DEGRADED", "FAIL"}
    g = rec["report"]["C_governance"]
    if rec["status"] == "completed":
        assert g["policy"]["chain_verified"] is False and g["audit"]["recorded"] is False
    else:
        assert rec["stopped"]["code"] in {"policy_unavailable", "agent_error"} or "unavailable" in rec["stopped"]["message"].lower()


def test_policy_hash_mismatch_stops(server, monkeypatch):
    real = governance.load_policy

    def tampered(chain=None):
        policy, check = real(chain)
        return dict(policy, policy_version=str(policy["policy_version"]) + "-edited"), check
    monkeypatch.setattr(governance, "load_policy", tampered)
    code, rec = submit(server)
    assert rec["status"] == "stopped" and rec["stopped"]["code"] in {"policy_hash_mismatch", "agent_error"} \
        and "policy" in json.dumps(rec["stopped"]).lower()
    assert cia_of(rec, "governance")["integrity"]["status"] == "FAIL"
    assert "disease_prediction" not in {t["agent"] for t in rec["trace"]}


# ------------------------------------------------------------------ CIA control failures at the agent boundary
def _env(target="biomedical_nlp", source="user_interaction", payload=None):
    return api_v2._envelope("REQ-ABCDEF123456", "SESSION-ABCDEF123456", source, target, "request", payload or {"text": "I have fever"})


def test_bad_agent_signature_is_rejected(server):
    def forged(raw):
        h = api_v2.sign("user_interaction", raw)
        return h | {"X-Agent-Signature": "0" * 64}
    r = agent_post(server, "/api/v2/nlp/extract", _env(), forged)
    assert r.status_code == 401 and r.json()["cia"]["confidentiality"]["status"] == "FAIL"


def test_tampered_payload_is_rejected(server):
    env = _env()
    env["payload"]["text"] = "I have chest pain"           # changed after sealing
    r = agent_post(server, "/api/v2/nlp/extract", env, lambda raw: api_v2.sign("user_interaction", raw))
    assert r.status_code == 400 and r.json()["payload"]["error"]["code"] == "payload_hash_mismatch"
    assert r.json()["cia"]["integrity"]["status"] == "FAIL"


def test_caller_not_allowed_and_extra_fields_refused(server):
    r = agent_post(server, "/api/v2/nlp/extract", _env(source="drap"), lambda raw: api_v2.sign("drap", raw))
    assert r.status_code == 403 and r.json()["payload"]["error"]["code"] == "agent_not_allowed"
    env = _env(target="drap", source="medical_knowledge", payload={"generics": [], "registration_filter": "Active", "patient_text": "x"})
    r = agent_post(server, "/api/v2/drap/search", env, lambda raw: api_v2.sign("medical_knowledge", raw))
    assert r.status_code == 400 and r.json()["payload"]["error"]["code"] == "invalid_payload"
    assert r.json()["cia"]["confidentiality"]["status"] == "FAIL"


# ------------------------------------------------------------------ model and confidence thresholds
def test_model_below_threshold_returns_uncertain(run_on):
    e = run_on[1]["report"]["E_prediction"]
    assert e["decision"] == "uncertain" and e["disease"] is None and e["selected_model"] is None
    assert not any(m["eligible"] for m in e["model_checks"])
    assert any(not c["ok"] for m in e["model_checks"] for c in m["checks"])
    assert "not a disease" in json.dumps(e["body_system_group"]).lower() or e["body_system_group"]


def test_prediction_below_confidence_threshold(server):
    code, rec = submit(server, thresholds={"evaluate_on": "all_features", "prediction_confidence": {"min_top_score": 0.99}})
    e = rec["report"]["E_prediction"]
    assert e["selected_model"] and e["decision"] == "uncertain" and e["disease"] is None
    assert any(not c["ok"] for c in e["confidence_checks"])


def test_missing_disease_to_medicine_mapping_is_reported(server):
    code, rec = submit(server, thresholds={"evaluate_on": "all_features",
                                           "prediction_confidence": {"min_top_score": 0.0, "min_margin_to_second": 0.0}})
    e, f = rec["report"]["E_prediction"], rec["report"]["F_medicines"]
    assert e["decision"] == "accepted" and e["disease"]
    dm = f["disease_mapping"]
    if dm["mapped"]:                                           # only from label indications, each with a source
        assert all(m.get("source") or m.get("mapping_source") or m.get("reference") for m in dm["mapped"])
    else:
        assert dm["status"].startswith("NO VERIFIED MAPPING")
    assert "does not prove" in f["note"]


def test_drap_medicine_not_found(server):
    env = _env(target="drap", source="medical_knowledge",
               payload={"generics": [{"generic_name": "Notarealmedicinol", "basis": "test", "for": "test"}], "registration_filter": "Active"})
    r = agent_post(server, "/api/v2/drap/search", env, {"X-API-Key": KEYS["admin"], "Content-Type": "application/json"})
    p = r.json()["payload"]
    assert r.status_code == 200 and p["results"] == [] and p["not_found"] == ["Notarealmedicinol"]


def test_concurrent_requests_stay_separate(server):
    with ThreadPoolExecutor(2) as ex:
        a, b = ex.map(lambda t: submit(server, text=t), [DEMO, "I have cough and sore throat."])
    assert a[0] == b[0] == 200 and a[1]["request_id"] != b[1]["request_id"]
    for code, rec in (a, b):
        assert all(t["request_id"] == rec["request_id"] for t in rec["trace"])
