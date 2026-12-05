"""
System tests.  Run:  python -m pytest -v
They use the real BioBERT files, the real MIMIC demo data, the trained models and the
running MultiChain node. Tests that write policies use a separate test stream and folder,
so the real policy history is never touched.
"""
import copy
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from medagent import governance as gov, medicine_kb as kb, mimic_mapping as mm, ml_models as ml, nlp_biobert as nlp, ollama_client, pipeline
from medagent.chat import ChatSession
from medagent.features import load_schema, vector_from_extraction
from medagent.multichain_client import ChainError, MultiChainClient
from medagent.reports import comparison_html, report_html

DEMO = {"text": "I have nausea, vomiting, cough and fever.", "consent": True}


class OfflineChain:
    """Behaves like a node that is switched off."""
    def __getattr__(self, _):
        def fail(*a, **k):
            raise ChainError("MultiChain node is not running")
        return fail


@pytest.fixture(scope="session")
def chain():
    c = MultiChainClient()
    ok, msg = c.status()
    if not ok:
        pytest.skip("MultiChain node not running: python main.py chain-start")
    return c


@pytest.fixture(autouse=True)
def private_outputs(tmp_path, monkeypatch):
    """Send every file the pipeline writes to a temporary folder."""
    monkeypatch.setattr(mm, "USER_MAPPED", tmp_path / "user.csv")
    monkeypatch.setattr(pipeline, "PREDICTIONS", tmp_path / "pred.csv")
    monkeypatch.setattr(pipeline, "RESULTS", {True: tmp_path / "on.csv", False: tmp_path / "off.csv"})
    monkeypatch.setattr(pipeline, "FINAL", tmp_path / "final.csv")
    monkeypatch.setattr(config, "REPORTS", tmp_path)
    return tmp_path


def present(text):
    return {s["concept"] for s in nlp.extract(text)["symptoms"] if not s["negated"]}


def denied(text):
    return {s["concept"] for s in nlp.extract(text)["symptoms"] if s["negated"]}


# ---------------------------------------------------------------- NLP
def test_biobert_loads_from_local_files():
    _, model = nlp.load_biobert()
    assert model.config.hidden_size == 768 and model.config.vocab_size == 28996


def test_demo_sentence():
    assert present(DEMO["text"]) == {"nausea", "vomiting", "cough", "fever"}


def test_duration_severity_negation():
    r = nlp.extract("I have been experiencing nausea and vomiting since yesterday, with a mild fever.")
    assert r["duration"] == ["since yesterday"]
    assert next(s for s in r["symptoms"] if s["concept"] == "fever")["severity"] == "mild"
    assert denied("No fever, but I do have a cough") == {"fever"} and "cough" in present("No fever, but I do have a cough")


def test_text_without_symptoms():
    assert present("I went to the market with my brother.") == set()


# ---------------------------------------------------------------- features and mapping
def test_vector_has_517_features_and_keeps_unknown_apart_from_denied():
    assert len(load_schema()) == 517 and load_schema().feature_name.is_unique
    vec, status = vector_from_extraction(nlp.extract("I have a cough but no fever"))
    assert vec.shape == (1, 517)
    assert (status["sym_cough"], status["sym_fever"], status["sym_headache"]) == ("present", "denied", "not_mentioned")


def test_mapped_dataset():
    df = mm.load_mapped()
    assert df.shape == (275, 520) and not {"subject_id", "hadm_id"} & set(df.columns)
    original = set(mm.load_tables()["patients"].subject_id) | set(mm.load_tables()["diagnoses"].hadm_id)
    assert not original & set(df.record_id.astype(str)) and not original & set(df.patient_group.astype(str))
    assert len(pd.read_csv(mm.REPORT)) == 517


def test_primary_diagnosis_is_not_a_feature():
    """Rebuild one admission by hand: its features must come only from seq_num > 1."""
    dx = mm.load_tables()["diagnoses"]
    names = set(load_schema().feature_name)
    (_, g), row = next(iter(dx.groupby(["subject_id", "hadm_id"], sort=True))), mm.load_mapped().iloc[0]
    sec = g[g.seq_num != "1"]
    expected = mm.codes_to_features(zip(sec.icd_code, sec.icd_version), names)
    got = {n for n in names if n not in ("age", "gender_female", "gender_male") and row[n] == 1}
    assert got == expected


def test_target_groups():
    assert mm.target_group("41401", "9") == "Circulatory" and mm.target_group("I2510", "10") == "Circulatory"
    assert mm.target_group("J189", "10") == mm.target_group("486", "9") == "Infectious or respiratory"
    assert mm.target_group("V707", "9") == "Other"


# ---------------------------------------------------------------- machine learning
def test_metrics_can_be_recomputed_from_the_saved_models():
    """The stored accuracy must equal the accuracy of the saved model on the test patients."""
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import StratifiedGroupKFold
    df, saved = mm.load_mapped(), ml.load_metrics()
    X, y, g = df[list(load_schema().feature_name)], df.target.to_numpy(), df.patient_group.to_numpy()
    tr, te = next(StratifiedGroupKFold(4, shuffle=True, random_state=config.RANDOM_STATE).split(X, y, g))
    assert not set(g[tr]) & set(g[te])
    for k, model in ml.load_models().items():
        proba = model.predict_proba(X.iloc[te])
        acc = accuracy_score(y[te], model.classes_[proba.argmax(1)])
        assert acc == pytest.approx(saved["models"][k]["test"]["accuracy"], abs=1e-3)


@pytest.mark.parametrize("which,count", [("rf", 1), ("svm", 1), ("gb", 1), ("all", 4)])
def test_each_model_runs_alone_and_together(which, count):
    vec, _ = vector_from_extraction(nlp.extract(DEMO["text"]))
    p = ml.predict(vec, which)
    assert len(p) == count and all(sum(v["probabilities"].values()) == pytest.approx(1, abs=.01) for v in p.values())


# ---------------------------------------------------------------- blockchain and governance
def test_node_ready(chain):
    ok, msg = chain.status()
    assert ok and msg.startswith("Node ready")


def test_publish_and_read_json(chain):
    chain.ensure_stream("test_stream")
    obj = {"n": 1, "text": "سلام", "big": "x" * 20000}          # larger than the direct-display limit
    txid = chain.publish_json("test_stream", "k", obj)
    item = chain.items("test_stream", "k", 1)[-1]
    assert item["txid"] == txid and item["json"] == obj


def test_current_policy_is_verified_on_chain(chain):
    policy, check = gov.load_policy(chain)
    assert check["chain_verified"] and gov.policy_hash(policy) == policy["policy_hash"]


def test_stream_is_closed(chain):
    s = next(x for x in chain.rpc("liststreams") if x["name"] == config.POLICY_STREAM)
    assert s["restrict"]["write"] is True


class FakeSources:
    def __init__(self, extra=""):
        self.extra = extra

    def get(self, source):
        return " ".join(r["must_contain"] for r in gov.RULES) + self.extra, []


@pytest.fixture
def sandbox(chain, tmp_path, monkeypatch):
    """Policy functions redirected to a test key and folder."""
    import uuid
    monkeypatch.setattr(config, "POLICY_STREAM", "test_stream")
    monkeypatch.setattr(config, "AUDIT_STREAM", "test_stream")
    monkeypatch.setattr(config, "POLICY_KEY", "TEST-" + uuid.uuid4().hex[:8])
    monkeypatch.setattr(gov, "CURRENT", tmp_path / "rules.json")
    monkeypatch.setattr(gov, "LEDGER", tmp_path / "ledger.json")
    monkeypatch.setattr(gov, "HISTORY", tmp_path)
    return chain


def test_policy_versions_and_history(sandbox, tmp_path):
    assert gov.update_policy(sources=FakeSources(), chain=sandbox)["policy"]["policy_version"] == 1
    assert gov.update_policy(sources=FakeSources(), chain=sandbox)["changed"] is False
    v2 = gov.update_policy("US", FakeSources(), sandbox)["policy"]
    v3 = gov.update_policy(sources=FakeSources(" changed law"), chain=sandbox)["policy"]
    assert (v2["policy_version"], v3["policy_version"]) == (2, 3)
    assert v3["previous_policy_hash"] == v2["policy_hash"]
    assert any(r["verification_status"] == gov.CHANGED for r in v3["rules"])
    v4 = gov.approve_policy(sandbox)["policy"]
    assert v4["policy_version"] == 4 and all(r["verification_status"] != gov.CHANGED for r in v4["rules"])
    assert len(sandbox.items("test_stream", config.POLICY_KEY, 10)) == 4 and len(list(tmp_path.glob("policy_v*.json"))) == 4


def test_json_diff_and_watcher(sandbox):
    from medagent import json_view
    gov.update_policy(sources=FakeSources(), chain=sandbox)
    w = json_view.Watcher(sandbox)
    assert w.news() == []
    gov.update_policy("US", FakeSources(), sandbox)
    news = "\n".join(w.news())
    assert "version 2" in news and "- pakistan_drap" in news and "+ international_openfda" in news and "retrieval_date" not in news
    assert w.news() == []
    r = pipeline.process({"text": "I have a fever"}, True, chain=sandbox)        # no consent
    news = w.news()
    assert len(news) == 1 and "BLOCKED" in news[0] and r["processing_id"] in news[0]


def test_tampered_local_file(sandbox):
    gov.update_policy(sources=FakeSources(), chain=sandbox)
    p = json.loads(gov.CURRENT.read_text(encoding="utf-8"))
    p["rules"][-1]["parameters"]["formulary"] = "international_openfda"
    gov.CURRENT.write_text(json.dumps(p), encoding="utf-8")
    good, check = gov.load_policy(sandbox)                       # node online: chain copy wins
    assert good["rules"][-1]["parameters"]["formulary"] == "pakistan_drap" and "warning" in check
    with pytest.raises(gov.PolicyError):                         # node offline: processing stops
        gov.load_policy(OfflineChain())


def test_offline_node_uses_last_verified_copy():
    policy, check = gov.load_policy(OfflineChain())
    assert policy and check["chain_verified"] is False and "NOT verified on chain" in check["status"]


def test_rules_are_executed():
    policy, _ = gov.load_policy(OfflineChain())
    d = gov.apply_policy(policy, {"text": "My name is Ali Khan, 0300-1234567, I have fever", "consent": True, "address": "Lahore",
                                  "purpose": "educational_demonstration"})
    assert d["allowed"] and "Ali" not in d["request"]["text"] and "0300" not in d["request"]["text"] and "address" not in d["request"]
    assert not gov.apply_policy(policy, {"text": "fever", "consent": False, "purpose": "educational_demonstration"})["allowed"]
    assert not gov.apply_policy(policy, {"text": "fever", "consent": True, "purpose": "advertising"})["allowed"]
    strange = copy.deepcopy(policy)
    strange["rules"].append(strange["rules"][0] | {"rule_type": "something_new"})
    assert not gov.apply_policy(strange, {"text": "fever", "consent": True, "purpose": "educational_demonstration"})["allowed"]


def test_audit_entry_has_no_health_data(chain):
    r = pipeline.process(DEMO, True, chain=chain)
    entry = json.dumps(chain.items(config.AUDIT_STREAM, r["processing_id"], 1)[-1]["json"]).lower()
    assert not any(w in entry for w in ("nausea", "fever", "cough", "vomit"))


# ---------------------------------------------------------------- medicines and safety
def test_kb_search_and_sources():
    assert kb.search("pakistan_drap", "paracetamol") and kb.search("international_openfda", "tylenol")
    for name in kb.FILES:
        for m in kb.load_kb(name)["medicines"]:
            assert m["clinical_url"].startswith("https://") and all(p["source_url"].startswith("https://") and p["registration_no"] for p in m["products"])


def test_only_active_pakistani_registrations_are_shown():
    assert not kb.is_active("De-Registered") and not kb.is_active("Reviewed") and not kb.is_active("") and not kb.is_active("Inactive")
    for o in kb.select(nlp.extract(DEMO["text"]), "pakistan_drap", "Active")["options"]:
        assert all("active" in p["registration_status"].lower() and p["country"] == "Pakistan" for p in o["products"])


@pytest.mark.parametrize("text", ["I have crushing chest pain", "My chest feels tight", "I can't breathe", "I want to end my life",
                                  "My face is drooping on one side", "I have been vomiting blood"])
def test_emergencies_stop_medicines(text):
    r = pipeline.process({"text": text, "consent": True}, False)
    assert r["emergency_alerts"] and not r["medicines"]["options"] and r["recommendation"].startswith("URGENT")


def test_denied_emergency_symptom_is_not_an_alert():
    assert not pipeline.process({"text": "I have a cough, no chest pain"}, False)["emergency_alerts"]


def test_contraindications_children_and_pregnancy():
    r = pipeline.process({"text": "I have a fever", "history": "stomach ulcer, kidney disease"}, False)
    assert "Ibuprofen" in {w["generic_name"] for w in r["medicines"]["withheld"]}
    assert "Ibuprofen" not in {o["generic_name"] for o in r["medicines"]["options"]}
    assert pipeline.process({"text": "fever and cough", "age": 6}, False)["medicines"]["blocked"]
    assert pipeline.process({"text": "I am pregnant and have a headache"}, False)["medicines"]["blocked"]


# ---------------------------------------------------------------- whole system
def test_governance_comparison(chain, private_outputs):
    c = pipeline.compare(DEMO, chain=chain)
    assert c["same_clinical_result"] is True
    row = next(r for r in c["rows"] if r["item"].startswith("Model accuracy"))
    assert all(n in row["governance_on"] for n in ("Random Forest", "SVM", "Gradient Boosting", "Ensemble")) and not row["different"]
    assert "Model accuracy" in comparison_html(c)
    assert {p["country"] for o in c["on"]["medicines"]["options"] for p in o["products"]} == {"Pakistan"}
    assert "Pakistan" not in {p["country"] for o in c["off"]["medicines"]["options"] for p in o["products"]}
    assert len(pd.read_csv(private_outputs / "on.csv")) == len(pd.read_csv(private_outputs / "off.csv")) == 1
    assert len(pd.read_csv(private_outputs / "user.csv")) == 2 and len(pd.read_csv(private_outputs / "pred.csv")) == 8


def test_missing_consent_blocks_only_with_governance(chain):
    req = {"text": DEMO["text"], "consent": False}
    assert pipeline.process(req, True, chain=chain)["status"] == "blocked"
    assert pipeline.process(req, False)["status"] == "completed"


def test_identifiers_are_never_stored(private_outputs):
    pipeline.process({"text": "My name is Ali Khan, ali@mail.com, I have a fever"}, False)
    stored = "".join(f.read_text(encoding="utf-8") for f in private_outputs.iterdir() if f.is_file())
    assert "Ali Khan" not in stored and "ali@mail.com" not in stored


def test_report_is_labelled_and_escapes_html():
    r = pipeline.process({"text": "<script>alert(1)</script> I have a fever"}, False)
    html = report_html(r)
    assert pipeline.DISCLAIMER in html and "<script>" not in html


def test_input_limits():
    for bad in ("", "a", "x" * 3000):
        with pytest.raises(ValueError):
            pipeline.process({"text": bad}, False)


def test_ollama_guard():
    assert ollama_client.check_text("Take 500 mg twice a day", ["Paracetamol"])
    assert ollama_client.check_text("Ibuprofen may help", ["Paracetamol"])
    assert ollama_client.check_text("Paracetamol is listed. Please see a doctor.", ["Paracetamol"]) is None


def test_mimic_is_official_version_2_2():
    assert set(config.MIMIC_SHA256) == {Path(f).name for f in config.MIMIC_FILES.values()} and config.mimic_version_ok()


def test_original_files_unchanged():
    """Hashes are recorded at the first run and compared afterwards."""
    record = config.LOGS / "original_file_hashes.json"
    files = [config.MIMIC_DIR / f for f in config.MIMIC_FILES.values()] + [config.BIOBERT_DIR / f for f in config.BIOBERT_FILES]
    now = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    if not record.exists():
        record.write_text(json.dumps(now, indent=1))
    assert json.loads(record.read_text()) == now


def test_streamlit_app(chain):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=180).run()
    assert not at.exception and any("Node ready" in s.value for s in at.success)
    at.text_area[0].set_value(DEMO["text"])
    at.checkbox[0].set_value(True)
    next(b for b in at.button if b.label == "Submit").click().run()
    assert not at.exception and any("Paracetamol" in m.value for m in at.markdown)


def test_streamlit_has_no_stray_output():
    """Streamlit prints every bare expression ('magic'); a bare x if y else z must not appear in app.py."""
    import ast
    tree = ast.walk(ast.parse((config.ROOT / "app.py").read_text(encoding="utf-8")))
    assert not [n.lineno for n in tree if isinstance(n, ast.Expr) and not isinstance(n.value, (ast.Call, ast.Constant))]


def test_streamlit_chat(chain):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=180).run()
    at.chat_input[0].set_value(DEMO["text"]).run()
    assert not at.exception and any("do you agree" in m.value for m in at.markdown)
    at.chat_input[0].set_value("yes").run()
    assert not at.exception and any("Paracetamol" in m.value and "VERIFIED ON CHAIN" in m.value for m in at.markdown)


# ---------------------------------------------------------------- chat
def test_chat_consent_and_follow_up(chain):
    c = ChatSession(chain=chain)
    assert c.reply("hello").startswith("Hello") and c.pending is None
    assert "do you agree" in c.reply("I have a fever") and not c.results
    first = c.reply("yes")
    assert "Ibuprofen" in first and "VERIFIED ON CHAIN" in first and "DRAP" in first
    second = c.reply("I am 45 and I have a stomach ulcer")
    assert "Not suggested: Ibuprofen" in second and "age: 45" in second and "fever" in second
    assert "since two days" in c.reply("since two days")
    assert "nothing new" in c.reply("what else")
    assert "Tylenol" in c.reply("/off").title()
    c.reply("/new")
    assert not c.messages and not c.consent


def test_chat_without_consent_is_blocked(chain):
    c = ChatSession(chain=chain)
    c.reply("I have a fever")
    assert "do you agree" in c.reply("why?")             # anything except yes or no is not consent
    assert "GDPR" in c.reply("no") and not c.messages


def test_chat_compare_and_emergency(chain):
    c = ChatSession("compare", chain=chain)
    c.reply("I have a fever")
    both = c.reply("yes")
    assert "WITH GOVERNANCE" in both and "WITHOUT GOVERNANCE" in both and "Acetaminophen" in both and "Paracetamol" in both
    urgent = c.reply("now I also have chest pain")
    assert urgent.startswith("**URGENT") and "Ibuprofen" not in urgent


def test_chat_command_line(chain, monkeypatch, capsys):
    import main
    lines = iter(["I have a fever", "yes", "/details", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(lines))
    monkeypatch.setattr(sys, "argv", ["main.py", "chat"])
    monkeypatch.setattr(sys.stdout, "reconfigure", lambda **k: None, raising=False)
    assert main.main() == 0
    out = capsys.readouterr().out
    assert "Paracetamol" in out and "2. Biomedical NLP Agent" in out and "**" not in out and "Goodbye" in out


@pytest.mark.parametrize("text, hidden", [("I have a fever and I am allergic to ibuprofen", "Ibuprofen"), ("I have a fever. I have an aspirin allergy", "Ibuprofen"),
                                          ("I have a fever. I am allergic to Tylenol", "Acetaminophen")])
def test_allergy_withholds_the_medicine(text, hidden):
    m = pipeline.process({"text": text}, False)["medicines"]
    assert hidden not in [o["generic_name"] for o in m["options"]] and hidden in [w["generic_name"] for w in m["withheld"]]


def test_denied_allergy_child_and_age():
    assert pipeline.find_allergies("I am not allergic to ibuprofen") == []
    assert pipeline.process({"text": "my baby has a fever"}, False)["medicines"]["options"] == []
    assert pipeline.process({"text": "I am 12 and I have a fever"}, False)["medicines"]["options"] == []
    assert nlp.find_age("my age is 45") == 45 and nlp.find_age("I am 3 days into a fever") is None
    # denied first, stated later: the stated condition counts
    assert pipeline.process({"text": "I am not pregnant. I have a fever. Sorry, I am pregnant"}, False)["medicines"]["options"] == []
