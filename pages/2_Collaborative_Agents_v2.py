"""
Results screen for the 10 collaborative agents (API v2).
It calls the running HTTPS API (python main.py api) with the local clinician key, so every agent runs through its own endpoint.
"""
import sys
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from medagent.api import read_key  # noqa: E402

API = "https://localhost:8443"
CERT = ROOT / "certs" / "cert.pem"

st.set_page_config(page_title="Collaborative Agents v2", layout="wide")
st.title("Collaborative AI Healthcare Agents (API v2)")
st.caption("AI-GENERATED EDUCATIONAL MEDICAL RECOMMENDATION — NOT A VALID CLINICAL PRESCRIPTION.")


def call(method, path, **kw):
    try:
        key = read_key("clinician")
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()
    try:
        r = requests.request(method, API + path, headers={"X-API-Key": key}, verify=str(CERT) if CERT.exists() else True, timeout=600, **kw)
    except requests.ConnectionError:
        st.error(f"The API is not running at {API}. Start it with: python main.py api")
        st.stop()
    return r.status_code, r.json()


def worst(c):
    s = {c[p]["status"] for p in ("confidentiality", "integrity", "availability")}
    return next(x for x in ("FAIL", "DEGRADED", "NOT IMPLEMENTED", "PASS") if x in s)


def badge(status):
    return {"PASS": "🟢 PASS", "FAIL": "🔴 FAIL", "DEGRADED": "🟠 DEGRADED", "NOT IMPLEMENTED": "⚪ NOT IMPLEMENTED"}.get(status, status)


with st.form("submit"):
    text = st.text_area("Symptoms", "I have headache, fever, nausea and body pain.")
    c1, c2, c3, c4 = st.columns(4)
    age = c1.number_input("Age", 0, 120, 30)
    gender = c2.selectbox("Gender", ["F", "M", None])
    consent = c3.checkbox("Patient consent", True)
    governance = c4.radio("Governance", ["on", "off"], horizontal=True)
    history = st.text_input("Medical history (optional)", "")
    go = st.form_submit_button("Run all agents")

if go:
    body = {"text": text, "age": int(age), "gender": gender, "consent": consent, "governance": governance, "history": history or None}
    with st.spinner("Agents are calling each other's APIs..."):
        code, rec = call("POST", "/api/v2/patient/submit", json=body)
    st.session_state["v2_result"] = (code, rec)

if "v2_result" in st.session_state:
    code, rec = st.session_state["v2_result"]
    if code != 200 or "report" not in rec:
        st.error(f"HTTP {code}: {rec.get('error') or rec.get('detail') or rec}")
        st.stop()
    st.write(f"**Request** `{rec['request_id']}` · **session** `{rec['session_id']}` · **status** {rec['status']} · "
             f"**governance** {rec['governance'].upper()} · {rec['ms']} ms")
    if rec.get("stopped"):
        st.warning(f"Stopped: {rec['stopped']['code']} — {rec['stopped']['message']}")
    rep = rec.get("report") or {}

    st.header("A. Patient input")
    a = rep.get("A_patient", {})
    st.write("Input (identifiers redacted):", a.get("input_redacted"))
    st.write("Symptoms:", ", ".join(a.get("symptoms", [])) or "none", " · Negated:", ", ".join(a.get("negated_symptoms", [])) or "none")
    st.json(a.get("context", {}), expanded=False)

    st.header("B. Agent execution (real API calls)")
    st.dataframe(pd.DataFrame(rep.get("B_agent_execution", rec.get("trace", []))), use_container_width=True, hide_index=True)

    st.header("C. Governance")
    g = rep.get("C_governance", {})
    st.write(f"Mode **{g.get('mode')}** · allowed **{g.get('allowed')}** · consent **{g.get('consent')}**")
    if g.get("policy"):
        st.json(g["policy"], expanded=False)
    if g.get("rules"):
        st.dataframe(pd.DataFrame(g["rules"]), use_container_width=True, hide_index=True)
    if g.get("audit"):
        st.write("Audit on MultiChain:", g["audit"])
    if g.get("note"):
        st.info(g["note"])

    st.header("D. CIA per agent (measured at runtime)")
    rows = [{"agent": c.get("agent"), "endpoint": c.get("endpoint"), "C": badge(c["confidentiality"]["status"]),
             "I": badge(c["integrity"]["status"]), "A": badge(c["availability"]["status"]), "overall": badge(worst(c))}
            for c in rep.get("D_cia", rec.get("cia", [])) if "confidentiality" in c]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    with st.expander("Executed controls and evidence"):
        st.json(rep.get("D_cia", rec.get("cia", [])), expanded=False)

    st.header("E. Disease prediction")
    e = rep.get("E_prediction", {})
    if e.get("decision") == "accepted":
        st.success(f"Disease category: {e.get('disease')} (model {e.get('selected_model')})")
    else:
        st.warning(f"Uncertain — no disease shown. {e.get('reason') or ''}")
    st.caption(e.get("score_note", ""))
    if e.get("ranked"):
        st.dataframe(pd.DataFrame(e["ranked"]), use_container_width=True, hide_index=True)
    for m in e.get("model_checks") or []:
        with st.expander(f"{m['model']}: {'eligible' if m['eligible'] else 'not eligible'} (CV macro-F1 {m.get('cv_f1_macro')})"):
            st.dataframe(pd.DataFrame(m["checks"]), use_container_width=True, hide_index=True)
    if e.get("confidence_checks"):
        st.write("Confidence checks:", e["confidence_checks"])
    if e.get("body_system_group"):
        st.caption(f"Body-system group (NOT a disease): {e['body_system_group']}")

    st.header("F. Medicines and DRAP")
    f = rep.get("F_medicines", {})
    dm = f.get("disease_mapping") or {}
    st.write(f"Disease → medicine: **{dm.get('status')}**")
    if dm.get("mapped"):
        st.dataframe(pd.DataFrame(dm["mapped"]), use_container_width=True, hide_index=True)
    if f.get("drap_records"):
        st.dataframe(pd.DataFrame(f["drap_records"]), use_container_width=True, hide_index=True)
    if f.get("not_found_in_drap"):
        st.write("Not found in DRAP:", ", ".join(f["not_found_in_drap"]))
    if f.get("withheld"):
        st.write("Withheld:", f["withheld"])
    if f.get("note"):
        st.info(f["note"])

    st.header("G. Safety")
    sg = rep.get("G_safety", {})
    st.error(sg.get("disclaimer", ""))
    for w in sg.get("warnings", []):
        st.write("•", w)
    st.caption(f"Report SHA-256: {rep.get('report_sha256')}")

with st.sidebar:
    if st.button("Agent status"):
        st.json(call("GET", "/api/v2/agents/status")[1], expanded=False)
