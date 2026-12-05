"""
app.py - Streamlit interface.  Start with:  streamlit run app.py
"""
import json

import pandas as pd
import streamlit as st

import config
from medagent import governance, medicine_kb, ml_models, nlp_biobert, ollama_client, pipeline
from medagent.chat import WELCOME, ChatSession
from medagent.mimic_mapping import MAPPED, REPORT
from medagent.multichain_client import ChainError, MultiChainClient
from medagent.reports import comparison_html, report_html

st.set_page_config(page_title="Governed medical agent", page_icon=":material/medical_information:", layout="wide")
CHAIN = MultiChainClient()
MODELS = {"All three + ensemble": "all", "Random Forest": "rf", "SVM": "svm", "Gradient Boosting": "gb"}


@st.cache_resource(show_spinner="Loading BioBERT v1.1 from the local folder ...")
def warm_up():
    """Load the heavy models once per server start."""
    nlp_biobert.load_biobert()
    nlp_biobert.load_head()
    ml_models.load_models()
    return True


def frame(rows, **kw):
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", **kw)
    else:
        st.caption("Nothing to show.")


# ------------------------------------------------------------------ sidebar: settings and status
with st.sidebar:
    st.header("Settings")
    mode = st.radio("Governance", ["ON", "OFF", "Compare ON and OFF"])
    model = MODELS[st.selectbox("Machine learning model", list(MODELS))]
    use_ollama = st.toggle("Plain-language summary (Ollama)", value=False)

    st.header("System status")
    ready, message = CHAIN.status()
    (st.success if ready else st.error)(message if ready else "MultiChain node is not ready")
    if not ready:
        st.caption(message)
        if st.button("Start MultiChain node"):
            try:
                CHAIN.start()
                st.rerun()
            except ChainError as err:
                st.error(str(err))
    try:
        policy, check = governance.load_policy(CHAIN)
        st.write(f"**Policy version:** {policy['policy_version']}")
        (st.success if check["chain_verified"] else st.warning)(check["status"])
        if check.get("warning"):
            st.warning(check["warning"])
        st.caption(f"Sources last checked: {check['last_source_check']}")
    except governance.PolicyError as err:
        policy = None
        st.error(str(err))
    for name, kb in medicine_kb.kb_status().items():
        st.write(f"**{name}:** " + (f"{kb['medicines']} medicines, {kb['products']} products" if kb["ready"] else "missing"))

# ------------------------------------------------------------------ main page
st.title("Medical agent with blockchain governance")
st.warning(pipeline.DISCLAIMER)
tab_prompt, tab_chat, tab_gov, tab_models, tab_kb = st.tabs(["Chat", "Form", "Governance", "Model evaluation", "Medicine search"])


def show_collaboration(r):
    """The collaboration log (every message between the agents) and the CIA controls applied to this request."""
    with st.expander("Agent collaboration log"):
        st.caption("Every row is one structured JSON message, sealed with SHA-256 and validated by the receiving agent. "
                   f"Log hash: {r['collaboration']['log_sha256'][:16]}...")
        frame([{"#": e["seq"], "ms": e["t_ms"], "From": e["from"], "To": e["to"], "Message": e["message_type"], "Status": e["status"],
                "Result": e.get("summary") or e.get("detail") or (e.get("error") or {}).get("message", "")} for e in r["collaboration"]["log"]])
    with st.expander("Confidentiality, Integrity and Availability controls applied"):
        frame([{"CIA": k.capitalize(), "Agent": e["agent"], "Control": e["control"], "Result": e["result"]}
               for k, rows in r["cia"].items() for e in rows])


def show_result(r):
    """Display one finished run."""
    if r["status"] == "blocked":
        st.error(f"Request stopped by the governance rules: {r['block_reason']}")
        show_collaboration(r)
        return
    if r["status"] == "failed":                          # an agent reported an error; nothing is guessed
        e = r["error"]
        st.error(f"The agents could not finish this request: {e['message']} (agent: {e['agent']}, code: {e['code']})")
        show_collaboration(r)
        return
    if r["emergency_alerts"]:
        st.error(r["recommendation"])
    x, f, m = r["extraction"], r["final_prediction"], r["medicines"]

    st.subheader("Medicine references")
    st.caption(f"Jurisdiction: {r['jurisdiction']}. Knowledge base: {medicine_kb.load_kb(m['formulary'])['title']}.")
    if m["blocked"]:
        st.warning(m["blocked"])
    for o in m["options"]:
        with st.container(border=True):
            st.markdown(f"**{o['generic_name']}** ({o['category']}), listed for: {', '.join(o['for_symptoms'])}")
            if o["scope_note"]:
                st.info(o["scope_note"])
            frame([{"Brand": p["brand"], "Company": p["company"], "Country": p["country"], "Registration": p["registration_no"],
                    "Status": p["registration_status"], "Source": p["source_url"]} for p in o["products"]],
                  column_config={"Source": st.column_config.LinkColumn(display_text="Open record")})
            with st.expander("Contraindications and warnings from the official text"):
                st.text(f"Contraindications: {o['contraindications']}\n\nWarnings: {o['warnings']}\n\nSource: {o['clinical_source']}\n{o['clinical_url']}")
    for w in m["withheld"]:
        st.write(f"Not suggested: **{w['generic_name']}**. {w['reason']}")
    if m["not_covered"]:
        st.write("No medicine reference for: " + ", ".join(m["not_covered"]))
    if not r["emergency_alerts"]:
        st.info(r["recommendation"])
    st.caption("Still unknown: " + ", ".join(r["missing_information"]))

    st.subheader("Predicted body-system group")
    c = st.columns(3)
    c[0].metric("Prediction", f["prediction"])
    c[1].metric("Confidence (uncalibrated)", f"{f['confidence_uncalibrated']:.0%}")
    c[2].metric("Accuracy with user-style input", f"{f['test_accuracy_user_style_input']:.0%}",
                f"baseline {f['baseline_accuracy']:.0%}", delta_color="off", delta_arrow="off")
    st.caption(f"{f['meaning']} Reliability: {f['reliability']}. It was not used to choose medicines.")
    frame([{"Model": p["model"], "Prediction": p["prediction"], "Confidence": p["confidence_uncalibrated"], **p["probabilities"]}
           for p in r["predictions"].values()])

    with st.expander("Symptoms extracted with BioBERT", expanded=True):
        frame([{"Words": s["text"], "Standard term": s["name"], "Denied": s["negated"], "Severity": s["severity"],
                "Method": s["method"], "Score": s["score"]} for s in x["symptoms"]])
        st.caption(f"Duration: {', '.join(x['duration']) or 'not given'}. History: {', '.join(c['name'] for c in x['conditions']) or 'not given'}.")
        if x["unmapped"]:
            st.caption("Not matched with enough certainty: " + ", ".join(u["text"] for u in x["unmapped"]))
    with st.expander(f"{r['features']['dimension']}-feature representation"):
        st.write(f"{r['features']['known']} known, {r['features']['not_mentioned']} not mentioned (unknown, not absent).")
        only = st.checkbox("Show only known features", True, key="known" + r["processing_id"])
        frame([v for v in r["features"]["vector"] if not only or v["status"] != "not_mentioned"])
    with st.expander("Match in the MIMIC-IV Demo dataset (version 2.2)"):
        frame(r["mimic_mapping"])
    if r["governance"]:
        with st.expander("Governance rules applied"):
            g = r["governance"]
            st.write(f"Policy v{g['policy_version']}: {g['check']['status']}")
            st.code(f"policy txid  {g['check']['txid']}\npolicy hash  {g['policy_hash']}\naudit txid   {g['audit_txid']}", language=None)
            frame(g["rules"])
    with st.expander("Agent steps"):
        frame(r["trace"])
    show_collaboration(r)

    pid = r["processing_id"]
    rows = [{"processing_id": pid, "generic_name": o["generic_name"], "brand": p["brand"], "country": p["country"],
             "registration_no": p["registration_no"], "status": p["registration_status"], "predicted_group": f["prediction"]}
            for o in m["options"] for p in o["products"]] or [{"processing_id": pid, "recommendation": r["recommendation"]}]
    d = st.columns(3)
    d[0].download_button("Download report (HTML)", report_html(r), f"{pid}.html", "text/html", key="h" + pid)
    d[1].download_button("Download JSON", json.dumps(r, indent=2, ensure_ascii=False), f"{pid}.json", "application/json", key="j" + pid)
    d[2].download_button("Download CSV", pd.DataFrame(rows).to_csv(index=False), f"{pid}.csv", "text/csv", key="c" + pid)


with tab_prompt:
    # Prompt-based use: the same ChatSession class as `python main.py chat`
    if "chat" not in st.session_state:
        st.session_state.chat, st.session_state.talk = ChatSession(chain=CHAIN), [("assistant", WELCOME)]
    chat = st.session_state.chat
    box = st.container()
    prompt = st.chat_input("Type your symptoms or a follow-up", max_chars=2000)
    if prompt:
        chat.mode, chat.model = {"ON": "on", "OFF": "off"}.get(mode, "compare"), model
        st.session_state.talk.append(("user", prompt))
        try:
            warm_up()
            with box, st.spinner("The agents are working ..."):
                if prompt.strip().lower() == "/why":         # how the diagnosis group follows from the symptoms
                    answer = chat.reply("/why")
                    answer = f"```text\n{answer}\n```" if chat.results else answer
                else:
                    answer = chat.reply(prompt) if not prompt.startswith("/") or prompt.strip() == "/new" else "Please use the settings on the left and the button below. Type /why to see how the prediction follows from your symptoms."
                if use_ollama and chat.results and answer.startswith("**I understood"):
                    answer += "\n\n**In simple words:** " + chat.reply("/explain")
        except (RuntimeError, OSError) as err:
            answer = f"Error: {err}"
        st.session_state.talk.append(("assistant", answer))
    with box:
        for role, words in st.session_state.talk:
            with st.chat_message(role):
                if role == "assistant":
                    st.markdown(words)
                else:
                    st.text(words)                       # user text is never read as Markdown
    left, right = st.columns(2)
    if left.button("New conversation", key="new_chat"):
        del st.session_state.chat, st.session_state.talk
        st.rerun()
    for res in chat.results:
        if res["status"] == "completed":
            label = "ON" if res["governance_enabled"] else "OFF"
            right.download_button(f"Download report (governance {label})", report_html(res), f"{res['processing_id']}.html", "text/html",
                                  key="chat" + res["processing_id"])

with tab_chat:
    with st.form("request"):
        text = st.text_area("Describe the symptoms", placeholder="I have nausea, vomiting, cough and fever.", max_chars=2000, height=100)
        a, b, c = st.columns([1, 1, 3])
        age = a.number_input("Age (optional)", 0, 120, value=None)
        gender = b.selectbox("Gender (optional)", ["Not given", "Female", "Male"])
        history = c.text_input("Medical history (optional)", placeholder="asthma, high blood pressure")
        consent = st.checkbox("I agree that the health information above is processed for this educational demonstration.")
        go = st.form_submit_button("Submit", type="primary")
    if go:
        req = {"text": text, "age": None if age is None else int(age), "gender": {"Female": "F", "Male": "M"}.get(gender),
               "history": history, "consent": consent}
        try:
            warm_up()
            with st.spinner("The agents are working ..."):
                if mode.startswith("Compare"):
                    st.session_state.out = ("compare", pipeline.compare(req, model, CHAIN), None)
                else:
                    res = pipeline.process(req, mode == "ON", model, CHAIN)
                    note = ollama_client.explain(res) if use_ollama and res["status"] == "completed" else None
                    st.session_state.out = ("single", res, note)
        except (ValueError, FileNotFoundError, RuntimeError) as err:
            st.session_state.pop("out", None)
            st.error(str(err))
    if "out" in st.session_state:
        kind, out, note = st.session_state.out
        if kind == "single":
            if note:
                if note[0]:
                    st.info(note[0])
                st.caption(note[1])
            show_result(out)
        else:
            st.subheader("Governance ON compared with OFF")
            st.write(out["summary"])
            if out["rows"]:
                # st.table wraps long cells, so the medicine row is fully readable
                # a 64-character transaction id has no spaces and would push the other columns aside; the reports keep it in full
                short = lambda v: v[:16] + "..." if len(str(v)) == 64 and " " not in v else v
                st.table(pd.DataFrame([{"Item": r["item"], "Governance ON": short(r["governance_on"]), "Governance OFF": r["governance_off"],
                                        "Different": "yes" if r["different"] else "no"} for r in out["rows"]]).set_index("Item"))
                st.download_button("Download comparison (HTML)", comparison_html(out), f"comparison_{out['on']['processing_id']}.html", "text/html")
            left, right = st.tabs(["Details: governance ON", "Details: governance OFF"])
            with left:
                show_result(out["on"])
            with right:
                show_result(out["off"])

with tab_gov:
    st.write("MultiChain stores and proves the policy. Python executes the rules.")
    if policy:
        st.code(f"policy   {policy['policy_id']} v{policy['policy_version']}\nhash     {policy['policy_hash']}\ntxid     {check['txid']}", language=None)
        frame([{"Rule": r["rule_id"], "Regulation": r["regulation"], "Jurisdiction": r["jurisdiction"], "Description": r["rule_description"],
                "Effective": r["effective_date"], "Retrieved": r["retrieval_date"], "Status": r["verification_status"],
                "Pending amendments": "; ".join(r["pending_amendments"]) or "none", "Source": r["source_url"]} for r in policy["rules"]])
        with st.expander("Policy JSON"):
            st.json(policy)
    if ready:
        with st.form("policy"):
            choice = st.selectbox("Jurisdiction rule", ["Keep current", "PK", "US"],
                                  help="Changing the rule publishes a new policy version; it takes effect with the next request.")
            if st.form_submit_button("Check official sources and update policy"):
                try:
                    with st.spinner("Downloading the official texts ..."):
                        u = governance.update_policy(None if choice == "Keep current" else choice, chain=CHAIN)
                    st.success(f"Version {u['policy']['policy_version']} published: {u['txid']}" if u["changed"] else "No change: the current version stays valid.")
                except ChainError as err:
                    st.error(str(err))
        try:
            st.subheader("Versions on the blockchain")
            frame([{"Version": i["json"]["policy_version"], "Effective": i["json"]["effective_date"], "Hash": i["json"]["policy_hash"],
                    "Transaction": i["txid"], "Confirmations": i["confirmations"]} for i in CHAIN.items(config.POLICY_STREAM, config.POLICY_KEY, 50)])
        except ChainError as err:
            st.caption(str(err))

with tab_models:
    m = ml_models.load_metrics()
    if not m:
        st.info("Models are not trained yet. Run: python main.py train")
    else:
        st.write(f"Target: {m['target']}. Trained on {m['train_admissions']} admissions of {m['train_patients']} patients, "
                 f"tested on {m['test_admissions']} admissions of {m['test_patients']} other patients.")
        frame([{"Model": v["name"], "Accuracy": v["test"]["accuracy"], "Precision": v["test"]["precision_macro"], "Recall": v["test"]["recall_macro"],
                "F1": v["test"]["f1_macro"], "ROC-AUC": v["test"]["roc_auc_ovr_macro"], "CV accuracy": v["cv5"]["accuracy"]["mean"],
                "Accuracy, user-style input": v["test_user_style_input"]["accuracy"]} for v in m["models"].values()])
        st.caption("A useful model must beat the baseline row. Precision, recall and F1 are macro averages.")
        left, right = st.columns(2)
        left.image(str(config.MODELS / "model_comparison.png"))
        right.image(str(config.MODELS / "confusion_matrices.png"))
        pick = st.selectbox("Classification report", list(m["models"]), format_func=lambda k: m["models"][k]["name"], index=0)
        st.code(m["models"][pick]["classification_report"], language=None)
    for label, path in (("Mapped dataset (CSV)", MAPPED), ("Feature mapping report (CSV)", REPORT)):
        if path.exists():
            st.download_button(label, path.read_bytes(), path.name, "text/csv")

with tab_kb:
    q = st.text_input("Search by generic name, brand or symptom", "paracetamol")
    for name in ("pakistan_drap", "international_openfda"):
        try:
            st.subheader(medicine_kb.load_kb(name)["title"])
            frame(medicine_kb.search(name, q) if q.strip() else [])
        except FileNotFoundError as err:
            st.info(str(err))
