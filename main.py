"""
main.py - command line for every stage of the project.  Run `python main.py -h`.
"""
import argparse
import json
import sys

import config

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def line(title):
    print(f"\n=== {title} " + "=" * max(3, 70 - len(title)))


def cmd_check(_):
    line("ENVIRONMENT CHECK")
    for name, ok, msg in config.check_environment():
        print(f"[{'OK' if ok else '!!'}] {name:<20} {msg}")
    from medagent.ollama_client import available
    ok, models = available()
    print(f"[{'OK' if ok else '--'}] {'Ollama (optional)':<20} {', '.join(models) if ok else 'not running'}")


def cmd_map(_):
    from medagent import mimic_mapping as mm
    line("MIMIC-IV DEMO 2.2 -> 517 FEATURES")
    df, rep = mm.build()
    print(f"Admissions: {len(df)}   Patients: {df.patient_group.nunique()}   Features: {df.shape[1] - len(mm.META)}")
    print(f"Features found in the data: {(rep.mapping_successful == 'yes').sum()}   unavailable: {(rep.mapping_successful == 'no').sum()}")
    print("Unavailable:", ", ".join(rep[rep.mapping_successful == "no"].biobert_feature_name))
    print("Target groups:", df.target.value_counts().to_dict())
    print(f"Saved: {mm.MAPPED}\nSaved: {mm.REPORT}")


def cmd_train_ner(_):
    from medagent import nlp_biobert
    line("TRAINING THE NER LAYER ON TOP OF BIOBERT (1-2 minutes)")
    t = nlp_biobert.train_ner()["handwritten_test"]
    print(f"Scores on {t['sentences']} unseen hand-written sentences")
    for k, label in (("biobert_only", "BioBERT only"), ("full_system", "BioBERT + vocabulary"), ("negation", "Negation")):
        print(f"  {label:<22} precision {t[k]['precision']:.3f}  recall {t[k]['recall']:.3f}  F1 {t[k]['f1']:.3f}")


def _print_metrics(m):
    print(f"Train: {m['train_admissions']} admissions / {m['train_patients']} patients   "
          f"Test: {m['test_admissions']} admissions / {m['test_patients']} patients (no patient in both)")
    print(f"\n{'Model':<32}{'Accuracy':>9}{'Precision':>10}{'Recall':>8}{'F1':>7}{'ROC-AUC':>9}{'CV accuracy':>16}{'User-style':>12}")
    for v in m["models"].values():
        t, cv = v["test"], v["cv5"]["accuracy"]
        print(f"{v['name']:<32}{t['accuracy']:>9.3f}{t['precision_macro']:>10.3f}{t['recall_macro']:>8.3f}{t['f1_macro']:>7.3f}"
              f"{t['roc_auc_ovr_macro']:>9.3f}{cv['mean']:>9.3f} ±{cv['std']:.3f}{v['test_user_style_input']['accuracy']:>12.3f}")
    print("\nPrecision, recall and F1 are macro averages. 'User-style' = accuracy when only age, gender, symptoms and history are known.")


def cmd_train(_):
    from medagent import ml_models
    line("TRAINING RANDOM FOREST, SVM AND GRADIENT BOOSTING")
    _print_metrics(ml_models.train())
    print(f"Plots saved in {config.MODELS}")


def cmd_check_parameters(_):
    from medagent import ml_models
    line("PARAMETER CHECK (cross-validation inside the training patients)")
    print(ml_models.check_parameters().to_string(index=False))


def cmd_evaluate(a):
    from medagent import ml_models
    m = ml_models.load_metrics()
    if not m:
        raise FileNotFoundError("No metrics yet. Run: python main.py train")
    line("MODEL EVALUATION")
    _print_metrics(m)
    for k in (["rf", "svm", "gb", "ensemble"] if a.model == "all" else [a.model]):
        line(m["models"][k]["name"])
        print(m["models"][k]["classification_report"])
        print("Confusion matrix (rows = actual, columns = predicted), order:", ", ".join(m["classes"]))
        for row in m["models"][k]["confusion_matrix"]:
            print("   ", row)


def cmd_build_kb(_):
    from medagent import kb_builder
    line("BUILDING MEDICINE KNOWLEDGE BASES FROM OFFICIAL SOURCES (about 3 minutes)")
    for n in kb_builder.build():
        print("  note:", n)
    for f in kb_builder.FILES.values():
        print("Saved:", f)


def cmd_kb_search(a):
    from medagent import medicine_kb
    for name in ("pakistan_drap", "international_openfda"):
        line(name)
        hits = medicine_kb.search(name, a.query)
        for h in hits:
            print(f"  {h['generic_name']:<17}{h['brand'][:34]:<36}{h['registration_no']:<16}{h['registration_status']}")
        if not hits:
            print("  nothing found")


def cmd_chain_start(_):
    from medagent.multichain_client import MultiChainClient
    print(MultiChainClient().start())


def cmd_chain_status(_):
    from medagent.multichain_client import MultiChainClient
    ok, msg = MultiChainClient().status()
    print(msg)
    return 0 if ok else 1


def cmd_chain_stop(_):
    from medagent.multichain_client import MultiChainClient
    print(MultiChainClient().stop())


def _policy_summary(p, txid):
    print(f"Policy {p['policy_id']} version {p['policy_version']}\nEffective  {p['effective_date']}\nStatus     {p['verification_status']}"
          f"\nHash       {p['policy_hash']}\nTxid       {txid}")
    for r in p["rules"]:
        print(f"  - {r['rule_id']:<24}{r['jurisdiction']:<4}{r['verification_status']}")
        for x in r["pending_amendments"]:
            print(f"      official site reports a pending amendment: {x}")


def cmd_policy_update(a):
    from medagent import governance
    line("CHECKING OFFICIAL SOURCES")
    u = governance.update_policy(a.jurisdiction)
    print("NEW VERSION PUBLISHED TO MULTICHAIN" if u["changed"] else "No change: the current version stays valid.")
    _policy_summary(u["policy"], u["txid"])


def cmd_policy_approve(_):
    from medagent import governance
    u = governance.approve_policy()
    print("No rule is waiting for review.") if not u else _policy_summary(u["policy"], u["txid"])


def cmd_policy_show(a):
    from medagent import governance
    p, c = governance.load_policy()
    line("CURRENT POLICY")
    _policy_summary(p, c["txid"])
    print("\nVerification:", json.dumps(c, indent=2))
    if a.json:
        print(json.dumps(p, indent=2, ensure_ascii=False))


def cmd_policy_history(_):
    from medagent.multichain_client import MultiChainClient
    line("POLICY HISTORY STORED ON THE BLOCKCHAIN")
    for i in MultiChainClient().items(config.POLICY_STREAM, config.POLICY_KEY, 50):
        p = i["json"]
        rule = next(r for r in p["rules"] if r["rule_type"] == "select_formulary")["parameters"]
        print(f"v{p['policy_version']:<3}{p['effective_date']}  {rule['jurisdiction']} -> {rule['formulary']:<22} "
              f"confirmations {i['confirmations']:<4} hash {p['policy_hash'][:16]}...  txid {i['txid'][:16]}...")


def cmd_json(a):
    """Print one kind of JSON. Only JSON is printed, so `> file.json` works too."""
    from medagent import governance, json_view
    from medagent.utils import read_json
    if a.what == "policy":
        found = [p for p, _ in json_view.policies() if a.version in (None, p["policy_version"])]
        if not found:
            raise ValueError("This policy version is not on the chain. See: python main.py policy-history")
        data = found[-1]
    elif a.what == "ledger":
        data = read_json(governance.LEDGER, {})
    elif a.what == "audit":
        data = [e | {"txid": t} for e, t in json_view.audits(count=a.last)]
    else:
        f = json_view.newest_request()
        if not f:
            raise FileNotFoundError("There is no request yet. Run: python main.py chat")
        data = read_json(f) if a.full else json_view.short_request(read_json(f))
    print(json.dumps(data, indent=2, ensure_ascii=False))


def cmd_policy_diff(a):
    from medagent import json_view
    p = {x["policy_version"]: x for x, _ in json_view.policies()}
    new = a.new or max(p, default=0)
    old = a.old or new - 1
    if old not in p or new not in p:
        raise ValueError(f"Versions on the chain: {', '.join(map(str, p)) or 'none'}")
    line(f"POLICY JSON: VERSION {old} -> VERSION {new}")
    print("(- old value, + new value)")
    print("\n".join(json_view.diff(p[old], p[new])))


def cmd_watch(_):
    from medagent import json_view
    line("WATCHING THE JSON ON THE BLOCKCHAIN")
    print("Leave this window open and work in another one. Stop with Ctrl+C.", flush=True)
    try:
        json_view.watch()
    except KeyboardInterrupt:
        print("\nStopped.")


def _request(a):
    return {"text": a.text, "age": a.age, "gender": a.gender, "history": a.history, "consent": a.consent}


def _print_result(r):
    for t in r["trace"]:
        print(f"{t['agent']:<36}{t['detail']}")
    if r["status"] == "blocked":
        print("\nREQUEST BLOCKED:", r["block_reason"])
        return
    if r["status"] == "failed":                          # an agent reported an error; nothing is guessed
        e = r["error"]
        print(f"\nREQUEST FAILED - agent '{e['agent']}' reported {e['code']}: {e['message']}")
        return
    print("\nPredictions (uncalibrated):")
    for p in r["predictions"].values():
        print(f"  {p['model']:<26}{p['prediction']:<28}{p['confidence_uncalibrated']:.1%}")
    print("\nMedicine references:")
    for o in r["medicines"]["options"]:
        print(f"  {o['generic_name']} [{', '.join(o['for_symptoms'])}]")
        for p in o["products"]:
            print(f"      {p['brand'][:38]:<40}{p['country']:<15}{p['registration_no']:<16}{p['registration_status']}")
    for w in r["medicines"]["withheld"]:
        print(f"  NOT SUGGESTED {w['generic_name']}: {w['reason']}")
    print("\nRecommendation:", r["recommendation"])
    print("\n" + r["disclaimer"])
    print("Report:", config.REPORTS / f"{r['processing_id']}.html")


def cmd_predict(a):
    from medagent import pipeline
    on = a.governance == "on"
    line(f"GOVERNANCE {'ENABLED' if on else 'DISABLED'}")
    r = pipeline.process(_request(a), on, a.model)
    _print_result(r)
    if a.explain and r["status"] == "completed":
        from medagent.ollama_client import explain
        text, msg = explain(r)
        line("PLAIN-LANGUAGE SUMMARY (OLLAMA)")
        print(text or "", f"[{msg}]", sep="\n")


def cmd_chat(a):
    """Prompt-based use: type a sentence, read the answer, ask again."""
    import os
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    from medagent import ml_models, nlp_biobert
    from medagent.chat import HELP, WELCOME, ChatSession, plain
    from medagent.multichain_client import MultiChainClient
    line("MEDICAL AGENT CHAT - EDUCATIONAL DEMONSTRATION, NOT MEDICAL ADVICE")
    print(MultiChainClient().status()[1])
    print("Loading BioBERT and the models ...")
    nlp_biobert.load_biobert(), nlp_biobert.load_head(), ml_models.load_models()
    chat = ChatSession(a.governance, a.model)
    print("\n" + plain(WELCOME) + "\n\n" + plain(HELP))
    while True:
        try:
            text = input(f"\nYou [{chat.mode.upper()}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            text = "/exit"
        if text.lower() in ("/exit", "/quit", "exit", "quit", "bye"):
            print("\nGoodbye.")
            return
        if text.lower() == "/details":
            for r in chat.results:
                line("GOVERNANCE " + ("ON" if r["governance_enabled"] else "OFF"))
                _print_result(r)
            if not chat.results:
                print("There is no answer yet.")
            continue
        try:
            print("\nAgent >", plain(chat.reply(text)))
        except (RuntimeError, OSError) as err:           # for example a CSV that is open in Excel; the chat goes on
            print("\nERROR:", err)


def cmd_compare(a):
    from medagent import pipeline
    from medagent.reports import comparison_html
    c = pipeline.compare(_request(a), a.model)
    line("GOVERNANCE ON")
    _print_result(c["on"])
    line("GOVERNANCE OFF")
    _print_result(c["off"])
    line("COMPARISON")
    for r in c["rows"]:
        print(f"{'*' if r['different'] else ' '} {r['item']}\n      ON : {r['governance_on']}\n      OFF: {r['governance_off']}")
    print("\n" + c["summary"])
    if c["rows"]:
        f = config.REPORTS / f"comparison_{c['on']['processing_id']}.html"
        f.write_text(comparison_html(c), encoding="utf-8")
        print("Comparison report:", f)


# ------------------------------------------------------------------ collaborative agents, CIA, API (added in Imp_v2)
def _print_log(r_or_file):
    """Print a collaboration log: every message between the agents, in the order it happened."""
    c = r_or_file["collaboration"] if "collaboration" in r_or_file else r_or_file
    line(f"COLLABORATION LOG {r_or_file.get('processing_id', '')}")
    print(f"{'#':>3} {'ms':>6}  {'from':<17}{'to':<17}{'message':<34}{'status':<10}result")
    for e in c["log"]:
        detail = e.get("summary") or e.get("detail") or (e.get("error") or {}).get("message", "")
        print(f"{e['seq']:>3} {e['t_ms']:>6}  {e['from']:<17}{e['to']:<17}{e['message_type']:<34}{e['status']:<10}{detail}")
    print(f"\nLog SHA-256: {c['log_sha256']}")
    if c.get("audit_log_entries"):
        print(f"The first {c['audit_log_entries']} entries are sealed on the blockchain with the audit entry (check: python main.py collab-log --verify)")


def _print_cia(r):
    line("CIA CONTROLS APPLIED TO THIS REQUEST")
    for k, rows in r["cia"].items():
        for e in rows:
            print(f"[{k[0].upper()}] {e['agent']:<17}{e['control'][:46]:<48}{e['result']}")


def cmd_run(a):
    """The collaborative workflow with the full message log and the CIA controls."""
    from medagent import pipeline
    on = a.governance == "on"
    line(f"COLLABORATIVE AGENTS - GOVERNANCE {'ENABLED' if on else 'DISABLED'} - MODEL {a.model.upper()}")
    r = pipeline.process(_request(a), on, a.model)
    _print_result(r)
    _print_log(r)
    _print_cia(r)


def cmd_why(a):
    """How the predicted diagnosis group follows from the symptoms: MIMIC evidence and the effect of each symptom."""
    from medagent import explain, pipeline
    on = a.governance == "on"
    r = pipeline.process(_request(a), on, a.model, save=False)
    if r["status"] != "completed":
        _print_result(r)
        return
    line("SYMPTOMS -> DIAGNOSIS GROUP: HOW THE PREDICTION IS REACHED")
    print(explain.format(explain.explain(r, a.model)))


def cmd_agents(_):
    from medagent.orchestrator import contracts
    line("AGENT CONTRACTS")
    for c in contracts():
        print(f"\n{c['title']}  ({'critical' if c['critical'] else 'non-critical'}, timeout {c['timeout_seconds']} s)\n  {c['responsibility']}")
        for kind, v in c["receives"].items():
            back = c["returns"][kind]
            print(f"  {kind:<26} FROM {', '.join(v['from'])}\n  {'':<26} GETS {v['input']}\n  {'':<26} GIVES {back['output']}\n  {'':<26} TO   {', '.join(back['to'])}")


def cmd_collab_log(a):
    from medagent import orchestrator
    from medagent.utils import read_json
    f = orchestrator.COLLAB_DIR / f"{a.processing_id}.json" if a.processing_id else orchestrator.latest_log()
    if not f or not f.exists():
        raise FileNotFoundError("No collaboration log yet. Run: python main.py run --consent --text \"I have a fever\"")
    data = read_json(f)
    if a.json:
        print(json.dumps(data, indent=2, ensure_ascii=False))
        return
    _print_log(data)
    if a.verify:
        v = orchestrator.verify_collaboration(data["processing_id"])
        line("INTEGRITY OF THIS LOG AGAINST THE BLOCKCHAIN")
        print(json.dumps(v, indent=2))


def cmd_chain_info(_):
    from medagent.multichain_client import MultiChainClient
    m = MultiChainClient()
    i, b = m.rpc("getinfo"), m.rpc("getblockchaininfo")
    line("MULTICHAIN NODE")
    for k in ("chainname", "version", "nodeaddress", "blocks", "connections", "port"):
        print(f"{k:<16}{i.get(k)}")
    print(f"{'rpc port':<16}{m.rpc_port}\n{'best block':<16}{b.get('bestblockhash')}\n{'protocol':<16}{i.get('protocolversion')}")


def cmd_streams(_):
    from medagent.multichain_client import MultiChainClient
    line("STREAMS")
    for s in MultiChainClient().rpc("liststreams"):
        print(f"{s['name']:<20}items {s.get('items', '?'):<6}keys {s.get('keys', '?'):<6}subscribed {s.get('subscribed')}  "
              f"open {s.get('restrict', {}).get('write') is False if isinstance(s.get('restrict'), dict) else s.get('open')}  created {s['createtxid'][:16]}...")


def cmd_policy_verify(a):
    from medagent.agents import policy_lifecycle
    line("GOVERNANCE AGENT + BLOCKCHAIN AGENT: POLICY VERIFICATION")
    r = policy_lifecycle(publish=a.publish, jurisdiction=a.jurisdiction)
    for s in r["steps"]:
        print(f"{s['step']:>2}. {s['name']:<36}{'OK  ' if s['ok'] else 'FAIL'}  {s['detail']}")
    print("\nRESULT:", "VERIFIED" if r["ok"] else "NOT VERIFIED")
    return 0 if r["ok"] else 1


def cmd_cia_check(_):
    from medagent import cia
    line("CIA CHECK - AVAILABILITY AND INTEGRITY OF THE AGENTS' RESOURCES")
    r = cia.readiness()
    for c in r["checks"]:
        print(f"[{'OK' if c['ok'] else '!!'}] {c['name']:<20}{c['detail']}")
    print(f"\nOverall status: {r['status'].upper()}")
    line("INTEGRITY OF PROTECTED FILES (SHA-256 against data/integrity/manifest.json)")
    for f in cia.verify_files():
        print(f"[{f['status']:<11}] {f['file']:<34}{(f['actual'] or '')[:24]}...")
    return 0 if r["status"] != "not_ready" else 1


def cmd_cia_matrix(_):
    from medagent import cia
    path = cia.export_matrix(config.ROOT / "documentation" / "CIA_mapping_matrix.csv")
    for row in cia.matrix_rows():
        print(f"\n{row['agent']}\n  C: {row['confidentiality']}\n  I: {row['integrity']}\n  A: {row['availability']}")
    print("\nSaved:", path)


def cmd_integrity_baseline(_):
    from medagent import cia
    m = cia.create_baseline()
    print(f"Recorded SHA-256 of {len(m['files'])} protected files in {cia.MANIFEST}")


def cmd_demo_tamper(_):
    from medagent import cia
    line("DEMONSTRATION: governance_rules.json EDITED WITHOUT A NEW VERIFIED HASH")
    for step, result in cia.tamper_demo():
        print(f"{step:<16}{result}")


def cmd_api(a):
    from medagent import api
    api.serve(insecure=a.insecure)


def cmd_api_cert(_):
    from medagent import api
    print("Certificate:", api.create_certificate(), "(self-signed for localhost, valid 365 days)")


def cmd_api_keys(_):
    from medagent import api
    print("New keys for clinician, auditor and admin written to", api.create_keys())
    print("Only their SHA-256 hashes are in .env. Restart the API so it reads the new hashes.")


def cmd_api_call(a):
    """Call the running API with the local key of a role and print the HTTP status and the JSON answer."""
    import requests
    from medagent import api
    cert, _ = api.tls_files()
    url = f"{'http' if a.insecure else 'https'}://localhost:{config.API_PORT}{a.path}"
    headers = {} if a.role == "none" else {"X-API-Key": api.read_key(a.role)}
    data = json.loads(a.data) if a.data else None
    print(f"{a.method} {url}   role: {a.role}" + (f"\nrequest body: {json.dumps(data)}" if data else ""))
    r = requests.request(a.method, url, json=data, headers=headers, timeout=300, verify=False if a.insecure else str(cert))
    print(f"HTTP {r.status_code}")
    print(json.dumps(r.json(), indent=2, ensure_ascii=False)[: a.max_chars])


def _needs_node(a):
    """Does this command read or write the blockchain?"""
    if a.cmd == "json":
        return a.what in ("policy", "audit")
    if a.cmd in ("predict", "chat"):
        return a.governance != "off"
    if a.cmd == "run":
        return a.governance != "off"
    return a.cmd in ("compare", "watch", "chain-info", "streams", "cia-check") or a.cmd.startswith("policy-") or \
        (a.cmd == "collab-log" and a.verify)


def _ensure_node():
    """Start the node in the background when it is off. If that fails, the command itself decides what to do."""
    from medagent.multichain_client import ChainError, MultiChainClient
    chain = MultiChainClient()
    if not chain.status()[0]:
        print("MultiChain node is off. Starting it in the background ...", file=sys.stderr)
        try:
            print(chain.start(), file=sys.stderr)        # stderr, so that printed JSON stays clean
        except (ChainError, OSError) as e:
            print(f"Could not start the node: {e}", file=sys.stderr)


def main():
    p = argparse.ArgumentParser(description="AI medical agent with BioBERT, MIMIC-IV demo, ML and MultiChain governance")
    s = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, text):
        q = s.add_parser(name, help=text)
        q.set_defaults(fn=fn)
        return q
    add("check", cmd_check, "check folders, files, MultiChain and Ollama")
    add("map", cmd_map, "create the 517-feature dataset and the mapping report")
    add("train-ner", cmd_train_ner, "train the symptom layer on top of BioBERT")
    add("train", cmd_train, "train and evaluate the three ML models")
    add("check-parameters", cmd_check_parameters, "compare the ML parameters with alternatives")
    q = add("evaluate", cmd_evaluate, "show the saved evaluation")
    q.add_argument("--model", choices=["rf", "svm", "gb", "ensemble", "all"], default="all")
    add("build-kb", cmd_build_kb, "download the medicine knowledge bases")
    add("kb-search", cmd_kb_search, "search both knowledge bases").add_argument("query")
    add("chain-start", cmd_chain_start, "create the chain if needed and start the node")
    add("chain-status", cmd_chain_status, "is the node ready?")
    add("chain-stop", cmd_chain_stop, "stop the node")
    q = add("policy-update", cmd_policy_update, "check official sources and publish a new version if needed")
    q.add_argument("--jurisdiction", choices=["PK", "US"], help="change the jurisdiction rule")
    add("policy-approve", cmd_policy_approve, "confirm rules after reading a changed official text")
    add("policy-show", cmd_policy_show, "read and verify the current policy").add_argument("--json", action="store_true")
    add("policy-history", cmd_policy_history, "list all versions stored on the chain")
    q = add("json", cmd_json, "print JSON: policy, ledger, audit or request")
    q.add_argument("what", choices=["policy", "ledger", "audit", "request"])
    q.add_argument("--version", type=int, help="policy version (default: newest)")
    q.add_argument("--last", type=int, default=1, help="how many audit entries")
    q.add_argument("--full", action="store_true", help="request with all 517 features")
    q = add("policy-diff", cmd_policy_diff, "show what changed in the policy JSON between two versions")
    q.add_argument("old", type=int, nargs="?", help="default: the version before the newest")
    q.add_argument("new", type=int, nargs="?", help="default: the newest version")
    add("watch", cmd_watch, "show every new policy and audit JSON as it is written")
    # collaborative agents, CIA and the HTTP API
    q = add("run", cmd_run, "collaborative agent workflow with message log and CIA controls")
    q.add_argument("--text", required=True)
    q.add_argument("--age", type=int)
    q.add_argument("--gender", choices=["F", "M"])
    q.add_argument("--history")
    q.add_argument("--consent", action="store_true")
    q.add_argument("--governance", choices=["on", "off"], default="on")
    q.add_argument("--model", choices=["rf", "svm", "gb", "all"], default="all")
    q = add("why", cmd_why, "show how the predicted diagnosis group follows from the symptoms (MIMIC evidence, effect of each symptom)")
    q.add_argument("--text", required=True)
    q.add_argument("--age", type=int)
    q.add_argument("--gender", choices=["F", "M"])
    q.add_argument("--history")
    q.add_argument("--consent", action="store_true")
    q.add_argument("--governance", choices=["on", "off"], default="on")
    q.add_argument("--model", choices=["rf", "svm", "gb", "all"], default="all")
    add("agents", cmd_agents, "show what each agent receives, from whom, and what it returns to whom")
    q = add("collab-log", cmd_collab_log, "show the collaboration log of the newest (or a given) request")
    q.add_argument("processing_id", nargs="?")
    q.add_argument("--verify", action="store_true", help="compare the log with the hash sealed on the blockchain")
    q.add_argument("--json", action="store_true")
    add("chain-info", cmd_chain_info, "blockchain information of the node")
    add("streams", cmd_streams, "streams on the chain with item counts")
    q = add("policy-verify", cmd_policy_verify, "10-step policy verification by the governance and blockchain agents")
    q.add_argument("--publish", action="store_true", help="check the official sources and publish a new version if needed")
    q.add_argument("--jurisdiction", choices=["PK", "US"])
    add("cia-check", cmd_cia_check, "health and integrity checks (availability + integrity)")
    add("cia-matrix", cmd_cia_matrix, "print and save the CIA mapping matrix (CSV)")
    add("integrity-baseline", cmd_integrity_baseline, "record SHA-256 of the protected files after a deliberate rebuild")
    add("demo-tamper", cmd_demo_tamper, "edit governance_rules.json without a new hash, show the detection, restore it")
    add("api", cmd_api, "start the HTTPS API on 127.0.0.1").add_argument("--insecure", action="store_true", help="plain HTTP (local tests only)")
    add("api-cert", cmd_api_cert, "create the self-signed TLS certificate")
    add("api-keys", cmd_api_keys, "create API keys for clinician, auditor and admin")
    q = add("api-call", cmd_api_call, "call the running API with the local key of a role")
    q.add_argument("method", choices=["GET", "POST"])
    q.add_argument("path", help="for example /api/v1/health/ready")
    q.add_argument("--role", choices=["clinician", "auditor", "admin", "none"], default="clinician")
    q.add_argument("--data", help="JSON body")
    q.add_argument("--insecure", action="store_true")
    q.add_argument("--max-chars", type=int, default=6000)
    for name, fn, text in (("predict", cmd_predict, "run one request"), ("compare", cmd_compare, "run one request with governance on and off")):
        q = add(name, fn, text)
        q.add_argument("--text", required=True)
        q.add_argument("--age", type=int)
        q.add_argument("--gender", choices=["F", "M"])
        q.add_argument("--history")
        q.add_argument("--consent", action="store_true", help="the user explicitly agrees to the processing of health data")
        q.add_argument("--model", choices=["rf", "svm", "gb", "all"], default="all")
        if name == "predict":
            q.add_argument("--governance", choices=["on", "off"], default="on")
            q.add_argument("--explain", action="store_true", help="add a summary written by Ollama")
    q = add("chat", cmd_chat, "talk to the agent: type a sentence, get a text answer")
    q.add_argument("--governance", choices=["on", "off", "compare"], default="on")
    q.add_argument("--model", choices=["rf", "svm", "gb", "all"], default="all")
    a = p.parse_args()
    from medagent.governance import PolicyError
    from medagent.multichain_client import ChainError
    try:
        if _needs_node(a):
            _ensure_node()
        return a.fn(a) or 0
    except (ChainError, PolicyError, FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"ERROR: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
