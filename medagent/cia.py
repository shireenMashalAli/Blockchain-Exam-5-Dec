"""
cia.py - Confidentiality, Integrity and Availability controls that are shared by several agents.

  CONFIDENTIALITY  on_chain_guard(): an audit entry may only contain ids, hashes, versions and rule results.
                   Anything else (symptoms, text, age ...) is refused BEFORE it reaches MultiChain,
                   because a blockchain entry can never be deleted.
  INTEGRITY        a manifest of SHA-256 hashes of the files the agents rely on (mapped MIMIC CSV,
                   feature schema, models, knowledge bases). An agent checks its files before use.
                   The append-only user CSV is checked before every append and re-sealed afterwards.
  AVAILABILITY     with_retry(): retries a temporary failure with growing waits.
                   readiness(): one health report (node, policy, models, BioBERT, knowledge bases, files).
"""
import json
import time

import config
from medagent.messages import errors
from medagent.utils import get_logger, now, read_json, sha256, write_json

log = get_logger("cia")
INTEGRITY_DIR = config.DATA / "integrity"
INTEGRITY_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST = INTEGRITY_DIR / "manifest.json"


def protected_files():
    """Files whose silent change would corrupt a result: name -> path (read by the agents, never by users)."""
    from medagent.features import SCHEMA
    from medagent.medicine_kb import FILES
    from medagent.mimic_mapping import MAPPED, REPORT
    files = {"mimic_biobert_517_mapped.csv": MAPPED, "feature_mapping_report.csv": REPORT, "feature_schema_517.csv": SCHEMA,
             "ml_metrics.json": config.MODELS / "ml_metrics.json", "biobert_ner_head.joblib": config.MODELS / "biobert_ner_head.joblib"}
    files |= {f"{k}.joblib": config.MODELS / f"{k}.joblib" for k in ("rf", "svm", "gb")}
    files |= {p.name: p for p in FILES.values()}
    return files


def file_hash(path):
    """SHA-256 of a file's bytes, read in blocks so large files do not fill the memory."""
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ------------------------------------------------------------------ INTEGRITY: file manifest
def create_baseline():
    """Record the current hash of every protected file. Run only after a deliberate rebuild (map, train, build-kb).

    Output: the manifest dictionary. It is also written to data/integrity/manifest.json.
    """
    manifest = read_json(MANIFEST, {"files": {}, "append_only": {}})
    manifest["files"] = {n: {"sha256": file_hash(p), "bytes": p.stat().st_size, "recorded_at": now()}
                         for n, p in protected_files().items() if p.exists()}
    manifest["baseline_created_at"] = now()
    write_json(MANIFEST, manifest)
    log.info("Integrity baseline recorded for %d files", len(manifest["files"]))
    return manifest


def verify_files(names=None):
    """Compare protected files with the manifest.

    Input: optional list of file names (default: all). Output: list of {file, status, expected, actual}.
    Status: OK, MODIFIED, MISSING or NO BASELINE. A caller decides whether a problem stops processing.
    """
    manifest, out = read_json(MANIFEST, {"files": {}}), []
    for name, path in protected_files().items():
        if names and name not in names:
            continue
        expected = manifest["files"].get(name, {}).get("sha256")
        actual = file_hash(path) if path.exists() else None
        status = ("MISSING" if actual is None else "NO BASELINE" if expected is None
                  else "OK" if actual == expected else "MODIFIED")
        out.append({"file": name, "status": status, "expected": expected, "actual": actual})
    return out


def check_append_only(path):
    """Before appending to an append-only CSV: is the file still exactly as we left it last time?

    Output: (ok, message). A file that was never sealed is accepted and sealed after the append.
    """
    sealed = read_json(MANIFEST, {}).get("append_only", {}).get(str(path))
    if not sealed or not path.exists():
        return True, "not sealed yet"
    actual = file_hash(path)
    return (actual == sealed["sha256"],
            "unchanged since the last append" if actual == sealed["sha256"] else
            f"{path.name} was changed outside the program after {sealed['sealed_at']}")


def seal_append_only(path):
    """After a successful append: remember the new hash of the file."""
    manifest = read_json(MANIFEST, {"files": {}, "append_only": {}})
    manifest.setdefault("append_only", {})[str(path)] = {"sha256": file_hash(path), "sealed_at": now()}
    write_json(MANIFEST, manifest)


# ------------------------------------------------------------------ CONFIDENTIALITY: what may go on the chain
AUDIT_ENTRY_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["processing_id", "time", "policy_version", "policy_hash", "allowed", "rules", "formulary"],
    "properties": {
        "processing_id": {"type": "string", "pattern": "^PROC-[0-9A-F]{12}$"},
        "time": {"type": "string", "maxLength": 40},
        "policy_version": {"type": "integer"},
        "policy_hash": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
        "allowed": {"type": "boolean"},
        "rules": {"type": "object", "additionalProperties": {"enum": ["pass", "BLOCK"]}},
        "formulary": {"enum": [None, "pakistan_drap", "international_openfda"]},
        "stage": {"enum": ["pre-processing", "release"]},
        "agents_completed": {"type": "array", "items": {"type": "string", "pattern": "^[a-z_]+$"}},
        "collaboration_log_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
    },
}


def on_chain_guard(entry):
    """Refuse an audit entry that contains anything except ids, hashes, versions and rule results.

    Error handling: raises ValueError listing every field that is not allowed. Nothing is published then.
    """
    found = errors(AUDIT_ENTRY_SCHEMA, entry)
    if found:
        raise ValueError("Refused to publish on the blockchain (possible health data): " + "; ".join(found[:5]))
    return entry


# ------------------------------------------------------------------ AVAILABILITY
def with_retry(call, attempts=3, first_wait=0.5, transient=None, on_retry=None):
    """Run `call()`; on a temporary failure wait 0.5 s, 1 s, ... and try again.

    Inputs: a function without arguments, the number of attempts, the first wait, the exception types that count
    as temporary and an optional callback(attempt, error). Output: (result, attempts_used).
    Error handling: the last error is raised again after the final attempt; other errors are raised at once.
    """
    from medagent.multichain_client import ChainError
    import requests
    transient = transient or (ChainError, requests.ConnectionError, requests.Timeout, TimeoutError)
    for attempt in range(1, attempts + 1):
        try:
            return call(), attempt
        except transient as e:
            if attempt == attempts:
                raise
            if on_retry:
                on_retry(attempt, e)
            log.warning("Attempt %d failed (%s); retrying", attempt, str(e)[:120])
            time.sleep(first_wait * 2 ** (attempt - 1))


def readiness(chain=None):
    """Health report used by `python main.py cia-check`, the API and the web page.

    Output: {"status": "ready" | "degraded" | "not_ready", "checked_at", "checks": [{name, ok, critical, detail}]}.
    "degraded" means the agents can still answer (for example with the last verified policy), and the answer
    says so. Nothing in this report contains health data or secrets.
    """
    from medagent import governance, medicine_kb
    from medagent.multichain_client import MultiChainClient
    chain = chain or MultiChainClient()
    checks = []

    def add(name, ok, critical, detail):
        checks.append({"name": name, "ok": bool(ok), "critical": critical, "detail": detail})

    try:
        ok, msg = chain.status()
    except Exception as e:                               # a broken client must not break the health report
        ok, msg = False, f"node status unavailable: {e}"
    add("multichain_node", ok, False, msg)
    try:
        policy, check = governance.load_policy(chain)
        add("governance_policy", check["chain_verified"], False,
            f"v{policy['policy_version']} - {check['status']}" + (f" - {check['warning']}" if check.get("warning") else ""))
    except governance.PolicyError as e:
        add("governance_policy", False, True, str(e))
    missing = [f for f in config.BIOBERT_FILES if not (config.BIOBERT_DIR / f).exists()]
    add("biobert_files", not missing, True, "BioBERT v1.1 files present" if not missing else f"missing: {missing}")
    models = [k for k in ("rf", "svm", "gb") if not (config.MODELS / f"{k}.joblib").exists()]
    add("ml_models", not models, True, "rf, svm, gb present" if not models else f"missing: {models}")
    kbs = medicine_kb.kb_status()
    add("knowledge_bases", all(k["ready"] for k in kbs.values()), True,
        ", ".join(f"{n}: {'ready' if k['ready'] else 'missing'}" for n, k in kbs.items()))
    files = verify_files()
    bad = [f"{f['file']} {f['status']}" for f in files if f["status"] != "OK"]
    add("file_integrity", not bad, True, "all protected files match the manifest" if not bad else "; ".join(bad))
    status = ("not_ready" if any(not c["ok"] and c["critical"] for c in checks)
              else "degraded" if any(not c["ok"] for c in checks) else "ready")
    return {"status": status, "checked_at": now(), "checks": checks}


# ------------------------------------------------------------------ the CIA matrix (single source for CSV and docs)
def matrix_rows():
    """One row per agent, read from the CIA attributes each agent class declares."""
    from medagent.agents import AGENTS
    return [{"agent": a.TITLE, "confidentiality": a.CIA["C"], "integrity": a.CIA["I"], "availability": a.CIA["A"],
             "security_controls": a.CIA["controls"], "governance_rules": a.CIA["rules"], "multichain_involvement": a.CIA["chain"],
             "evidence": a.CIA["evidence"]} for a in AGENTS.values()]


def export_matrix(path):
    """Write the CIA mapping matrix as CSV (UTF-8 with BOM so Excel shows it correctly)."""
    import pandas as pd
    pd.DataFrame(matrix_rows()).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def tamper_demo():
    """Show what happens when governance_rules.json is edited without a new verified hash.

    Steps: keep a byte copy, change one rule parameter in the file, read the policy with the node online and with
    the node offline, then restore the original bytes. Output: a list of (step, result) for printing.
    The original file is restored even if something fails (finally).
    """
    from medagent import governance
    from medagent.multichain_client import ChainError
    original = governance.CURRENT.read_bytes()
    steps = []
    try:
        p = json.loads(original)
        rule = next(r for r in p["rules"] if r["rule_type"] == "require_consent")
        rule["rule_type"] = "notice"                            # an attacker tries to switch off the consent rule
        rule["parameters"] = {"text": "consent no longer needed"}
        governance.CURRENT.write_text(json.dumps(p, indent=2), encoding="utf-8")
        steps.append(("1. File edited", "GDPR-CONSENT turned into a harmless notice; the stored policy_hash was NOT updated"))
        steps.append(("2. Hash check", f"stored {p['policy_hash'][:16]}... computed {governance.policy_hash(p)[:16]}... -> "
                                       f"{'MATCH' if governance.policy_hash(p) == p['policy_hash'] else 'MISMATCH'}"))
        used, check = governance.load_policy()
        consent = next(r for r in used["rules"] if r["rule_id"] == "GDPR-CONSENT")["rule_type"]
        steps.append(("3. Node online", f"{check['status']}; local_file_matches_chain={check['local_file_matches_chain']}; "
                                        f"rule used: GDPR-CONSENT = {consent} (blockchain copy)"))

        class Offline:
            def items(self, *a, **k):
                raise ChainError("simulated: MultiChain node is not running")
        try:
            governance.load_policy(Offline())
            steps.append(("4. Node offline", "ERROR: the edited file was accepted"))
        except governance.PolicyError as e:
            steps.append(("4. Node offline", f"PROCESSING STOPPED: {e}"))
    finally:
        governance.CURRENT.write_bytes(original)
        steps.append(("5. Restored", "original governance_rules.json written back; hash check "
                                     + ("MATCH" if governance.policy_hash(json.loads(original)) == json.loads(original)["policy_hash"] else "MISMATCH")))
    return steps
