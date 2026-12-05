"""
json_view.py - shows the JSON data of the project and how it changes.

  policy   the rules, one JSON document per version, stored on MultiChain
  ledger   version, hash and transaction id of every policy version (local file)
  audit    one small JSON document per request with governance ON, stored on MultiChain
  request  the full result of one request (local file in data/reports)
"""
import time

import config
from medagent import governance
from medagent.multichain_client import MultiChainClient
from medagent.utils import read_json


def policies(chain=None):
    """All policy versions on the chain, oldest first: [(policy, txid)]."""
    return [(i["json"], i["txid"]) for i in (chain or MultiChainClient()).items(config.POLICY_STREAM, config.POLICY_KEY, 1000)]


def audits(chain=None, count=1):
    """Newest audit entries, oldest first: [(entry, txid)]."""
    rows = (chain or MultiChainClient()).rpc("liststreamitems", config.AUDIT_STREAM, False, count, -count)
    return [(r["data"]["json"], r["txid"]) for r in rows if isinstance(r["data"], dict) and "processing_id" in r["data"].get("json", {})]


def newest_request():
    files = sorted(config.REPORTS.glob("PROC-*.json"), key=lambda f: f.stat().st_mtime)
    return files[-1] if files else None


def short_request(result):
    """The request JSON without the features that were not mentioned (they fill thousands of lines)."""
    out = dict(result)
    if "features" in out:
        out["features"] = out["features"] | {"vector": [v for v in out["features"]["vector"] if v["status"] != "not_mentioned"]}
    return out


def _flat(value, path=""):
    """{'rules.GDPR-CONSENT.jurisdiction': 'EU', ...}: every single value with its place in the JSON."""
    if isinstance(value, dict) and value:
        return {k: v for name, x in value.items() for k, v in _flat(x, f"{path}.{name}" if path else name).items()}
    if isinstance(value, list) and value and isinstance(value[0], dict):
        return {k: v for i, x in enumerate(value) for k, v in _flat(x, f"{path}.{x.get('rule_id', i)}").items()}
    return {path: value}


def diff(old, new):
    """Lines for every value that differs. The download time changes with every version, so it is left out."""
    a, b, out = _flat(old), _flat(new), []
    for k in dict.fromkeys([*a, *b]):
        if a.get(k) != b.get(k) and not k.endswith(".retrieval_date"):
            out += [f"  {k}", f"    - {a.get(k, '(did not exist)')}", f"    + {b.get(k, '(removed)')}"]
    return out


class Watcher:
    """Remembers what was already shown; news() returns the text for everything that is new."""

    def __init__(self, chain=None):
        self.chain = chain or MultiChainClient()
        self.policy = (policies(self.chain) or [(None, None)])[-1]
        self.audit = {t for _, t in audits(self.chain, 50)}
        self.ledger = read_json(governance.LEDGER, {"versions": []})

    def news(self):
        out = []
        for p, txid in policies(self.chain):
            old = self.policy[0]
            if old is None or p["policy_version"] > old["policy_version"]:
                out.append("\n".join([f"NEW POLICY JSON: version {p['policy_version']}   txid {txid}",
                                      *(diff(old, p) if old else ["  first version"])]))
                self.policy = (p, txid)
        ledger = read_json(governance.LEDGER, {"versions": []})
        if ledger != self.ledger:
            checked_only = len(ledger["versions"]) == len(self.ledger["versions"])      # a new version was already shown above
            self.ledger = ledger
            if checked_only and not out:
                out.append(f"POLICY CHECKED, NOTHING CHANGED: version {self.policy[0]['policy_version']} stays valid")
        for e, txid in audits(self.chain, 50):
            if txid not in self.audit:
                self.audit.add(txid)
                rules = ", ".join(f"{k} {v}" for k, v in e["rules"].items())
                out.append(f"NEW AUDIT JSON: {e['processing_id']}   {'ALLOWED' if e['allowed'] else 'BLOCKED'}   policy v{e['policy_version']}"
                           + (f"   medicines from {e['formulary']}" if e["allowed"] else "") + f"\n  {rules}\n  txid {txid}")
        return out


def watch(seconds=2, show=print):
    """Run until Ctrl+C."""
    w = Watcher()
    while True:
        for text in w.news():
            show(f"\n[{time.strftime('%H:%M:%S')}] {text}", flush=True)
        time.sleep(seconds)
