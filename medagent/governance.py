"""
governance.py - versioned policy + rule engine (the project's "smart contract").

WHO DOES WHAT
  MultiChain  stores every policy version, time-stamped and unchangeable.
  Python      reads the policy from the chain, checks its hash and EXECUTES the rules.
              MultiChain does not run this logic by itself.

WHAT THE RULES COVER
  HIPAA / GDPR rules    privacy only: consent, data minimisation, removal of identifiers,
                        audit, human review. They never choose a medicine.
  Jurisdiction rule     a separate, explicit project rule: which country's formulary is used.

WHAT "RETRIEVE THE LATEST RULES" MEANS HERE
  The program downloads the current official text of each cited article and stores its
  SHA-256 hash. The executable parameters were written by a person after reading that
  text: software cannot turn new law into correct code. If the official text changes,
  the next policy version is marked "review required" instead of pretending to adapt.
"""
import copy
import re
from html import unescape

import requests

import config
from medagent.multichain_client import ChainError, MultiChainClient
from medagent.utils import canonical_json, get_logger, now, read_json, redact, sha256, write_json

log = get_logger("governance")
CURRENT = config.GOVERNANCE / "governance_rules.json"
LEDGER = config.GOVERNANCE / "ledger.json"        # version -> hash -> transaction id
HISTORY = config.GOVERNANCE / "history"

VERIFIED = "verified against official source"
CHANGED = "official text changed - human review required"
STALE = "source unreachable - last verified copy used"
UNVERIFIED = "not verified - source unreachable and no earlier copy"
PROJECT = "project rule - source reachable"

FORMULARIES = {"PK": "pakistan_drap", "US": "international_openfda"}


class PolicyError(RuntimeError):
    """Raised when no trustworthy policy is available. Processing must stop."""


# ------------------------------------------------------------------ rule definitions
def _ecfr(section):
    return {"source_url": f"https://www.ecfr.gov/current/title-45/section-{section}", "source": ("ecfr", section)}


def _gdpr(article):
    return {"source_url": "https://eur-lex.europa.eu/eli/reg/2016/679/oj", "source": ("gdpr", article)}


# `must_contain` proves that the downloaded text really is the cited rule.
RULES = [
    {"rule_id": "HIPAA-MIN-NECESSARY", "regulation": "HIPAA Privacy Rule, 45 CFR 164.502(b)", "jurisdiction": "US",
     "rule_description": "Use only the minimum necessary health information: fields that are not needed are dropped.",
     "effective_date": "2003-04-14", "must_contain": "minimum necessary", **_ecfr("164.502"),
     "rule_type": "allowed_fields", "parameters": {"fields": ["text", "age", "gender", "history"]}},
    {"rule_id": "HIPAA-DEIDENTIFY", "regulation": "HIPAA Privacy Rule, 45 CFR 164.514(b)", "jurisdiction": "US",
     "rule_description": "Remove direct identifiers from the text before processing.",
     "effective_date": "2003-04-14", "must_contain": "telephone numbers", **_ecfr("164.514"),
     "rule_type": "redact_identifiers", "parameters": {"kinds": ["email", "cnic", "phone", "name"]}},
    {"rule_id": "HIPAA-AUDIT", "regulation": "HIPAA Security Rule, 45 CFR 164.312(b)", "jurisdiction": "US",
     "rule_description": "Record every processing decision in an audit trail that holds no health data.",
     "effective_date": "2005-04-20", "must_contain": "audit controls", **_ecfr("164.312"),
     "rule_type": "audit", "parameters": {"stream": config.AUDIT_STREAM}},
    {"rule_id": "GDPR-CONSENT", "regulation": "GDPR Article 9(2)(a)", "jurisdiction": "EU",
     "rule_description": "Health data is processed only with the explicit consent of the user.",
     "effective_date": "2018-05-25", "must_contain": "explicit consent", **_gdpr(9),
     "rule_type": "require_consent", "parameters": {}},
    {"rule_id": "GDPR-PRINCIPLES", "regulation": "GDPR Article 5(1)", "jurisdiction": "EU",
     "rule_description": "Purpose limitation and data minimisation: the stated purpose must be an allowed one.",
     "effective_date": "2018-05-25", "must_contain": "data minimisation", **_gdpr(5),
     "rule_type": "allowed_purposes", "parameters": {"purposes": ["educational_demonstration"]}},
    {"rule_id": "GDPR-HUMAN-REVIEW", "regulation": "GDPR Article 22", "jurisdiction": "EU",
     "rule_description": "No decision is based only on automated processing: the report needs review by a clinician.",
     "effective_date": "2018-05-25", "must_contain": "automated processing", **_gdpr(22),
     "rule_type": "notice", "parameters": {"text": "This output must be reviewed by a qualified healthcare professional."}},
    {"rule_id": "JURISDICTION-FORMULARY", "regulation": "Project rule (DRAP register of registered products)",
     "jurisdiction": "PK", "effective_date": None,
     "rule_description": "Medicine references come from the formulary of the configured jurisdiction. "
                         "For Pakistan only products shown as active in the DRAP register are allowed.",
     "must_contain": "Registered Product Data", "source_url": "https://eapp.dra.gov.pk/WebProductIndex.php",
     "source": ("page", "https://eapp.dra.gov.pk/WebProductIndex.php"),
     "rule_type": "select_formulary", "parameters": {"jurisdiction": "PK", "formulary": "pakistan_drap",
                                                     "require_registration_status": "Active"}},
]


# ------------------------------------------------------------------ official sources
def _plain(markup):
    """Remove tags and extra spaces so that layout changes do not alter the hash."""
    return re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", markup))).strip()


class Sources:
    """Downloads official texts; the GDPR file and the eCFR date are fetched once."""

    def __init__(self):
        self._gdpr = self._date = None

    def get(self, source):
        kind, ref = source
        if kind == "ecfr":
            if not self._date:
                titles = self._http("https://www.ecfr.gov/api/versioner/v1/titles.json").json()["titles"]
                self._date = next(t["up_to_date_as_of"] for t in titles if t["number"] == 45)
            xml = self._http(f"https://www.ecfr.gov/api/versioner/v1/full/{self._date}/title-45.xml"
                             f"?part=164&section={ref}").content.decode("utf-8")
            pending = [_plain(x) for x in re.findall(r"<XREF.*?</XREF>", xml, re.S) if "amendment" in x]
            return _plain(re.sub(r"<XREF.*?</XREF>", " ", xml, flags=re.S)), pending
        if kind == "gdpr":
            if not self._gdpr:
                # Machine-readable service of the EU Publications Office (CELEX number of the GDPR)
                r = self._http("http://publications.europa.eu/resource/celex/32016R0679",
                               {"Accept": "application/xhtml+xml", "Accept-Language": "eng"})
                self._gdpr = _plain(r.content.decode("utf-8"))
            # Article headings are followed by a capitalised title; references inside sentences are not.
            m = re.search(rf"\bArticle {ref} [A-Z][a-z].*?(?=\bArticle {ref + 1} [A-Z][a-z])", self._gdpr)
            if not m:
                raise ValueError(f"GDPR article {ref} not found")
            return m.group(), []
        return _plain(self._http(ref).content.decode("utf-8", "replace")), []

    @staticmethod
    def _http(url, headers=None):
        r = requests.get(url, headers=headers or {}, timeout=60)
        r.raise_for_status()
        return r


# ------------------------------------------------------------------ building policies
def policy_hash(policy):
    """Hash of everything except the hash field itself."""
    return sha256(canonical_json({k: v for k, v in policy.items() if k != "policy_hash"}))


def _material(policy):
    """The parts whose change justifies a new version (dates of checking do not)."""
    skip = {"retrieval_date", "verification_status", "reviewed_by_person_on"}
    return [{k: v for k, v in r.items() if k not in skip} for r in policy["rules"]]


def build_policy(previous=None, jurisdiction=None, sources=None):
    """Retrieve and check all sources, then assemble the next policy version."""
    sources = sources or Sources()
    old = {r["rule_id"]: r for r in previous["rules"]} if previous else {}
    stamp, rules = now(), []
    for definition in RULES:
        d = copy.deepcopy(definition)
        source, proof, prev = d.pop("source"), d.pop("must_contain"), old.get(d["rule_id"])
        is_project = d["rule_type"] == "select_formulary"
        if is_project:
            chosen = jurisdiction or (prev["parameters"]["jurisdiction"] if prev else "PK")
            d["jurisdiction"] = chosen
            d["parameters"].update(jurisdiction=chosen, formulary=FORMULARIES[chosen],
                                   require_registration_status="Active" if chosen == "PK" else None)
            d["effective_date"] = prev["effective_date"] if prev and prev["parameters"] == d["parameters"] else stamp[:10]
        try:
            text, pending = sources.get(source)
            if proof.lower() not in text.lower():
                raise ValueError("expected wording not found in the downloaded text")
            # A web page changes for cosmetic reasons, so only legal texts are hashed.
            d["source_text_sha256"] = None if is_project else sha256(text)
            d["pending_amendments"] = pending
            d["retrieval_date"] = stamp
            changed = prev and prev["source_text_sha256"] != d["source_text_sha256"]
            still_open = prev and prev["verification_status"] == CHANGED
            d["verification_status"] = PROJECT if is_project else CHANGED if changed or still_open else VERIFIED
        except (requests.RequestException, ValueError, KeyError, StopIteration) as e:
            log.warning("Source for %s unavailable: %s", d["rule_id"], e)
            d["source_text_sha256"] = prev["source_text_sha256"] if prev else None
            d["pending_amendments"] = prev["pending_amendments"] if prev else []
            d["retrieval_date"] = prev["retrieval_date"] if prev else None
            d["verification_status"] = STALE if prev and prev["retrieval_date"] else UNVERIFIED
        rules.append(d)
    policy = {"policy_id": config.POLICY_KEY, "policy_version": (previous["policy_version"] + 1) if previous else 1,
              "effective_date": stamp, "previous_policy_hash": previous["policy_hash"] if previous else None,
              "verification_status": VERIFIED if all(r["verification_status"] in (VERIFIED, PROJECT) for r in rules)
              else "at least one rule needs attention - see rules", "rules": rules}
    policy["policy_hash"] = policy_hash(policy)
    return policy


def _save(policy, txid):
    """Keep every version as its own file; governance_rules.json is the newest one."""
    write_json(HISTORY / f"policy_v{policy['policy_version']:04d}.json", policy)
    write_json(CURRENT, policy)
    ledger = read_json(LEDGER, {"versions": []})
    ledger["versions"] = [v for v in ledger["versions"] if v["version"] != policy["policy_version"]]
    ledger["versions"].append({"version": policy["policy_version"], "policy_hash": policy["policy_hash"],
                               "txid": txid, "saved_at": now()})
    ledger["last_source_check"] = now()
    write_json(LEDGER, ledger)


def update_policy(jurisdiction=None, sources=None, chain=None):
    """Check the sources and publish a new version when something relevant changed.

    The node must be running: an unpublished policy would not be traceable.
    """
    chain = chain or MultiChainClient()
    for s in (config.POLICY_STREAM, config.AUDIT_STREAM):
        chain.ensure_stream(s)
    items = chain.items(config.POLICY_STREAM, config.POLICY_KEY, 1)
    previous = items[-1]["json"] if items else None
    new = build_policy(previous, jurisdiction, sources)
    if previous and _material(previous) == _material(new):
        ledger = read_json(LEDGER, {"versions": []})
        ledger["last_source_check"] = now()
        write_json(LEDGER, ledger)
        return {"changed": False, "policy": previous, "txid": items[-1]["txid"],
                "source_status": {r["rule_id"]: r["verification_status"] for r in new["rules"]}}
    txid = chain.publish_json(config.POLICY_STREAM, config.POLICY_KEY, new)
    _save(new, txid)
    log.info("Published policy v%s in %s", new["policy_version"], txid)
    return {"changed": True, "policy": new, "txid": txid,
            "source_status": {r["rule_id"]: r["verification_status"] for r in new["rules"]}}


def approve_policy(chain=None):
    """A person has read the changed official text and confirms the executable rules still fit."""
    chain = chain or MultiChainClient()
    old = chain.items(config.POLICY_STREAM, config.POLICY_KEY, 1)[-1]["json"]
    new = copy.deepcopy(old)
    for r in new["rules"]:
        if r["verification_status"] == CHANGED:
            r["verification_status"] = VERIFIED
            r["reviewed_by_person_on"] = now()
    if new["rules"] == old["rules"]:
        return None
    new.update(policy_version=old["policy_version"] + 1, effective_date=now(), previous_policy_hash=old["policy_hash"])
    new["verification_status"] = (VERIFIED if all(r["verification_status"] in (VERIFIED, PROJECT) for r in new["rules"])
                                  else "at least one rule needs attention - see rules")
    new["policy_hash"] = policy_hash(new)
    txid = chain.publish_json(config.POLICY_STREAM, config.POLICY_KEY, new)
    _save(new, txid)
    return {"policy": new, "txid": txid}


# ------------------------------------------------------------------ runtime
def load_policy(chain=None):
    """Return (policy, check). The chain copy wins; a failed hash check stops processing."""
    chain = chain or MultiChainClient()
    ledger = read_json(LEDGER, {"versions": []})
    check = {"last_source_check": ledger.get("last_source_check")}
    known = {v["version"]: v for v in ledger["versions"]}
    try:
        items = chain.items(config.POLICY_STREAM, config.POLICY_KEY, 1)
    except ChainError as e:
        policy = read_json(CURRENT)
        if not policy:
            raise PolicyError(f"No policy available: {e}") from e
        record = known.get(policy["policy_version"])
        if policy_hash(policy) != policy["policy_hash"] or not record or record["policy_hash"] != policy["policy_hash"]:
            raise PolicyError("The local policy file does not match its recorded hash and the node is offline. "
                              "Processing stopped.") from e
        return policy, check | {"status": "LOCAL COPY - hash matches the local record, NOT verified on chain",
                                "chain_verified": False, "txid": record["txid"], "reason": str(e)}
    if not items:
        raise PolicyError("The governance stream is empty. Run: python main.py policy-update")
    item, policy = items[-1], items[-1]["json"]
    if policy_hash(policy) != policy["policy_hash"]:
        raise PolicyError("The policy read from the chain does not match its own hash. Processing stopped.")
    record = known.get(policy["policy_version"])
    if record and record["policy_hash"] != policy["policy_hash"]:
        raise PolicyError("The chain policy differs from the hash recorded when it was published. Processing stopped.")
    local = read_json(CURRENT)
    local_ok = bool(local) and policy_hash(local) == policy["policy_hash"]
    check |= {"status": "VERIFIED ON CHAIN", "chain_verified": True, "txid": item["txid"],
              "confirmations": item["confirmations"], "publisher": item["publishers"][0], "local_file_matches_chain": local_ok}
    if not local_ok:
        check["warning"] = ("Local governance_rules.json differs from the blockchain copy (edited or damaged). "
                            "The blockchain copy was used.")
        log.warning(check["warning"])
    return policy, check


def apply_policy(policy, request):
    """Execute every rule against a request. Returns the decision and the cleaned request."""
    req = dict(request)
    steps, notices, formulary, allowed = [], [], None, True
    for r in policy["rules"]:
        kind, par, ok, detail = r["rule_type"], r["parameters"], True, ""
        if kind == "require_consent":
            ok = req.get("consent") is True
            detail = "explicit consent given" if ok else "explicit consent missing"
        elif kind == "allowed_purposes":
            ok = req.get("purpose") in par["purposes"]
            detail = f"purpose '{req.get('purpose')}' is {'allowed' if ok else 'not allowed'}"
        elif kind == "allowed_fields":
            control = {"consent", "purpose"}                       # needed by the rules, not health data
            dropped = sorted(set(req) - set(par["fields"]) - control)
            req = {k: v for k, v in req.items() if k in par["fields"] or k in control}
            detail = f"dropped fields: {', '.join(dropped)}" if dropped else "no unnecessary fields"
        elif kind == "redact_identifiers":
            found = set()
            for field in ("text", "history"):
                if req.get(field):
                    req[field], kinds = redact(req[field], par["kinds"])
                    found |= set(kinds)
            detail = f"removed: {', '.join(sorted(found))}" if found else "no direct identifiers found"
        elif kind == "select_formulary":
            formulary = par
            detail = f"jurisdiction {par['jurisdiction']} -> formulary '{par['formulary']}'"
        elif kind == "notice":
            notices.append(par["text"])
            detail = "notice added to the report"
        elif kind == "audit":
            detail = f"decision recorded in stream '{par['stream']}' when the node is available"
        else:                                                       # unknown rule: fail safely
            ok, detail = False, f"unknown rule type '{kind}'"
        allowed = allowed and ok
        steps.append({"rule_id": r["rule_id"], "regulation": r["regulation"], "result": "pass" if ok else "BLOCK",
                      "detail": detail, "source_status": r["verification_status"]})
    return {"allowed": allowed, "steps": steps, "notices": notices, "formulary": formulary, "request": req}


def record_audit(processing_id, policy, decision, chain=None):
    """Write the decision to the audit stream. No symptoms or personal data go on the chain,
    because blockchain entries can never be erased (GDPR Article 17)."""
    entry = {"processing_id": processing_id, "time": now(), "policy_version": policy["policy_version"],
             "policy_hash": policy["policy_hash"], "allowed": decision["allowed"],
             "rules": {s["rule_id"]: s["result"] for s in decision["steps"]},
             "formulary": (decision["formulary"] or {}).get("formulary")}
    try:
        return (chain or MultiChainClient()).publish_json(config.AUDIT_STREAM, processing_id, entry)
    except ChainError as e:
        log.warning("Audit entry not written: %s", e)
        return None
