"""
medicine_kb.py - search the knowledge bases and choose medicine references.

Both modes (governance on / off) call the SAME functions with the same safety checks.
Only the formulary name and the registration rule differ.

A medicine is listed because its official label names the user's SYMPTOM. The machine
learning prediction is deliberately not used: it is trained on 100 hospital patients and
is not reliable enough to influence medicines.
"""
from functools import lru_cache

from medagent.kb_builder import FILES
from medagent.lexicon import CONDITIONS, RED_FLAG_COMBINATIONS, RED_FLAGS, SYMPTOMS
from medagent.utils import read_json

MAX_PRODUCTS = 3


@lru_cache
def load_kb(formulary):
    kb = read_json(FILES[formulary]) if formulary in FILES else None
    if not kb:
        raise FileNotFoundError(f"Knowledge base '{formulary}' missing. Run: python main.py build-kb")
    return kb


def kb_status():
    out = {}
    for name in FILES:
        kb = read_json(FILES[name])
        out[name] = {"ready": bool(kb)} | ({} if not kb else {
            "title": kb["title"], "built_on": kb["built_on"], "medicines": len(kb["medicines"]),
            "products": sum(len(m["products"]) for m in kb["medicines"])})
    return out


def search(formulary, query):
    """Free-text search over generic name, brand, category and symptom names."""
    q, hits = query.lower().strip(), []
    for m in load_kb(formulary)["medicines"]:
        names = " ".join([m["generic_name"], m["key"], m["category"], *(SYMPTOMS[s][0] for s in m["symptoms"])]).lower()
        products = [p for p in m["products"] if q in p["brand"].lower()]
        if q in names or products:
            hits += [{"generic_name": m["generic_name"], "category": m["category"], **p} for p in (products or m["products"])]
    return hits


def red_flags(present):
    """Emergency messages for a set of symptom ids."""
    out = [msg for k, msg in RED_FLAGS.items() if k in present]
    return out + [msg for combo, msg in RED_FLAG_COMBINATIONS if combo <= present]


def is_active(status):
    s = status.lower()
    return "active" in s and "inactive" not in s


def select(extraction, formulary, require_status=None, alerts=()):
    """Return medicine references, the ones withheld (with reasons) and uncovered symptoms."""
    present = {s["concept"] for s in extraction["symptoms"] if not s["negated"]}
    history = {c["concept"] for c in extraction["conditions"] if not c["negated"]}
    age = extraction["age"]
    result = {"formulary": formulary, "options": [], "withheld": [], "not_covered": []}

    block = None
    if alerts:
        block = "Emergency warning signs are present: no medicine is suggested. Seek medical care now."
    elif age is not None and age < 18:
        block = "The user is under 18: medicines for children need a doctor or pharmacist."
    elif age is None and extraction.get("child_mentioned"):
        block = "A child was mentioned and no age was given: medicines for children need a doctor or pharmacist."
    elif "pregnancy" in history:
        block = "Pregnancy was mentioned: medicines in pregnancy need a doctor or pharmacist."
    if block:
        return result | {"blocked": block}

    covered = set()
    for m in load_kb(formulary)["medicines"]:
        relevant = [s for s in m["symptoms"] if s in present]
        if not relevant:
            continue
        reasons = [CONDITIONS[c][0] for c in m["avoid_if"] if c in history]
        reasons += [SYMPTOMS[s][0] for s in m["avoid_symptoms"] if s in present]
        products = [p for p in m["products"] if not require_status or is_active(p["registration_status"])]
        if reasons:
            result["withheld"].append({"generic_name": m["generic_name"], "reason": "Caution in the official label: " + ", ".join(reasons),
                                       "source": m["clinical_url"]})
        elif not products:
            result["withheld"].append({"generic_name": m["generic_name"], "reason": "No product with an active registration in the register",
                                       "source": load_kb(formulary)["title"]})
        else:
            covered |= set(relevant)
            keys = ("generic_name", "category", "indications", "contraindications", "warnings", "scope_note", "clinical_source",
                    "clinical_url", "verified_on")
            result["options"].append({k: m[k] for k in keys} | {
                "for_symptoms": [SYMPTOMS[s][0] for s in relevant], "products": products[:MAX_PRODUCTS],
                "products_rejected_by_policy": len(m["products"]) - len(products)})
    result["not_covered"] = [SYMPTOMS[s][0] for s in sorted(present - covered)]
    return result | {"blocked": None}
