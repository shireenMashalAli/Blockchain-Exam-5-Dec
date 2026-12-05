"""
kb_builder.py - downloads the two medicine knowledge bases from official sources.

  pakistan_drap        products from the public register of the Drug Regulatory Authority
                       of Pakistan (eapp.dra.gov.pk)
  international_openfda products and label text from openFDA (US Food and Drug Administration)

DRAP publishes registrations (brand, company, number, status), not clinical texts. The
indications, contraindications and warnings of a molecule therefore come from its openFDA
label - or, for domperidone, which has no FDA label, from the UK regulator MHRA. The
source is stored with every entry.

Nothing in this file is a brand list to be trusted: the names under "look_for" are only
search terms. A product enters the knowledge base only when the register returns it.
"""
import csv
import json
import re
import time
from html import unescape

import requests

import config
from medagent.utils import get_logger, now, write_json

log = get_logger("kb")
DRAP_API = "https://eapp.dra.gov.pk/productView.php"
DRAP_PAGE = "https://eapp.dra.gov.pk/product_view_web.php?reg_no="
FDA_API = "https://api.fda.gov/drug/label.json"
MHRA = "drug-safety-update/domperidone-risks-of-cardiac-side-effects"
FILES = {"pakistan_drap": config.KB_DIR / "pakistan_drap.json",
         "international_openfda": config.KB_DIR / "international_openfda.json"}

# symptoms       what the molecule is listed for in this project (checked against the label below)
# avoid_if       conditions that make the project withhold the molecule
# avoid_symptoms symptoms that make the project withhold it
MOLECULES = [
    dict(key="paracetamol", pk="Paracetamol", us="Acetaminophen", substance="ACETAMINOPHEN", category="Analgesic / antipyretic",
         symptoms=["fever", "headache", "muscle_pain", "back_pain", "joint_pain"], avoid_if=["liver_disease", "alcohol", "anticoagulant"],
         look_for={"pk": ["Panadol Tablet", "Calpol"], "us": ["Tylenol"]}),
    dict(key="ibuprofen", pk="Ibuprofen", us="Ibuprofen", substance="IBUPROFEN", category="Non-steroidal anti-inflammatory (NSAID)",
         symptoms=["fever", "headache", "muscle_pain", "back_pain", "joint_pain"],
         avoid_if=["peptic_ulcer", "ckd", "heart_failure", "ischemic_heart", "hypertension", "liver_disease", "anticoagulant", "asthma", "stroke"],
         look_for={"pk": ["Brufen"], "us": ["Advil", "Motrin IB"]}),
    dict(key="domperidone", pk="Domperidone", us="Domperidone", substance="DOMPERIDONE", category="Antiemetic (dopamine antagonist)",
         symptoms=["nausea", "vomiting"], avoid_if=["arrhythmia", "heart_failure", "ischemic_heart", "liver_disease"],
         look_for={"pk": ["Motilium"], "us": []}),
    dict(key="ondansetron", pk="Ondansetron", us="Ondansetron", substance="ONDANSETRON HYDROCHLORIDE", category="Antiemetic (5-HT3 antagonist)",
         symptoms=["nausea", "vomiting"], avoid_if=["arrhythmia", "heart_failure"],
         scope_note="The label covers nausea and vomiting caused by chemotherapy, radiotherapy or surgery. Any other use is a doctor's decision.",
         look_for={"pk": ["Zofran", "Onset"], "us": ["Zofran"]}),
    dict(key="dextromethorphan", pk="Dextromethorphan", us="Dextromethorphan", substance="DEXTROMETHORPHAN HYDROBROMIDE", category="Cough suppressant",
         symptoms=["cough"], avoid_if=["asthma", "copd", "tobacco"], look_for={"pk": [], "us": ["Delsym", "Robitussin"]}),
    dict(key="guaifenesin", pk="Guaifenesin", us="Guaifenesin", substance="GUAIFENESIN", category="Expectorant",
         symptoms=["cough"], avoid_if=["asthma", "copd", "tobacco"], look_for={"pk": [], "us": ["Mucinex"]}),
    dict(key="loperamide", pk="Loperamide", us="Loperamide", substance="LOPERAMIDE HYDROCHLORIDE", category="Antidiarrhoeal",
         symptoms=["diarrhea"], avoid_if=["liver_disease", "arrhythmia"], avoid_symptoms=["fever", "melena"],
         look_for={"pk": ["Imodium"], "us": ["Imodium A-D"]}),
    dict(key="omeprazole", pk="Omeprazole", us="Omeprazole", substance="OMEPRAZOLE", category="Proton pump inhibitor",
         symptoms=["heartburn"], avoid_if=[], avoid_symptoms=["dysphagia", "melena"],
         look_for={"pk": ["Risek", "Losec"], "us": ["Prilosec OTC"]}),
    dict(key="famotidine", pk="Famotidine", us="Famotidine", substance="FAMOTIDINE", category="H2 blocker",
         symptoms=["heartburn"], avoid_if=["ckd"], avoid_symptoms=["dysphagia", "melena"],
         look_for={"pk": ["Pepcidine"], "us": ["Pepcid AC"]}),
    dict(key="cetirizine", pk="Cetirizine", us="Cetirizine", substance="CETIRIZINE HYDROCHLORIDE", category="Antihistamine",
         symptoms=["runny_nose", "itching"], avoid_if=["ckd", "liver_disease"], look_for={"pk": ["Rigix", "Zyrtec"], "us": ["Zyrtec"]}),
    dict(key="loratadine", pk="Loratadine", us="Loratadine", substance="LORATADINE", category="Antihistamine",
         symptoms=["runny_nose", "itching"], avoid_if=["ckd", "liver_disease"], look_for={"pk": ["Softin"], "us": ["Claritin"]}),
    dict(key="lactulose", pk="Lactulose", us="Lactulose", substance="LACTULOSE", category="Osmotic laxative",
         symptoms=["constipation"], avoid_if=["diabetes"], look_for={"pk": ["Duphalac"], "us": []}),
]

# Words that must occur in the official text before a screen or indication is accepted.
EVIDENCE = {
    "liver_disease": r"liver|hepatic", "alcohol": r"alcohol", "peptic_ulcer": r"ulcer", "ckd": r"kidney|renal",
    "heart_failure": r"heart failure|heart disease|cardiac disease", "ischemic_heart": r"heart disease|heart attack|cardiac disease|myocardial",
    "hypertension": r"high blood pressure|hypertension", "anticoagulant": r"blood thinn|anticoagulant|warfarin",
    "asthma": r"asthma", "stroke": r"stroke", "arrhythmia": r"arrhythmia|QT|cardiac conduction|heart rhythm|heartbeat",
    "copd": r"emphysema|chronic bronchitis", "tobacco": r"smoking", "diabetes": r"diabet",
    "fever": r"fever", "melena": r"bloody|black stool|blood in|bleeding", "dysphagia": r"swallow",
    "nausea": r"nausea", "vomiting": r"vomiting", "headache": r"headache", "muscle_pain": r"muscular aches|muscle", "back_pain": r"backache",
    "joint_pain": r"arthritis", "cough": r"cough", "diarrhea": r"diarrhea", "heartburn": r"heartburn",
    "runny_nose": r"runny nose|sneezing", "itching": r"itch|prurit|hives|urticaria", "constipation": r"constipation",
}
SALT_WORDS = {"as", "hcl", "2hcl", "hydrochloride", "dihydrochloride", "dihydrate", "maleate", "hbr", "hydrobromide",
              "monohydrate", "anhydrous", "base", "eq", "equivalent", "to", "bp", "usp", "ep", "ph", "eur", "dc", "pure", "grade", "ip", ""}

# The project only handles adults, so products made for children are left out.
CHILD = re.compile(r"child|infant|pa?ediatric|\bpaed|junior|\bkids|drops", re.I)

session = requests.Session()
session.headers["User-Agent"] = "medagent-student-project/1.0"


def _get(method, url, **kw):
    for attempt in range(3):
        try:
            r = session.request(method, url, timeout=90, **kw)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            time.sleep(0.4)                                # be polite to public servers
            return r
        except requests.RequestException as e:
            log.warning("%s failed (%s), attempt %d", url, e, attempt + 1)
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Source not reachable: {url}")


def _shorten(text, limit=700):
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    return cut[:max(cut.rfind(". "), limit // 2) + 1] + " [shortened - see source]"


# ------------------------------------------------------------------ DRAP
def _single_ingredient(generic_name, molecule):
    """True for 'Cetirizine 2HCl', false for combinations and for 'Levocetirizine'."""
    words = re.split(r"[^a-z0-9]+", generic_name.lower())
    return molecule.lower() in words and not (set(words) - {molecule.lower()} - SALT_WORDS)


def drap_products(mol, limit=8):
    """Human, oral, single-ingredient products of one molecule, oldest registrations first."""
    found = json.loads(_get("GET", DRAP_API, params={"searchGeneric": mol["pk"], "_type": "generic name"}).content.decode("utf-8-sig"))["results"]
    rows = []
    for g in found:
        rows += json.loads(_get("POST", DRAP_API, data={"masterID": g["id"]}).content.decode("utf-8-sig"))
    rows = [r for r in rows if re.fullmatch(r"\d+", r["registrationNo"] or "") and _single_ingredient(r["genericName"] or "", mol["pk"])]
    rows.sort(key=lambda r: int(r["registrationNo"]))
    wanted = [r for n in mol["look_for"]["pk"] for r in [x for x in rows if (x["approvedName"] or "").strip().lower().startswith(n.lower())][:2]]
    out, seen = [], set()
    for r in wanted + rows[:25]:
        if len(out) >= limit or r["registrationNo"] in seen:
            continue
        seen.add(r["registrationNo"])
        html = _get("POST", DRAP_API, data={"webRegNo": r["registrationNo"]}).content.decode("utf-8-sig")
        d = {k: unescape(re.sub(r"<[^>]+>", "", v)).strip() for k, v in
             re.findall(r'text-muted small fw-medium">([^<]+)</span><span class="fw-semibold">(.*?)</span></div>', html, re.S)}
        if d.get("Used For") != "Human" or "oral" not in d.get("Route of Admin", "").lower():
            continue
        # A label claim with two or more strengths is a combination, whatever the generic field says.
        if CHILD.search(d["Product Name"]) or len(re.findall(r"\d\s*(?:mg|mcg|gm?)\b", d.get("Label Claim", ""), re.I)) > 1:
            continue
        out.append({"brand": re.split(r"\s+Each\b", d["Product Name"])[0].strip(), "company": d.get("Company Name", ""), "registration_no": d["Registration No"],
                    "registration_date": d.get("Registration Date", ""), "registration_status": d.get("Registration Status", ""),
                    "dosage_form": d.get("Dosage Form", ""), "active_ingredient": r["genericName"].strip(),
                    "country": "Pakistan", "source_url": DRAP_PAGE + d["Registration No"]})
    return out, len(rows)


# ------------------------------------------------------------------ openFDA and MHRA
def _labels(query, limit=50):
    r = _get("GET", FDA_API, params={"search": query, "limit": limit, "sort": "effective_time:desc"})
    return r.json()["results"] if r else []


def _section(label, *names):
    return " ".join(" ".join(label[n]) for n in names if n in label)


def fda_entry(mol, limit=6):
    """US products of one molecule and the label used for the clinical text."""
    base = f'openfda.substance_name.exact:"{mol["substance"]}"'
    labels = []
    for n in mol["look_for"]["us"]:
        labels += _labels(f'{base} AND openfda.brand_name:"{n}"', 10)
    labels += _labels(f"{base} AND openfda.route:ORAL")
    labels = [x for x in labels if x["openfda"].get("substance_name") == [mol["substance"]] and "ORAL" in x["openfda"].get("route", [])]
    labels = [x for x in labels if not CHILD.search(x["openfda"]["brand_name"][0])]
    branded = [x for x in labels if mol["us"].lower() not in x["openfda"]["brand_name"][0].lower()]
    products, seen = [], set()
    for x in branded or labels:                            # unbranded generics only when no brand exists
        o = x["openfda"]
        brand = o["brand_name"][0] if branded else f"{o['brand_name'][0]} (unbranded generic)"
        maker = (o.get("manufacturer_name") or [""])[0]
        key = brand.lower() if branded else maker.lower()
        if key in seen or len(products) >= limit:
            continue
        seen.add(key)
        products.append({"brand": brand, "company": maker, "registration_no": "NDC " + (o.get("product_ndc") or ["?"])[0],
                         "registration_date": x.get("effective_time", ""), "registration_status": "Label published by FDA",
                         "dosage_form": o.get("product_type", [""])[0].title(), "active_ingredient": mol["substance"].title(),
                         "country": "United States", "source_url": f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={x['set_id']}"})
    best = next((x for x in labels if "indications_and_usage" in x and ("warnings" in x or "warnings_and_cautions" in x)), None)
    if not best:
        return products, None
    parts = {"indications": _section(best, "indications_and_usage"),
             "contraindications": _section(best, "contraindications", "do_not_use"),
             "warnings": _section(best, "boxed_warning", "ask_doctor", "ask_doctor_or_pharmacist", "warnings", "warnings_and_cautions", "stop_use")}
    full = " ".join(v if isinstance(v, str) else " ".join(map(str, v)) for k, v in best.items() if k != "openfda" and isinstance(v, (str, list)))
    return products, {**parts, "full": full, "source": f"openFDA label of {best['openfda']['brand_name'][0]}, {best.get('effective_time', '')}",
                      "url": f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={best['set_id']}"}


def mhra_domperidone():
    """Domperidone has no FDA label; the UK regulator's safety update is used instead."""
    body = _get("GET", f"https://www.gov.uk/api/content/{MHRA}").json()["details"]["body"]
    text = re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", body)))

    start = text.find("Advice for healthcare professionals")
    advice = text[start:]
    ind = re.search(r"Indication (.*?) Contraindications", advice)
    con = re.search(r"Contraindications (.*?) Posology", advice)
    return {"indications": ind.group(1) if ind else "", "contraindications": con.group(1) if con else "",
            "warnings": text[text.find("A European review assessed"):start].strip(), "full": text,
            "source": "MHRA Drug Safety Update (UK), May 2014, updated December 2019", "url": f"https://www.gov.uk/{MHRA}"}


# ------------------------------------------------------------------ assemble
def build():
    pk, us, notes = [], [], []
    for mol in MOLECULES:
        us_products, clinical = fda_entry(mol)
        if mol["key"] == "domperidone":
            clinical = mhra_domperidone()
        if not clinical or not clinical["indications"]:
            notes.append(f"{mol['key']}: no usable official clinical text - left out")
            continue
        # Keep only statements that the official text supports.
        indications = clinical["indications"] + " " + clinical["full"] if mol["key"] == "domperidone" else clinical["indications"]
        keep = {"symptoms": [s for s in mol["symptoms"] if re.search(EVIDENCE[s], indications, re.I)]}
        for f in ("avoid_if", "avoid_symptoms"):
            keep[f] = [s for s in mol.get(f, []) if re.search(EVIDENCE[s], clinical["full"], re.I)]
        for f, kept in keep.items():
            lost = set(mol.get(f, [])) - set(kept)
            if lost:
                notes.append(f"{mol['key']}: {f} {sorted(lost)} not found in the official text - removed")
        entry = {"key": mol["key"], "category": mol["category"], **keep, "scope_note": mol.get("scope_note", ""),
                 "indications": _shorten(clinical["indications"]),
                 "contraindications": _shorten(clinical["contraindications"]) or "No separate section in the source label - see source",
                 "warnings": _shorten(clinical["warnings"], 900), "clinical_source": clinical["source"], "clinical_url": clinical["url"],
                 "verified_on": now()}
        pk_products, total = drap_products(mol)
        if pk_products:
            pk.append({**entry, "generic_name": mol["pk"], "products": pk_products, "register_matches": total})
        else:
            notes.append(f"{mol['key']}: no human, oral, single-ingredient product found in the DRAP register")
        if us_products:
            us.append({**entry, "generic_name": mol["us"], "products": us_products, "register_matches": len(us_products)})
        else:
            notes.append(f"{mol['key']}: no branded single-ingredient product with a label in openFDA")
        print(f"  {mol['key']:<17} Pakistan {len(pk_products)} products, international {len(us_products)} products", flush=True)
    for name, entries, title in (("pakistan_drap", pk, "Pakistan - DRAP register of registered products"),
                                 ("international_openfda", us, "International - openFDA (United States)")):
        write_json(FILES[name], {"formulary": name, "title": title, "built_on": now(), "notes": notes, "medicines": entries,
                                 "limitation": "Registration does not prove that a product is in stock in pharmacies."})
        with open(FILES[name].with_suffix(".csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["generic_name", "brand_name", "active_ingredient", "company", "country", "registration_no", "registration_status",
                        "registration_date", "dosage_form", "category", "indications", "contraindications", "warnings",
                        "product_source", "clinical_source", "verified_on"])
            for e in entries:
                for p in e["products"]:
                    w.writerow([e["generic_name"], p["brand"], p["active_ingredient"], p["company"], p["country"], p["registration_no"],
                                p["registration_status"], p["registration_date"], p["dosage_form"], e["category"], e["indications"],
                                e["contraindications"], e["warnings"], p["source_url"], e["clinical_url"], e["verified_on"]])
    return notes
