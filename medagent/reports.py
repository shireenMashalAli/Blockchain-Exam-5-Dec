"""
reports.py - turns results into printable HTML pages.

Every value passes through html.escape, so text typed by a user or received from a
website can never run as code in the browser.
"""
from html import escape

CSS = """
body{font-family:Segoe UI,Arial,sans-serif;color:#1c2733;max-width:900px;margin:24px auto;padding:0 20px;line-height:1.45}
h1{font-size:24px;margin:0;color:#0b3d66}h2{font-size:16px;color:#0b3d66;border-bottom:1px solid #c9d6e2;padding-bottom:4px;margin-top:26px}
.warn{background:#fff3cd;border:1px solid #d8b64c;padding:10px 12px;font-weight:600;margin:14px 0}
.alert{background:#fde2e2;border:1px solid #c53030;padding:12px;font-weight:600;margin:14px 0}
table{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0}th,td{border:1px solid #d5dee6;padding:6px 8px;text-align:left;vertical-align:top;overflow-wrap:anywhere}
th{background:#eef3f7}.small{font-size:12px;color:#52616f}.med{border:1px solid #c9d6e2;padding:4px 14px 10px;margin:12px 0;break-inside:avoid}
.diff{background:#e8f4ec}
"""


def e(x):
    return escape(str(x if x is not None else "not given"))


def table(head, rows):
    return ("<table><tr>" + "".join(f"<th>{e(h)}</th>" for h in head) + "</tr>" +
            "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>")


def link(url):
    return f'<a href="{escape(url)}">{escape(url)}</a>' if str(url).startswith("http") else e(url)


def page(title, body):
    return f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>{e(title)}</title><style>{CSS}</style></head><body>{body}</body></html>"


def report_html(r):
    """Prescription-style educational report for one result."""
    h = [f"<h1>Medical information report</h1><p class='small'>{e(r['processing_id'])} &middot; {e(r['timestamp'])} (UTC)</p>",
         f"<div class='warn'>{e(r['disclaimer'])}</div>"]
    if r["status"] == "blocked":
        h.append(f"<div class='alert'>Request stopped by the governance rules: {e(r['block_reason'])}</div>")
        return page("Request blocked", "".join(h))
    x, f, m = r["extraction"], r["final_prediction"], r["medicines"]
    if r["emergency_alerts"]:
        h.append(f"<div class='alert'>{e(r['recommendation'])}</div>")

    h.append("<h2>1. User information</h2>" + table(["Description", "Age", "Gender", "Duration", "History"], [[
        e(r["input_text"]), e(x["age"]), e({"F": "Female", "M": "Male"}.get(x["gender"])), e(", ".join(x["duration"]) or None),
        e(", ".join(c["name"] + (" (denied)" if c["negated"] else "") for c in x["conditions"]) or None)]]))
    h.append("<h2>2. Symptoms extracted with BioBERT v1.1</h2>" + table(
        ["Words used", "Standard term", "Stated or denied", "Severity", "Method", "Score"],
        [[e(s["text"]), e(s["name"]), "denied" if s["negated"] else "stated", e(s["severity"]), e(s["method"]), e(s["score"])] for s in x["symptoms"]]))
    if x["unmapped"]:
        h.append("<p class='small'>Phrases that could not be matched with enough certainty: " + e(", ".join(u["text"] for u in x["unmapped"])) + "</p>")

    ft = r["features"]
    known = [v for v in ft["vector"] if v["status"] != "not_mentioned"]
    h.append(f"<h2>3. {ft['dimension']}-feature representation</h2><p>{ft['known']} features are known from the user, {ft['not_mentioned']} were not mentioned "
             "(unknown, not absent). The full vector is in the JSON file.</p>" +
             table(["Id", "Feature", "Value", "Status"], [[e(v["id"]), e(v["name"]), e(v["value"]), e(v["status"])] for v in known]))
    h.append("<h2>4. Match in the MIMIC-IV Demo dataset (version 2.2)</h2>" + table(["Entity", "ICD codes found", "Admissions", "Status"],
             [[e(i["entity"]), e(i["codes_found"]), e(i["admissions"]), e(i["status"])] for i in r["mimic_mapping"]]))
    h.append("<h2>5. Machine learning result</h2>" + table(["Model", "Predicted group", "Confidence (uncalibrated)"],
             [[e(p["model"]), e(p["prediction"]), f"{p['confidence_uncalibrated']:.1%}"] for p in r["predictions"].values()]))
    h.append(f"<p>{e(f['meaning'])} Accuracy on held-out patients: {f['test_accuracy']:.1%}; with the few inputs a user provides: "
             f"{f['test_accuracy_user_style_input']:.1%}; always guessing the most frequent group: {f['baseline_accuracy']:.1%}. "
             f"<b>Reliability: {e(f['reliability'])}.</b> This result was not used to choose medicines.</p>")

    g = r["governance"]
    h.append("<h2>6. Governance</h2>")
    if g:
        c = g["check"]
        h.append(table(["Policy", "Verification", "Transaction id", "Jurisdiction"],
                       [[f"{e(g['policy_id'])} v{e(g['policy_version'])}", e(c["status"]), e(c["txid"]), e(r["jurisdiction"])]]))
        if c.get("warning"):
            h.append(f"<div class='warn'>{e(c['warning'])}</div>")
        h.append(table(["Rule", "Result", "Detail", "Source status"], [[e(s["regulation"]), e(s["result"]), e(s["detail"]), e(s["source_status"])] for s in g["rules"]]))
    else:
        h.append("<p>Governance was switched off: no policy, consent check, jurisdiction rule or audit record was applied.</p>")

    h.append(f"<h2>7. Medicine references</h2><p class='small'>Knowledge base: {e(m['formulary'])}. Registration does not prove that a product is in stock.</p>")
    if m["blocked"]:
        h.append(f"<div class='warn'>{e(m['blocked'])}</div>")
    for o in m["options"]:
        h.append(f"<div class='med'><h3>{e(o['generic_name'])} <span class='small'>{e(o['category'])}</span></h3>"
                 f"<p><b>Listed for:</b> {e(', '.join(o['for_symptoms']))}</p>" +
                 (f"<p><b>Important:</b> {e(o['scope_note'])}</p>" if o["scope_note"] else "") +
                 table(["Brand", "Company", "Country", "Registration", "Status", "Source"],
                       [[e(p["brand"]), e(p["company"]), e(p["country"]), e(p["registration_no"]), e(p["registration_status"]), link(p["source_url"])] for p in o["products"]]) +
                 f"<p class='small'><b>Official indication:</b> {e(o['indications'])}</p><p class='small'><b>Contraindications:</b> {e(o['contraindications'])}</p>"
                 f"<p class='small'><b>Warnings:</b> {e(o['warnings'])}</p><p class='small'><b>Clinical source:</b> {e(o['clinical_source'])} - {link(o['clinical_url'])}, "
                 f"retrieved {e(o['verified_on'])}. Products rejected by the registration rule: {e(o['products_rejected_by_policy'])}. "
                 f"Admissions with this drug in the MIMIC demo: {e(o['mimic_demo_admissions_with_drug'])}.</p></div>")
    if m["withheld"]:
        h.append("<h3>Not suggested</h3>" + table(["Medicine", "Reason", "Source"], [[e(w["generic_name"]), e(w["reason"]), link(w["source"])] for w in m["withheld"]]))
    if m["not_covered"]:
        h.append(f"<p>No medicine reference for: {e(', '.join(m['not_covered']))}.</p>")
    h.append(f"<h2>8. Missing information</h2><p>{e(', '.join(r['missing_information']))}</p>")
    notices = " ".join(g["notices"]) if g else "This output must be reviewed by a qualified healthcare professional."
    h.append(f"<h2>9. Final recommendation</h2><p>{e(r['recommendation'])}</p><p>{e(notices)}</p>"
             "<p>Dose: to be decided by a doctor or pharmacist. This system never proposes one.</p>"
             "<p>Reviewed by (name, licence number, signature): ______________________________</p>")
    h.append(f"<div class='warn'>{e(r['disclaimer'])}</div>")
    return page("Medical information report", "".join(h))


def comparison_html(c):
    rows = "".join(f"<tr class='{'diff' if r['different'] else ''}'><td><b>{e(r['item'])}</b></td><td>{e(r['governance_on'])}</td>"
                   f"<td>{e(r['governance_off'])}</td><td>{'yes' if r['different'] else 'no'}</td></tr>" for r in c["rows"])
    return page("Governance comparison", "<h1>Governance ON compared with OFF</h1>"
                f"<div class='warn'>{e(c['on']['disclaimer'])}</div><p>Input: {e(c['on']['input_text'])}</p><p>{e(c['summary'])}</p>"
                f"<table><tr><th>Item</th><th>Governance ON</th><th>Governance OFF</th><th>Different</th></tr>{rows}</table>"
                f"<p class='small'>Runs: {e(c['on']['processing_id'])} and {e(c['off']['processing_id'])}</p>")
