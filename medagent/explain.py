"""
explain.py - shows HOW the predicted diagnosis group follows from the symptoms (NEW in Imp_v2).

For one finished result of pipeline.process() it answers three questions, using only real data and the saved models:

  1. EVIDENCE IN THE TRAINING DATA
     For every symptom or condition the user has: which MIMIC-IV Demo admissions had the same feature (an ICD code
     recorded as a secondary diagnosis), and what their MAIN diagnosis (seq_num = 1) was - group and ICD code.
  2. MODEL STARTING POINT
     The probabilities of the 5 groups when nothing is known (all 517 features "not mentioned").
  3. EFFECT OF EACH SYMPTOM
     The same model is run again with one feature removed at a time (set back to "not mentioned").
     The difference in the probability of the predicted group is that feature's effect.
     This is a simple, model-independent explanation ("leave one out"); it shows association, not cause.

Nothing is written to disk. The real MIMIC ids are only used in memory to rebuild the main ICD code
(the training CSV keeps only the group), and they are never returned.
"""
from functools import lru_cache

import numpy as np
import pandas as pd

import config
from medagent import ml_models
from medagent.features import load_schema
from medagent.mimic_mapping import TITLES, load_mapped, load_tables, target_group


@lru_cache(maxsize=1)
def main_diagnoses():
    """record_id -> main ICD code, version and title, rebuilt in the order used by mimic_mapping.build().

    Output: DataFrame with record_id, main_icd_code, icd_version, title, target.
    Error handling: if the MIMIC files are not available, an empty frame is returned and the explanation
    simply shows groups without ICD codes.
    """
    try:
        dx = load_tables()["diagnoses"]
    except FileNotFoundError:
        return pd.DataFrame(columns=["record_id", "main_icd_code", "icd_version", "title", "target"])
    titles = pd.read_csv(TITLES, dtype=str).fillna("").set_index(["icd_version", "icd_code"])["title"] if TITLES.exists() else {}
    rows = []
    for _, g in dx.groupby(["subject_id", "hadm_id"], sort=True):            # same loop as mimic_mapping.build()
        primary = g[g.seq_num == "1"]
        if primary.empty:
            continue
        first = primary.iloc[0]
        rows.append({"record_id": f"MIMIC-{len(rows) + 1:04d}", "main_icd_code": first.icd_code, "icd_version": first.icd_version,
                     "title": titles.get((first.icd_version, first.icd_code), "") if len(titles) else "",
                     "group": target_group(first.icd_code, first.icd_version)})
    out = pd.DataFrame(rows).merge(load_mapped()[["record_id", "target"]], on="record_id")
    if not (out.group == out.target).all():
        raise ValueError("The rebuilt main diagnoses do not match the training file; run: python main.py map")
    return out.drop(columns="group")


def _vector(result):
    """The 517 values of a result as a one-row DataFrame (None -> NaN, as the ML agent does)."""
    vec = result["features"]["vector"]
    return pd.DataFrame([[np.nan if f["value"] is None else f["value"] for f in vec]], columns=[f["name"] for f in vec])


def _proba(vec, model):
    preds = ml_models.predict(vec, model)
    key = "ensemble" if model == "all" else model
    return preds[key]["probabilities"], preds[key]["model"]


def explain(result, model="all", examples=3):
    """Explain the prediction of one completed result.

    Inputs: a result of pipeline.process() with status "completed", the model key (rf, svm, gb or all) and how many
    example main diagnoses to list per feature. Output: a dictionary (see the module docstring); format() prints it.
    """
    if result.get("status") != "completed":
        raise ValueError("Only a completed result can be explained.")
    schema = load_schema().set_index("feature_name")
    data, main = load_mapped(), main_diagnoses()
    vec = _vector(result)
    used = [f for f in result["features"]["vector"] if f["status"] == "present"]
    denied = [f["name"] for f in result["features"]["vector"] if f["status"] == "denied" and not f["name"].startswith("gender")]

    # 1. evidence in the training data
    evidence = []
    for f in used:
        name = f["name"]
        if name in ("age", "gender_female", "gender_male"):
            continue
        rows = data[data[name] == 1]
        ex = main[main.record_id.isin(rows.record_id)]
        top = (ex.groupby(["main_icd_code", "icd_version", "title"]).size().sort_values(ascending=False).head(examples)
               .reset_index(name="n").to_dict("records")) if len(ex) else []
        evidence.append({"feature": name, "definition": schema.loc[name, "definition"],
                         "icd_rule": schema.loc[name, "mapping_logic"], "admissions": int(len(rows)),
                         "groups": {str(k): int(v) for k, v in rows.target.value_counts().items()},
                         "example_main_diagnoses": top})
    symptoms = [e["feature"] for e in evidence]
    together = data[(data[symptoms] == 1).all(axis=1)] if symptoms else data.iloc[0:0]

    # 2. model starting point and the user's prediction
    empty = pd.DataFrame([[0.0] * vec.shape[1]], columns=vec.columns)
    empty["age"] = np.nan
    start, model_name = _proba(empty, model)
    now, _ = _proba(vec, model)
    predicted = max(now, key=now.get)

    # 3. effect of each known feature (leave one out)
    effects = []
    for f in used:
        v = vec.copy()
        v[f["name"]] = np.nan if f["name"] == "age" else 0.0
        without, _ = _proba(v, model)
        effects.append({"feature": f["name"], "value": f["value"],
                        "with": now[predicted], "without": without[predicted],
                        "effect": round(now[predicted] - without[predicted], 4),
                        "group_without": max(without, key=without.get)})
    effects.sort(key=lambda e: -abs(e["effect"]))

    return {"model": model_name, "predicted": predicted, "probabilities": now, "start": start,
            "evidence": evidence, "admissions_with_all": {"count": int(len(together)),
                                                          "groups": {str(k): int(v) for k, v in together.target.value_counts().items()}},
            "denied": denied, "effects": effects, "training_groups": {str(k): int(v) for k, v in data.target.value_counts().items()},
            "note": ("Association in 275 hospital admissions, not cause. The prediction is a body-system group, not a "
                     "diagnosis, and it is not used to choose medicines.")}


def format(x):
    """Plain text for CMD and the chat."""
    pct = lambda p: f"{p:.0%}"  # noqa: E731
    lines = [f"WHY THE MODEL PREDICTS '{x['predicted']}' ({x['model']})", ""]
    lines.append("Step 1 - Starting point (nothing known), learned from the 275 MIMIC-IV admissions:")
    lines += [f"   {g:<27} {pct(p)}" for g, p in sorted(x["start"].items(), key=lambda t: -t[1])]
    lines += ["", "Step 2 - Your symptoms and what the same features meant in MIMIC-IV Demo 2.2:"]
    if not x["evidence"]:
        lines.append("   no symptom or condition was recognised, so only age/gender (if given) changed the starting point")
    for e in x["evidence"]:
        lines.append(f"   {e['definition']}  [{e['feature']}, from ICD: {e['icd_rule']}]")
        if not e["admissions"]:
            lines.append("      never recorded in the 275 admissions -> the model learned nothing from it")
            continue
        groups = ", ".join(f"{g} {n}" for g, n in sorted(e["groups"].items(), key=lambda t: -t[1]))
        lines.append(f"      {e['admissions']} admission(s) had it; their main diagnosis group: {groups}")
        for d in e["example_main_diagnoses"]:
            lines.append(f"      e.g. main ICD-{d['icd_version']} {d['main_icd_code']} {d['title'][:60]} ({d['n']}x)")
    a = x["admissions_with_all"]
    if len(x["evidence"]) > 1:
        groups = ", ".join(f"{g} {n}" for g, n in a["groups"].items()) or "-"
        lines.append(f"   Admissions with ALL of these together: {a['count']} ({groups})")
    if x["denied"]:
        lines.append(f"   Denied by you (counted as 0): {', '.join(x['denied'])}")
    lines += ["", f"Step 3 - Effect of each item on the probability of '{x['predicted']}' (removed one at a time):"]
    for e in x["effects"]:
        sign = "±" if abs(e["effect"]) < 0.005 else "+" if e["effect"] > 0 else "-"
        lines.append(f"   {e['feature']:<24} {sign}{abs(e['effect']):.0%}   ({pct(e['without'])} without it -> {pct(e['with'])} with it)")
    lines += ["", "Result - probabilities with your information:"]
    lines += [f"   {g:<27} {pct(p)}" + ("   <- predicted" if g == x["predicted"] else "")
              for g, p in sorted(x["probabilities"].items(), key=lambda t: -t[1])]
    p0, p1 = x["start"][x["predicted"]], x["probabilities"][x["predicted"]]
    lines.append(f"   Your information moved '{x['predicted']}' from {pct(p0)} (starting point) to {pct(p1)}."
                 + ("  It barely changed: the prediction mostly reflects how common this group is." if abs(p1 - p0) < 0.05 else ""))
    lines += ["", x["note"]]
    return "\n".join(lines)
