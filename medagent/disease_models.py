"""
disease_models.py - disease-level prediction (NEW in Imp_v2, used by the api/v2 Disease Prediction and Model Selection agents).

LABEL       the 3-character ICD category of the MAIN diagnosis (seq_num = 1) of each MIMIC-IV Demo admission,
            for example "ICD-9 038" (septicaemia). This is the most specific disease label the data supports.
            ICD-9 and ICD-10 categories stay separate: no official ICD-9 -> ICD-10 mapping file (GEMs) is in the project.
SUPPORT     a category is a class only if at least `min_training_admissions_per_class` admissions have it
            (data/reference/model_thresholds.json). All other admissions are left out of this task and counted
            as "not covered". The existing body-system classifier (ml_models.py) is unchanged and separate.
EVALUATION  grouped 4-fold cross-validation by PATIENT (no patient in a training and a test fold), out-of-fold
            predictions -> accuracy, macro precision/recall/F1, per-class recall, confusion matrix, ROC-AUC,
            fold-to-fold stability, and the same scores for "user-style" input (ICD-category features hidden).
MODELS      the same Random Forest, SVM and Gradient Boosting settings as the body-system task + soft-voting
            ensemble. The saved models are refitted on all eligible admissions with exactly those settings.
SCORES      the highest class probability is an UNCALIBRATED score, not the chance of being right.
Run:  python main.py train-disease
"""
import warnings
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold

import config
from medagent import ml_models
from medagent.features import category, load_schema
from medagent.mimic_mapping import load_mapped
from medagent.utils import get_logger, now, read_json, write_json

log = get_logger("disease")
DIR = config.MODELS / "disease"
METRICS = DIR / "disease_metrics.json"
THRESHOLDS = config.REFERENCE / "model_thresholds.json"
KEYS = ("rf", "svm", "gb")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")


def thresholds():
    """The configured thresholds (model eligibility and prediction confidence are separate groups)."""
    t = read_json(THRESHOLDS, None)
    if not t:
        raise FileNotFoundError(f"Threshold file missing: {THRESHOLDS}")
    return {k: t[k] for k in ("evaluate_on", "model_eligibility", "prediction_confidence")}


def disease_labels():
    """record_id -> disease label (main-diagnosis ICD category) and a readable name, from MIMIC-IV Demo."""
    from medagent.explain import main_diagnoses
    m = main_diagnoses().copy()
    m["category"] = [category(c, v) for c, v in zip(m.main_icd_code, m.icd_version)]
    m["disease"] = [f"ICD-{v} {c[:3]}" for c, v in zip(m.main_icd_code, m.icd_version)]
    # name = title of the most frequent main code inside the category (a real ICD title, not invented)
    top = (m[m.title != ""].groupby(["disease", "main_icd_code", "title"]).size().reset_index(name="n")
           .sort_values(["disease", "n"], ascending=[True, False]).drop_duplicates("disease"))
    names = dict(zip(top.disease, top.title))
    m["disease_name"] = m.disease.map(names).fillna("")
    return m[["record_id", "disease", "disease_name", "main_icd_code", "icd_version"]]


def dataset(min_support):
    """Admissions whose disease category has at least `min_support` admissions. Output: X, y, groups, info."""
    df = load_mapped().merge(disease_labels(), on="record_id")
    counts = df.disease.value_counts()
    keep = counts[counts >= min_support].index
    d = df[df.disease.isin(keep)].reset_index(drop=True)
    names = list(load_schema().feature_name)
    info = {"admissions_total": len(df), "categories_total": int(counts.size), "admissions_used": len(d),
            "classes": {k: {"name": d.loc[d.disease == k, "disease_name"].iloc[0], "admissions": int(counts[k]),
                            "patients": int(d.loc[d.disease == k, "patient_group"].nunique())} for k in sorted(keep)},
            "categories_left_out": int(counts.size - len(keep)), "admissions_left_out": int(len(df) - len(d))}
    return d[names], d.disease.to_numpy(), d.patient_group.to_numpy(), info


def _proba(model, X, classes):
    """Probabilities in the order of `classes` (a training fold may miss a class: its column is 0)."""
    p = model.predict_proba(X)
    out = np.zeros((len(X), len(classes)))
    for j, c in enumerate(model.classes_):
        out[:, list(classes).index(c)] = p[:, j]
    return out


def _scores(y, P, classes):
    pred = classes[P.argmax(1)]
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0, labels=classes)
    _, rc, _, sup = precision_recall_fscore_support(y, pred, average=None, zero_division=0, labels=classes)
    try:
        from sklearn.metrics import roc_auc_score
        auc = round(float(roc_auc_score(y, P, multi_class="ovr", average="macro", labels=classes)), 4)
    except ValueError:
        auc = None
    return {"accuracy": round(float((pred == y).mean()), 4), "precision_macro": round(float(p), 4),
            "recall_macro": round(float(r), 4), "f1_macro": round(float(f), 4), "roc_auc_ovr_macro": auc,
            "per_class_recall": {c: round(float(x), 4) for c, x in zip(classes, rc)},
            "confusion_matrix": confusion_matrix(y, pred, labels=classes).tolist()}


def train(min_support=None):
    """Evaluate (grouped CV by patient) and save the disease models. Output: the metrics dictionary."""
    min_support = min_support or thresholds()["model_eligibility"]["min_training_admissions_per_class"]
    X, y, g, info = dataset(min_support)
    classes = np.array(sorted(set(y)))
    if len(classes) < 2:
        raise ValueError(f"Fewer than 2 disease categories have {min_support} admissions: disease prediction is not possible.")
    user_cols = [n for n in X.columns if n.startswith("icd")]
    oof = {k: np.zeros((len(X), len(classes))) for k in (*KEYS, "dummy")}
    oof_user = {k: np.zeros((len(X), len(classes))) for k in (*KEYS, "dummy")}
    fold_f1 = {k: [] for k in (*KEYS, "ensemble", "dummy")}
    fold_f1_user = {k: [] for k in (*KEYS, "ensemble", "dummy")}
    splitter = StratifiedGroupKFold(4, shuffle=True, random_state=config.RANDOM_STATE)
    for a, b in splitter.split(X, y, g):
        assert not set(g[a]) & set(g[b]), "a patient is in a training and a test fold"
        hidden = X.iloc[b].copy()
        hidden[user_cols] = 0                                 # what a chat user can give: no ICD categories
        for k in (*KEYS, "dummy"):
            m = ml_models.fit(k, X.iloc[a], y[a])
            oof[k][b], oof_user[k][b] = _proba(m, X.iloc[b], classes), _proba(m, hidden, classes)
        for store, src in ((fold_f1, oof), (fold_f1_user, oof_user)):
            ens = np.mean([src[k][b] for k in KEYS], axis=0)
            for k, P in [(k, src[k][b]) for k in (*KEYS, "dummy")] + [("ensemble", ens)]:
                store[k].append(_scores(y[b], P, classes)["f1_macro"])
    oof["ensemble"] = np.mean([oof[k] for k in KEYS], axis=0)
    oof_user["ensemble"] = np.mean([oof_user[k] for k in KEYS], axis=0)

    DIR.mkdir(parents=True, exist_ok=True)
    from medagent.cia import file_hash
    models = {k: ml_models.fit(k, X, y) for k in KEYS}
    for k, m in models.items():
        joblib.dump(m, DIR / f"{k}.joblib")
    label = ml_models.NAMES | {"ensemble": ml_models.ENSEMBLE, "dummy": "Baseline (most frequent class)"}
    result = {"trained_at": now(), "task": "disease category (3-character ICD of the main diagnosis)", "min_support": min_support,
              "evaluation": "grouped 4-fold cross-validation by patient, out-of-fold predictions", "classes": list(classes),
              "data": info, "models": {}}
    for k in (*KEYS, "ensemble", "dummy"):
        s = _scores(y, oof[k], classes)
        result["models"][k] = {"name": label[k], "cv": s, "cv_user_style_input": _scores(y, oof_user[k], classes),
                               "cv_fold_f1_macro": {"mean": round(float(np.mean(fold_f1[k])), 4), "std": round(float(np.std(fold_f1[k])), 4),
                                                    "folds": fold_f1[k]},
                               "cv_user_style_fold_f1_macro": {"mean": round(float(np.mean(fold_f1_user[k])), 4),
                                                               "std": round(float(np.std(fold_f1_user[k])), 4), "folds": fold_f1_user[k]},
                               "model_sha256": file_hash(DIR / f"{k}.joblib") if k in KEYS else None}
    write_json(METRICS, result)
    load.cache_clear()
    log.info("Disease models trained on %d admissions, %d classes", len(X), len(classes))
    return result


@lru_cache(maxsize=1)
def load():
    """(models, metrics). FileNotFoundError when `python main.py train-disease` was never run."""
    if not METRICS.exists() or not all((DIR / f"{k}.joblib").exists() for k in KEYS):
        raise FileNotFoundError("Disease models not trained yet. Run: python main.py train-disease")
    return {k: joblib.load(DIR / f"{k}.joblib") for k in KEYS}, read_json(METRICS)


def model_versions():
    """SHA-256 recorded at training time and the hash of the file now (integrity of the model files)."""
    from medagent.cia import file_hash
    _, m = load()
    return {k: {"recorded": m["models"][k]["model_sha256"], "actual": file_hash(DIR / f"{k}.joblib")} for k in KEYS}


def predict(vec, top=5):
    """Ranked disease categories per model for one 517 vector (DataFrame with one row)."""
    models, m = load()
    classes = list(m["classes"])
    P = {k: _proba(models[k], vec, np.array(classes))[0] for k in KEYS}
    P["ensemble"] = np.mean([P[k] for k in KEYS], axis=0)
    names = {c: m["data"]["classes"][c]["name"] for c in classes}
    return {k: {"model": m["models"][k]["name"],
                "ranked": [{"disease": classes[i], "disease_name": names[classes[i]], "score_uncalibrated": round(float(p[i]), 4)}
                           for i in np.argsort(-p)[:top]]} for k, p in P.items()}


BASIS = {"user_style_input": ("cv_user_style_input", "cv_user_style_fold_f1_macro"), "all_features": ("cv", "cv_fold_f1_macro")}


def eligibility(key, metrics, t, evaluate_on="user_style_input"):
    """Check one model against the model-eligibility thresholds. Output: (eligible, [checks]).

    evaluate_on = "user_style_input" (default): the scores when only what a patient can type is known (symptoms,
    conditions, age, gender) - this is the input the app really receives. "all_features": with the hospital ICD codes.
    """
    score_key, std_key = BASIS[evaluate_on]
    mm, base = metrics["models"][key], metrics["models"]["dummy"][score_key]["accuracy"]
    s = mm[score_key]
    share = np.mean([v > 0 for v in s["per_class_recall"].values()])
    checks = [("accuracy gain over baseline", s["accuracy"] - base, ">=", t["min_accuracy_gain_over_baseline"]),
              ("macro precision", s["precision_macro"], ">=", t["min_macro_precision"]),
              ("macro recall", s["recall_macro"], ">=", t["min_macro_recall"]),
              ("macro F1", s["f1_macro"], ">=", t["min_macro_f1"]),
              ("share of classes with recall > 0", share, ">=", t["min_share_of_classes_with_recall_above_zero"]),
              ("CV macro-F1 std (stability)", mm[std_key]["std"], "<=", t["max_cv_macro_f1_std"]),
              ("admissions per class", min(c["admissions"] for c in metrics["data"]["classes"].values()), ">=",
               t["min_training_admissions_per_class"])]
    out = [{"check": n, "value": round(float(v), 4), "rule": f"{op} {lim}", "ok": bool(v >= lim if op == ">=" else v <= lim)}
           for n, v, op, lim in checks]
    return all(c["ok"] for c in out), out


def select(predictions, t=None):
    """Model Selection: eligible models only, best by macro F1 (then stability), then the confidence threshold.

    Output: {"models": [...eligibility...], "selected": key or None, "decision": "accepted" | "uncertain", ...}.
    Accuracy alone is never used to choose.
    """
    t = t or thresholds()
    _, metrics = load()
    rows = []
    basis = t.get("evaluate_on", "user_style_input")
    score_key, std_key = BASIS[basis]
    for k in (*KEYS, "ensemble"):
        ok, checks = eligibility(k, metrics, t["model_eligibility"], basis)
        rows.append({"model_key": k, "model": metrics["models"][k]["name"], "eligible": ok, "checks": checks, "evaluated_on": basis,
                     "cv_f1_macro": metrics["models"][k][score_key]["f1_macro"], "cv_f1_std": metrics["models"][k][std_key]["std"]})
    eligible = sorted([r for r in rows if r["eligible"]], key=lambda r: (-r["cv_f1_macro"], r["cv_f1_std"]))
    out = {"models": rows, "thresholds": t, "selected": None, "decision": "uncertain", "prediction": None, "ranked": []}
    if not eligible:
        out["reason"] = "No model meets the model-eligibility thresholds, so no disease is predicted."
        return out
    best = eligible[0]["model_key"]
    ranked = predictions[best]["ranked"]
    top, second = ranked[0]["score_uncalibrated"], ranked[1]["score_uncalibrated"] if len(ranked) > 1 else 0.0
    c = t["prediction_confidence"]
    conf = [{"check": "top score (uncalibrated)", "value": top, "rule": f">= {c['min_top_score']}", "ok": top >= c["min_top_score"]},
            {"check": "margin to second", "value": round(top - second, 4), "rule": f">= {c['min_margin_to_second']}",
             "ok": top - second >= c["min_margin_to_second"]}]
    out |= {"selected": best, "selected_model": metrics["models"][best]["name"], "confidence_checks": conf, "ranked": ranked}
    if all(x["ok"] for x in conf):
        out |= {"decision": "accepted", "prediction": ranked[0]}
    else:
        out["reason"] = "The selected model is eligible, but this prediction is below the confidence threshold."
    return out
