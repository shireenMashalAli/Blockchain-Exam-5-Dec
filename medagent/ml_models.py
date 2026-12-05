"""
ml_models.py - Random Forest, SVM and Gradient Boosting on the 517 features.

TASK        predict the body-system group of the main diagnosis of an admission
SPLIT       by PATIENT: all admissions of one person are either in training or in test
BASELINE    a dummy model that always answers the most frequent class. A model is only
            useful if it beats this baseline.
ENSEMBLE    the average of the three models' probabilities (soft voting), as drawn in
            the architecture diagram
CONFIDENCE  the highest class probability. With 275 admissions there is too little data
            to calibrate it, so it is labelled "uncalibrated" everywhere.
"""
import warnings
from functools import lru_cache

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

import config
from medagent.features import load_schema
from medagent.mimic_mapping import load_mapped
from medagent.utils import get_logger, now, read_json, write_json

log = get_logger("ml")
METRICS = config.MODELS / "ml_metrics.json"
NAMES = {"rf": "Random Forest", "svm": "SVM", "gb": "Gradient Boosting"}
ENSEMBLE = "Ensemble (soft voting)"

# SVC(probability=True) is requested by the brief; newer scikit-learn versions announce
# that this option will change, which does not affect the results here.
warnings.filterwarnings("ignore", message=".*probability.*", category=FutureWarning)


def make_model(key):
    """Pipeline = fill missing age + standardise age + classifier."""
    est = {
        # Many independent trees on random subsets: stable with many sparse columns.
        "rf": RandomForestClassifier(n_estimators=200, max_depth=15, class_weight="balanced",
                                     random_state=config.RANDOM_STATE, n_jobs=-1),
        # Widest-margin separation in a curved (RBF) space: suited to more columns than rows.
        # C=10 instead of the suggested 1.0: the only change supported by check_parameters().
        "svm": SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, class_weight="balanced",
                   random_state=config.RANDOM_STATE),
        # Small trees added one after another, each correcting earlier errors.
        "gb": GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, max_depth=3,
                                         random_state=config.RANDOM_STATE),
        "dummy": DummyClassifier(strategy="most_frequent"),
    }[key]
    age = Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    return Pipeline([("prep", ColumnTransformer([("age", age, ["age"])], remainder="passthrough")), ("clf", est)])


def fit(key, X, y):
    # Gradient Boosting has no class_weight option, so balanced sample weights are used.
    extra = {"clf__sample_weight": compute_sample_weight("balanced", y)} if key == "gb" else {}
    return make_model(key).fit(X, y, **extra)


def scores(y, proba, classes):
    pred = classes[proba.argmax(1)]
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    out = {"accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
           "precision_macro": p, "recall_macro": r, "f1_macro": f}
    try:
        out["roc_auc_ovr_macro"] = roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=classes)
    except ValueError:
        out["roc_auc_ovr_macro"] = None
    return {k: None if v is None else round(float(v), 4) for k, v in out.items()}, pred


def _all_probas(models, X):
    P = {k: m.predict_proba(X) for k, m in models.items()}
    P["ensemble"] = np.mean([P[k] for k in NAMES], axis=0)
    return P


def train():
    """Hold-out test + 5-fold cross-validation (both by patient), then save everything."""
    df = load_mapped()
    names = list(load_schema().feature_name)
    X, y, g = df[names], df.target.to_numpy(), df.patient_group.to_numpy()
    classes = np.array(sorted(set(y)))
    label = NAMES | {"ensemble": ENSEMBLE, "dummy": "Baseline (most frequent class)"}

    # First fold of a 4-fold patient-level split = about 25 % held-out test data.
    tr, te = next(StratifiedGroupKFold(4, shuffle=True, random_state=config.RANDOM_STATE).split(X, y, g))
    assert not set(g[tr]) & set(g[te]), "a patient is in both training and test data"
    models = {k: fit(k, X.iloc[tr], y[tr]) for k in [*NAMES, "dummy"]}
    proba = _all_probas(models, X.iloc[te])

    # A chat user supplies only age, gender, symptoms and history - never the 437 ICD
    # categories. Hiding those in the test set shows what to expect for such input.
    chat_like = X.iloc[te].copy()
    chat_like[[n for n in names if n.startswith("icd")]] = 0
    proba_chat = _all_probas(models, chat_like)

    result = {"trained_at": now(), "target": "body-system group of the primary diagnosis", "classes": list(classes),
              "admissions": len(df), "patients": int(len(set(g))), "train_admissions": len(tr), "test_admissions": len(te),
              "train_patients": len(set(g[tr])), "test_patients": len(set(g[te])), "models": {}}
    for k, P in proba.items():
        m, pred = scores(y[te], P, classes)
        result["models"][k] = {
            "name": label[k], "test": m, "test_user_style_input": scores(y[te], proba_chat[k], classes)[0],
            "confusion_matrix": confusion_matrix(y[te], pred, labels=classes).tolist(),
            "classification_report": classification_report(y[te], pred, zero_division=0)}

    # Cross-validation: every patient is tested once, which is steadier than one split.
    folds = {k: [] for k in proba}
    for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=config.RANDOM_STATE).split(X, y, g):
        P = _all_probas({k: fit(k, X.iloc[a], y[a]) for k in [*NAMES, "dummy"]}, X.iloc[b])
        for k in P:
            folds[k].append(scores(y[b], P[k], classes)[0])
    for k, rows in folds.items():
        f = pd.DataFrame(rows).astype(float)
        result["models"][k]["cv5"] = {c: {"mean": round(f[c].mean(), 4), "std": round(f[c].std(), 4)} for c in f}

    # The saved models are the ones that were tested, so the reported scores describe them.
    for k in NAMES:
        joblib.dump(models[k], config.MODELS / f"{k}.joblib")
    write_json(METRICS, result)
    load_models.cache_clear()
    _plots(result)
    log.info("Models trained: %s", {k: v["test"]["accuracy"] for k, v in result["models"].items()})
    return result


def check_parameters():
    """Compare the parameters from the brief with alternatives, using TRAINING patients only.

    Rule fixed beforehand: keep the brief's values unless an alternative is better by more
    than one standard deviation of the fold scores. With few patients, smaller gains are noise.
    """
    df = load_mapped()
    X, y, g = df[list(load_schema().feature_name)], df.target.to_numpy(), df.patient_group.to_numpy()
    tr, _ = next(StratifiedGroupKFold(4, shuffle=True, random_state=config.RANDOM_STATE).split(X, y, g))
    X, y, g = X.iloc[tr], y[tr], g[tr]
    options = {
        "rf": [{}, {"max_depth": 5}, {"max_depth": None}, {"min_samples_leaf": 3}, {"n_estimators": 500}],
        "svm": [{"C": 1.0}, {"C": 0.3}, {"C": 3.0}, {"C": 10.0}, {"C": 1.0, "gamma": 0.01}, {"C": 10.0, "gamma": 0.01}],
        "gb": [{}, {"n_estimators": 50}, {"n_estimators": 300}, {"learning_rate": 0.05}, {"max_depth": 2}],
    }
    rows = []
    for k, alternatives in options.items():
        for n, par in enumerate(alternatives):              # the first entry is always the brief's setting
            f1 = []
            for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=7).split(X, y, g):
                m = make_model(k).set_params(**{f"clf__{p}": v for p, v in par.items()})
                extra = {"clf__sample_weight": compute_sample_weight("balanced", y[a])} if k == "gb" else {}
                m.fit(X.iloc[a], y[a], **extra)
                f1.append(scores(y[b], m.predict_proba(X.iloc[b]), m.classes_)[0]["f1_macro"])
            rows.append({"model": NAMES[k], "parameters": str(par) if n else "brief", "f1_macro_mean": round(float(np.mean(f1)), 4),
                         "f1_macro_std": round(float(np.std(f1)), 4)})
    out = pd.DataFrame(rows)
    base = out[out.parameters == "brief"].set_index("model")
    out["clearly_better_than_brief"] = [r.f1_macro_mean > base.f1_macro_mean[r.model] + base.f1_macro_std[r.model] for r in out.itertuples()]
    out.to_csv(config.MODELS / "parameter_check.csv", index=False)
    return out


def _plots(res):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for ax, k in zip(axes.flat, [*NAMES, "ensemble"]):
        sns.heatmap(res["models"][k]["confusion_matrix"], annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=res["classes"], yticklabels=res["classes"])
        ax.set(title=res["models"][k]["name"], xlabel="Predicted", ylabel="Actual")
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(config.MODELS / "confusion_matrices.png", dpi=130)
    plt.close(fig)

    order = ["dummy", *NAMES, "ensemble"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(order))
    for i, (metric, text, colour) in enumerate((("accuracy", "Accuracy", "#1f5fa8"), ("f1_macro", "Macro F1", "#e08a1e"))):
        cv = [res["models"][k]["cv5"][metric] for k in order]
        bars = ax.bar(x + (i - .5) * .38, [c["mean"] for c in cv], .36, yerr=[c["std"] for c in cv], capsize=3,
                      label=text, color=colour)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    ax.set_xticks(x, ["Baseline", "Random Forest", "SVM", "Gradient Boosting", "Ensemble"])
    ax.set(ylim=(0, 1), ylabel="Score", title="5-fold patient-level cross-validation (bar = mean, line = 1 std)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(config.MODELS / "model_comparison.png", dpi=150)
    plt.close(fig)


@lru_cache
def load_models():
    missing = [k for k in NAMES if not (config.MODELS / f"{k}.joblib").exists()]
    if missing:
        raise FileNotFoundError("Models not trained yet. Run: python main.py train")
    return {k: joblib.load(config.MODELS / f"{k}.joblib") for k in NAMES}


def load_metrics():
    return read_json(METRICS)


def predict(vec, which="all"):
    """Predict for one 517 vector. which = rf | svm | gb | all (all three + ensemble)."""
    models = load_models()
    keys = list(NAMES) if which == "all" else [which]
    classes = models[keys[0]].classes_
    P = {k: models[k].predict_proba(vec)[0] for k in keys}
    if which == "all":
        P["ensemble"] = np.mean(list(P.values()), axis=0)
    return {k: {"model": NAMES.get(k, ENSEMBLE), "prediction": str(classes[p.argmax()]),
                "confidence_uncalibrated": round(float(p.max()), 4),
                "probabilities": {str(c): round(float(v), 4) for c, v in zip(classes, p)}} for k, p in P.items()}
