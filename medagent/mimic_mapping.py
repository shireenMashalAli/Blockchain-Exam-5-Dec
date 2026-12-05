"""
mimic_mapping.py - maps the MIMIC-IV demo tables onto the 517 features.

TABLES USED
  patients       age and gender
  diagnoses_icd  symptoms, conditions, ICD categories and the prediction target
  prescriptions  NOT a model input. Drugs are ordered after doctors already suspect a
                 diagnosis, so using them would leak the answer. The table is only
                 used to describe how often a medicine appears in the cohort.

TARGET
  The body-system group of the PRIMARY diagnosis (seq_num = 1) of an admission.
  FEATURES come only from secondary diagnoses (seq_num > 1), so the code that
  defines the answer is never an input.
"""
from functools import lru_cache

import pandas as pd

import config
from medagent.build_reference import TITLES, build as build_titles
from medagent.features import build_schema, codes_to_features
from medagent.lexicon import CONDITIONS, SYMPTOMS, matches
from medagent.utils import append_csv, get_logger, now

log = get_logger("mapping")
MAPPED = config.PROCESSED / "mimic_biobert_517_mapped.csv"
REPORT = config.PROCESSED / "feature_mapping_report.csv"
USER_MAPPED = config.PROCESSED / "user_mapped_records.csv"
META = ["record_id", "patient_group", "target"]


@lru_cache
def load_tables():
    """Read the original files (never written to). Codes stay text so '0389' keeps its zero."""
    out = {}
    for name, f in config.MIMIC_FILES.items():
        path = config.MIMIC_DIR / f
        if not path.exists():
            raise FileNotFoundError(f"MIMIC file missing: {path}")
        out[name] = pd.read_csv(path, dtype=str, low_memory=False)
    return out


def target_group(code, version):
    """Body-system group from the official ICD chapter ranges of both ICD versions."""
    if version == "10":
        c = code[0]
        if c == "I":
            return "Circulatory"
        if c == "K":
            return "Digestive"
        if c in "ABJ":
            return "Infectious or respiratory"
        if c in "ST":
            return "Injury or complication"
        return "Other"
    if code[0] in "EV":
        return "Other"
    n = int(code[:3])
    if 390 <= n <= 459:
        return "Circulatory"
    if 520 <= n <= 579:
        return "Digestive"
    if n <= 139 or 460 <= n <= 519:
        return "Infectious or respiratory"
    if n >= 800:
        return "Injury or complication"
    return "Other"


def build():
    """Create the schema, the mapped CSV and the mapping report."""
    t = load_tables()
    dx, patients = t["diagnoses"], t["patients"].set_index("subject_id")
    titles = pd.read_csv(TITLES, dtype=str).fillna("") if TITLES.exists() else build_titles()
    secondary = dx[dx.seq_num.astype(int) > 1]
    schema = build_schema(secondary, titles)
    names = list(schema.feature_name)
    nameset = set(names)

    # New neutral ids replace subject_id / hadm_id. patient_group is needed only to keep
    # one patient's admissions on the same side of the train/test split.
    group_of = {s: f"P{i:03d}" for i, s in enumerate(sorted(dx.subject_id.unique()), 1)}
    rows = []
    for (subject, _), g in dx.groupby(["subject_id", "hadm_id"], sort=True):
        primary = g[g.seq_num == "1"]
        if primary.empty:
            continue
        sec = g[g.seq_num != "1"]
        on = codes_to_features(zip(sec.icd_code, sec.icd_version), nameset)
        row = {n: int(n in on) for n in names}
        p = patients.loc[subject]
        row["age"] = int(p.anchor_age)
        row["gender_female"], row["gender_male"] = int(p.gender == "F"), int(p.gender == "M")
        first = primary.iloc[0]
        meta = {"record_id": f"MIMIC-{len(rows) + 1:04d}", "patient_group": group_of[subject],
                "target": target_group(first.icd_code, first.icd_version)}
        rows.append(meta | row)
    df = pd.DataFrame(rows, columns=META + names)
    df.to_csv(MAPPED, index=False, encoding="utf-8")

    # ---- mapping report: one line per feature, including the failures ----
    method = {"demographic": "direct column", "symptom": "vocabulary concept -> ICD prefix",
              "condition": "vocabulary concept -> ICD prefix", "icd_category": "3-character ICD category"}
    transform = {"age": "none in the CSV; median fill + standardisation inside the model pipeline"}
    rep = []
    for r in schema.itertuples():
        n = int((df[r.feature_name] > 0).sum())
        rep.append({
            "biobert_feature_name": r.feature_name, "feature_identifier": r.feature_id,
            "definition": r.definition,
            "mimic_source_table": r.source_table, "mimic_source_column": r.source_column,
            "mapping_method": method[r.block], "mapping_rule": r.mapping_logic,
            "transformation": transform.get(r.feature_name, "multi-hot: 1 if recorded, else 0"),
            "available_from_user_text": "no (clinical coding only)" if r.block == "icd_category" else "yes",
            "admissions_with_feature": n,
            "mapping_successful": "yes" if n else "no",
            "feature_unavailable": "no" if n else "yes - never recorded as a secondary diagnosis in this demo dataset",
        })
    rep = pd.DataFrame(rep)
    rep.to_csv(REPORT, index=False, encoding="utf-8")
    log.info("Mapped %d admissions x %d features", len(df), len(names))
    return df, rep


def load_mapped():
    if not MAPPED.exists():
        raise FileNotFoundError("Mapped dataset missing. Run: python main.py map")
    return pd.read_csv(MAPPED)


def map_user_record(processing_id, vec, extraction):
    """Save one user's 517 vector (append-only) and describe its support in MIMIC (kept for compatibility)."""
    append_user_record(processing_id, vec)
    return entity_matches(extraction)


def append_user_record(processing_id, vec):
    """Append one user's 517 vector to user_mapped_records.csv.

    User rows go to their own file: mixing self-reported, unlabelled rows into the
    training CSV would corrupt it. No text and no identifier is written.
    """
    append_csv(USER_MAPPED, [{"processing_id": processing_id, "timestamp": now(), "source": "user_input"}
                             | vec.iloc[0].to_dict()])


def entity_matches(extraction):
    """For every stated symptom and condition: which ICD codes and how many admissions of the
    MIMIC-IV demo (diagnoses_icd) match it, or 'no equivalent in this demo dataset'."""
    dx = load_tables()["diagnoses"]
    info = []
    for kind, group in (("symptoms", SYMPTOMS), ("conditions", CONDITIONS)):
        for e in extraction[kind]:
            if e["negated"]:
                continue
            c = group[e["concept"]]
            hit = dx[[matches(x, v, c) for x, v in zip(dx.icd_code, dx.icd_version)]]
            info.append({"entity": c[0], "feature": ("sym_" if kind == "symptoms" else "cond_") + e["concept"],
                         "mimic_table": "diagnoses_icd",
                         "codes_found": ", ".join(sorted(hit.icd_code.unique())) or "none",
                         "admissions": int(hit.hadm_id.nunique()),
                         "status": "mapped" if len(hit) else "no equivalent in this demo dataset"})
    return info


def cohort_use(names):
    """How many demo admissions had a drug whose name contains one of `names`."""
    rx = load_tables()["prescriptions"]
    mask = rx.drug.str.lower().str.contains("|".join(n.lower() for n in names), na=False, regex=True)
    return int(rx[mask].hadm_id.nunique())
