"""
features.py - definition of the 517-feature clinical representation.

WHERE DOES 517 COME FROM?
  The number comes from the project brief. No feature list was supplied with the
  BioBERT or MIMIC files, and no count in the MIMIC tables equals 517. BioBERT
  itself outputs 768 numbers per token, not 517 clinical features. The schema is
  therefore DEFINED here, from real data, in four blocks:

    1. demographics      3   age, female, male (patients table)
    2. symptoms         50   vocabulary concepts mapped to ICD-9 and ICD-10
    3. conditions       27   medical-history concepts mapped the same way
    4. ICD categories  437   the most frequent remaining 3-character ICD categories
                       ---
                       517

  Block 4 is ranked by number of patients (ties: alphabetical). The ranking never
  looks at the prediction target.

MISSING IS NOT ABSENT
  Every feature has a value and a status:
    present       stated by the user / coded in the admission   -> 1
    denied        the user said they do NOT have it             -> 0
    not_mentioned nothing is known                              -> 0
  The models need a number, so the last two share 0, but the status is kept in the
  JSON so that "unknown" is never reported as "absent".
"""
from functools import lru_cache

import numpy as np
import pandas as pd

import config
from medagent.lexicon import CONDITIONS, SYMPTOMS, matches

SCHEMA = config.REFERENCE / "feature_schema_517.csv"


def category(code, version):
    """3-character ICD category, labelled with its version (icd9_428, icd10_I50)."""
    n = 4 if version == "9" and code.startswith("E") else 3
    return f"icd{version}_{code[:n]}"


def in_vocabulary(code, version):
    return any(matches(code, version, c) for g in (SYMPTOMS, CONDITIONS) for c in g.values())


def build_schema(dx, titles):
    """Create the schema table from the diagnosis rows and save it."""
    rows = [
        ("age", "demographic", "Age in years", "patients", "anchor_age", "numeric value"),
        ("gender_female", "demographic", "Gender recorded as F", "patients", "gender", "F -> 1"),
        ("gender_male", "demographic", "Gender recorded as M", "patients", "gender", "M -> 1"),
    ]
    for block, prefix, group in (("symptom", "sym", SYMPTOMS), ("condition", "cond", CONDITIONS)):
        for key, c in group.items():
            rule = f"ICD-9 prefix {'/'.join(c[2])}; ICD-10 prefix {'/'.join(c[3])}"
            rows.append((f"{prefix}_{key}", block, c[0], "diagnoses_icd", "icd_code + icd_version", rule))

    # Codes already covered by blocks 2-3 are left out so no diagnosis is counted twice.
    rest = dx[[not in_vocabulary(c, v) for c, v in zip(dx.icd_code, dx.icd_version)]].copy()
    rest["cat"] = [category(c, v) for c, v in zip(rest.icd_code, rest.icd_version)]
    rank = rest.groupby("cat").subject_id.nunique().reset_index(name="n")
    rank = rank.sort_values(["n", "cat"], ascending=[False, True])
    need = config.FEATURE_COUNT - len(rows)
    if len(rank) < need:
        raise ValueError(f"Only {len(rank)} ICD categories available, {need} needed")
    title = {(r.icd_version, r.icd_code): r.title for r in titles.itertuples()}
    rest["title"] = [title.get((v, c), "") for c, v in zip(rest.icd_code, rest.icd_version)]
    example = rest[rest.title != ""].groupby("cat").title.agg(lambda s: s.value_counts().index[0])
    for cat in rank.cat.head(need):
        ver, code = cat.split("_")
        rows.append((cat, "icd_category",
                     f"{ver.upper()} category {code}, e.g. {example.get(cat, 'title unavailable')}",
                     "diagnoses_icd", "icd_code + icd_version", f"first {len(code)} characters = {code}"))
    df = pd.DataFrame(rows, columns=["feature_name", "block", "definition", "source_table",
                                     "source_column", "mapping_logic"])
    df.insert(0, "feature_id", [f"F{i:03d}" for i in range(1, len(df) + 1)])
    assert len(df) == config.FEATURE_COUNT and df.feature_name.is_unique
    df.to_csv(SCHEMA, index=False, encoding="utf-8")
    load_schema.cache_clear()
    return df


@lru_cache
def load_schema():
    if not SCHEMA.exists():
        raise FileNotFoundError("Feature schema missing. Run: python main.py map")
    return pd.read_csv(SCHEMA)


def codes_to_features(codes, names):
    """Set of feature names switched on by a list of (icd_code, icd_version)."""
    on = set()
    for code, ver in codes:
        hit = {f"sym_{k}" for k, c in SYMPTOMS.items() if matches(code, ver, c)}
        hit |= {f"cond_{k}" for k, c in CONDITIONS.items() if matches(code, ver, c)}
        on |= hit or ({category(code, ver)} & names)
    return on


def vector_from_extraction(extraction):
    """Turn the NLP result of one user into the 517 vector plus a status per feature."""
    schema = load_schema()
    names = list(schema.feature_name)
    value = dict.fromkeys(names, 0.0)
    status = dict.fromkeys(names, "not_mentioned")
    for group, prefix in (("symptoms", "sym"), ("conditions", "cond")):
        for e in extraction[group]:
            f = f"{prefix}_{e['concept']}"
            value[f], status[f] = (0.0, "denied") if e["negated"] else (1.0, "present")
    age, gender = extraction.get("age"), extraction.get("gender")
    value["age"] = np.nan if age is None else float(age)   # NaN: filled with the training median
    status["age"] = "not_mentioned" if age is None else "present"
    if gender in ("F", "M"):
        f, other = ("gender_female", "gender_male") if gender == "F" else ("gender_male", "gender_female")
        value[f], status[f], status[other] = 1.0, "present", "denied"
    vec = pd.DataFrame([[value[n] for n in names]], columns=names)
    assert vec.shape == (1, config.FEATURE_COUNT)
    return vec, status
