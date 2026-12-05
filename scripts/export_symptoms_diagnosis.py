"""
export_symptoms_diagnosis.py - one CSV row per MIMIC admission: its symptoms (the sym_ features that are 1)
next to its label: the main ICD diagnosis (seq_num 1), the ICD category used by the disease models, and the
body-system group (target). Reads mimic_biobert_517_mapped.csv and MIMIC-IV Demo; writes a NEW file only.
Run:  python scripts/export_symptoms_diagnosis.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from medagent import mimic_mapping as mm  # noqa: E402
from medagent.explain import main_diagnoses  # noqa: E402

data = mm.load_mapped()
diag = main_diagnoses().set_index("record_id")
sym = [c for c in data.columns if c.startswith("sym_")]
rows = data[["record_id", "target"] + sym].copy()
rows["symptoms"] = data[sym].apply(lambda r: ", ".join(c[4:].replace("_", " ") for c in sym if r[c] == 1) or "(none)", axis=1)
rows["symptom_count"] = data[sym].sum(axis=1).astype(int)
out = rows[["record_id", "symptoms", "symptom_count"]].join(diag, on="record_id")
out["icd_category"] = out["main_icd_code"].astype(str).str[:3]
cols = ["record_id", "symptoms", "symptom_count", "main_icd_code", "icd_version", "icd_category"] + \
       [c for c in diag.columns if c not in ("main_icd_code", "icd_version", "target")] + ["target"]
out = out[cols].rename(columns={"target": "body_system_label"})
dest = config.REPORTS / "symptoms_and_diagnosis.csv"
dest.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(dest, index=False)
print(out.head(10).to_string(index=False))
print(f"\n{len(out)} rows written to {dest}")
