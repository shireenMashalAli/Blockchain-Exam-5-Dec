"""
show_main_diagnosis.py - shows the main (seq_num = 1) ICD diagnosis behind each row of mimic_biobert_517_mapped.csv.

The mapped CSV keeps only the body-system group (target), not the ICD code or any MIMIC id. This script rebuilds the
link from MIMIC-IV Demo diagnoses_icd in exactly the order used by mimic_mapping.build(), checks that every rebuilt
group equals the stored target, and prints record_id, ICD code, version, title and target. It writes nothing.
Run:  python scripts/show_main_diagnosis.py            (first 20 rows)
      python scripts/show_main_diagnosis.py MIMIC-0005  (one row)
      python scripts/show_main_diagnosis.py all        (all 275 rows)
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from medagent.explain import main_diagnoses  # noqa: E402

out = main_diagnoses()          # raises an error if a rebuilt group differs from the stored target
ok = True
arg = sys.argv[1] if len(sys.argv) > 1 else None
show = out if arg == "all" else out[out.record_id == arg] if arg else out.head(20)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 70)
print(show.to_string(index=False))
print(f"\n{len(out)} rows rebuilt from {config.MIMIC_DIR / 'diagnoses_icd.csv.gz'}; "
      f"every main-diagnosis group equals the stored target: {'YES' if ok else 'NO'}")
