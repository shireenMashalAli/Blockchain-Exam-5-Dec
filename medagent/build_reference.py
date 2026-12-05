"""
build_reference.py - one-time download of official titles for the ICD codes in MIMIC.

The MIMIC demo folder has no d_icd_diagnoses table, so codes have no names.
Only the bare ICD codes are sent to the US National Library of Medicine (NLM)
Clinical Tables API; no patient data leaves the computer.
"""
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

import config
from medagent.utils import get_logger

log = get_logger("reference")
TITLES = config.REFERENCE / "icd_titles.csv"
API = "https://clinicaltables.nlm.nih.gov/api"


def dotted(code, version):
    """41401 -> 414.01, E8859 -> E885.9, I2510 -> I25.10"""
    cut = 4 if version == "9" and code.startswith("E") else 3
    return code if len(code) <= cut else f"{code[:cut]}.{code[cut:]}"


def lookup(item):
    version, code = item
    d = dotted(code, version)
    if version == "10":
        url, params = f"{API}/icd10cm/v3/search", {"sf": "code", "terms": d, "maxList": 20}
    else:
        url, params = f"{API}/icd9cm_dx/v3/search", {"sf": "code_dotted", "df": "code_dotted,long_name", "terms": d, "maxList": 20}
    for attempt in range(3):
        try:
            rows = requests.get(url, params=params, timeout=30).json()[3] or []
            title = next((r[1].strip() for r in rows if r[0].strip() == d), "")
            return {"icd_version": version, "icd_code": code, "title": title}
        except (requests.RequestException, ValueError) as e:
            log.warning("ICD lookup %s failed: %s", d, e)
            time.sleep(1 + attempt)
    return {"icd_version": version, "icd_code": code, "title": ""}


def build():
    dx = pd.read_csv(config.MIMIC_DIR / config.MIMIC_FILES["diagnoses"], dtype=str)
    codes = sorted(set(zip(dx.icd_version, dx.icd_code)))
    with ThreadPoolExecutor(4) as pool:
        df = pd.DataFrame(pool.map(lookup, codes))
    df.to_csv(TITLES, index=False, encoding="utf-8")
    return df


if __name__ == "__main__":
    d = build()
    print(f"{len(d)} codes, {(d.title != '').sum()} with an official title -> {TITLES}")
