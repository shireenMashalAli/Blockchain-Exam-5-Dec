"""Small helpers shared by all modules: logging, hashing, time stamps, safe CSV append."""
import hashlib
import json
import logging
import re
import uuid
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler

import pandas as pd

import config


def get_logger(name):
    log = logging.getLogger(name)
    if not log.handlers:
        h = RotatingFileHandler(config.LOGS / "medagent.log", maxBytes=1_000_000,
                                backupCount=3, encoding="utf-8")
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        log.addHandler(h)
        log.setLevel(logging.INFO)
    return log


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_processing_id():
    """Random id: it contains nothing derived from the person or the text."""
    return "PROC-" + uuid.uuid4().hex[:12].upper()


def canonical_json(obj):
    """Same content always gives the same text, so its hash is reproducible."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_json(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")      # write then rename: no half-written files
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def append_csv(path, rows):
    """Append rows and keep every earlier record. Refuses to mix different columns."""
    df = pd.DataFrame(rows)
    if path.exists():
        cols = list(pd.read_csv(path, nrows=0).columns)
        if cols != list(df.columns):
            raise ValueError(f"{path.name}: columns changed; move the old file away first")
    df.to_csv(path, mode="a", header=not path.exists(), index=False, encoding="utf-8")


# Direct identifiers that must never be stored, whichever mode is running.
IDENTIFIERS = {
    "email": r"[\w.+-]+@[\w-]+\.[\w.]+",
    "cnic": r"\b\d{5}-?\d{7}-?\d\b",                       # Pakistani national identity number
    "phone": r"(?<!\w)\+?\d[\d\s-]{8,}\d\b",
    "name": r"(?i:\bmy name is\s+|\bname\s*:\s*)[A-Za-z]+(?:\s+[A-Z][a-z]+)?",
}


def redact(text, kinds=tuple(IDENTIFIERS)):
    """Replace identifiers with a tag; return (clean_text, list_of_kinds_found)."""
    found = []
    for k in kinds:
        text, n = re.subn(IDENTIFIERS[k], f"[{k.upper()} REMOVED]", text)
        if n:
            found.append(k)
    return text, found
