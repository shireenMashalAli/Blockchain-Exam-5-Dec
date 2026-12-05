"""
config.py - the single place where every path and setting is defined.

Any value can be overridden with an environment variable or a `.env` file
(see `.env.example`), so no other module contains a hard-coded path.
"""
import os
import shutil
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")


def _path(name, default):
    return Path(os.getenv(name, str(default)))


# ---- Inputs supplied by the student (read-only: the project never writes here) ----
BIOBERT_DIR = _path("BIOBERT_DIR", r"C:\Shireen\Uni\Exam Blockchain\Biobert")
MIMIC_DIR = _path("MIMIC_DIR", r"C:\Shireen\Uni\Exam Blockchain\MiMic")
BIOBERT_FILES = ["config.json", "pytorch_model.bin", "vocab.txt"]
MIMIC_FILES = {
    "patients": "patients.csv.gz",
    "diagnoses": "diagnoses_icd.csv.gz",
    "prescriptions": "prescriptions.csv.gz",
}

# ---- Outputs created by the project ----
DATA = ROOT / "data"
PROCESSED = DATA / "processed"
REFERENCE = DATA / "reference"
GOVERNANCE = DATA / "governance"
KB_DIR = DATA / "knowledge_base"
REPORTS = DATA / "reports"
MODELS = ROOT / "models"
LOGS = ROOT / "logs"

FEATURE_COUNT = 517          # dimension required by the project brief
RANDOM_STATE = 42

# ---- MultiChain ----
MULTICHAIN_DIR = _path("MULTICHAIN_DIR", r"C:\Users\user\Downloads\multichain-windows-2.3.3")
CHAIN_NAME = os.getenv("CHAIN_NAME", "medgovchain")
# A project-local data directory keeps this chain apart from any other chain
# on the computer (those live in %APPDATA%\MultiChain).
CHAIN_DATADIR = _path("CHAIN_DATADIR", ROOT / "blockchain")
POLICY_STREAM = "governance_rules"
AUDIT_STREAM = "governance_audit"
POLICY_KEY = "MEDGOV-POLICY"

# ---- Collaborative agents and CIA controls ----
# Availability: when the node stays unavailable after 3 attempts, may the last verified LOCAL policy be used?
# It is always marked "NOT verified on chain". Set ALLOW_POLICY_FALLBACK=false in .env to block every request instead.
ALLOW_POLICY_FALLBACK = os.getenv("ALLOW_POLICY_FALLBACK", "true").lower() == "true"
RETRY_WAIT = float(os.getenv("RETRY_WAIT", "0.5"))          # first wait between attempts, doubled each time

# ---- HTTP API (python main.py api) ----
API_HOST = os.getenv("API_HOST", "127.0.0.1")                # reachable from this computer only
API_PORT = int(os.getenv("API_PORT", "8443"))
CERT_DIR = ROOT / "certs"                                     # self-signed TLS certificate and key (never shared)
OPENSSL = os.getenv("OPENSSL", r"C:\Program Files\Git\usr\bin\openssl.exe")

# ---- Ollama (optional; only rewrites finished results in plain language) ----
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")

for _d in (PROCESSED, REFERENCE, GOVERNANCE / "history", KB_DIR, REPORTS, MODELS, LOGS):
    _d.mkdir(parents=True, exist_ok=True)


def multichain_exe(name):
    """Full path of a MultiChain program, or None when it cannot be found."""
    local = MULTICHAIN_DIR / f"{name}.exe"
    return str(local) if local.exists() else shutil.which(name)


# Official SHA-256 checksums of MIMIC-IV Clinical Database Demo, version 2.2
# (https://physionet.org/files/mimic-iv-demo/2.2/SHA256SUMS.txt)
MIMIC_VERSION = "2.2"
MIMIC_SHA256 = {"diagnoses_icd.csv.gz": "958565670c0b3903c0c12825366dc2bae8561d2d55f16feac0c949dd630ed3e4",
                "patients.csv.gz": "59dcc6cd8450ddf03ad32cc7d76e41caa4c9633541715987f590c74835cf6fae",
                "prescriptions.csv.gz": "33c392ba5b9299b08eca0a61911ba106f0aebdba26ed31b856bb9ffd49fe3654"}


def mimic_version_ok():
    """True when the three files are byte for byte the official version 2.2 files."""
    import hashlib
    return all((MIMIC_DIR / f).exists() and hashlib.sha256((MIMIC_DIR / f).read_bytes()).hexdigest() == h for f, h in MIMIC_SHA256.items())


def check_environment():
    """Return a list of (check, ok, message) so the CLI and UI can show clear errors."""
    out = []

    def add(name, ok, good, bad):
        out.append((name, bool(ok), good if ok else bad))

    add("BioBERT directory", BIOBERT_DIR.is_dir(), str(BIOBERT_DIR),
        f"Not found: {BIOBERT_DIR}. Set BIOBERT_DIR in .env")
    missing = [f for f in BIOBERT_FILES if not (BIOBERT_DIR / f).exists()]
    add("BioBERT files", not missing, "weights, config and vocabulary present",
        f"Missing: {', '.join(missing)}")
    add("MIMIC directory", MIMIC_DIR.is_dir(), str(MIMIC_DIR),
        f"Not found: {MIMIC_DIR}. Set MIMIC_DIR in .env")
    missing = [f for f in MIMIC_FILES.values() if not (MIMIC_DIR / f).exists()]
    add("MIMIC files", not missing, "patients, diagnoses_icd, prescriptions present",
        f"Missing: {', '.join(missing)}")
    add("MIMIC version", mimic_version_ok(), f"MIMIC-IV Demo {MIMIC_VERSION}, official checksums match",
        f"The files are not the official MIMIC-IV Demo {MIMIC_VERSION} files")
    exes = [e for e in ("multichaind", "multichain-cli", "multichain-util") if not multichain_exe(e)]
    add("MultiChain programs", not exes, str(MULTICHAIN_DIR),
        f"Missing: {', '.join(exes)}. Set MULTICHAIN_DIR in .env")
    from medagent.multichain_client import MultiChainClient
    ok, msg = MultiChainClient().status()
    add("MultiChain node", ok, msg, msg)
    return out
