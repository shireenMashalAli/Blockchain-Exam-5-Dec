"""
Shared test settings: every test writes integrity seals and collaboration logs to a temporary folder,
so the real data/integrity/manifest.json and data/collaboration/ are never changed by a test run.
"""
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from medagent import cia, orchestrator  # noqa: E402


@pytest.fixture(autouse=True)
def private_cia_files(tmp_path, monkeypatch):
    manifest = tmp_path / "manifest.json"
    if cia.MANIFEST.exists():
        shutil.copy(cia.MANIFEST, manifest)
    monkeypatch.setattr(cia, "MANIFEST", manifest)
    collab = tmp_path / "collaboration"
    collab.mkdir()
    monkeypatch.setattr(orchestrator, "COLLAB_DIR", collab)
    return manifest
