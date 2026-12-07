"""Tests marked `needs_data` use the built index and section files (not in git). They are skipped when the
data is absent; CI downloads a snapshot so they run there (see .github/workflows/ci.yml)."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HAS_DATA = (ROOT / "data" / "chroma").exists() and (ROOT / "data/finlex/aliens_act/sections_fi.jsonl").exists()


def pytest_configure(config):
    config.addinivalue_line("markers", "needs_data: requires the built index and section files")


def pytest_collection_modifyitems(config, items):
    if HAS_DATA:
        return
    skip = pytest.mark.skip(reason="needs the data snapshot (run the update job or download the release snapshot)")
    for item in items:
        if "needs_data" in item.keywords:
            item.add_marker(skip)
