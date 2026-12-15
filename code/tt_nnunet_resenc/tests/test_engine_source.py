import hashlib
import json
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[1]
RECORD = json.loads((PKG / "tt" / "ENGINE_SOURCE.json").read_text())


@pytest.mark.parametrize("rel", sorted(RECORD["files"]))
def test_vendored_engine_file_unchanged(rel):
    """An engine change is a re-sync (tools/sync_engine.py) or a new module, never an edit of a vendored file."""
    got = hashlib.sha256((PKG / rel).read_bytes()).hexdigest()
    assert got == RECORD["files"][rel]["sha256"], f"{rel} differs from totalsegmentator-p150@{RECORD['commit'][:10]}"
