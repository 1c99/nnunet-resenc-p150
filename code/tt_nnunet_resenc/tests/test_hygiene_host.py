"""No committed file carries a home path, user name or host name, and none is over 5 MB (the repo's publish rules).
Skips outside a git checkout (an installed package)."""
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
BANNED = re.compile("|".join(["/" + "Users/", "/" + "home/", "won" + "chan", "aor" + "us"]), re.I)


def tracked():
    try:
        out = subprocess.check_output(["git", "-C", str(ROOT), "ls-files"], text=True, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return [ROOT / p for p in out.splitlines()]


def test_no_private_paths_or_names():
    hits = []
    for p in tracked():
        try:
            text = p.read_text()
        except (UnicodeDecodeError, OSError):
            continue
        hits += [f"{p.relative_to(ROOT)}: {m.group(0)}" for m in BANNED.finditer(text)]
    assert not hits, hits[:10]


def test_no_file_over_5_mb():
    big = [str(p.relative_to(ROOT)) for p in tracked() if p.is_file() and p.stat().st_size > 5 * 1024 * 1024]
    assert not big, big
