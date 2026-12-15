#!/usr/bin/env python3
"""Vendor the generic nnU-Net TTNN engine from a totalsegmentator-p150 checkout at one commit.

    python tools/sync_engine.py --src ../totalsegmentator-p150 --rev <commit>

Reads every file in FILES from `git show <rev>:<path>` (never the working tree), applies SUBSTITUTIONS, writes it
under code/tt_nnunet_resenc/, and records source commit and sha256s in code/tt_nnunet_resenc/tt/ENGINE_SOURCE.json.
test_engine_source.py fails when a vendored file differs from its record, so an engine change is either a re-sync
or a new module next to the vendored ones.
"""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "code" / "tt_nnunet_resenc"
SRC_PKG = "code/tt_totalseg"
FILES = [
    "tt/arch.py", "tt/blocking.py", "tt/compare.py", "tt/fused_norm.py", "tt/layout.py", "tt/network.py",
    "tt/norm_split.py", "tt/ops.py", "tt/profiles.py", "tt/trace.py",
    "tt/kernels/norm_compute.cpp", "tt/kernels/norm_reader.cpp", "tt/kernels/norm_writer.cpp",
    "host/sliding_window.py", "reference/decompositions.py",
]
SUBSTITUTIONS = [("tt_totalseg", "tt_nnunet_resenc"), ("TT_TOTALSEG_", "NNUNET_RESENC_")]


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="totalsegmentator-p150 git checkout")
    ap.add_argument("--rev", required=True)
    a = ap.parse_args()
    rev = subprocess.check_output(["git", "-C", a.src, "rev-parse", a.rev], text=True).strip()
    record = {"source": "totalsegmentator-p150", "commit": rev, "substitutions": SUBSTITUTIONS, "files": {}}
    for rel in FILES:
        raw = subprocess.check_output(["git", "-C", a.src, "show", f"{rev}:{SRC_PKG}/{rel}"])
        text = raw.decode()
        for old, new in SUBSTITUTIONS:
            text = text.replace(old, new)
        out = PKG / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
        record["files"][rel] = {"source_sha256": sha256(raw), "sha256": sha256(text.encode())}
    (PKG / "tt" / "ENGINE_SOURCE.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"vendored {len(FILES)} files from totalsegmentator-p150@{rev[:10]}")


if __name__ == "__main__":
    main()
