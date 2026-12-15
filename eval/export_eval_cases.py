#!/usr/bin/env python3
"""code/tt_nnunet_resenc/eval_cases.json: every gate and held-out case of the card (variant, split, id, channel files
relative to the data root, their sha256), from the committed goldens. code/scripts/fetch_samples.sh checks downloads
against it.

    python eval/export_eval_cases.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    out = []
    for p in sorted((ROOT / "eval" / "goldens").glob("*.json")):
        g = json.loads(p.read_text())
        if g["split"] not in ("gate", "heldout"):
            continue
        for c in g["cases"]:
            out.append({"variant": g["variant"], "split": g["split"], "id": c["id"],
                        "files": dict(zip(c["images"], c["image_sha256"]))})
    dest = ROOT / "code" / "tt_nnunet_resenc" / "eval_cases.json"
    dest.write_text(json.dumps(out, indent=1) + "\n")
    print(f"{len(out)} cases -> {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
