#!/usr/bin/env python3
"""End to end through the production path (`NnUNetResEnc.from_pretrained` + `__call__`), each case of one split
compared with its fp32 CPU golden (eval/make_goldens.py, official nnU-Net v2 inference).

    flock ~/.p150.lock python code/scripts/e2e.py --variant msd-spleen --split gate --profile accurate
    flock ~/.p150.lock python code/scripts/e2e.py --variant msd-spleen --split gate --control tile_offset
    python code/scripts/e2e.py --variant msd-spleen --split gate --backend cpu_fp32     # the reference path

Controls (tt_nnunet_resenc.e2e.install_control): kernel_flip, kernel_flip_all, tile_offset. Writes
packaging/evidence/p150/e2e/<variant>.<split>.<profile>[.<control>][.device_io].json (tt; `.device_io` when the tile
crossed PCIe through the engine's tile_io.py) or packaging/evidence/cpu/e2e/<variant>.<split>.cpu_fp32.json.
"""
import argparse
import json
import os
from pathlib import Path

from tt_nnunet_resenc.e2e import CONTROLS, run_split

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("NNUNET_RESENC_DATA", Path.home() / "data" / "nnunet-resenc-p150"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--split", required=True, choices=["sample", "gate", "heldout"])
    ap.add_argument("--profile", default="accurate")
    ap.add_argument("--backend", default="tt", choices=["tt", "cpu_fp32"])
    ap.add_argument("--control", choices=CONTROLS)
    ap.add_argument("--cases", nargs="*", default=(), help="case ids (default: the whole split)")
    a = ap.parse_args()
    goldens_rel = f"eval/goldens/{a.variant}.{a.split}.json"
    res = run_split(a.variant, a.split, a.profile, DATA, json.loads((ROOT / goldens_rel).read_text()), a.backend,
                    a.control, a.cases)
    res["goldens"] = goldens_rel
    print("worst", json.dumps(res["worst"]), "fails_thresholds", json.dumps(res["fails_thresholds"]),
          "fails_gates", json.dumps(res["fails_gates"]), flush=True)
    from tt_nnunet_resenc.backends import tile_io
    res["tile_io"] = tile_io() if a.backend == "tt" else None
    name = f"{a.variant}.{a.split}.{a.profile if a.backend == 'tt' else a.backend}" + (f".{a.control}" if a.control else "") \
        + (".device_io" if res["tile_io"] == "device" else "")
    dest = ROOT / "packaging" / "evidence" / ("p150" if a.backend == "tt" else "cpu") / "e2e" / f"{name}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(res, indent=1) + "\n")
    print("wrote", dest.relative_to(ROOT))


if __name__ == "__main__":
    main()
