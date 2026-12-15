#!/usr/bin/env python3
"""Per-stage PCC/NRMSE of the TT network against the fp32 reference on one real tile, with two negative controls.

    flock ~/.p150.lock python code/scripts/stage_pcc.py --variant msd-spleen --case spleen_17 --profiles accurate fast

Controls (each must fail the stage gate): `kernel_flip`, the TT network built from weights whose enc1 conv kernels are
mirrored along W (a weight layout slip); `input_flip`, the TT network fed the tile mirrored along its last axis.
Writes packaging/evidence/p150/stage_pcc/<variant>.<case>.json. The tile and the fp32 reference stages are cached
under $NNUNET_RESENC_DATA/cache/stage_ref/, keyed by variant, case and checkpoint sha256; `--prepare-only` fills the
cache without the device, so the CPU reference never runs while the card lock is held.
"""
import argparse
import json
import os
import time
from pathlib import Path

import torch

from tt_nnunet_resenc.reference.model import forward_with_stages, load_bundle
from tt_nnunet_resenc.stages import central_tile, preprocess, stage_report
from tt_nnunet_resenc.variants import load_registry
from tt_nnunet_resenc.weights import WeightStore

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("NNUNET_RESENC_DATA", Path.home() / "data" / "nnunet-resenc-p150"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--profiles", nargs="+", default=["accurate", "fast"])
    ap.add_argument("--controls", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--prepare-only", action="store_true")
    a = ap.parse_args()
    from tt_nnunet_resenc.tt import close_device, device_info, open_device
    v = load_registry().variant(a.variant)
    case = next(c for c in json.loads((ROOT / "eval" / "splits.json").read_text())[a.variant]["gate"]
                if c["id"] == a.case)
    bundle = load_bundle(WeightStore(DATA / "weights").model_dir(v), v.checkpoint, v.configuration)
    cache = DATA / "cache" / "stage_ref" / f"{a.variant}.{a.case}.{v.files[v.checkpoint][:12]}.pt"
    if cache.is_file():
        tile, ref, ref_s = torch.load(cache).values()
    else:
        tile = central_tile(preprocess([str(DATA / f) for f in case["images"]], bundle), bundle.patch_size)
        torch.set_num_threads(16)
        t0 = time.perf_counter()
        ref = forward_with_stages(bundle.network, tile)
        ref_s = time.perf_counter() - t0
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"tile": tile, "ref": ref, "seconds": ref_s}, cache.with_suffix(".tmp"))
        cache.with_suffix(".tmp").rename(cache)
    if a.prepare_only:
        print("cached", cache.name, f"{ref_s:.1f} s")
        return
    out = {"variant": a.variant, "case": a.case, "tile_shape": list(tile.shape), "reference_seconds": round(ref_s, 1),
           "profiles": {}}
    dev = open_device(0)
    out["device"] = device_info()
    try:
        for prof in a.profiles:
            row = stage_report(bundle, tile, ref, dev, prof, a.controls)
            out["profiles"][prof] = row
            print(prof, json.dumps({k: row[k] for k in row if k not in ("stages", "stage_seconds")}), flush=True)
            for k, m in row["stages"].items():
                print(prof, k, {n: round(x, 6) for n, x in m.items()}, flush=True)
    finally:
        close_device(force=True)
    dest = ROOT / "packaging" / "evidence" / "p150" / "stage_pcc" / f"{a.variant}.{a.case}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", dest.relative_to(ROOT))


if __name__ == "__main__":
    main()
