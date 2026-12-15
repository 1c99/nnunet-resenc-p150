#!/usr/bin/env python3
"""fp32 goldens with official nnU-Net v2 inference: MIC-DKFZ nnUNet at the commit in NNUNET_COMMIT (it reads the
.safetensors checkpoints; nnunetv2 2.8.1 from PyPI does not), CPU, fp32, fold_all, tile step 0.5, Gaussian blending,
test-time mirroring off (this package serves without mirroring).

    PYTHONPATH=$DATA/nnUNet-master python eval/make_goldens.py --variant msd-spleen --split gate

Writes $DATA/goldens/<variant>/<case>.nii.gz and eval/goldens/<variant>.<split>.json: per case the input files and
their sha256, the label map sha256, the Dice of the golden against the dataset's ground truth per class, and seconds.
"""
import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("NNUNET_RESENC_DATA", Path.home() / "data" / "nnunet-resenc-p150"))
NNUNET_COMMIT = "d1c069b7adb14dd4dbd373515cc611ab0de1e1e9"


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def label_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr.astype(np.uint8)).tobytes()).hexdigest()


def dice_per_class(pred: np.ndarray, ref: np.ndarray, labels) -> dict:
    out = {}
    for c in labels:
        p, r = pred == c, ref == c
        denom = int(p.sum()) + int(r.sum())
        out[str(c)] = None if denom == 0 else 2.0 * int((p & r).sum()) / denom
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--threads", type=int, default=24)
    a = ap.parse_args()
    import SimpleITK as sitk
    import torch
    import nnunetv2
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    torch.set_num_threads(a.threads)
    src = Path(nnunetv2.__file__).resolve().parents[1]
    commit = subprocess.check_output(["git", "-C", str(src), "rev-parse", "HEAD"], text=True).strip()
    assert commit == NNUNET_COMMIT, f"nnunetv2 from {src} is at {commit}, expected {NNUNET_COMMIT}"

    reg = json.loads((ROOT / "code" / "tt_nnunet_resenc" / "variants.json").read_text())["variants"][a.variant]
    cases = json.loads((ROOT / "eval" / "splits.json").read_text())[a.variant][a.split]
    model_dir = DATA / "weights" / reg["repo"].split("/")[1] / reg["model_dir"]
    for rel, sha in reg["files"].items():
        assert sha256_file(model_dir / rel) == sha, rel
    pred = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=False,
                           perform_everything_on_device=False, device=torch.device("cpu"), verbose=False,
                           allow_tqdm=False)
    pred.initialize_from_trained_model_folder(str(model_dir), use_folds=("all",),
                                              checkpoint_name="checkpoint_final.safetensors")
    labels = [int(v) for k, v in json.loads((model_dir / "dataset.json").read_text())["labels"].items()
              if k != "background"]
    out_dir = DATA / "goldens" / a.variant
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in cases:
        files = [str(DATA / f) for f in case["images"]]
        out = out_dir / f"{case['id']}.nii.gz"
        t0 = time.perf_counter()
        pred.predict_from_files([files], [str(out)], save_probabilities=False, overwrite=True,
                                num_processes_preprocessing=1, num_processes_segmentation_export=1)
        sec = time.perf_counter() - t0
        seg = sitk.GetArrayFromImage(sitk.ReadImage(str(out)))
        row = {"id": case["id"], "images": case["images"], "image_sha256": [sha256_file(f) for f in files],
               "golden": str(out.relative_to(DATA)), "golden_label_sha256": label_sha256(seg),
               "shape_zyx": list(seg.shape), "seconds": round(sec, 1)}
        if case.get("label"):
            ref = sitk.GetArrayFromImage(sitk.ReadImage(str(DATA / case["label"])))
            row["label"] = case["label"]
            row["dice_vs_ground_truth"] = dice_per_class(seg, ref, labels)
        rows.append(row)
        print(json.dumps({k: row[k] for k in ("id", "seconds", "shape_zyx")}), flush=True)
    res = {"variant": a.variant, "split": a.split, "nnunet_commit": commit, "torch": torch.__version__,
           "threads": a.threads, "settings": {"tile_step_size": 0.5, "use_gaussian": True, "use_mirroring": False,
                                             "folds": ["all"], "device": "cpu", "dtype": "float32"},
           "weights": {"repo": reg["repo"], "revision": reg["revision"], "files": reg["files"]}, "cases": rows}
    dest = ROOT / "eval" / "goldens" / f"{a.variant}.{a.split}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(res, indent=1) + "\n")
    print("wrote", dest.relative_to(ROOT))


if __name__ == "__main__":
    main()
