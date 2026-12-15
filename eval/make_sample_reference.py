#!/usr/bin/env python3
"""samples/sample.reference.json and the reference label map of the shipped sample, from its fp32 golden (official
nnU-Net v2, eval/goldens/msd-spleen.sample.json). Also runs the package's cpu_fp32 path on the sample and records
whether its label map equals the golden.

    PYTHONPATH=code python eval/make_sample_reference.py
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("NNUNET_RESENC_DATA", Path.home() / "data" / "nnunet-resenc-p150"))
SAMPLES = ROOT / "code" / "tt_nnunet_resenc" / "samples"


def main() -> None:
    from tt_nnunet_resenc.api import NnUNetResEnc
    g = json.loads((ROOT / "eval" / "goldens" / "msd-spleen.sample.json").read_text())
    case = g["cases"][0]
    images = [Path(p).name for p in case["images"]]
    seg_name = images[0].replace(".nii.gz", ".reference.seg.nii.gz")
    (SAMPLES / seg_name).write_bytes((DATA / case["golden"]).read_bytes())
    golden = sitk.GetArrayFromImage(sitk.ReadImage(str(SAMPLES / seg_name)))
    with NnUNetResEnc.from_pretrained(backend="cpu_fp32", variant=g["variant"], weights_dir=DATA / "weights",
                                      warmup=False) as m:
        out = m([str(SAMPLES / f) for f in images])
    ds = json.loads((ROOT / "code" / "tt_nnunet_resenc" / "plans" / f"{g['variant']}.dataset.json").read_text())
    ref = {"variant": g["variant"], "images": images, "reference_seg": seg_name,
           "source": "Medical Segmentation Decathlon Task09_Spleen, case spleen_10 (Memorial Sloan Kettering Cancer "
                     "Center; Antonelli et al., Nature Communications 2022), http://medicaldecathlon.com",
           "license": "CC-BY-SA-4.0 (https://creativecommons.org/licenses/by-sa/4.0/)",
           "changes": "cropped to 26 x 204 x 204 voxels (z, y, x) around the spleen by eval/make_sample.py; voxels unchanged",
           "image_sha256": [hashlib.sha256((SAMPLES / f).read_bytes()).hexdigest() for f in images],
           "class_names": {str(v): k for k, v in ds["labels"].items()},
           "shape_zyx": list(golden.shape),
           "label_image_sha256": hashlib.sha256(np.ascontiguousarray(golden.astype(np.uint8)).tobytes()).hexdigest(),
           "voxel_counts": {k: int((golden == v).sum()) for k, v in ds["labels"].items() if v != 0},
           "n_tiles": out.n_tiles, "network_input_shape": out.network_input_shape,
           "reference": "fp32 CPU, official nnU-Net v2 inference at " + g["nnunet_commit"][:10] + ", fold_all, "
                        "tile step 0.5, Gaussian blending, mirroring off",
           "package_cpu_fp32_equals_reference": bool(np.array_equal(out.labels_zyx, golden)),
           "package_cpu_fp32_voxel_agreement": float((out.labels_zyx == golden).mean())}
    (SAMPLES / "sample.reference.json").write_text(json.dumps(ref, indent=1) + "\n")
    print(json.dumps({k: ref[k] for k in ("shape_zyx", "voxel_counts", "n_tiles", "package_cpu_fp32_equals_reference",
                                          "package_cpu_fp32_voxel_agreement")}))


if __name__ == "__main__":
    main()
