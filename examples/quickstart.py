#!/usr/bin/env python3
"""Quickstart: the model card's Python snippet on the shipped sample CT (a crop of MSD Task09 spleen_10).

    pip install -e .                                   # once, from the repo root, in an environment with ttnn
    python examples/quickstart.py [--backend tt|cpu_fp32] [--profile fast|accurate]

Writes <out-dir>/quickstart.json (the JSON of POST /predict without the label map) and <out-dir>/quickstart.seg.nii.gz.
The sample is found relative to this file (code/tt_nnunet_resenc/samples/sample.reference.json names its channel
files and variant; without that file the msd-spleen crop runs). `--backend cpu_fp32` runs the fp32 CPU reference without a device.
"""
import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SAMPLES = REPO / "code" / "tt_nnunet_resenc" / "samples"
ap = argparse.ArgumentParser()
ap.add_argument("--backend", choices=["tt", "cpu_fp32"], help="default: $NNUNET_RESENC_BACKEND or tt")
ap.add_argument("--profile", choices=["fast", "accurate"], help="default: $NNUNET_RESENC_PROFILE or the package default")
ap.add_argument("--device-id", type=int, default=None)
ap.add_argument("--out-dir", default=str(REPO / "examples" / "output"))
args = ap.parse_args()
out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
REF = SAMPLES / "sample.reference.json"   # release v0.1 ships no reference files: fall back to the same sample
sample = json.loads(REF.read_text()) if REF.is_file() else {"variant": "msd-spleen",
                                                            "images": ["msd_spleen_10_crop.nii.gz"]}
channels = [str(SAMPLES / f) for f in sample["images"]]

# --- the model card snippet ----------------------------------------------------------------------------------------
from tt_nnunet_resenc import NnUNetResEnc

with NnUNetResEnc.from_pretrained(backend=args.backend, profile=args.profile, device_id=args.device_id,
                                  variant=sample["variant"]) as model:
    out = model(channels)                       # one NIfTI per channel (paths or bytes), in channel order

print(out.voxel_counts())
# ---------------------------------------------------------------------------------------------------------------------

(out_dir / "quickstart.json").write_text(json.dumps(out.to_dict(include_segmentation=False), indent=1) + "\n")
out.save(out_dir / "quickstart.seg.nii.gz")
print(f"{out.variant} on {out.backend}{f' ({out.profile})' if out.profile else ''}: {out.n_tiles} tiles -> "
      f"{out_dir / 'quickstart.json'}  timing_ms={out.timing_ms}")
