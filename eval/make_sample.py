#!/usr/bin/env python3
"""The shipped sample: a crop of MSD Task09 spleen_10 (CC-BY-SA-4.0) around the spleen, 128 x 200 x 200 mm (z, y, x)
centred on the centroid of its ground-truth spleen label, so one sliding-window tile of msd-spleen covers it.

    python eval/make_sample.py      # writes code/tt_nnunet_resenc/samples/msd_spleen_10_crop.nii.gz
                                    # and the same file under $NNUNET_RESENC_DATA/raw/sample/ for the golden

The voxels are copied unchanged (int16 HU); the origin moves with the crop, so the geometry stays physical.
"""
import os
from pathlib import Path

import numpy as np
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("NNUNET_RESENC_DATA", Path.home() / "data" / "nnunet-resenc-p150"))
EXTENT_MM_ZYX = (128.0, 200.0, 200.0)


def main() -> None:
    img = sitk.ReadImage(str(DATA / "raw/Task09_Spleen/imagesTr/spleen_10.nii.gz"))
    lab = sitk.GetArrayFromImage(sitk.ReadImage(str(DATA / "raw/Task09_Spleen/labelsTr/spleen_10.nii.gz")))
    centre = np.argwhere(lab > 0).mean(0)
    spacing_zyx = np.array(img.GetSpacing()[::-1])
    half = np.round(np.array(EXTENT_MM_ZYX) / spacing_zyx / 2).astype(int)
    size_zyx = np.array(lab.shape)
    lo = np.clip(np.round(centre).astype(int) - half, 0, None)
    hi = np.minimum(lo + 2 * half, size_zyx)
    lo = np.maximum(hi - 2 * half, 0)
    crop = sitk.RegionOfInterest(img, [int(x) for x in (hi - lo)[::-1]], [int(x) for x in lo[::-1]])
    out = ROOT / "code" / "tt_nnunet_resenc" / "samples" / "msd_spleen_10_crop.nii.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(crop, str(out), useCompression=True)
    (DATA / "raw" / "sample").mkdir(parents=True, exist_ok=True)
    (DATA / "raw" / "sample" / out.name).write_bytes(out.read_bytes())
    print(out.relative_to(ROOT), crop.GetSize(), crop.GetSpacing(), out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
