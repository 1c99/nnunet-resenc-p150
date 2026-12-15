#!/usr/bin/env python3
"""SPIDER cases as NIfTI: the Zenodo release (record 10159290, CC-BY-4.0) ships .mha; this package and nnU-Net's
reader take .nii.gz. Each listed case is read and written with SimpleITK (voxels, spacing, origin and direction
unchanged) to $NNUNET_RESENC_DATA/raw/spider_nii/<case>.nii.gz.

    python eval/prepare_spider.py 1_t2 2_t1 ...
"""
import os
import sys
from pathlib import Path

import SimpleITK as sitk

DATA = Path(os.environ.get("NNUNET_RESENC_DATA", Path.home() / "data" / "nnunet-resenc-p150"))


def main(cases) -> None:
    out_dir = DATA / "raw" / "spider_nii"
    out_dir.mkdir(parents=True, exist_ok=True)
    for c in cases:
        img = sitk.ReadImage(str(DATA / "raw" / "spider" / "images" / f"{c}.mha"))
        sitk.WriteImage(img, str(out_dir / f"{c}.nii.gz"), useCompression=True)
        print(c, img.GetSize(), [round(s, 3) for s in img.GetSpacing()], img.GetPixelIDTypeAsString())


if __name__ == "__main__":
    main(sys.argv[1:])
