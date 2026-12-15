#!/usr/bin/env python3
"""Render media/: three axial slices of the shipped sample CT with this package's label map overlaid, and write
media/ATTRIBUTION.md for it.

    python code/scripts/make_demo.py --backend cpu_fp32                     # run the Python API now
    python code/scripts/make_demo.py --seg <quickstart.seg.nii.gz> --backend tt --profile accurate
        # render a label map an earlier API run wrote (examples/quickstart.py), recording how it was made

The slices are the three with the most foreground in the label map. --backend / --profile are recorded as given.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "code" / "tt_nnunet_resenc" / "samples"
OUT = ROOT / "media" / "sample_msd_spleen.png"


def render(image: np.ndarray, labels: np.ndarray, spacing_zyx, title: str, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    zs = np.argsort(-(labels > 0).reshape(labels.shape[0], -1).sum(1))[:3]
    lo, hi = -160, 240                                  # abdominal CT window, HU
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), dpi=100)
    for ax, z in zip(axes, sorted(zs)):
        ax.imshow(np.clip(image[z], lo, hi), cmap="gray", origin="lower", aspect=spacing_zyx[1] / spacing_zyx[2])
        ax.imshow(np.ma.masked_equal(labels[z], 0), cmap="autumn", alpha=0.55, origin="lower",
                  aspect=spacing_zyx[1] / spacing_zyx[2], interpolation="nearest")
        ax.set_title(f"axial slice {z}")
        ax.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", type=Path, help="label map of the sample written by an API run")
    ap.add_argument("--backend", choices=["tt", "cpu_fp32"], required=True)
    ap.add_argument("--profile", choices=["fast", "accurate"])
    a = ap.parse_args()
    import SimpleITK as sitk
    ref = json.loads((SAMPLES / "sample.reference.json").read_text())
    channels = [SAMPLES / f for f in ref["images"]]
    img = sitk.ReadImage(str(channels[-1]))
    if a.seg:
        labels = sitk.GetArrayFromImage(sitk.ReadImage(str(a.seg)))
    else:
        from tt_nnunet_resenc import NnUNetResEnc
        with NnUNetResEnc.from_pretrained(backend=a.backend, profile=a.profile, variant=ref["variant"],
                                          warmup=False) as model:
            labels = model([str(c) for c in channels]).labels_zyx
    how = a.backend + (f", {a.profile} profile, on a p150" if a.backend == "tt" and a.profile else "")
    render(sitk.GetArrayFromImage(img).astype(np.float32), labels, img.GetSpacing()[::-1],
           f"nnunet-resenc-p150, {ref['variant']} ({how}): label map over the sample CT", OUT)
    sha = hashlib.sha256(OUT.read_bytes()).hexdigest()
    (ROOT / "media" / "ATTRIBUTION.md").write_text(f"""# Media attribution

| file | source | licence | changes | size | made with |
| --- | --- | --- | --- | --- | --- |
| `{OUT.name}` | `code/tt_nnunet_resenc/samples/` ({', '.join(f.name for f in channels)}): {ref['source']} | {ref['license']} | the three axial slices with the most labelled voxels, window -160 to 240 HU, the label map of this package overlaid | {OUT.stat().st_size} bytes, sha256 `{sha}` | `code/scripts/make_demo.py`; label map: this package, variant `{ref['variant']}`, {how} (tt-metal v0.81.0-rc1, `18b718f8`) |

Research use only. Not a medical device, not for diagnosis, and not for any clinical decision.
""")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes) and media/ATTRIBUTION.md")


if __name__ == "__main__":
    main()
