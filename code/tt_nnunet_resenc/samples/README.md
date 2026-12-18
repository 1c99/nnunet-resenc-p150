# Sample

> **Release v0.2.** The `*.reference.json` files described here are not in this release. Accuracy check v2
> results are in `docs/ACCURACY.md`.


| file | what | sha256 |
| --- | --- | --- |
| `msd_spleen_10_crop.nii.gz` | abdominal CT, 26 x 204 x 204 voxels (z, y, x), 5 x 0.977 x 0.977 mm, int16 HU: case `spleen_10` of the Medical Segmentation Decathlon Task09_Spleen (Memorial Sloan Kettering Cancer Center; Antonelli et al., Nature Communications 2022, http://medicaldecathlon.com), cropped around the spleen by `eval/make_sample.py`, voxels unchanged | `fc03de23351fa0254e496cb270f40887c416fc356efde216498fd609e6317edb` |

Licence: CC-BY-SA-4.0 (https://creativecommons.org/licenses/by-sa/4.0/), as the Decathlon release; the crop is an
adaptation under the same licence. The case is a training case of the `msd-spleen` checkpoint (fold_all trains on all
41 labelled cases), so the sample shows the pipeline, not the checkpoint's accuracy.

The development repository also keeps two files that releases do not ship: the fp32 CPU label map of the crop
from official nnU-Net v2 inference with `MIC-DKFZ/nnUNet_msd-spleen` (fold_all, tile step 0.5, Gaussian blending,
mirroring off), `msd_spleen_10_crop.reference.seg.nii.gz`, and `sample.reference.json` (variant, channel files,
class names, shape, voxel counts, tile count, the image and label sha256 values and the reference's provenance).
There the package's `cpu_fp32` backend reproduces that label map exactly; `server/smoke_test.py` and
`tests/test_api_host.py` check that, and the `tt` backend against the frozen `sample.*` gates of
`tests/test_e2e_device.gates.json`.
