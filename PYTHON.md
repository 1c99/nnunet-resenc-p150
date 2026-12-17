# Python API: nnU-Net v2 ResEnc on Blackhole

> **Release v0.2.** The v1 frozen gates, the fp32 reference outputs (`*.reference.json`) and the goldens are not in
> this release; accuracy check v2 results are in `docs/ACCURACY.md`. Commands below that compare
> with those files (the smoke test's reference check, the device accuracy tests) need them.


`tt_nnunet_resenc` runs three public nnU-Net v2 Residual Encoder (ResEnc) checkpoints on one Tenstorrent Blackhole
p150 through TTNN, with an fp32 CPU reference backend that runs the upstream network. Both backends share nnU-Net
v2's own reader, preprocessing, sliding window with Gaussian blending and export; only the tile forward differs.

## Install

```bash
pip install -e .                 # from the repo root: numpy<2, torch, nnunetv2 2.8.1, SimpleITK, safetensors, ...
pip install -e '.[server]'       # + fastapi, uvicorn, pydantic (the HTTP server)
pip install -e '.[test]'         # + pytest, httpx
```

The `tt` backend imports `ttnn` from a tt-metal build at v0.81.0-rc1 (`18b718f8`). The `cpu_fp32` backend needs no
device and no ttnn.

## Quickstart

```python
from tt_nnunet_resenc import NnUNetResEnc

with NnUNetResEnc.from_pretrained(device_id=0) as model:                   # weights -> device -> warm-up
    out = model("ct.nii.gz")                                                # default variant: msd-spleen
    out = model("t2.nii.gz", variant="spider")                              # one NIfTI per channel
    out = model(["adc.nii.gz", "dwi.nii.gz"], variant="isles2022")          # channels in variant order
print(out.to_dict())                                                        # the JSON body of POST /predict
```

`examples/quickstart.py` runs this on the shipped sample CT (`--backend cpu_fp32` without a device).

## `NnUNetResEnc.from_pretrained(...)`

`from_pretrained(model_id=None, *, revision=None, profile=None, backend=None, device_id=None, weights_dir=None,
variant=None, preload=None, warmup=None)`

| argument | default | meaning |
| --- | --- | --- |
| `backend` | `$NNUNET_RESENC_BACKEND`, then `tt` | `tt` (p150) or `cpu_fp32` (upstream network on the CPU) |
| `profile` | `$NNUNET_RESENC_PROFILE`, then `accurate` | precision profile of the `tt` backend (`fast` or `accurate`) |
| `device_id` | `$TT_DEVICE_ID`, then 0 | the chip; one chip per process |
| `weights_dir` | `$NNUNET_RESENC_WEIGHTS_DIR`, then the Hub | a directory laid out like `snapshot_download(repo, local_dir=<dir>/<repo name>)` |
| `variant` | `$NNUNET_RESENC_VARIANT`, then `msd-spleen` | the default variant of `model(...)` |
| `model_id`, `revision` | `MIC-DKFZ/nnUNet_msd-spleen` at its pinned commit | another Hub repo or revision for the manifest's weights pointer (variants.json's default variant, `msd-spleen`); its files must still match the pinned sha256 |
| `preload` | `$NNUNET_RESENC_PRELOAD` (comma list), then the variant | variants built (and warmed up) before the first call |
| `warmup` | `$NNUNET_RESENC_WARMUP`, then on | run zero tiles through every preloaded network |

Variants (`code/tt_nnunet_resenc/variants.json`, the only place they are described):

| variant | Hub repo | network | channels | task |
| --- | --- | --- | --- | --- |
| `spider` | `MIC-DKFZ/nnUNet_spider` | ResEnc L, 3d_fullres, fold_all | MR | lumbar spine: 9 vertebrae, 9 discs, spinal canal |
| `msd-spleen` | `MIC-DKFZ/nnUNet_msd-spleen` | ResEnc L, 3d_fullres, fold_all | CT | spleen |
| `isles2022` | `MIC-DKFZ/nnUNet_isles2022` | ResEnc M, 3d_fullres, fold_all | ADC, DWI | ischemic stroke lesion |

Every file the package reads (`plans.json`, `dataset.json`, `fold_all/checkpoint_final.safetensors`) is checked
against its sha256 in `variants.json` before it is used; a mismatch raises.

## Warm-up

The first call of a network on the device compiles its programs and uploads its weights. `from_pretrained` runs two
zero tiles through every preloaded network, so the first request pays neither. A variant that was not preloaded is
built and compiled on its first call.

## Call: `model(images, variant=None)`

`images` is one NIfTI (path or bytes, `.nii` or `.nii.gz`) per channel, in the variant's channel order; a single
channel may be passed bare. Refused with `InputError` before any voxel is resampled: a wrong channel count, a file
that is not a single-file NIfTI-1, a decompressed size over `NNUNET_RESENC_MAX_NIFTI_MB` (1024), more than
`NNUNET_RESENC_MAX_INPUT_VOXELS` voxels per channel (512 x 512 x 2048), a spacing outside 0.05 to 50 mm, channels
whose size, spacing, origin or direction differ, and more than `NNUNET_RESENC_MAX_VOXELS` voxels (512 x 512 x 512)
after resampling to the network spacing. NaN or inf in any tile's logits or in the blended logits raises
`NonFiniteOutput`.

## Output

`SegmentationOutput`: `labels_zyx` (uint8, SimpleITK array order, the geometry of the first channel), `nifti_gz`
(the label map written by nnU-Net's writer, gzip mtime 0), `class_names`, `network_input_shape`, `n_tiles`,
`backend`, `profile`, `timing_ms` (`prepare`, `read`, `preprocess`, `network`, `export`, `call`).
`to_dict(include_segmentation=True)` is the `/predict` body without the server's own timings; `save(path)` writes
the `.nii.gz`; `voxel_counts()` maps class names to voxel counts.

## Lifetime and information

`close()` (or the `with` block) releases the device. `info` reports the weights pins, the variants, the precision
profile and the input and output description; `device_info` reports the device id, the dispatch core type and the
compute grid that actually opened.

## Tests

```bash
PYTHONPATH=code python -m pytest -q code/tt_nnunet_resenc/tests -m "not device"     # host tests, no device
flock ~/.p150.lock env PYTHONPATH=code python -m pytest -q code/tt_nnunet_resenc/tests -m device   # a p150
```

## Limits

Batch 1 and one chip. 3d_fullres configurations only, test-time mirroring off, fold_all only. Research use only:
not a medical device, not for diagnosis, and not for any clinical decision.
