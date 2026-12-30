# Serving nnU-Net v2 ResEnc on Blackhole with tt-model-manager

> **Release v0.2.** The v1 frozen gates, the fp32 reference outputs (`*.reference.json`) and the goldens are not in
> this release; accuracy check v2 results are in `docs/ACCURACY.md`. Commands below that compare
> with those files (the smoke test's reference check, the device accuracy tests) need them.


This repo is the authoring source of the tt-model container package `1c99/nnunet-resenc-p150`
(`kind: tt-dit-server`, schema 5.1). `tt-model.yaml` is the manifest, `code/` the port, and
`code/tt_nnunet_resenc/server/app.py` the ASGI app uvicorn runs. Weights are pinned pointers, never in the image.

| item | value |
|---|---|
| tt-metal | `https://github.com/tenstorrent/tt-metal.git` @ `18b718f8cc9c9f15ecec754e28489d1dc915dd81` (`v0.81.0-rc1`), unpatched |
| weights | three MIC-DKFZ nnU-Net Hub repos, each at a pinned commit, three files each (`plans.json`, `dataset.json`, `fold_all/checkpoint_final.safetensors`), sha256-checked against `code/tt_nnunet_resenc/variants.json` before use |
| default variant | `msd-spleen` (`MIC-DKFZ/nnUNet_msd-spleen`, ResEnc L, CC-BY-SA-4.0) |
| app | `tt_nnunet_resenc.server.app:app` (uvicorn; the lifespan does weights, then device, then warm-up) |
| device recipe | `ttnn.open_device(device_id, l1_small_size=32768, trace_region_size=256 MB, dispatch_core_config=DispatchCoreConfig(<TT_DISPATCH_CORE_TYPE>))` (`code/tt_nnunet_resenc/tt/__init__.py`); `/health` `device` reports the dispatch and compute grid the chip actually opened with |
| hardware | one Blackhole p150 (`hardware: p150`, `mesh_device: P150`, `TT_MESH_SHAPE=1x1`) |
| profiles | `fast`, `accurate` (default); `NNUNET_RESENC_PROFILE` selects the row of `code/tt_nnunet_resenc/tt/profiles.py` |

## 1. Run on the host (no Docker)

### Mac or any CPU host: the `cpu_fp32` backend

The fp32 CPU reference serves the same HTTP contract without a device. The weights of the variants used are fetched
from the Hub at their pinned revisions (or set `NNUNET_RESENC_WEIGHTS_DIR`):

```bash
pip install -e ".[server,test]"
NNUNET_RESENC_BACKEND=cpu_fp32 PYTHONPATH=code \
  python -m uvicorn --host 127.0.0.1 --port 20000 --lifespan on tt_nnunet_resenc.server.app:app &
S=$!
until curl -s http://127.0.0.1:20000/health | grep -q '"status":"ok"'; do kill -0 $S || break; sleep 2; done
python code/tt_nnunet_resenc/server/client.py code/tt_nnunet_resenc/samples/msd_spleen_10_crop.nii.gz \
  --url http://127.0.0.1:20000 --save-seg seg.nii.gz; R=$?; kill -INT $S; wait $S; echo exit=$R
```

The client prints the response without the label map (`status` 200, `voxel_counts`, `n_tiles`) and writes the label
map to `seg.nii.gz`. It does not compare it with a reference. `server/smoke_test.py` does, against
`samples/sample.reference.json`, which this release does not ship: here it stops with `FileNotFoundError`.

### p150

The stock tt-metal tree does not open a p150 with Ethernet dispatch, so set `TT_DISPATCH_CORE_TYPE=worker`:

```bash
pip install -e ".[server,test]"                      # in the tt-metal python_env at 18b718f8
export TT_DISPATCH_CORE_TYPE=worker NNUNET_RESENC_WEIGHTS_DIR=<weights root>
python -m uvicorn --host 127.0.0.1 --port 20000 --lifespan on tt_nnunet_resenc.server.app:app &
S=$!
until curl -s http://127.0.0.1:20000/health | grep -q '"status":"ok"'; do kill -0 $S || break; sleep 2; done
python code/tt_nnunet_resenc/server/client.py code/tt_nnunet_resenc/samples/msd_spleen_10_crop.nii.gz \
  --url http://127.0.0.1:20000 --save-seg seg.nii.gz; R=$?; kill -TERM $S; wait $S; echo exit=$R
```

Boot log landmarks: `Loading weights` -> `Opening device` -> `Warming up: <variant>` -> `Warmup complete` -> uvicorn
`Application startup complete`. A startup failure raises and uvicorn exits non-zero; there is no CPU fallback.
SIGTERM closes the model and the device.

## 2. Package, serve, push

```bash
# offline validation (no Docker, no device): must print VALID
python -c "from tt_kernel.container_manifest import load_container_manifest as L; m=L('tt-model.yaml', check_sources=True); p=m.resolve_profile(); print('VALID', m.name, m.kind, p.hardware, p.mesh_device)"

# build (requires amd64 + Docker; not run)
tt-model package --container tt-model.yaml --out <build-dir>

# serve + smoke + stop, once per serve profile (requires amd64 + Docker + p150; not run). It runs smoke_test.py,
# so it also needs the reference file that this release does not ship.
bash code/scripts/container_smoke.sh <build-dir>/nnunet-resenc-p150 --profile accurate
bash code/scripts/container_smoke.sh <build-dir>/nnunet-resenc-p150 --profile fast

# publish (requires the owner and an HF token; not run)
cp -r PYTHON.md SERVING.md tt-model.yaml pyproject.toml build_info.json examples media patches <build-dir>/nnunet-resenc-p150/
tt-model push <build-dir>/nnunet-resenc-p150 --publish
```

## 3. Request and response contract

### 3.1 Request (`POST /predict`, `application/json`; unknown fields are a 422)

| field | meaning |
|---|---|
| `images` | 1 to 4 `{"format": "nifti", "data": "<base64 of a .nii or .nii.gz file>"}`, one per channel in the variant's channel order (`GET /info` `input.channels`: `spider` MR; `msd-spleen` CT; `isles2022` ADC, DWI). Each 3D, voxel spacing 0.05 to 50 mm, at most `NNUNET_RESENC_MAX_INPUT_VOXELS` voxels; all channels on one grid (size, spacing, origin, direction); at most `NNUNET_RESENC_MAX_VOXELS` voxels after resampling to the variant's network spacing |
| `variant` | optional; `spider`, `msd-spleen` or `isles2022` (default `$NNUNET_RESENC_VARIANT`, `msd-spleen`) |
| `return_segmentation` | optional, default `true`; `false` omits the label map |

### 3.2 Response (200)

`model`, `variant`, `backend`, `profile`, `shape_zyx`, `label_image_sha256` (sha256 of the uint8 label array in
SimpleITK z, y, x order), `voxel_counts` (class name to voxels), `network_input_shape` (the preprocessed volume),
`n_tiles`, `segmentation` (`{"format": "nifti", "encoding": "gzip+base64", "data": ...}`, the label map in the
geometry of the first channel), `timing_ms` (`prepare`, `read`, `preprocess`, `network`, `export`, `call` from the
model; `decode` (base64 and header checks), `lock_wait`, `model_call`, `total` from the server).

Other routes: `GET /` (routes), `GET /health` and `GET /v1/health` (always 200: `status` `ok`, `starting` or `error`,
plus `backend`, `profile`, `device`, `error`), `GET /info` (backend, profile, precision row, weights pin of the
default variant, the variants with their channels and tasks, boot time), `GET /v1/models` (a stub). These run on the
event loop, so they answer while every worker thread waits for the device.

### 3.3 Errors

| code | when |
|---|---|
| 400 | invalid or empty base64, 0 or more than 4 images, a channel count that does not match the variant, a file that is not a single-file NIfTI-1, a truncated or corrupt gzip stream, a .nii.gz that decompresses past `NNUNET_RESENC_MAX_NIFTI_MB`, not 3D or not scalar, spacing outside 0.05 to 50 mm, channels on different grids, more than `NNUNET_RESENC_MAX_INPUT_VOXELS` voxels as sent or `NNUNET_RESENC_MAX_VOXELS` after resampling, an unknown variant. All checked from the headers before the request waits for the device |
| 413 | request body above `NNUNET_RESENC_MAX_BODY_MB`, counted as it streams in |
| 422 | schema error (unknown field, wrong type, `format` other than `nifti`) |
| 503 | the model is still starting or failed to start; or `NNUNET_RESENC_MAX_QUEUE` `/predict` requests are already admitted, answered before the body is read, with `Retry-After: 10` |
| 500 | an inference failure with its detail; NaN or inf in a tile's logits or in the blended logits (`NonFiniteOutput`), never an all-background 200 |

### 3.4 Environment the app reads (never at import)

The input limits are read on every request; the rest at start-up.

| variable | default | meaning |
|---|---|---|
| `NNUNET_RESENC_BACKEND` | `tt` | `tt` or `cpu_fp32`; the image pins `tt` |
| `NNUNET_RESENC_PROFILE` | `accurate` | precision profile (`fast`, `accurate`) |
| `NNUNET_RESENC_VARIANT` | `msd-spleen` | default variant of requests |
| `NNUNET_RESENC_PRELOAD` | the variant | comma list of variants built and warmed at start-up |
| `NNUNET_RESENC_WARMUP` | `1` | `0` skips the warm-up tiles |
| `NNUNET_RESENC_WEIGHTS_DIR` | unset | local weights root (`<root>/<repo name>/<model folder>/...`); no Hub access |
| `NNUNET_RESENC_FUSED_NORM` | `1` | `1` fused InstanceNorm kernel, `0` the TTNN composite |
| `NNUNET_RESENC_TILE_IO` | `device` | `device`: a tile crosses PCIe at its real channel count and is padded and re-laid out on the device; `host`: the engine's path, padded to 32 channels on the host (bit-identical label maps; about 1.5x slower per tile call on the p150a, 2026-12-10, 64-voxel conv3d blocks, [docs/PERFORMANCE.md](https://github.com/1c99/nnunet-resenc-p150/blob/main/docs/PERFORMANCE.md)) |
| `NNUNET_RESENC_TRACE` | `0` | `1` captures the tile forward once per network and replays it (`host` tile I/O only) |
| `NNUNET_RESENC_TRACE_REGION_MB` | `256` | trace region reserved at device open |
| `NNUNET_RESENC_MAX_BODY_MB` | `1024` | request body limit (413) |
| `NNUNET_RESENC_MAX_QUEUE` | `2` | `/predict` requests admitted at once; one more is a 503 with `Retry-After` |
| `NNUNET_RESENC_MAX_NIFTI_MB` | `1024` | decompressed size of one channel (400) |
| `NNUNET_RESENC_MAX_INPUT_VOXELS` | `536870912` (512 x 512 x 2048) | voxels of one channel as sent (400) |
| `NNUNET_RESENC_MAX_VOXELS` | `134217728` (512 x 512 x 512) | voxels after resampling to the network spacing (400); the fp16 logits take 2 bytes x classes x voxels |
| `HF_MODEL`, `TT_MODEL_WEIGHTS_REVISION`, `TT_WEIGHTS_REVISION` | unset (the image sets `TT_WEIGHTS_REVISION` to the pinned commit) | another Hub repo or revision for the `msd-spleen` weights (the manifest's pointer); its files must still match the pinned sha256. The other variants always use their own pins in `variants.json` |
| `TT_MESH_SHAPE` | `1x1` | anything else is refused |
| `TT_DEVICE_ID` | `0` | chip to open |
| `TT_DISPATCH_CORE_TYPE` | `worker` | `worker` (the stock 18b718f8 tree opens a p150 this way), `eth`, or `auto` (`eth` only when the tree has the Blackhole ETH-dispatch patch, else `worker` with a warning) |

## 4. Caveats

- Batch 1, one chip; requests are serialized under one lock, and at most `NNUNET_RESENC_MAX_QUEUE` (2) are admitted
  at once. A variant that is not preloaded downloads and builds its network on its first request.
- A request holds its admission slot while its body streams in, with no deadline on reading the body. The uvicorn
  commands here bind to 127.0.0.1; a server reachable from other hosts needs a reverse proxy that buffers request
  bodies and times out slow uploads.
- `tt-model package --container` and `container_smoke.sh` are written but were not run: they need amd64 with Docker.
- Research use only. Not a medical device, not for diagnosis, and not for any clinical decision.
