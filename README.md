**Research use only. Not a medical device. Not for diagnosis or treatment.**

# nnU-Net ResEnc on Tenstorrent p150a

Three public nnU-Net v2 Residual Encoder 3D segmentation checkpoints running on one Tenstorrent Blackhole p150a, with an fp32 CPU reference backend and an HTTP server.

[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)
[![CI](https://github.com/1c99/nnunet-resenc-p150/actions/workflows/ci.yml/badge.svg)](https://github.com/1c99/nnunet-resenc-p150/actions/workflows/ci.yml)
[![tt-metal 18b718f8](https://img.shields.io/badge/tt--metal-18b718f8-6f42c1)](https://github.com/tenstorrent/tt-metal/tree/18b718f8cc9c9f15ecec754e28489d1dc915dd81)
[![Status: Runs on p150a](https://img.shields.io/badge/status-Runs%20on%20p150a-green)](#results-on-tenstorrent-p150a)

## What it does

- Segments one 3D volume, one NIfTI file per input channel, into a uint8 label map in the input geometry, with per-class voxel counts.
- Serves three checkpoints chosen per request: `msd-spleen` (default; spleen in CT), `spider` (lumbar spine MR) and `isles2022` (stroke lesion from ADC and DWI MR).
- Runs every network tile on the p150a (`tt`) or on any CPU in fp32 (`cpu_fp32`). Reading, preprocessing, the sliding window and the export are nnU-Net v2's own functions.
- Two precision profiles: `accurate` (the default, HiFi4) and `fast` (HiFi2).
- Serves `POST /predict`, `GET /health` and `GET /info` with FastAPI.

## Results on Tenstorrent p150a

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| `msd-spleen` tile forward on the device, 80 x 256 x 256 (p50, N=10) | 527.0 | 535.2 | ms |
| `msd-spleen` tile call with upload and read-back (p50, N=10) | 572.5 | 580.6 | ms |
| Python call, spleen_17 CT, 27 tiles (p50, N=3) | 21397 | 21611 | ms |
| Served `POST /predict`, spleen_17 CT, client wall (p50, N=3) | 21625 | 21827 | ms |

Source: [`server/accurate.served.spleen_17.json`](packaging/evidence/p150/wavefive-r7-9700x/server/accurate.served.spleen_17.json), [`server/fast.served.spleen_17.json`](packaging/evidence/p150/wavefive-r7-9700x/server/fast.served.spleen_17.json), [`speed/msd-spleen.spleen_17.accurate.device_io.json`](packaging/evidence/p150/wavefive-r7-9700x/speed/msd-spleen.spleen_17.accurate.device_io.json), [`speed/msd-spleen.spleen_17.fast.device_io.json`](packaging/evidence/p150/wavefive-r7-9700x/speed/msd-spleen.spleen_17.fast.device_io.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/nnunet-resenc-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

Measured on one p150a in the WAVEFIVE test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`), batch 1 unless stated. Status: **Runs on p150a**.

Every speed row with its N, p90 and evidence file: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## Quickstart

**Install.**

```bash
git clone https://github.com/1c99/nnunet-resenc-p150
cd nnunet-resenc-p150
pip install -e ".[server]"
```

**Run.**

```python
from tt_nnunet_resenc import NnUNetResEnc

with NnUNetResEnc.from_pretrained(backend="cpu_fp32") as model:   # backend="tt" on a p150a
    out = model("code/tt_nnunet_resenc/samples/msd_spleen_10_crop.nii.gz")   # default variant: msd-spleen
print(out.to_dict(include_segmentation=False))
```

**Serve.**

```bash
python -m uvicorn --host 127.0.0.1 --port 20000 --lifespan on tt_nnunet_resenc.server.app:app
```

More: [PYTHON.md](PYTHON.md) (Python API), [SERVING.md](SERVING.md) (HTTP server).

## Validation

**Accuracy validation in progress: the p150a outputs are being compared against fp32 reference outputs, using pass criteria fixed before measurement. Results will be published in v0.2.**

## Limitations

- Research use only. Every checkpoint is `fold_all`, trained on all labelled cases of its dataset, so no labelled case here is unseen by the model.
- Input is one 3D NIfTI per channel: no DICOM, no `.mha` (convert with SimpleITK first), no 4D series. Above 512 x 512 x 512 voxels after resampling, the request is refused with 400.
- Results differ from `nnUNetv2_predict` defaults: test-time mirroring is off, and only `fold_all` and `3d_fullres` are served. No cascade, no fold ensembling, no probabilities.
- Batch 1, one chip. The host CPU runs nnU-Net's reading, preprocessing and export; for `spider` the export is the largest host part.
- Only `accurate` was timed on `spider` and `isles2022`.

## Citation

Cite nnU-Net: F. Isensee et al.,
[nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation](https://doi.org/10.1038/s41592-020-01008-z),
Nature Methods (2021). For the Residual Encoder presets: F. Isensee et al.,
[nnU-Net Revisited: A Call for Rigorous Validation in 3D Medical Image Segmentation](https://arxiv.org/abs/2404.09556),
MICCAI (2024).

## Model licence and weights

- **Weights are not in this repository and are never redistributed.** The code downloads the unmodified MIC-DKFZ
  checkpoints from Hugging Face at pinned commits the first time a variant runs, and sha256-checks each file against
  `code/tt_nnunet_resenc/variants.json`:
  - [MIC-DKFZ/nnUNet_msd-spleen](https://huggingface.co/MIC-DKFZ/nnUNet_msd-spleen) at
    `56074c79848f6ae4b3b4fbacea7acb2f7bf5b23e` (the default)
  - [MIC-DKFZ/nnUNet_spider](https://huggingface.co/MIC-DKFZ/nnUNet_spider) at
    `866f0d7f5374b6380e45bdbb04aee13126635989`
  - [MIC-DKFZ/nnUNet_isles2022](https://huggingface.co/MIC-DKFZ/nnUNet_isles2022) at
    `3f54edfa81d380830a0e50af999bbb2096e69648`
- **Upstream terms.** `msd-spleen` is [CC-BY-SA-4.0](https://creativecommons.org/licenses/by-sa/4.0/), a share-alike
  licence: anything derived from those weights must be shared under CC-BY-SA-4.0 too. `spider` and `isles2022` are
  [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). Your use of the weights is governed by the terms on each
  model page. The copies of each checkpoint's `plans.json` and `dataset.json` in `code/tt_nnunet_resenc/plans/` carry
  the same licences.
- **Download.** The repositories are not gated, so no token is required. If you prefer an authenticated download, or
  your network requires one, log in with your own account first:

  ```bash
  pip install -U "huggingface_hub[cli]"
  hf auth login          # your own Hugging Face token
  hf download MIC-DKFZ/nnUNet_msd-spleen --revision 56074c79848f6ae4b3b4fbacea7acb2f7bf5b23e
  ```

- **Code licence.** The code in this repository is Apache-2.0 ([LICENSE](LICENSE)); third-party attributions are
  in [NOTICE](NOTICE).
- **Data.** The sample CT crop, its reference label map and the renders in `media/` are from the Medical Segmentation
  Decathlon Task09_Spleen and are CC-BY-SA-4.0. The ISLES 2022 and SPIDER evaluation volumes are not shipped. See
  [NOTICE](NOTICE) and `code/tt_nnunet_resenc/samples/README.md`.
