# Changelog

All notable changes to nnunet-resenc-p150 are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.4] - 2026-12-31

### Fixed

- `SERVING.md`: the run commands use `server/client.py`; `server/smoke_test.py` needs a reference file the release does
  not ship. The host tile I/O ratio is about 1.5x (it said 1.8x), from the 2026-12-10 speed files.
- `docs/PERFORMANCE.md`: it pointed to logs that are not shipped; the served rows name `eval/served_bench.py`; the host
  tile I/O, `spider` and `isles2022` rows carry their date; it says that `bench.py` needs an unshipped file.
- `docs/ACCURACY.md`: the reproduce commands need a file the release does not ship.
- `NOTICE`: `isles2022` is ResEnc M (it said all checkpoints are ResEnc L), and the TTNN engine is in the vendored
  tt-med-common.
- `README.md`: the serve command needs `NNUNET_RESENC_BACKEND=cpu_fp32` on a CPU; the sample's reference label map is
  not shipped.
- `README.md` and `docs/ACCURACY.md` said the model also ran in bf16 on the CPU. For this network that run fails, which
  is why every row is NO-DATA. No row or verdict changed.

### Also in this release (on main, not released before)

- docs: NOTICE now carries tt-metal's NOTICE lines and the adapted files' copyright lines (Apache-2.0 section 4(d)).
- Docs wording only: the machine the numbers were measured on is now called "the test PC". No code, number or link changed.

## [0.2.3] - 2026-12-20

### Changed

- `packaging/ci/suite.yaml` and `packaging/ci/bench_baseline.json`: the regression baseline of the Python call is the
  2026-12-19 record of this code (`speed/conv3d_blocks/`).
- The TTNN engine, `tile_io` and the fused InstanceNorm now come from tt-med-common 0.4.1 (vendored under
  `code/tt_nnunet_resenc/_vendor/`); `tt/network.py` and `tt/profiles.py` keep the `NNUNET_RESENC_*` switches. The
  sha256 of every device output of both profiles is the same before and after on the p150a (`tools/bitcheck.py` of
  tt-med-common, recorded on the change before its commit; the records are in the development repository).
- conv3d output blocks from a p150a sweep (tt-med-common 0.4.1): 256 or 512 voxels a block, 1 x 8 x 32 for the 1 x 3 x
  3 convs, instead of 64; channel blocks unchanged. The sha256 of every device output is unchanged (recorded the same
  way); the `msd-spleen` tile forward falls from 527.0 to 447.0 ms (`fast`) and 535.0 to 457.8 ms (`accurate`).
- The README speed table, the model card and `docs/PERFORMANCE.md` read the 2026-12-19 tile measurements of this code
  (`speed/conv3d_blocks/`, `conv3d_blocks/ab/`); the whole-call and served rows stay those of 2026-12-10, labelled
  with their date.
- CI installs `torch==2.11.0` and `torchvision==0.26.0` (CPU wheels), the versions of the test PC's reference
  environment and tt-metal `18b718f8`, instead of the newest wheels.

### Fixed

- Model card `related`: it links every other 1c99 package published on the Hugging Face Hub (`gr00t-h-p150`,
  `cosmos-h-dreams-p150`, `rad-dino-p150`, `midnight-p150`, `totalsegmentator-p150` and `fast-foundationstereo-p150`)
  and no unpublished one.

## [0.2.2] - 2026-12-18

### Changed

- `tt-model.yaml` pins `torch==2.11.0` (CPU wheel) in `runtime.packages` and checks it in `verify`, as the test PC's
  reference environment and tt-metal `18b718f8` do.

### Fixed

- Model card `related`: it links every other 1c99 package published on the Hugging Face Hub on 2026-12-18
  (`gr00t-h-p150`, `cosmos-h-dreams-p150`, `rad-dino-p150`, `midnight-p150` and `totalsegmentator-p150`) and no
  unpublished one (those entries were 404 links).
- NOTICE and the card's licensing notes said the sample's reference label map
  (`msd_spleen_10_crop.reference.seg.nii.gz`) ships next to it; it is in the development repository only, not in the
  public release or the Hugging Face package.
- `code/tt_nnunet_resenc/samples/README.md`: the table lists only the shipped sample, with its sha256; the reference
  label map and `sample.reference.json` are in the development repository only, and the README says so.

## [0.2.1] - 2026-12-17

### Removed

- Not listed in the 0.2.0 entry: 0.2.0 stopped shipping the development evidence of 0.1.0 under `packaging/evidence/`
  (device test logs, per-stage and end-to-end PCC records, gate checks, served smoke tests, earlier runs). The release
  ships the speed files its docs read and the accuracy check v2 evidence.

### Fixed

- NOTICE names the vendored tt-med-common (`code/tt_nnunet_resenc/_vendor/tt_med_common`).
- README and model card: they said `docs/PERFORMANCE.md` gives every speed row with its N, p90 and evidence file,
  which not every page does; they now say it gives every speed row and how it was measured.

## [0.2.0] - 2026-12-17

### Added

- `packaging/ci/suite.yaml`: the device suite, the device-test failures the card lists, and the card speed rows, for
  `tt-med ci-device` and `tt-med bench`. `packaging/ci/bench_baseline.json`: those speed rows from the test PC
  evidence, the baseline for the 15% regression check.
- Accuracy check v2 results from the test PC's p150a: every row with its numbers in
  [docs/ACCURACY.md](docs/ACCURACY.md), the evidence in `packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/` and
  the reference manifest `eval/v2/reference_manifest.v2.json`.

### Changed

- The README's Validation section is now an Accuracy section, and `docs/VALIDATION.md` points to `docs/ACCURACY.md`.
- `code/scripts/container_smoke.sh` rewritten, with a host test.

## [0.1.0] - 2026-12-15

### Added

- First public release of nnU-Net ResEnc on Tenstorrent p150a.
- The TTNN port for one Tenstorrent p150a (`tt` backend) and the fp32 CPU reference (`cpu_fp32` backend), in
  the `fast` and `accurate` precision profiles.
- The Python API ([PYTHON.md](PYTHON.md)) and the FastAPI server ([SERVING.md](SERVING.md)).
- Speed on the p150a, read from the committed evidence ([docs/PERFORMANCE.md](docs/PERFORMANCE.md)), and the
  validation status ([docs/VALIDATION.md](docs/VALIDATION.md)): accuracy validation in progress, results in v0.2.
- `LICENSE` (Apache-2.0), `NOTICE`, `CONTRIBUTING.md`, `SECURITY.md` and a CI workflow that runs ruff and the
  host tests.
