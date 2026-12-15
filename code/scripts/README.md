# Scripts

| script | purpose | needs a device |
| --- | --- | --- |
| `stage_pcc.py` | per-stage PCC / NRMSE of the TT network against the fp32 upstream network on one real tile, with the input-flip and kernel-flip negative controls; `--prepare-only` caches the tile and the reference | yes (except `--prepare-only`) |
| `e2e.py` | one split through the production path, every case against its fp32 CPU golden, optionally with a negative control; `--backend cpu_fp32` runs the reference path | yes for `tt` |
| `bench.py` | warm speed: per-tile device forward, per-tile call, and whole calls with the API's stage breakdown; `--host-only` returns zero logits | yes (except `--host-only`) |
| `profile_summary.py` | op tables from a tt-metal device-profiler ops CSV or an op-count JSON | no |
| `make_demo.py` | renders `media/` from the shipped sample through the Python API and writes `media/ATTRIBUTION.md` | `tt` only |
| `container_smoke.sh` | serves one profile of the built container package, runs `smoke_test.py`, keeps the evidence, stops it | yes (amd64 + Docker; not run) |
| `fetch_samples.sh` | downloads the public evaluation volumes of the gate and held-out splits and checks their sha256 | no |

`eval/make_goldens.py` (repo only) writes the fp32 goldens with official nnU-Net v2 inference.
