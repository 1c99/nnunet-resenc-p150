# nnU-Net ResEnc on Tenstorrent p150a: accuracy

Port verdict: **NO-DATA**. `accurate`: 14 NO-DATA; `fast`: 14 NO-DATA.

Measured on one p150a in the test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`). Scored 2026-12-16, port code at `e0f04b3`.

## How the check works

This check asks one question: does the p150a give the same answer as the same model on a CPU? It does not measure how often the model is right on real cases (clinical or task accuracy).

The p150a computes in lower precision than an fp32 CPU, so its answer differs a little from the fp32 answer. To judge how much difference is normal, the check also runs the same model in bf16 on the CPU. How far that bf16 CPU answer lands from the fp32 answer (`e_ref`) is the **bf16 envelope**: how much the answer naturally moves at bf16 precision. For this network the bf16 run fails, so there is no envelope and every row is NO-DATA. By the rule, a row passes when the p150a's distance from the fp32 answer (`d_device`) is at most 1.5 x `e_ref` plus a small floor; together that is the `bound`. The rule, the factor and the floors were fixed before anything was measured ([pre-registration](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_PREREG.md)). An [addendum](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_1_ADDENDUM.md) of 2026-12-16 added two rules. It changed no constant and re-scored no result, and it discloses two ports measured before it.

Every reference was recomputed from scratch on the test PC, which is why the evidence folder is named `cleanroom-v2`. No earlier reference, gate or result is used.

- `device vs fp32`: the metric of the p150a output against the fp32 output (for a similarity or an agreement, 1 is identical; for an error, 0 is identical).
- `d_device`: that value as a distance from a perfect match. `e_ref`: the same distance for the bf16 CPU output.
- `bound`: 1.5 x `e_ref` plus the floor of the metric's type (similarity 1e-05, agreement 0.001, relative_error 0.002, abs_unitless 0.002, abs_mm 0.1, abs_deg 0.1, psnr_db 1e-05).
- `verdict`: PASS when `d_device` is at most the bound. NO-DATA, NOT-GATED and INCONCLUSIVE rows keep their reason (notes below).
- **PASS** / **FAIL**: inside or outside the bound. A FAIL stays a FAIL.
- **NO-DATA**: the bf16 CPU reference cannot be computed, so there is no envelope. The p150a output is still compared with fp32, and that value is shown.
- **NOT-GATED**: the metric does not compare with fp32 (for example a batch run against a single run). It is reported, not judged.
- **INCONCLUSIVE**: a reference is missing or does not match its manifest.
- The port verdict is FAIL if any row fails, else INCONCLUSIVE if any row is inconclusive, else PASS if any row passes, else NO-DATA.
- Splits: `sample` is the input that ships with the port. `gate` and `heldout` are two fixed sets of cases chosen before the run. The names come from the earlier v1 check, where `gate` cases set the thresholds and `heldout` cases tested them; here both are judged by the same rule. `heldout` means kept out of that choice, not necessarily out of the model's training data. A split name starts with its checkpoint (`msd-spleen`, `spider`, `isles2022`). Every checkpoint is `fold_all`, trained on all labelled cases of its dataset, so the `heldout` cases are not unseen by the model.
- Metrics by type: agreement: `voxel_label_agreement`, `dice_vs_fp32`. Each name says what is compared with fp32 (`cosine`, `pcc`: similarity, 1 is identical; `dice`, `agreement`: overlap, 1 is identical; `err`, `delta`, `nrmse`, `mm`, `deg`: an error, 0 is identical).
- Commit hashes on this page (for example `e0f04b3`) are from the development history, which is not public, so they cannot be looked up in this repository. `results.json` records the commit of the run, and `build_info.json` records the sha256 of the `code/` folder this release ships.

## `accurate` profile

14 NO-DATA.

| split | metric | device vs fp32 | d_device | e_ref | bound | verdict | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| msd-spleen.sample | voxel_label_agreement | 0.99999 | n/a | n/a | n/a | NO-DATA | see note 1 |
| msd-spleen.sample | dice_vs_fp32 | 0.999896 | n/a | n/a | n/a | NO-DATA | see note 1 |
| msd-spleen.gate | voxel_label_agreement | 0.999996 | n/a | n/a | n/a | NO-DATA | see note 1 |
| msd-spleen.gate | dice_vs_fp32 | 0.999586 | n/a | n/a | n/a | NO-DATA | see note 1 |
| msd-spleen.heldout | voxel_label_agreement | 0.999999 | n/a | n/a | n/a | NO-DATA | see note 1 |
| msd-spleen.heldout | dice_vs_fp32 | 0.999859 | n/a | n/a | n/a | NO-DATA | see note 1 |
| isles2022.gate | voxel_label_agreement | 0.999999 | n/a | n/a | n/a | NO-DATA | see note 1 |
| isles2022.gate | dice_vs_fp32 | 0.999339 | n/a | n/a | n/a | NO-DATA | see note 1 |
| isles2022.heldout | voxel_label_agreement | 0.999992 | n/a | n/a | n/a | NO-DATA | see note 1 |
| isles2022.heldout | dice_vs_fp32 | 0.997585 | n/a | n/a | n/a | NO-DATA | see note 1 |
| spider.gate | voxel_label_agreement | 0.999883 | n/a | n/a | n/a | NO-DATA | see note 1 |
| spider.gate | dice_vs_fp32 | 0.99872 | n/a | n/a | n/a | NO-DATA | see note 1 |
| spider.heldout | voxel_label_agreement | 0.999903 | n/a | n/a | n/a | NO-DATA | see note 1 |
| spider.heldout | dice_vs_fp32 | 0.999153 | n/a | n/a | n/a | NO-DATA | see note 1 |

## `fast` profile

14 NO-DATA.

| split | metric | device vs fp32 | d_device | e_ref | bound | verdict | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| msd-spleen.sample | voxel_label_agreement | 0.999992 | n/a | n/a | n/a | NO-DATA | see note 1 |
| msd-spleen.sample | dice_vs_fp32 | 0.999915 | n/a | n/a | n/a | NO-DATA | see note 1 |
| msd-spleen.gate | voxel_label_agreement | 0.999992 | n/a | n/a | n/a | NO-DATA | see note 1 |
| msd-spleen.gate | dice_vs_fp32 | 0.999138 | n/a | n/a | n/a | NO-DATA | see note 1 |
| msd-spleen.heldout | voxel_label_agreement | 0.999997 | n/a | n/a | n/a | NO-DATA | see note 1 |
| msd-spleen.heldout | dice_vs_fp32 | 0.999813 | n/a | n/a | n/a | NO-DATA | see note 1 |
| isles2022.gate | voxel_label_agreement | 0.999995 | n/a | n/a | n/a | NO-DATA | see note 1 |
| isles2022.gate | dice_vs_fp32 | 0.998017 | n/a | n/a | n/a | NO-DATA | see note 1 |
| isles2022.heldout | voxel_label_agreement | 0.999986 | n/a | n/a | n/a | NO-DATA | see note 1 |
| isles2022.heldout | dice_vs_fp32 | 0.995595 | n/a | n/a | n/a | NO-DATA | see note 1 |
| spider.gate | voxel_label_agreement | 0.999838 | n/a | n/a | n/a | NO-DATA | see note 1 |
| spider.gate | dice_vs_fp32 | 0.998492 | n/a | n/a | n/a | NO-DATA | see note 1 |
| spider.heldout | voxel_label_agreement | 0.999869 | n/a | n/a | n/a | NO-DATA | see note 1 |
| spider.heldout | dice_vs_fp32 | 0.998977 | n/a | n/a | n/a | NO-DATA | see note 1 |

## Notes

1. NO-DATA: The bf16 CPU run that sets the envelope cannot run for this network: PyTorch on a CPU has no bf16 version of one of its layers (3D average pooling). With no envelope there is no verdict. The p150a output was compared with fp32 anyway, and that value is shown. Recorded reason: ref_bf16 not computable: the upstream network cannot run after .to(torch.bfloat16) on the CPU: its residual blocks' AvgPool3d skip raises NotImplementedError ('avg_pool3d_out_frame' not implemented for 'BFloat16') in torch 2.11.0+cpu; an emulated bf16 path would change the pre-registered ref_bf16 definition.

## Disclosures

- No bf16 CPU reference can run for this network, so every row is NO-DATA. The p150a output was still compared with fp32; those values are in the tables. The port declared the bf16 reference impossible before trying it. The attempt the addendum requires ran afterwards, on 2026-12-16, and failed with the same error: `packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/bf16_attempt.log`. The accuracy-gate addendum discloses this ([section 3](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_1_ADDENDUM.md)).

## Evidence

- [`cleanroom-v2/results.json`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json)
- [`eval/v2/reference_manifest.v2.json`](../eval/v2/reference_manifest.v2.json) (reference manifest)
- [`cleanroom-v2/bf16_attempt.log`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/bf16_attempt.log)
- [`cleanroom-v2/device.log`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/device.log)
- [`cleanroom-v2/refs.log`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/refs.log)

The reference tensors themselves are not shipped; the manifest records the sha256 of each one.

## Reproduce

The run needs this port installed in the tt-metal Python environment and a p150a. The CPU settings below are the pre-registered ones; `results.json` records them under `host.env`. The references ran with torch `2.11.0+cpu`.

```bash
export ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2,STRICT ONEDNN_MAX_CPU_ISA=AVX2 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
python code/scripts/cleanroom_v2.py refs     # fp32 and bf16 CPU references and their manifest
python code/scripts/cleanroom_v2.py device   # every profile on the p150a, then the scores
python code/scripts/cleanroom_v2.py score    # the verdicts again, from the saved outputs
```

From this release alone, these commands do not run to the end: the `msd-spleen.sample` split reads `code/tt_nnunet_resenc/samples/sample.reference.json`, which is not shipped, so they stop with `FileNotFoundError`.

The inputs of each split are listed, with their sha256, under `inputs` in the reference manifest. The reference tensors are not shipped: compare the ones you recompute with the sha256 values in the manifest.
