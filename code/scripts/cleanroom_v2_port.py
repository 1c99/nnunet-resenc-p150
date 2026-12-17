"""nnU-Net ResEnc adapter of cleanroom_v2.py: the end-to-end cases of test_e2e_device.py, with the metrics of
tt_nnunet_resenc/e2e.py.

The references are official nnU-Net v2 inference (MIC-DKFZ nnUNet at eval/make_goldens.py NNUNET_COMMIT, on
PYTHONPATH): `nnUNetPredictor` on the CPU, fold_all, tile step 0.5, Gaussian blending, no mirroring, as the v1
goldens. ref_fp32 runs the network in float32. ref_bf16 would be the same predictor with its network after
`.to(torch.bfloat16)`, each tile fed in bfloat16 and its logits cast back to float32 (hooks on the network, so
nnU-Net's own per-fold `load_state_dict` keeps it bfloat16); that network cannot run in bfloat16 on the CPU
(NOT_COMPUTABLE), so the manifest records every bf16 reference as not computable and its rows are NO-DATA. The device is the production `NnUNetResEnc.__call__` of
each profile. The compared output is the label map.

Splits are `<variant>.<split>` of eval/splits.json (msd-spleen sample, gate and heldout; isles2022 and spider gate
and heldout). A split's metric is its worst case, as e2e.split_values."""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from tt_nnunet_resenc._vendor.tt_med_common import gates_v2, refmanifest  # noqa: F401  (used by cleanroom_v2.py)

PORT = "nnunet-resenc-p150"
PROFILES = ("accurate", "fast")
ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("NNUNET_RESENC_DATA", Path.home() / "data" / "nnunet-resenc-p150"))
SAMPLES = ROOT / "code" / "tt_nnunet_resenc" / "samples"
TMP = ROOT / "eval" / "cache" / "v2" / "tmp"
SPLITS = ("msd-spleen.sample", "msd-spleen.gate", "msd-spleen.heldout", "isles2022.gate", "isles2022.heldout",
          "spider.gate", "spider.heldout")
METRICS = {s: ("voxel_label_agreement", "dice_vs_fp32") for s in SPLITS}
# (role, split) -> reason: references recorded as not computable (GATES_V2_PREREG.md section 5). Every ResEnc
# network's strided residual blocks (dynamic_network_architectures BasicBlockD) take their skip through AvgPool3d, and
# the CPU build of the canonical torch has no BFloat16 kernel for it, so `model.to(torch.bfloat16)` cannot run.
BF16_REASON = ("the upstream network cannot run after .to(torch.bfloat16) on the CPU: its residual blocks' AvgPool3d "
               "skip raises NotImplementedError ('avg_pool3d_out_frame' not implemented for 'BFloat16') in torch "
               "2.11.0+cpu; an emulated bf16 path would change the pre-registered ref_bf16 definition")
NOT_COMPUTABLE: dict[tuple[str, str], str] = {("bf16", s): BF16_REASON for s in SPLITS}


@dataclass(frozen=True)
class Case:
    id: str
    images: tuple[Path, ...]


@dataclass(frozen=True)
class Split:
    name: str
    variant: str
    cases: tuple[Case, ...]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(c.id for c in self.cases)

    def describe(self) -> dict:
        return {"variant": self.variant, "n": len(self.cases),
                "cases": [{"id": c.id, "image_sha256": [refmanifest.file_sha256(p) for p in c.images]}
                          for c in self.cases]}


def _variant_reg(variant: str) -> dict:
    return json.loads((ROOT / "code" / "tt_nnunet_resenc" / "variants.json").read_text())["variants"][variant]


def load_split(split: str) -> Split:
    variant, name = split.split(".")
    if name == "sample":
        ref = json.loads((SAMPLES / "sample.reference.json").read_text())
        return Split(split, variant, (Case("msd_spleen_10_crop", tuple(SAMPLES / f for f in ref["images"])),))
    cases = json.loads((ROOT / "eval" / "splits.json").read_text())[variant][name]
    return Split(split, variant, tuple(Case(c["id"], tuple(DATA / p for p in c["images"])) for c in cases))


@lru_cache(maxsize=None)
def _labels(variant: str) -> tuple[int, ...]:
    if variant == "synthetic":
        return (0, 1, 2)
    reg = _variant_reg(variant)
    ds = DATA / "weights" / reg["repo"].split("/")[1] / reg["model_dir"] / "dataset.json"
    return tuple(int(v) for k, v in json.loads(ds.read_text())["labels"].items())


def _predictor(variant: str, dtype: torch.dtype):
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    reg = _variant_reg(variant)
    model_dir = DATA / "weights" / reg["repo"].split("/")[1] / reg["model_dir"]
    pred = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=False,
                           perform_everything_on_device=False, device=torch.device("cpu"), verbose=False,
                           allow_tqdm=False)
    pred.initialize_from_trained_model_folder(str(model_dir), use_folds=("all",),
                                              checkpoint_name="checkpoint_final.safetensors")
    if dtype == torch.bfloat16:
        net = pred.network.to(torch.bfloat16)
        net.register_forward_pre_hook(lambda _m, args: tuple(a.to(torch.bfloat16) for a in args))
        net.register_forward_hook(lambda _m, _i, out: out.float())
    return pred


def reference(dtype: torch.dtype):
    import SimpleITK as sitk

    predictors = {}

    def run(s: Split) -> dict[str, torch.Tensor]:
        if s.variant not in predictors:
            predictors.clear()
            predictors[s.variant] = _predictor(s.variant, dtype)
        pred = predictors[s.variant]
        TMP.mkdir(parents=True, exist_ok=True)
        out = {}
        for k, c in enumerate(s.cases):
            dest = TMP / f"{c.id}.nii.gz"
            pred.predict_from_files([[str(p) for p in c.images]], [str(dest)], save_probabilities=False,
                                    overwrite=True, num_processes_preprocessing=1, num_processes_segmentation_export=1)
            out[f"{k}.labels"] = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(str(dest))).astype(np.float32))
            dest.unlink()
        return out
    return run


@contextmanager
def device(profile: str):
    from tt_nnunet_resenc.api import NnUNetResEnc

    models = {}

    def run(s: Split) -> dict[str, torch.Tensor]:
        if s.variant not in models:
            for m in models.values():
                m.close()
            models.clear()
            models[s.variant] = NnUNetResEnc.from_pretrained(backend="tt", profile=profile,
                                                             weights_dir=DATA / "weights", variant=s.variant)
        m = models[s.variant]
        return {f"{k}.labels": torch.from_numpy(m([str(p) for p in c.images], variant=s.variant).labels_zyx
                                                .astype(np.float32)) for k, c in enumerate(s.cases)}
    try:
        yield run
    finally:
        for m in models.values():
            m.close()


def metrics(out: dict, ref: dict, s: Split) -> dict[str, float]:
    """e2e.label_metrics of every case against ref_fp32, and e2e.split_values: the worst case of the split."""
    from tt_nnunet_resenc.e2e import label_metrics

    rows = [label_metrics(out[f"{k}.labels"].numpy().astype(np.int64), ref[f"{k}.labels"].numpy().astype(np.int64),
                          _labels(s.variant)) for k in range(len(s.cases))]
    return {"voxel_label_agreement": float(np.min([r["voxel_label_agreement"] for r in rows])),
            "dice_vs_fp32": float(np.min([r["dice_vs_fp32_mean"] for r in rows]))}


def synthetic_split(split: str) -> Split:
    return Split(split, "synthetic", (Case("x", ()),))


def synthetic_outputs(split: str) -> dict[str, torch.Tensor]:
    return {"0.labels": torch.randint(0, 3, (4, 4, 4), generator=torch.Generator().manual_seed(0)).float()}
