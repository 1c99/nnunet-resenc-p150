"""End-to-end agreement of a label map with the fp32 CPU golden of the same case, and the frozen e2e gates.

Gate keys are `<split>.<metric>_<variant>` (variant with `-` as `_`) for the default profile and
`<profile>:<split>.<metric>_<variant>` for the others; splits are `sample`, `gate` and `heldout`
(eval/splits.json). Thresholds are per variant (THRESHOLDS), each fixed before that variant's first p150 run and
only ever tightened, with committed evidence that every real run passes the tighter value and a negative control fails
it (TIGHTENED); `value_at_freeze` is copied from the first green run. Every comparison is written as the pass
condition, so NaN fails.
"""
import json
import math
import time
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence

import numpy as np

GATES_PATH = Path(__file__).resolve().parent / "tests" / "test_e2e_device.gates.json"
METRICS = {
    "voxel_label_agreement": {"direction": "min", "metric": "fraction of voxels whose label equals the fp32 CPU golden's"},
    "dice_vs_fp32": {"direction": "min",
                     "metric": "mean over foreground classes of Dice(tt label map, fp32 CPU golden label map)"},
}
# variant -> metric -> threshold
THRESHOLDS = {
    "msd-spleen": {"voxel_label_agreement": 0.9999, "dice_vs_fp32": 0.995},
    "isles2022": {"voxel_label_agreement": 0.9995, "dice_vs_fp32": 0.98},
    "spider": {"voxel_label_agreement": 0.9995, "dice_vs_fp32": 0.98},
}
TIGHTENED = {
    "msd-spleen": {
        "from": {"voxel_label_agreement": 0.995, "dice_vs_fp32": 0.97},
        "evidence": "every msd-spleen run the gates froze from (gate and held-out, both profiles) passes 0.9999 / "
                    "0.995; the kernel-flip control (enc1 kernels mirrored along W) passed 0.995 / 0.97 and fails "
                    "0.9999 / 0.995"},
}


def threshold(variant: str, metric: str) -> dict:
    return {"threshold": THRESHOLDS[variant][metric], **METRICS[metric]}


def dice(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    denom = int(a.sum()) + int(b.sum())
    return None if denom == 0 else 2.0 * int((a & b).sum()) / denom


def label_metrics(pred: np.ndarray, ref: np.ndarray, labels: Iterable[int]) -> dict:
    """pred vs ref (same shape, integer labels). Dice per foreground class present in either map."""
    assert pred.shape == ref.shape, (pred.shape, ref.shape)
    per = {str(c): dice(pred == c, ref == c) for c in labels if c != 0}
    present = [d for d in per.values() if d is not None]
    return {"voxel_label_agreement": float((pred == ref).mean()), "dice_vs_fp32": per,
            "dice_vs_fp32_mean": float(np.mean(present)) if present else 1.0,
            "dice_vs_fp32_min": float(min(present)) if present else 1.0}


def key(profile: str, split: str, metric: str, variant: str) -> str:
    from tt_nnunet_resenc.tt.profiles import DEFAULT_PROFILE
    k = f"{split}.{metric}_{variant.replace('-', '_')}"
    return k if profile == DEFAULT_PROFILE else f"{profile}:{k}"


def passes(value: float, threshold: float, direction: str) -> bool:
    if direction == "min":
        return value >= threshold
    if direction == "max":
        return value <= threshold
    raise ValueError(direction)


def split_values(result: dict) -> Dict[str, float]:
    """One e2e result file (scripts/e2e.py) -> {metric: worst value over its cases}; a NaN in any case is the worst
    (np.min propagates it, the builtin min would skip it)."""
    cases = result["cases"]
    return {"voxel_label_agreement": float(np.min([c["voxel_label_agreement"] for c in cases])),
            "dice_vs_fp32": float(np.min([c["dice_vs_fp32_mean"] for c in cases]))}


def failures(result: dict, gates: Optional[dict] = None) -> Dict[str, float]:
    """Gate keys this result fails (missing gates count as failures), with the measured value."""
    gates = json.loads(GATES_PATH.read_text())["gates"] if gates is None else gates
    out = {}
    for metric, value in split_values(result).items():
        k = key(result["profile"], result["split"], metric, result["variant"])
        g = gates.get(k)
        if g is None or not (isinstance(value, float) and math.isfinite(value)) or not passes(value, g["threshold"], g["direction"]):
            out[k] = value
    return out


CONTROLS = ("kernel_flip", "kernel_flip_all", "tile_offset")


def install_control(model, variant: str, control: str) -> None:
    """Swap the variant's tile forward for a negative control, each a plausible port bug the gates must reject:
    `kernel_flip` builds the network from weights whose enc1 conv kernels are mirrored along W (weight layout slip);
    `kernel_flip_all` mirrors every conv kernel along W (the slip in the shared weight conversion); `tile_offset` rolls every tile's logits by 8 voxels along the last axis before blending (tile placement slip)."""
    import copy

    import torch

    from tt_nnunet_resenc.backends import make_forward
    from tt_nnunet_resenc.stages import kernel_flipped
    bundle, forward = model._runtime(variant)
    if control in ("kernel_flip", "kernel_flip_all"):
        bad = copy.copy(bundle)
        bad.network = kernel_flipped(bundle.network, whole=control == "kernel_flip_all")
        forward = make_forward(bad, model.backend, model.profile, model._device)
    elif control == "tile_offset":
        inner = forward

        def forward(x):
            return torch.roll(inner(x), 8, dims=-1)
    else:
        raise ValueError(f"control {control!r} is not one of {CONTROLS}")
    model._runtimes[variant] = (bundle, forward)


def run_split(variant: str, split: str, profile: str, data: Path, goldens: dict, backend: str = "tt",
              control: Optional[str] = None, cases: Sequence[str] = ()) -> dict:
    """The production path (from_pretrained + __call__) on every golden case of one split, each label map compared with
    its fp32 CPU golden (data/<golden>). Returns the result record scripts/e2e.py writes."""
    import SimpleITK as sitk

    from tt_nnunet_resenc.api import NnUNetResEnc
    rows = [c for c in goldens["cases"] if not cases or c["id"] in cases]
    t0 = time.perf_counter()
    model = NnUNetResEnc.from_pretrained(backend=backend, profile=profile, weights_dir=data / "weights",
                                         variant=variant)
    boot_s = time.perf_counter() - t0
    out_rows = []
    try:
        if control:
            install_control(model, variant, control)
        labels = [int(i) for i in model._runtime(variant)[0].dataset_json["labels"].values()]
        for c in rows:
            golden = sitk.GetArrayFromImage(sitk.ReadImage(str(data / c["golden"])))
            out = model([str(data / f) for f in c["images"]], variant=variant)
            row = {"id": c["id"], **label_metrics(out.labels_zyx, golden, labels), "n_tiles": out.n_tiles,
                   "network_input_shape": out.network_input_shape, "timing_ms": out.timing_ms,
                   "label_image_sha256": out.to_dict(False)["label_image_sha256"],
                   "golden_label_sha256": c["golden_label_sha256"],
                   "identical_to_golden": bool(np.array_equal(out.labels_zyx, golden))}
            out_rows.append(row)
            print(json.dumps({k: row[k] for k in ("id", "voxel_label_agreement", "dice_vs_fp32_mean",
                                                   "dice_vs_fp32_min", "n_tiles")}), flush=True)
        device = model.device_info
    finally:
        model.close()
    res = {"variant": variant, "split": split, "profile": profile, "backend": backend, "control": control,
           "device": device, "boot_s": round(boot_s, 1), "cases": out_rows}
    res["worst"] = split_values(res)
    res["fails_thresholds"] = failures(res, {key(profile, split, m, variant): threshold(variant, m) for m in METRICS})
    res["fails_gates"] = failures(res) if GATES_PATH.is_file() else "no frozen gates yet"
    return res
