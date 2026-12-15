"""End to end on the tt backend through the production path (`NnUNetResEnc.from_pretrained` + `__call__`), every case
compared with its fp32 CPU golden (official nnU-Net v2 inference, eval/make_goldens.py). Gates:
test_e2e_device.gates.json, thresholds fixed before the first p150 run (tt_nnunet_resenc.e2e.THRESHOLDS), values
frozen from the first green run, never loosened.

  sample.*   the shipped sample vs its stored fp32 CPU label map
  gate.*     the gate split of each variant (eval/splits.json), the split that chose the profile
  heldout.*  held-out cases, never used to choose the device precision

Selection by environment: NNUNET_RESENC_E2E_PROFILE (default accurate), NNUNET_RESENC_E2E_RUNS (comma list of
<variant>:<split>, default every variant and split with goldens), NNUNET_RESENC_DATA (default ~/data/nnunet-resenc-p150).
A whole volume takes minutes on the device, so `scripts/e2e.py` runs one split at a time and writes the evidence.
"""
import json
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.device

from tt_nnunet_resenc.e2e import CONTROLS, GATES_PATH, METRICS, failures, key, label_metrics, run_split  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
DATA = Path(os.environ.get("NNUNET_RESENC_DATA", Path.home() / "data" / "nnunet-resenc-p150"))
PROFILE = os.environ.get("NNUNET_RESENC_E2E_PROFILE", "accurate")
GOLDENS = sorted((ROOT / "eval" / "goldens").glob("*.json"))
RUNS = [r.split(":") for r in os.environ.get("NNUNET_RESENC_E2E_RUNS", "").split(",") if r] or \
       [p.stem.split(".") for p in GOLDENS]


@pytest.mark.parametrize("variant,split", RUNS, ids=[f"{v}:{s}" for v, s in RUNS])
def test_split_meets_frozen_gates(variant, split):
    pytest.importorskip("ttnn")
    goldens = json.loads((ROOT / "eval" / "goldens" / f"{variant}.{split}.json").read_text())
    res = run_split(variant, split, PROFILE, DATA, goldens)
    assert failures(res) == {}, res["worst"]


@pytest.mark.parametrize("control", CONTROLS)
def test_negative_control_fails_the_gates(control):
    pytest.importorskip("ttnn")
    variant, split = RUNS[0]
    gates = json.loads(GATES_PATH.read_text())["gates"]
    keys = {key(PROFILE, split, m, variant) for m in METRICS}
    assert keys <= set(gates), f"no frozen gate for {sorted(keys - set(gates))}: a control cannot fail a missing gate"
    goldens = json.loads((ROOT / "eval" / "goldens" / f"{variant}.{split}.json").read_text())
    res = run_split(variant, split, PROFILE, DATA, goldens, control=control, cases=[goldens["cases"][0]["id"]])
    assert failures(res, gates), f"{control} passed every gate: {res['worst']}"


def test_sample_matches_its_fp32_reference():
    pytest.importorskip("ttnn")
    import SimpleITK as sitk

    from tt_nnunet_resenc.api import NnUNetResEnc
    from tt_nnunet_resenc.e2e import GATES_PATH, key, passes
    samples = ROOT / "code" / "tt_nnunet_resenc" / "samples"
    ref = json.loads((samples / "sample.reference.json").read_text())
    with NnUNetResEnc.from_pretrained(backend="tt", profile=PROFILE, weights_dir=DATA / "weights",
                                      variant=ref["variant"]) as model:
        out = model([str(samples / f) for f in ref["images"]])
    golden = sitk.GetArrayFromImage(sitk.ReadImage(str(samples / ref["reference_seg"])))
    m = label_metrics(out.labels_zyx, golden, [int(k) for k in ref["class_names"]])
    gates = json.loads(GATES_PATH.read_text())["gates"]
    for metric, value in (("voxel_label_agreement", m["voxel_label_agreement"]), ("dice_vs_fp32", m["dice_vs_fp32_mean"])):
        g = gates[key(PROFILE, "sample", metric, ref["variant"])]
        assert passes(value, g["threshold"], g["direction"]), (metric, value, g["threshold"])
