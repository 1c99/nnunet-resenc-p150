"""Per-stage PCC of the TT network against the upstream fp32 network on one real preprocessed tile of each variant
(the central sliding-window tile of a gate-split case), with the two negative controls of stages.stage_report.
Gates: test_pcc_device.gates.json, frozen from the first green p150 run (packaging/evidence/p150/stage_pcc/), never
loosened. Data: NNUNET_RESENC_DATA (weights and raw cases, default ~/data/nnunet-resenc-p150)."""
import json
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.device

ROOT = Path(__file__).resolve().parents[3]
GATES_PATH = Path(__file__).with_suffix(".gates.json")
GATES = json.loads(GATES_PATH.read_text()) if GATES_PATH.is_file() else {"variants": {}}
DATA = Path(os.environ.get("NNUNET_RESENC_DATA", Path.home() / "data" / "nnunet-resenc-p150"))
RUNS = [(v, row["case"], p) for v, row in GATES["variants"].items() for p in row["profiles"]]


@pytest.mark.parametrize("variant,case,profile", RUNS, ids=[f"{v}:{p}" for v, _, p in RUNS])
def test_stages_meet_frozen_gates(device, variant, case, profile):
    from tt_nnunet_resenc.reference.model import forward_with_stages, load_bundle
    from tt_nnunet_resenc.stages import central_tile, preprocess, stage_report
    from tt_nnunet_resenc.variants import load_registry
    from tt_nnunet_resenc.weights import WeightStore
    g = GATES["variants"][variant]["profiles"][profile]
    v = load_registry().variant(variant)
    split = json.loads((ROOT / "eval" / "splits.json").read_text())[variant]["gate"]
    files = [str(DATA / f) for f in next(c for c in split if c["id"] == case)["images"]]
    bundle = load_bundle(WeightStore(DATA / "weights").model_dir(v), v.checkpoint, v.configuration)
    tile = central_tile(preprocess(files, bundle), bundle.patch_size)
    row = stage_report(bundle, tile, forward_with_stages(bundle.network, tile), device, profile)
    print(variant, profile, json.dumps({k: row[k] for k in ("min_stage_pcc", "max_stage_nrmse", "argmax_agreement")}))
    assert row["min_stage_pcc"] >= g["stage_pcc_min"], row["stages"]
    assert row["argmax_agreement"] >= g["argmax_agreement_min"]
    for control in ("control_input_flip", "control_kernel_flip"):
        c = row[control]
        assert not (c["min_stage_pcc"] >= g["stage_pcc_min"] and c["argmax_agreement"] >= g["argmax_agreement_min"]), \
            f"{control} passed the gates: {c}"
