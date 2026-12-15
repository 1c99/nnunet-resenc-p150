"""The frozen stage gates (test_pcc_device.gates.json) against the committed p150 evidence they were frozen from: every
frozen run passes its gate and both of its negative controls fail it. Reads committed files only; no device."""
import json
import math
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GATES = json.loads((HERE / "test_pcc_device.gates.json").read_text())
ROWS = [(v, p, g) for v, row in GATES["variants"].items() for p, g in row["profiles"].items()]


def frozen_run(gate: dict) -> dict:
    path = ROOT / gate["frozen_from"]
    if not path.is_file():
        pytest.skip("the freeze-time run this gate was frozen from is not in this checkout")
    return json.loads(path.read_text())


def passes(m: dict, g: dict) -> bool:
    return m["min_stage_pcc"] >= g["stage_pcc_min"] and m["argmax_agreement"] >= g["argmax_agreement_min"]


@pytest.mark.parametrize("variant,profile,gate", ROWS, ids=[f"{v}:{p}" for v, p, _ in ROWS])
def test_frozen_run_passes_and_controls_fail(variant, profile, gate):
    run = frozen_run(gate)
    assert run["variant"] == variant and run["case"] == GATES["variants"][variant]["case"]
    row = run["profiles"][profile]
    assert passes(row, gate), {k: row[k] for k in ("min_stage_pcc", "argmax_agreement")}
    for control in ("control_input_flip", "control_kernel_flip"):
        assert not passes(row[control], gate), (control, row[control])


def test_nan_fails_a_stage_gate():
    g = {"stage_pcc_min": 0.9999, "argmax_agreement_min": 0.9999}
    assert not passes({"min_stage_pcc": math.nan, "argmax_agreement": 1.0}, g)
    assert not passes({"min_stage_pcc": 1.0, "argmax_agreement": math.nan}, g)


def floor4(x: float) -> float:
    return math.floor(x * 1e4) / 1e4


@pytest.mark.parametrize("variant,profile,gate", ROWS, ids=[f"{v}:{p}" for v, p, _ in ROWS])
def test_gates_follow_the_rounding_rule_in_the_note(variant, profile, gate):
    """Stage PCC: the frozen run's minimum rounded down to 4 decimals (accurate) or that minus 1e-4 (fast). Argmax:
    the frozen run's agreement rounded down to 4 decimals, capped at 0.9999."""
    row = frozen_run(gate)["profiles"][profile]
    pcc = floor4(row["min_stage_pcc"]) - (1e-4 if profile == "fast" else 0.0)
    assert gate["stage_pcc_min"] == pytest.approx(pcc, abs=1e-12)
    assert gate["argmax_agreement_min"] == pytest.approx(min(floor4(row["argmax_agreement"]), 0.9999), abs=1e-12)
