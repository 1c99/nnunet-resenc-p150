"""The frozen e2e gates (test_e2e_device.gates.json) against the committed p150 results: every value_at_freeze is the
worst case of its sources and passes its threshold, no threshold is looser than the one fixed before the first run,
every committed tt result meets its gates, and every committed negative-control result fails them. No device."""
import json
from pathlib import Path

import pytest

from tt_nnunet_resenc.e2e import GATES_PATH, METRICS, THRESHOLDS, failures, passes, split_values

ROOT = Path(__file__).resolve().parents[3]
GATES = json.loads(GATES_PATH.read_text())["gates"]
RESULTS = sorted((ROOT / "packaging" / "evidence" / "p150").glob("**/e2e/*.json"))


def load(p):
    return json.loads(Path(p).read_text())


@pytest.mark.parametrize("k", sorted(GATES))
def test_value_at_freeze_is_the_worst_case_of_its_sources(k):
    g = GATES[k]
    if not all((ROOT / s).is_file() for s in g["sources"]):
        pytest.skip("the freeze-time results this gate was frozen from are not in this checkout")
    metric = next(m for m in METRICS if k.split(":", 1)[-1].split(".", 1)[1].startswith(m + "_"))
    variant = load(ROOT / g["sources"][0])["variant"]
    assert g["threshold"] == THRESHOLDS[variant][metric] and g["direction"] == METRICS[metric]["direction"]
    worst = [split_values(load(ROOT / s))[metric] for s in g["sources"]]
    assert g["value_at_freeze"] == (min(worst) if g["direction"] == "min" else max(worst))
    assert passes(g["value_at_freeze"], g["threshold"], g["direction"])


@pytest.mark.parametrize("path", [p for p in RESULTS if not load(p).get("control")], ids=lambda p: p.stem)
def test_every_committed_run_meets_its_gates(path):
    assert failures(load(path), GATES) == {}


@pytest.mark.parametrize("path", [p for p in RESULTS if load(p).get("control")], ids=lambda p: p.stem)
def test_every_committed_control_fails_its_gates(path):
    res = load(path)
    keyed = {k: v for k, v in failures(res, GATES).items() if k in GATES}
    assert keyed, f"control {res['control']} passed every frozen gate: {res['worst']}"


@pytest.mark.parametrize("path", [p for p in RESULTS if p.stem.endswith(".device_io")
                                  and p.with_name(p.name.replace(".device_io", "")).is_file()], ids=lambda p: p.stem)
def test_device_tile_io_label_maps_equal_the_host_path(path):
    """Both tile I/O paths ran on the same cases: every label map is bit-identical (sha256 of the uint8 array)."""
    dev, host = load(path), load(path.with_name(path.name.replace(".device_io", "")))
    assert [c["id"] for c in dev["cases"]] == [c["id"] for c in host["cases"]]
    assert [c["label_image_sha256"] for c in dev["cases"]] == [c["label_image_sha256"] for c in host["cases"]]
