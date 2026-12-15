import math

import numpy as np
import pytest

from tt_nnunet_resenc.e2e import METRICS, failures, key, label_metrics, passes, threshold


def test_label_metrics_dice_and_agreement():
    ref = np.zeros((4, 4, 4), np.uint8)
    ref[:2] = 1
    pred = ref.copy()
    pred[0, 0, :2] = 0
    m = label_metrics(pred, ref, [0, 1, 2])
    assert m["dice_vs_fp32"]["2"] is None and m["dice_vs_fp32"]["1"] == pytest.approx(2 * 30 / 62)
    assert m["voxel_label_agreement"] == pytest.approx(62 / 64)
    assert m["dice_vs_fp32_mean"] == m["dice_vs_fp32_min"] == m["dice_vs_fp32"]["1"]


@pytest.mark.parametrize("direction", ["min", "max"])
def test_nan_fails_every_gate(direction):
    assert not passes(math.nan, 0.5, direction)


def test_failures_use_the_worst_case_and_the_profile_key():
    gates = {key("fast", "gate", m, "msd-spleen"): threshold("msd-spleen", m) for m in METRICS}
    assert set(gates) == {"fast:gate.voxel_label_agreement_msd_spleen", "fast:gate.dice_vs_fp32_msd_spleen"}
    good = {"voxel_label_agreement": 0.99999, "dice_vs_fp32_mean": 0.999}
    res = {"variant": "msd-spleen", "split": "gate", "profile": "fast", "cases": [good, dict(good)]}
    assert failures(res, gates) == {}
    res["cases"][1] = {"voxel_label_agreement": 0.99999, "dice_vs_fp32_mean": math.nan}
    assert list(failures(res, gates)) == ["fast:gate.dice_vs_fp32_msd_spleen"]
    assert key("accurate", "heldout", "dice_vs_fp32", "spider") == "heldout.dice_vs_fp32_spider"
