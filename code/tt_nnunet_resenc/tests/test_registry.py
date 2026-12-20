import json

import pytest
import torch

from tt_nnunet_resenc.variants import plans_files
from tt_nnunet_resenc._vendor.tt_med_common.unet.arch import build_torch, pad_channels, parse_block
from tt_nnunet_resenc.variants import load_registry
from tt_nnunet_resenc.weights import sha256_file

REG = load_registry()
NAMES = sorted(REG.variants)


def test_three_resenc_variants_with_a_default():
    assert NAMES == ["isles2022", "msd-spleen", "spider"]
    assert REG.default == "msd-spleen"


@pytest.mark.parametrize("name", NAMES)
def test_committed_plans_match_registry_sha256(name):
    v = REG.variant(name)
    for rel, path in plans_files(name).items():
        assert sha256_file(path) == v.files[rel], rel


@pytest.mark.parametrize("name", NAMES)
def test_dataset_channels_match_registry(name):
    ds = json.loads(plans_files(name)["dataset.json"].read_text())
    assert tuple(ds["channel_names"][str(i)] for i in range(len(ds["channel_names"]))) == REG.variant(name).channels


@pytest.mark.parametrize("name", NAMES)
def test_engine_parses_plans(name):
    v = REG.variant(name)
    plans = json.loads(plans_files(name)["plans.json"].read_text())
    block = plans["configurations"][v.configuration]["architecture"]
    spec = parse_block(block)
    assert spec.network == "ResidualEncoderUNet" and spec.ndim == 3
    assert spec.features[0] == 32 and spec.features[-1] == 320
    assert spec.n_per_stage[:5] == (1, 3, 4, 6, 6)


@pytest.mark.parametrize("name", NAMES)
def test_padding_is_identity_for_aligned_resenc(name):
    """Every ResEnc M/L width is a multiple of 32, so pad_channels must leave every weight unchanged."""
    v = REG.variant(name)
    block = json.loads(plans_files(name)["plans.json"].read_text())["configurations"][v.configuration]["architecture"]
    net = build_torch(block, len(v.channels), 2).eval()
    wide = pad_channels(net)
    a, b = net.state_dict(), wide.state_dict()
    assert a.keys() == b.keys()
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_api_weights_pointer_is_the_registry_default():
    from tt_nnunet_resenc.api import NnUNetResEnc
    v = REG.variant(REG.default)
    assert (NnUNetResEnc.DEFAULT_REPO, NnUNetResEnc.DEFAULT_REVISION) == (v.repo, v.revision)
