"""The engine's tile_io.py (tt_med_common.unet, vendored) moves only the real channels across PCIe and pads on the device; its tile logits must equal the
engine's host-padded path bit for bit, for a 1-channel and a 2-channel ResEnc network (random weights, real plans;
isles2022 at its real 80 x 96 x 80 patch: the engine itself rejects some small shapes in a norm reshape), and for the
real msd-spleen checkpoint at its 80 x 256 x 256 patch in both profiles (weights from $NNUNET_RESENC_DATA/weights)."""
import json
import os
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.device


@pytest.mark.parametrize("variant,shape", [("isles2022", (1, 2, 80, 96, 80)), ("msd-spleen", (1, 1, 16, 64, 64))])
def test_device_tile_io_matches_host_tile_io(device, variant, shape):
    from tt_nnunet_resenc._vendor.tt_med_common.unet import tile_io
    from tt_nnunet_resenc._vendor.tt_med_common.unet.arch import build_torch
    from tt_nnunet_resenc.tt.network import TtUNet
    from tt_nnunet_resenc.variants import plans_files
    block = json.loads(plans_files(variant)["plans.json"].read_text())["configurations"]["3d_fullres"]["architecture"]
    torch.manual_seed(0)
    net = build_torch(block, shape[1], 3).eval()
    tt = TtUNet.from_block(block, net.state_dict(), device, "accurate")
    x = torch.randn(shape)
    ref = tt.untraced(x)
    got = tile_io.forward(tt, x)
    assert got.shape == ref.shape and got.dtype == torch.float32
    assert torch.equal(got, ref), (got - ref).abs().max()


@pytest.mark.parametrize("profile", ["accurate", "fast"])
def test_device_tile_io_matches_host_tile_io_with_real_weights(device, profile):
    from tt_nnunet_resenc.reference.model import load_bundle
    from tt_nnunet_resenc._vendor.tt_med_common.unet import tile_io
    from tt_nnunet_resenc.tt.network import TtUNet
    from tt_nnunet_resenc.variants import load_registry
    from tt_nnunet_resenc.weights import WeightStore
    data = Path(os.environ.get("NNUNET_RESENC_DATA", Path.home() / "data" / "nnunet-resenc-p150"))
    v = load_registry().variant("msd-spleen")
    bundle = load_bundle(WeightStore(data / "weights").model_dir(v), v.checkpoint, v.configuration)
    assert bundle.patch_size == [80, 256, 256]
    tt = TtUNet.from_block(bundle.block, bundle.network.state_dict(), device, profile)
    torch.manual_seed(0)
    x = torch.randn(1, 1, *bundle.patch_size)
    ref = tt.untraced(x)
    got = tile_io.forward(tt, x)
    assert got.shape == ref.shape == (1, bundle.num_classes, *bundle.patch_size)
    assert torch.equal(got, ref), (got - ref).abs().max()
