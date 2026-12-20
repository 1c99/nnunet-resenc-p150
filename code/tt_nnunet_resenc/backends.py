"""Tile forwards. `cpu_fp32` is the upstream torch module (reference/model.py); `tt` is the vendored engine's TtUNet
built from the same module's plans block and state dict. Both map a [1, C, *patch] fp32 tile to fp32 logits.

$NNUNET_RESENC_TILE_IO picks how a `tt` tile crosses PCIe: `device` (default; the engine's tile_io.py: real channels only, padding
and layout on the device) or `host` (the engine's own path: padded on the host, traced when $NNUNET_RESENC_TRACE=1). On
the p150a the two gave bit-identical tile logits and label maps, and `device` cut a warm 80 x 256 x 256 tile call from
896 ms to 581 ms (packaging/evidence/p150/wavefive-r7-9700x/speed/)."""
import os
from typing import Optional

from tt_nnunet_resenc.reference.model import Bundle, PatchForward, make_patch_forward

BACKENDS = ("tt", "cpu_fp32")
TILE_IO_ENV = "NNUNET_RESENC_TILE_IO"
TILE_IO = ("device", "host")
DEFAULT_TILE_IO = "device"


def tile_io() -> str:
    v = (os.environ.get(TILE_IO_ENV) or DEFAULT_TILE_IO).strip().lower()
    if v not in TILE_IO:
        raise ValueError(f"{TILE_IO_ENV}={v!r}; expected one of {TILE_IO}")
    return v


def make_forward(bundle: Bundle, backend: str, profile: Optional[str] = None, device=None) -> PatchForward:
    if backend == "cpu_fp32":
        return make_patch_forward(bundle.network)
    if backend != "tt":
        raise ValueError(f"backend {backend!r} is not one of {BACKENDS}")
    from tt_nnunet_resenc.tt.network import TtUNet
    io = tile_io()
    net = TtUNet.from_block(bundle.block, bundle.network.state_dict(), device, profile)
    if io == "device":
        from tt_nnunet_resenc._vendor.tt_med_common.unet import tile_io as tio

        def forward(x):
            return tio.forward(net, x.float())
    else:
        def forward(x):
            return net(x.float())
    forward.net, forward.tile_io = net, io
    return forward
