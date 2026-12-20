"""The shared plans-driven nnU-Net engine (`tt_med_common.unet`, vendored under `tt_nnunet_resenc._vendor`) with this
port's switches: $NNUNET_RESENC_TRACE (tile trace) and $NNUNET_RESENC_FUSED_NORM (fused or composite InstanceNorm)."""
from tt_nnunet_resenc._vendor.tt_med_common.unet import network as _engine
from tt_nnunet_resenc.tt.profiles import FUSED_NORM_ENV


class TtUNet(_engine.TtUNet):
    TRACE_ENV = "NNUNET_RESENC_TRACE"
    FUSED_NORM_ENV = FUSED_NORM_ENV
