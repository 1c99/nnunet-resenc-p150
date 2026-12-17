"""nnU-Net v2 Residual Encoder (ResEnc) segmentation on one Tenstorrent Blackhole p150 (TTNN), with an fp32 CPU
reference backend. `NnUNetResEnc` is imported lazily so the server module imports without torch."""
__version__ = "0.2.0"
PACKAGE_REPO = "1c99/nnunet-resenc-p150"


def __getattr__(name):
    if name == "NnUNetResEnc":
        from tt_nnunet_resenc.api import NnUNetResEnc
        return NnUNetResEnc
    raise AttributeError(name)


__all__ = ["NnUNetResEnc", "PACKAGE_REPO", "__version__"]
