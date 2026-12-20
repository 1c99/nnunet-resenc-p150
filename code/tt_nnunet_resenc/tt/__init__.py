"""TTNN backend: one P150 per process, opened and closed here for every path (API, server, tests, scripts).
The engine is tt-med-common's `unet` package, vendored under `tt_nnunet_resenc._vendor` (tools/vendor.py there)."""
import atexit
import logging
import os
import warnings
from pathlib import Path
from typing import Optional

log = logging.getLogger("tt_nnunet_resenc")
_DEVICE = None
_DEVICE_INFO: dict = {}
_REFS = 0

DEVICE_PARAMS = {"l1_small_size": 32768, "trace_region_size": int(os.environ.get("NNUNET_RESENC_TRACE_REGION_MB", "256")) << 20}
DISPATCH_ENV = "TT_DISPATCH_CORE_TYPE"
DISPATCH_MODES = ("eth", "worker", "auto")
_ETH_PATCH_MARKER = "single_chip_arch_1cq_no_dispatch_s"   # a symbol tt-metal's Blackhole ETH-dispatch patch adds


def _eth_dispatch_patched() -> bool:
    root = os.environ.get("TT_METAL_HOME")
    if not root:
        return False
    try:
        return _ETH_PATCH_MARKER in (Path(root) / "tt_metal" / "impl" / "dispatch" / "topology.cpp").read_text(errors="ignore")
    except OSError:
        return False


def resolve_dispatch(value: Optional[str] = None) -> str:
    """$TT_DISPATCH_CORE_TYPE: `worker` (default: one Tensix column dispatches; stock tt-metal 18b718f8 opens a p150
    this way), `eth`, or `auto` (`eth` when the tt-metal tree has the Blackhole ETH-dispatch patch, else `worker`
    with a warning)."""
    v = (value or os.environ.get(DISPATCH_ENV) or "worker").strip().lower()
    if v not in DISPATCH_MODES:
        raise ValueError(f"{DISPATCH_ENV}={v!r}; expected one of {DISPATCH_MODES}")
    if v != "auto":
        return v
    if _eth_dispatch_patched():
        return "eth"
    msg = (f"{DISPATCH_ENV}=auto: the tt-metal tree has no Blackhole ETH-dispatch patch "
           "(tt_metal/impl/dispatch/topology.cpp); opening with worker dispatch")
    warnings.warn(msg, RuntimeWarning, stacklevel=3)
    log.warning(msg)
    return "worker"


def open_device(device_id: int = 0, dispatch: Optional[str] = None):
    """One P150 per process, L1_SMALL for conv; dispatch from resolve_dispatch(). Every call takes a
    reference that close_device() releases; the chip closes with the last one (or at exit)."""
    global _DEVICE, _DEVICE_INFO, _REFS
    if _DEVICE is not None:
        if device_id != _DEVICE_INFO["device_id"]:
            raise RuntimeError(f"device {_DEVICE_INFO['device_id']} is already open in this process; "
                               f"cannot also open device {device_id}")
        if (mode := resolve_dispatch(dispatch)) != _DEVICE_INFO["dispatch"]:
            raise RuntimeError(f"device {device_id} is already open with {_DEVICE_INFO['dispatch']} dispatch in this "
                               f"process; cannot reopen it with {mode} dispatch")
        _REFS += 1
        return _DEVICE
    mode = resolve_dispatch(dispatch)
    import ttnn
    core = ttnn.DispatchCoreType.ETH if mode == "eth" else ttnn.DispatchCoreType.WORKER
    _DEVICE = ttnn.open_device(device_id=device_id, l1_small_size=DEVICE_PARAMS["l1_small_size"],
                               trace_region_size=DEVICE_PARAMS["trace_region_size"], dispatch_core_config=ttnn.DispatchCoreConfig(core))
    _REFS = 1
    g = _DEVICE.compute_with_storage_grid_size()
    _DEVICE_INFO = {"device_id": device_id, "dispatch": mode, "grid": f"{g.x}x{g.y}"}
    log.info("Device %d open: %s dispatch, compute grid %dx%d", device_id, mode, g.x, g.y)
    atexit.register(close_device, force=True)
    return _DEVICE


def device_info() -> dict:
    """What the open device was opened with: device_id, dispatch, compute grid. Empty when none is open."""
    return dict(_DEVICE_INFO) if _DEVICE is not None else {}


def close_device(force: bool = False) -> None:
    """Release one reference; the chip closes when none is left, or at once with force=True."""
    global _DEVICE, _REFS
    if _DEVICE is None:
        return
    _REFS -= 1
    if _REFS > 0 and not force:
        return
    import sys
    import ttnn
    if "tt_nnunet_resenc._vendor.tt_med_common.unet.trace" in sys.modules:
        sys.modules["tt_nnunet_resenc._vendor.tt_med_common.unet.trace"].release()
    dev, _DEVICE, _REFS = _DEVICE, None, 0
    ttnn.close_device(dev)


