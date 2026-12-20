"""Stage-level comparison of the TT network with the fp32 reference on one real preprocessed tile.

The tile comes from a real case: nnU-Net's reader and DefaultPreprocessor (as host/pipeline.py runs them), then the
sliding-window tile whose centre is nearest the centre of the volume. Rows hold PCC, NRMSE and max abs error per stage
plus the tile argmax agreement, the quantities test_pcc_device.gates.json gates."""
from typing import Dict, Sequence

import numpy as np
import torch

from tt_nnunet_resenc.host.sliding_window import plan_tiles
from tt_nnunet_resenc.reference.model import Bundle
from tt_nnunet_resenc._vendor.tt_med_common.unet.compare import metrics


def preprocess(files: Sequence[str], bundle: Bundle) -> torch.Tensor:
    """[C, X, Y, Z] fp32 network-space volume, exactly the sliding window's input."""
    from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
    rw = bundle.plans_manager.image_reader_writer_class()
    data, props = rw.read_images(list(files))
    data, _, _ = DefaultPreprocessor(verbose=False).run_case_npy(data, None, props, bundle.plans_manager,
                                                                  bundle.configuration_manager, bundle.dataset_json)
    return torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32))


def central_tile(volume: torch.Tensor, patch: Sequence[int]) -> torch.Tensor:
    """[1, C, *patch] tile of the sliding-window plan nearest the volume centre (zero padded like upstream)."""
    from acvl_utils.cropping_and_padding.padding import pad_nd_image
    padded, _ = pad_nd_image(volume, list(patch), "constant", {"value": 0}, True, None)
    plan = plan_tiles(volume.shape[1:], patch, 0.5)
    centre = np.array(plan.padded_shape) / 2

    def dist(sl):
        return float(np.sum((np.array([s.start + p / 2 for s, p in zip(sl[1:], patch)]) - centre) ** 2))
    sl = min(plan.slicers, key=dist)
    return padded[sl][None].clone().contiguous()


def compare(ref: Dict[str, torch.Tensor], got: Dict[str, torch.Tensor]) -> dict:
    assert set(got) == set(ref), (sorted(set(ref) ^ set(got)))
    rows = {k: metrics(got[k], ref[k]) for k in ref}
    agree = (got["logits"].argmax(1) == ref["logits"].argmax(1)).float().mean().item()
    return {"stages": rows, "argmax_agreement": agree,
            "min_stage_pcc": min(r["pcc"] for r in rows.values()),
            "max_stage_nrmse": max(r["nrmse"] for r in rows.values())}


def kernel_flipped(net: torch.nn.Module, whole: bool = False) -> torch.nn.Module:
    """Negative control: a copy of `net` whose enc1 conv kernels (or, with `whole`, every conv kernel wider than 1)
    are mirrored along W (a weight layout slip in one stage, or in the shared weight conversion)."""
    import copy
    bad = copy.deepcopy(net)
    with torch.no_grad():
        for m in (bad if whole else bad.encoder.stages[1]).modules():
            if isinstance(m, torch.nn.Conv3d) and m.kernel_size[-1] > 1:
                m.weight.copy_(m.weight.flip(-1))
    return bad


def stage_report(bundle: Bundle, tile: torch.Tensor, ref: Dict[str, torch.Tensor], device, profile: str,
                 controls: bool = True) -> dict:
    """compare() of the TT network on `tile` (second run, after the compile run), its per-stage device seconds and,
    with `controls`, the input-flip and kernel-flip negative controls."""
    import gc
    import time

    from tt_nnunet_resenc.tt.network import TtUNet
    net = TtUNet.from_block(bundle.block, bundle.network.state_dict(), device, profile)
    net.stages(tile)
    t0 = time.perf_counter()
    row = compare(ref, net.stages(tile))
    row["device_seconds_with_sync"] = round(time.perf_counter() - t0, 3)
    row["stage_seconds"] = {k: round(s, 4) for k, s in net.stage_seconds.items()}
    if controls:
        flipped = compare(ref, net.stages(tile.flip(-1)))
        row["control_input_flip"] = {k: flipped[k] for k in ("min_stage_pcc", "argmax_agreement")}
    del net
    gc.collect()
    if controls:
        bad = TtUNet.from_block(bundle.block, kernel_flipped(bundle.network).state_dict(), device, profile)
        flipped = compare(ref, bad.stages(tile))
        row["control_kernel_flip"] = {k: flipped[k] for k in ("min_stage_pcc", "argmax_agreement")}
        del bad
        gc.collect()
    return row
