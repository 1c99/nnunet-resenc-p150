"""Host pipeline shared by both backends: nnU-Net v2's own preprocessing and export around the engine's sliding window.

The steps are those of `nnUNetPredictor.predict_from_files` with test-time mirroring off and one fold:
SimpleITKIO reads the channels, DefaultPreprocessor crops, transposes, normalizes and resamples, the sliding window
blends Gaussian-weighted tile logits in fp16 (host/sliding_window.py, the engine's port of nnU-Net 2.8.1), and
`convert_predicted_logits_to_segmentation_with_correct_shape` resamples back and takes the argmax. Only the tile
forward differs between backends.

Every refusal a request can earn is decided in `prepare_inputs`, from the headers, before any voxel is read and
before the device lock: channel count, NIfTI magic, decompressed size, voxel count, spacing, matching geometry across
channels, and the voxel count after resampling to the network spacing.
"""
import gzip
import math
import os
import shutil
import tempfile
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from tt_nnunet_resenc.host.sliding_window import NonFiniteOutput, all_finite, plan_tiles, sliding_window_logits  # noqa: F401
from tt_nnunet_resenc.reference.model import Bundle, PatchForward

ImageLike = Union[str, Path, bytes, bytearray]

MAX_NIFTI_MB = 1024                  # decompressed .nii bytes per channel; $NNUNET_RESENC_MAX_NIFTI_MB
MAX_INPUT_VOXELS = 512 * 512 * 2048  # voxels per channel as sent; $NNUNET_RESENC_MAX_INPUT_VOXELS
MAX_VOXELS = 512 * 512 * 512         # voxels after resampling to the network spacing; $NNUNET_RESENC_MAX_VOXELS
SPACING_MM = (0.05, 50.0)
TILE_STEP = 0.5                      # nnU-Net's default tile_step_size


class InputError(ValueError):
    """A request the package refuses (HTTP 400)."""


def limit(name: str, default: float) -> float:
    v = os.environ.get(name, "").strip()
    return float(v) if v else default


@dataclass
class Prepared:
    """Checked channel files in a temporary directory (removed by close())."""
    files: List[str]
    size_xyz: Tuple[int, int, int]
    spacing_xyz: Tuple[float, float, float]
    resampled_voxels: int
    tmp: Optional[str] = None

    def close(self) -> None:
        if self.tmp:
            shutil.rmtree(self.tmp, ignore_errors=True)
            self.tmp = None


def _write_nii(image: ImageLike, dest: Path, cap: int) -> None:
    """One channel as an uncompressed .nii at `dest`, decompressing at most `cap` bytes."""
    if isinstance(image, (str, Path)):
        p = Path(image)
        if not p.is_file():
            raise InputError(f"{p.name}: no such file")
        raw = p.read_bytes()
    elif isinstance(image, (bytes, bytearray)):
        raw = bytes(image)
    else:
        raise InputError(f"unsupported image type {type(image).__name__}; give a NIfTI path or NIfTI bytes")
    if raw[:2] == b"\x1f\x8b":
        d = zlib.decompressobj(16 + zlib.MAX_WBITS)
        with open(dest, "wb") as f:
            n = 0
            try:
                for i in range(0, len(raw), 1 << 20):
                    chunk = d.decompress(raw[i:i + (1 << 20)], cap + 1 - n)
                    n += len(chunk)
                    if n > cap or d.unconsumed_tail:
                        raise InputError(f"the .nii.gz decompresses to more than {cap >> 20} MB "
                                         "(NNUNET_RESENC_MAX_NIFTI_MB)")
                    f.write(chunk)
            except zlib.error as e:
                raise InputError(f"corrupt gzip stream: {e}") from None
            if not d.eof:
                raise InputError("truncated gzip stream")
        head = dest.read_bytes()[:348] if n >= 348 else b""
    else:
        if len(raw) > cap:
            raise InputError(f"the .nii is larger than {cap >> 20} MB (NNUNET_RESENC_MAX_NIFTI_MB)")
        dest.write_bytes(raw)
        head = raw[:348]
    if len(head) < 348 or head[344:348] != b"n+1\x00":
        raise InputError("not a single-file NIfTI-1 image (.nii or .nii.gz)")


def _header(path: str):
    import SimpleITK as sitk
    r = sitk.ImageFileReader()
    r.SetFileName(path)
    try:
        r.ReadImageInformation()
    except RuntimeError as e:
        raise InputError(f"cannot read the NIfTI header: {str(e).strip().splitlines()[-1]}") from None
    return r


def prepare_inputs(images: Sequence[ImageLike], bundle: Bundle, channels: Sequence[str]) -> Prepared:
    if isinstance(images, (str, Path, bytes, bytearray)):
        images = [images]
    if len(images) != len(channels):
        raise InputError(f"expected {len(channels)} channel image(s) in this order: {', '.join(channels)}; "
                         f"got {len(images)}")
    cap = int(limit("NNUNET_RESENC_MAX_NIFTI_MB", MAX_NIFTI_MB) * (1 << 20))
    tmp = tempfile.mkdtemp(prefix="nnunet-resenc-")
    try:
        files, headers = [], []
        for i, img in enumerate(images):
            f = Path(tmp) / f"case_{i:04d}.nii"
            _write_nii(img, f, cap)
            files.append(str(f))
            headers.append(_header(str(f)))
        geo = None
        for ch, r in zip(channels, headers):
            if r.GetDimension() != 3 or r.GetNumberOfComponents() != 1:
                raise InputError(f"{ch}: expected a 3D scalar image, got {r.GetDimension()}D with "
                                 f"{r.GetNumberOfComponents()} component(s)")
            size, spacing = tuple(int(s) for s in r.GetSize()), tuple(float(s) for s in r.GetSpacing())
            lo, hi = SPACING_MM
            if not all(math.isfinite(s) and lo <= s <= hi for s in spacing):
                raise InputError(f"{ch}: voxel spacing {spacing} mm is outside {lo}-{hi} mm")
            n_in = math.prod(size)
            in_cap = int(limit("NNUNET_RESENC_MAX_INPUT_VOXELS", MAX_INPUT_VOXELS))
            if n_in > in_cap:
                raise InputError(f"{ch}: {n_in} voxels; the limit is {in_cap} (NNUNET_RESENC_MAX_INPUT_VOXELS)")
            this = (size, tuple(round(s, 4) for s in spacing),
                    tuple(round(o, 3) for o in r.GetOrigin()), tuple(round(d, 4) for d in r.GetDirection()))
            if geo is not None and this != geo:
                raise InputError(f"channel {ch} has a different geometry (size, spacing, origin or direction) "
                                 f"from channel {channels[0]}")
            geo = this
        size, spacing = geo[0], tuple(float(s) for s in headers[0].GetSpacing())
        # nnU-Net works in z, y, x (SimpleITK array order), transposed by the plans
        zyx_n, zyx_s = size[::-1], spacing[::-1]
        tf = bundle.plans_manager.transpose_forward
        target = bundle.configuration_manager.spacing
        n_out = math.prod(max(1, round(zyx_n[t] * zyx_s[t] / s)) for t, s in zip(tf, target))
        out_cap = int(limit("NNUNET_RESENC_MAX_VOXELS", MAX_VOXELS))
        if n_out > out_cap:
            raise InputError(f"the image would have {n_out} voxels at the network spacing {tuple(target)} mm; "
                             f"the limit is {out_cap} (NNUNET_RESENC_MAX_VOXELS)")
        return Prepared(files, size, spacing, n_out, tmp)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


@dataclass
class Result:
    labels_zyx: np.ndarray            # uint8, SimpleITK array order of the input
    nifti_gz: bytes                   # the label map written by nnU-Net's writer (input geometry), gzip mtime 0
    network_input_shape: List[int]
    n_tiles: int
    timings_s: Dict[str, float] = field(default_factory=dict)


def argmax_classes(logits) -> np.ndarray:
    """Class axis argmax, first maximum on ties (nnU-Net's numpy argmax), on torch threads."""
    return torch.as_tensor(logits).argmax(0).numpy()


@torch.inference_mode()
def segment(prepared: Prepared, bundle: Bundle, forward: PatchForward, step: float = TILE_STEP) -> Result:
    from nnunetv2.inference.export_prediction import convert_predicted_logits_to_segmentation_with_correct_shape
    from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
    pm, cm, ds = bundle.plans_manager, bundle.configuration_manager, bundle.dataset_json
    rw = pm.image_reader_writer_class()
    t = {}
    t0 = time.perf_counter()
    try:
        data, props = rw.read_images(prepared.files)
    except (AssertionError, RuntimeError) as e:
        raise InputError(f"cannot read the images: {e}") from None
    t["read"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    data, _, props = DefaultPreprocessor(verbose=False).run_case_npy(data, None, props, pm, cm, ds)
    x = torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32))
    t["preprocess"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    n_tiles = len(plan_tiles(x.shape[1:], cm.patch_size, step).slicers)
    logits = sliding_window_logits(x, forward, cm.patch_size, bundle.num_classes, step)
    t["network"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    lm = pm.get_label_manager(ds)
    if not lm.has_regions:
        lm.convert_logits_to_segmentation = argmax_classes
    seg = convert_predicted_logits_to_segmentation_with_correct_shape(logits.numpy(), pm, cm, lm, props, False)
    out = Path(prepared.files[0]).with_name("seg.nii.gz")
    rw.write_seg(seg, str(out), props)
    nifti_gz = _normalized_gzip(out.read_bytes())
    t["export"] = time.perf_counter() - t0
    return Result(np.asarray(seg, dtype=np.uint8), nifti_gz, list(x.shape[1:]), n_tiles, t)


def _normalized_gzip(raw: bytes) -> bytes:
    """The writer's .nii.gz recompressed with mtime 0, so equal label maps give equal bytes."""
    return gzip.compress(gzip.decompress(raw), mtime=0)
