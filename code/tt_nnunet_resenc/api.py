"""Python API: public nnU-Net v2 ResEnc checkpoints on one Tenstorrent Blackhole p150.

    from tt_nnunet_resenc import NnUNetResEnc

    with NnUNetResEnc.from_pretrained(device_id=0) as model:          # weights -> device -> warm-up
        out = model("ct.nii.gz")                                       # default variant: msd-spleen
        out = model(["adc.nii.gz", "dwi.nii.gz"], variant="isles2022")  # one file per channel, in channel order
    print(out.to_dict())                                                # the JSON body of POST /predict

Both backends share host/pipeline.py (nnU-Net v2's own reader, preprocessing, sliding window and export); only the
tile forward differs (backends.py). variants.json is the only place a variant is described.
"""
import base64
import hashlib
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from tt_nnunet_resenc import PACKAGE_REPO, __version__
from tt_nnunet_resenc.backends import BACKENDS
from tt_nnunet_resenc.host.pipeline import ImageLike, InputError, Prepared  # noqa: F401  (InputError is public)

MODEL_NAME = "nnunet-resenc-p150"
Images = Union[ImageLike, Sequence[ImageLike]]


def _env(name: str) -> Optional[str]:
    v = os.environ.get(name)
    return v.strip() if v and v.strip() else None


@dataclass
class SegmentationOutput:
    """One label map in the geometry of the first input channel (uint8, SimpleITK z, y, x array order)."""

    variant: str
    labels_zyx: np.ndarray
    nifti_gz: bytes
    class_names: Dict[int, str]
    network_input_shape: List[int]
    n_tiles: int
    backend: str
    profile: Optional[str]
    timing_ms: Dict[str, float] = field(default_factory=dict)

    def voxel_counts(self) -> Dict[str, int]:
        idx, n = np.unique(self.labels_zyx, return_counts=True)
        return {self.class_names.get(int(i), str(int(i))): int(c) for i, c in zip(idx, n) if i != 0}

    def save(self, path: Union[str, Path]) -> Path:
        path = Path(path)
        path.write_bytes(self.nifti_gz)
        return path

    def to_dict(self, include_segmentation: bool = True) -> dict:
        out = {"model": MODEL_NAME, "variant": self.variant, "backend": self.backend, "profile": self.profile,
               "shape_zyx": list(self.labels_zyx.shape),
               "label_image_sha256": hashlib.sha256(np.ascontiguousarray(self.labels_zyx).tobytes()).hexdigest(),
               "voxel_counts": self.voxel_counts(), "network_input_shape": self.network_input_shape,
               "n_tiles": self.n_tiles}
        if include_segmentation:
            out["segmentation"] = {"format": "nifti", "encoding": "gzip+base64",
                                   "data": base64.b64encode(self.nifti_gz).decode("ascii")}
        out["timing_ms"] = dict(self.timing_ms)
        return out


class NnUNetResEnc:
    # The manifest's weights pointer: the repo and revision of variants.json's default variant. Every variant has its
    # own pinned repo and revision in variants.json; model_id / revision override this one only.
    DEFAULT_REPO = "MIC-DKFZ/nnUNet_msd-spleen"
    DEFAULT_REVISION = "56074c79848f6ae4b3b4fbacea7acb2f7bf5b23e"
    MODEL_NAME = MODEL_NAME
    ENV_PREFIX = "NNUNET_RESENC"
    PACKAGE_REPO = PACKAGE_REPO

    def __init__(self, registry, store, backend: str, profile: Optional[str], device_id: int, variant: str):
        self.registry, self.store, self.backend, self.profile = registry, store, backend, profile
        self.device_id, self.default_variant = device_id, variant
        self._bundles: Dict[str, object] = {}       # host only: plans, dataset.json, torch module
        self._runtimes: Dict[str, tuple] = {}       # (bundle, forward); a tt forward holds a network on the device
        self._overrides: Dict[str, tuple] = {}      # variant -> (repo, revision) given to from_pretrained
        self._device = None
        self.warmup_ms: Optional[float] = None

    @classmethod
    def from_pretrained(cls, model_id: Optional[str] = None, *, revision: Optional[str] = None,
                        profile: Optional[str] = None, backend: Optional[str] = None, device_id: Optional[int] = None,
                        weights_dir: Optional[Union[str, Path]] = None, variant: Optional[str] = None,
                        preload: Optional[Sequence[str]] = None, warmup: Optional[bool] = None) -> "NnUNetResEnc":
        """Resolve and sha-check weights, open the device (tt), build every preloaded variant and warm it up.

        Defaults: backend $NNUNET_RESENC_BACKEND then `tt`; profile $NNUNET_RESENC_PROFILE then the package default;
        device $TT_DEVICE_ID then 0; weights `weights_dir`, then $NNUNET_RESENC_WEIGHTS_DIR, then each variant's Hub
        repo at its pinned revision (`model_id`/`revision` override the manifest's pointer, variants.json's default
        variant, whose files must still match their sha256); variant
        $NNUNET_RESENC_VARIANT then variants.json's default; preload $NNUNET_RESENC_PRELOAD (comma list) then the
        variant; warm-up $NNUNET_RESENC_WARMUP (1/0) then on."""
        from tt_nnunet_resenc.tt.profiles import DEFAULT_PROFILE, PROFILES
        from tt_nnunet_resenc.variants import load_registry
        from tt_nnunet_resenc.weights import WeightStore

        backend = backend or _env("NNUNET_RESENC_BACKEND") or "tt"
        if backend not in BACKENDS:
            raise ValueError(f"backend {backend!r} is not one of {BACKENDS}")
        profile = profile or _env("NNUNET_RESENC_PROFILE") or DEFAULT_PROFILE
        if profile not in PROFILES:
            raise ValueError(f"profile {profile!r} is not one of {sorted(PROFILES)}")
        device_id = int(device_id if device_id is not None else (_env("TT_DEVICE_ID") or 0))
        weights_dir = weights_dir or _env("NNUNET_RESENC_WEIGHTS_DIR")
        registry = load_registry()
        variant = variant or _env("NNUNET_RESENC_VARIANT") or registry.default
        if preload is None:
            env_pre = _env("NNUNET_RESENC_PRELOAD")
            preload = [p.strip() for p in env_pre.split(",") if p.strip()] if env_pre else [variant]
        names = list(dict.fromkeys([variant, *preload]))
        for name in names:
            if name not in registry.variants:
                raise ValueError(f"unknown variant {name!r}; one of {sorted(registry.variants)}")
        if warmup is None:
            warmup = (_env("NNUNET_RESENC_WARMUP") or "1") not in ("0", "false", "no")
        store = WeightStore(Path(weights_dir) if weights_dir else None)
        model = cls(registry, store, backend, profile, device_id, variant)
        model._overrides[registry.default] = (model_id, revision)
        print(f"Loading weights: {', '.join(names)} ({store.source})", flush=True)
        for name in names:
            model._model_dir(name)
        if backend == "tt":
            from tt_nnunet_resenc.tt import device_info, open_device, resolve_dispatch
            print(f"Opening device {device_id} ({resolve_dispatch()} dispatch)", flush=True)
            model._device = open_device(device_id)
        try:
            if model._device is not None:
                print(f"Device open: {device_info()}", flush=True)
            for name in names:
                model._runtime(name)
            if warmup:
                model._warm_up(names)
        except BaseException:   # KeyboardInterrupt and SystemExit too: never leave the chip held
            model.close()
            raise
        print("Warmup complete", flush=True)
        return model

    def _model_dir(self, name: str) -> Path:
        repo, revision = self._overrides.get(name, (None, None))
        return self.store.model_dir(self.registry.variant(name), repo, revision)

    def _bundle(self, name: str):
        if name not in self._bundles:
            from tt_nnunet_resenc.reference.model import load_bundle
            v = self.registry.variant(name)
            self._bundles[name] = load_bundle(self._model_dir(name), v.checkpoint, v.configuration)
        return self._bundles[name]

    def _runtime(self, name: str) -> tuple:
        """Builds the variant's network on the device the first time: call it only where the device may be used."""
        if name not in self._runtimes:
            from tt_nnunet_resenc.backends import make_forward
            bundle = self._bundle(name)
            self._runtimes[name] = (bundle, make_forward(bundle, self.backend, self.profile, self._device))
        return self._runtimes[name]

    def _warm_up(self, names: Sequence[str]) -> None:
        """Two zero tiles through every preloaded network: compiles the device programs and uploads the weights before
        the first request (the second call is the one a traced network captures on)."""
        import torch
        t0 = time.perf_counter()
        for name in dict.fromkeys(names):
            bundle, forward = self._runtime(name)
            print(f"Warming up: {name}", flush=True)
            x = torch.zeros(1, bundle.num_input_channels, *bundle.patch_size)
            for _ in range(2 if self.backend == "tt" else 1):
                forward(x)
        self.warmup_ms = (time.perf_counter() - t0) * 1e3

    def _variant(self, variant: Optional[str]):
        name = variant or self.default_variant
        if name not in self.registry.variants:
            raise InputError(f"unknown variant {name!r}; one of {sorted(self.registry.variants)}")
        return name, self.registry.variant(name)

    def prepare(self, images: Images, variant: Optional[str] = None) -> Prepared:
        """Every input check of __call__ (headers only, no voxels resampled), without the device: the server runs it
        before it takes the device lock."""
        from tt_nnunet_resenc.host.pipeline import prepare_inputs
        name, v = self._variant(variant)
        return prepare_inputs(images, self._bundle(name), v.channels)

    def __call__(self, images: Union[Images, Prepared], variant: Optional[str] = None) -> SegmentationOutput:
        from tt_nnunet_resenc.host.pipeline import segment
        name, v = self._variant(variant)
        t0 = time.perf_counter()
        prepared = images if isinstance(images, Prepared) else self.prepare(images, name)
        try:
            bundle, forward = self._runtime(name)
            t1 = time.perf_counter()
            res = segment(prepared, bundle, forward)
        finally:
            prepared.close()
        labels = {int(i): k for k, i in bundle.dataset_json["labels"].items()}
        timing = {"prepare": (t1 - t0) * 1e3, **{k: s * 1e3 for k, s in res.timings_s.items()},
                  "call": (time.perf_counter() - t0) * 1e3}
        return SegmentationOutput(name, res.labels_zyx, res.nifti_gz, labels, res.network_input_shape, res.n_tiles,
                                  self.backend, self.profile if self.backend == "tt" else None,
                                  {k: round(t, 3) for k, t in timing.items()})

    def close(self) -> None:
        self._runtimes.clear()
        self._bundles.clear()
        if self._device is not None:
            from tt_nnunet_resenc.tt import close_device
            self._device = None
            close_device()

    def __enter__(self) -> "NnUNetResEnc":
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False

    @property
    def variants(self) -> List[str]:
        return sorted(self.registry.variants)

    @property
    def info(self) -> dict:
        from tt_nnunet_resenc.tt.profiles import get_profile
        v = self.registry.variant(self.default_variant)
        return {"weights": {"repo": v.repo, "revision": v.revision, "source": self.store.source},
                "variant": self.default_variant, "variants": self.variants, "warm_variants": list(self._runtimes),
                "precision": asdict(get_profile(self.profile)) if self.backend == "tt" else "fp32 (CPU reference)",
                "input": {"kind": "3D NIfTI, one file per channel", "batch_size": 1,
                          "channels": {n: list(self.registry.variant(n).channels) for n in self.variants}},
                "output": {"kind": "uint8 label map in the geometry of the first channel",
                           "tasks": {n: self.registry.variant(n).task for n in self.variants}},
                "warmup_ms": self.warmup_ms, "version": __version__}

    @property
    def device_info(self) -> Optional[dict]:
        if self.backend != "tt":
            return {"backend": "cpu_fp32", "device": "cpu"}
        from tt_nnunet_resenc.tt import DEVICE_PARAMS, device_info
        opened = device_info() if self._device is not None else {}
        return {"backend": "tt", "device_id": self.device_id, "dispatch": opened.get("dispatch"),
                "grid": opened.get("grid"), "l1_small_size": DEVICE_PARAMS["l1_small_size"],
                "open": self._device is not None}
