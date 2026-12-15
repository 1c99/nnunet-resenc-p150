"""Weights: resolve a variant's nnU-Net model folder and check every file against variants.json before it is read;
read the network weights from nnU-Net's .safetensors checkpoint into the upstream module.

Sources, in order: a local weights root laid out like `huggingface_hub.snapshot_download(local_dir=root/<repo name>)`
(`<root>/<repo name>/<model_dir>/...`), else the variant's Hub repo at its pinned revision through the HF cache.
"""
import hashlib
import threading
from pathlib import Path
from typing import Dict, Optional

import torch

STATE_TENSOR = "__nnunet_checkpoint_state__"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


class WeightStore:
    def __init__(self, weights_dir: Optional[Path] = None):
        self.root = Path(weights_dir) if weights_dir is not None else None
        self._checked: Dict[str, Path] = {}
        self._lock = threading.Lock()

    @property
    def source(self) -> str:
        return "local directory" if self.root is not None else "Hugging Face Hub"

    def model_dir(self, variant, repo: Optional[str] = None, revision: Optional[str] = None) -> Path:
        """The checked model folder of `variant` (repo/revision override the registry's, for the default variant)."""
        repo, revision = repo or variant.repo, revision or variant.revision
        key = f"{repo}@{revision}/{variant.model_dir}"
        with self._lock:
            if key in self._checked:
                return self._checked[key]
            paths = {rel: self._fetch(repo, revision, f"{variant.model_dir}/{rel}") for rel in variant.files}
            for rel, path in paths.items():
                got = sha256_file(path)
                if got != variant.files[rel]:
                    raise RuntimeError(f"{variant.name}: {rel} sha256 {got} != variants.json {variant.files[rel]}")
            folder = paths["plans.json"].parent
            self._checked[key] = folder
            return folder

    def _fetch(self, repo: str, revision: str, rel: str) -> Path:
        if self.root is not None:
            p = self.root / repo.split("/")[-1] / rel
            if not p.is_file():
                raise FileNotFoundError(f"{p} not found under the local weights directory")
            return p
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(repo, rel, revision=revision))


def load_safetensors_into(net: torch.nn.Module, path: Path) -> torch.nn.Module:
    """Load nnU-Net's checkpoint_final.safetensors into `net`, strictly.

    nnU-Net stores a tensor that the state dict lists under several names (dynamic_network_architectures aliases,
    e.g. `...conv.weight` and `...all_modules.0.weight`) once, under one of them. So every group of state dict names
    that share storage must have exactly one stored tensor, and every stored network tensor must be used."""
    from safetensors import safe_open
    sd = net.state_dict(keep_vars=True)
    groups: Dict[int, list] = {}
    for name, t in sd.items():
        groups.setdefault(t.data_ptr(), []).append(name)
    with safe_open(str(path), framework="pt") as f:
        stored = {k for k in f.keys() if k != STATE_TENSOR}
        used, loaded = set(), {}
        for names in groups.values():
            hits = [n for n in names if n in stored]
            if len(hits) != 1:
                raise KeyError(f"{path.name}: {len(hits)} stored tensors for {names}")
            t = f.get_tensor(hits[0])
            for n in names:
                loaded[n] = t
            used.add(hits[0])
    if stored - used:
        raise KeyError(f"{path.name}: stored tensors not in the network: {sorted(stored - used)[:5]}")
    net.load_state_dict(loaded, strict=True)
    return net

