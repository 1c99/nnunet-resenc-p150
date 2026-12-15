"""The served checkpoints. variants.json is the only place a variant is described: Hub repo and revision, the
nnU-Net model folder inside it, the fold, the channels in input order, the licence, and the sha256 of every file
the package reads."""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

VARIANTS_JSON = Path(__file__).resolve().parent / "variants.json"
PLANS_DIR = Path(__file__).resolve().parent / "plans"


@dataclass(frozen=True)
class Variant:
    name: str
    repo: str
    revision: str
    model_dir: str
    fold: str
    configuration: str
    preset: str
    license: str
    modality: str
    task: str
    channels: Tuple[str, ...]
    files: Dict[str, str]

    @property
    def checkpoint(self) -> str:
        return f"fold_{self.fold}/checkpoint_final.safetensors"


@dataclass(frozen=True)
class Registry:
    default: str
    variants: Dict[str, Variant]

    def variant(self, name: str) -> Variant:
        return self.variants[name]


def load_registry(path: Path = VARIANTS_JSON) -> Registry:
    data = json.loads(Path(path).read_text())
    variants = {}
    for name, v in data["variants"].items():
        v = dict(v, channels=tuple(v["channels"]))
        variants[name] = Variant(name=name, **v)
        if variants[name].checkpoint not in v["files"]:
            raise ValueError(f"{name}: files has no {variants[name].checkpoint}")
    if data["default"] not in variants:
        raise ValueError(f"default {data['default']!r} is not a variant")
    return Registry(data["default"], variants)


def plans_files(name: str) -> Dict[str, Path]:
    """The committed copies of a variant's plans.json and dataset.json (sha256 in variants.json)."""
    return {rel: PLANS_DIR / f"{name}.{rel}" for rel in ("plans.json", "dataset.json")}
