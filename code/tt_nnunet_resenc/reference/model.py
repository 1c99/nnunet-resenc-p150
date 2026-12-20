"""fp32 CPU reference: the upstream ResidualEncoderUNet built from the checkpoint's plans.json exactly as nnU-Net builds
it at inference (nnunetv2.utilities.get_network_from_plans, deep supervision off), with the checkpoint's weights.
Nothing here reimplements the network."""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, List

import torch

from tt_nnunet_resenc.weights import load_safetensors_into

if TYPE_CHECKING:
    from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager, PlansManager

PatchForward = Callable[[torch.Tensor], torch.Tensor]
"""[1, C, *patch] float32 preprocessed tile -> [1, num_classes, *patch] float32 logits."""


@dataclass
class Bundle:
    network: torch.nn.Module
    plans_manager: "PlansManager"
    configuration_manager: "ConfigurationManager"
    dataset_json: dict

    @property
    def patch_size(self) -> List[int]:
        return list(self.configuration_manager.patch_size)

    @property
    def num_classes(self) -> int:
        return self.plans_manager.get_label_manager(self.dataset_json).num_segmentation_heads

    @property
    def num_input_channels(self) -> int:
        return len(self.dataset_json["channel_names"])

    @property
    def block(self) -> dict:
        """The engine's architecture block (tt_med_common.unet.arch)."""
        cm = self.configuration_manager
        return {"network_class_name": cm.network_arch_class_name, "arch_kwargs": cm.network_arch_init_kwargs,
                "_kw_requires_import": list(cm.network_arch_init_kwargs_req_import)}


def load_bundle(model_dir: Path, checkpoint: str, configuration: str = "3d_fullres") -> Bundle:
    from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
    from nnunetv2.utilities.label_handling.label_handling import determine_num_input_channels
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    model_dir = Path(model_dir)
    pm = PlansManager(json.loads((model_dir / "plans.json").read_text()))
    ds = json.loads((model_dir / "dataset.json").read_text())
    cm = pm.get_configuration(configuration)
    net = get_network_from_plans(cm.network_arch_class_name, cm.network_arch_init_kwargs,
                                 cm.network_arch_init_kwargs_req_import, determine_num_input_channels(pm, cm, ds),
                                 pm.get_label_manager(ds).num_segmentation_heads, allow_init=False,
                                 deep_supervision=False)
    load_safetensors_into(net, model_dir / checkpoint)
    return Bundle(net.to(dtype=torch.float32, device="cpu").eval(), pm, cm, ds)


def make_patch_forward(network: torch.nn.Module) -> PatchForward:
    @torch.inference_mode()
    def forward(x: torch.Tensor) -> torch.Tensor:
        return network(x.float())
    return forward


def stage_names(network: torch.nn.Module) -> Dict[str, torch.nn.Module]:
    """Named major blocks in execution order, the per-stage PCC checkpoints; the same names as tt/network.py."""
    named = {}
    if getattr(network.encoder, "stem", None) is not None:
        named["stem"] = network.encoder.stem
    for i, st in enumerate(network.encoder.stages):
        named[f"enc{i}"] = st
    dec = network.decoder
    for i in range(len(dec.stages)):
        named[f"dec{i}.up"] = dec.transpconvs[i]
        named[f"dec{i}"] = dec.stages[i]
    named["logits"] = dec.seg_layers[-1]
    return named


@torch.inference_mode()
def forward_with_stages(network: torch.nn.Module, x: torch.Tensor) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    handles = [mod.register_forward_hook(lambda m, i, o, name=name: out.__setitem__(name, o.detach().clone()))
               for name, mod in stage_names(network).items()]
    try:
        final = network(x)
    finally:
        for h in handles:
            h.remove()
    assert torch.equal(final, out["logits"]), "logits hook must equal network output"
    return out
