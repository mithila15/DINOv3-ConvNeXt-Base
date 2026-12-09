"""Paired mask-side pseudo-scale transfer to the released ESCNet segmentation model."""
from copy import deepcopy
from functools import lru_cache
import importlib
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import NamedTuple

import torch
from torch import nn

from fsa_study.generators import NativeConvGenerator, ProjectionGenerator
from fsa_study.utilizers import SKUtilizer

if __package__:
    from .prepare_escnet_assets import verify_checkpoint, verify_source
else:
    from prepare_escnet_assets import verify_checkpoint, verify_source


ARM_NAMES = ("native", "same_grid", "pseudo_scale")


@lru_cache(maxsize=1)
def _official_model_class(source):
    # Upstream uses absolute imports under a namespace package named "models".
    # Isolate that namespace so another project's "models" cannot be used here.
    root = ModuleType("models")
    root.__path__ = [str(source / "models")]
    root.__package__ = "models"

    def upstream_module(name):
        return name == "models" or name.startswith("models.")

    previous = {k: v for k, v in sys.modules.items() if upstream_module(k)}
    for name in previous:
        del sys.modules[name]
    sys.modules["models"] = root
    try:
        return importlib.import_module("models.ESCNet").ESCNet
    finally:
        for name in list(sys.modules):
            if upstream_module(name):
                del sys.modules[name]
        sys.modules.update(previous)


def build_official(source_dir, checkpoint):
    """Return the frozen upstream ESCNet in eval mode on CPU with verified COD weights."""
    source_dir = Path(source_dir).resolve(strict=True)
    verify_source(source_dir)
    verify_checkpoint(checkpoint)
    config = SimpleNamespace(backbone="pvt_v2_b4", lateral_channels=[512, 320, 128, 64])
    model = _official_model_class(source_dir)(config, pretrained=False)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True)
    return model.requires_grad_(False).eval()


class EscnetFeatures(NamedTuple):
    image: torch.Tensor
    x1: torch.Tensor
    x2: torch.Tensor
    x3: torch.Tensor
    x4: torch.Tensor
    edge: torch.Tensor


@torch.no_grad()
def shared_features(official, normalized_input):
    """Encode ImageNet-normalized RGB and compute original edge guidance once per batch."""
    if official.training:
        raise ValueError("Frozen ESCNet encoder and edge branch must stay in evaluation mode")
    features = official.encoder(normalized_input)
    x1, x2, x3, x4 = [align(x) for align, x in zip(reversed(official.channel_align), features)]
    native = [normalized_input, x1, x2, x3, x4]
    edge = official.edge_branch(native).sigmoid()
    return EscnetFeatures(*native, edge)


class EscnetScaleAdapter(nn.Module):
    """Learn a mask-side displacement from the pretrained native x4."""
    def __init__(self, variant):
        super().__init__()
        channels = 128  # The official ESCNet's INTER_CHANNELS.
        self.generator = (ProjectionGenerator(channels) if variant == "same_grid"
                          else NativeConvGenerator(channels, scale_factors=(1.5, 0.5)))
        self.fusion = SKUtilizer(channels)
        self.gain = nn.Parameter(torch.zeros(()))

    def forward(self, x4):
        fused = self.fusion(self.generator(x4))
        return x4 + self.gain * (fused - x4)


class EscnetMaskArm(nn.Module):
    def __init__(self, official, variant):
        super().__init__()
        self.decoder = deepcopy(official.mask_decoder).requires_grad_(True)
        self.adapter = None if variant == "native" else EscnetScaleAdapter(variant)

    def forward(self, cached):
        # Edge/texture and high-resolution skip paths see the original evidence.
        x4 = cached.x4 if self.adapter is None else self.adapter(cached.x4)
        native = [cached.image, cached.x1, cached.x2, cached.x3, x4]
        return self.decoder(native, cached.edge)


def build_arm(official, arm_name, seed=3407):
    """Clone the same trainable decoder and initialize matched SK arms from the same CPU RNG."""
    if arm_name not in ARM_NAMES:
        raise ValueError(f"Unknown ESCNet arm {arm_name!r}; expected one of {ARM_NAMES}")
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        arm = EscnetMaskArm(official, arm_name)
    return arm.eval()
