"""Single-pass CNN feature adapters and strict, local-only checkpoint loading.

CNN implementations are torchvision's ConvNeXt-Tiny and ResNet-50 (V1.5).
Classification pooling/heads are not part of these segmentation encoders.
No constructor requests pretrained weights or accesses the network.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .conditions import validate_scale_options


BACKBONE_NAMES = ("pvt_v2_b2", "convnext_tiny", "resnet50", "dinov3_convnext_base")
FEATURE_MODES = ("multistage", "last")
BACKBONE_CHANNELS = {
    "pvt_v2_b2": (64, 128, 320, 512),
    "convnext_tiny": (96, 192, 384, 768),
    "resnet50": (256, 512, 1024, 2048),
    "dinov3_convnext_base": (128, 256, 512, 1024),
}
BACKBONE_STAGES = {
    "pvt_v2_b2": ("reduction_2", "reduction_3", "reduction_4", "reduction_5"),
    "convnext_tiny": ("features.1", "features.3", "features.5", "features.7"),
    "resnet50": ("layer1", "layer2", "layer3", "layer4"),
    "dinov3_convnext_base": ("stages.0", "stages.1", "stages.2", "stages.3"),
}
CLASSIFIER_KEYS = {
    "pvt_v2_b2": ("head.weight", "head.bias"),
    "convnext_tiny": ("classifier.0.weight", "classifier.0.bias",
                      "classifier.2.weight", "classifier.2.bias"),
    "resnet50": ("fc.weight", "fc.bias"),
    "dinov3_convnext_base": ("head.fc.weight", "head.fc.bias", "head.weight", "head.bias"),
}


def validate_backbone_options(backbone, feature_mode):
    if backbone not in BACKBONE_NAMES:
        raise ValueError(f"Unknown backbone {backbone!r}; choose {BACKBONE_NAMES}")
    if feature_mode not in FEATURE_MODES:
        raise ValueError(f"Unknown feature_mode {feature_mode!r}; choose {FEATURE_MODES}")


class ConvNeXtFeatures(nn.Module):
    """Expose stage endpoints while executing the CNN exactly once per image."""
    backbone_name = "convnext_tiny"

    def __init__(self, feature_mode="multistage", output_stride=32):
        super().__init__()
        validate_backbone_options(self.backbone_name, feature_mode)
        from torchvision.models import convnext_tiny
        self.features = convnext_tiny(weights=None).features
        self.feature_mode = feature_mode
        validate_scale_options(self.backbone_name, feature_mode, output_stride)
        self.output_stride = output_stride
        if output_stride == 16:
            # Retain all pretrained tensors and the final stage. The last 2x2
            # downsampler becomes stride1; explicit bottom/right padding below
            # keeps the stride16 spatial grid instead of shrinking it by one.
            self.features[6][1].stride = (1, 1)

    def forward(self, x):
        endpoints = {}
        for index, block in enumerate(self.features):
            if index == 6 and self.output_stride == 16:
                x = F.pad(x, (0, 1, 0, 1), mode="replicate")
            x = block(x)
            if index in (1, 3, 5, 7) and (self.feature_mode == "multistage" or index == 7):
                endpoints[f"reduction_{(index + 3) // 2}"] = x
        return endpoints


class ResNetFeatures(nn.Module):
    """Use torchvision's ResNet-50 V1.5; last mode exports only Layer4."""
    backbone_name = "resnet50"

    def __init__(self, feature_mode="multistage"):
        super().__init__()
        validate_backbone_options(self.backbone_name, feature_mode)
        from torchvision.models import resnet50
        model = resnet50(weights=None)
        for name in ("conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4"):
            self.add_module(name, getattr(model, name))
        self.feature_mode = feature_mode

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        endpoints = {}
        for index in range(1, 5):
            x = getattr(self, f"layer{index}")(x)
            if self.feature_mode == "multistage" or index == 4:
                endpoints[f"reduction_{index + 1}"] = x
        return endpoints


class DINOv3ConvNeXtBaseFeatures(nn.Module):
    """DINOv3 ConvNeXt-Base feature adapter using timm's feature interface.

    The encoder is invoked once. ``last`` exports only stride-32 reduction_5;
    ``multistage`` exports all four hierarchical stages. No classifier is used.
    Model construction is local/offline: pretrained weights are loaded separately.
    """
    backbone_name = "dinov3_convnext_base"
    model_id = "convnext_base.dinov3_lvd1689m"

    def __init__(self, feature_mode="last"):
        super().__init__()
        validate_backbone_options(self.backbone_name, feature_mode)
        import timm
        out_indices = (3,) if feature_mode == "last" else (0, 1, 2, 3)
        self.features = timm.create_model(
            self.model_id, pretrained=False, features_only=True, out_indices=out_indices
        )
        self.feature_mode = feature_mode
        channels = tuple(self.features.feature_info.channels())
        expected = (1024,) if feature_mode == "last" else (128, 256, 512, 1024)
        if channels != expected:
            raise RuntimeError(f"Unexpected DINOv3 ConvNeXt-Base feature channels {channels}; expected {expected}")

    def forward(self, x):
        values = self.features(x)
        levels = (5,) if self.feature_mode == "last" else (2, 3, 4, 5)
        return {f"reduction_{level}": value for level, value in zip(levels, values)}


def build_cnn_backbone(backbone, feature_mode, output_stride=32):
    validate_backbone_options(backbone, feature_mode)
    validate_scale_options(backbone, feature_mode, output_stride)
    if backbone == "convnext_tiny":
        return ConvNeXtFeatures(feature_mode, output_stride)
    if backbone == "resnet50":
        return ResNetFeatures(feature_mode)
    if backbone == "dinov3_convnext_base":
        if output_stride != 32:
            raise ValueError("DINOv3 ConvNeXt-Base currently supports output_stride=32 only")
        return DINOv3ConvNeXtBaseFeatures(feature_mode)
    raise ValueError("The archived PVT encoder must be constructed by StudyModel")


def load_backbone(encoder, path, backbone=None):
    """Import only a matching local encoder, never silently filter feature keys.

    Accept official torchvision CNN or archived PVT flat state dictionaries,
    optionally wrapped in ``state_dict``. Only explicitly named classification
    head tensors are discarded. Other keys and tensor shapes must match exactly.
    """
    backbone = backbone or getattr(encoder, "backbone_name", "pvt_v2_b2")
    if backbone not in BACKBONE_NAMES:
        raise ValueError(f"Unknown backbone: {backbone}")
    checkpoint_path = Path(path).expanduser().resolve(strict=True)
    if checkpoint_path.suffix == ".safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError as error:
            raise RuntimeError("Install safetensors to load this checkpoint: pip install safetensors") from error
        state = load_file(str(checkpoint_path), device="cpu")
    else:
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if isinstance(state, Mapping) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, Mapping) or not all(isinstance(k, str) and isinstance(v, torch.Tensor)
                                               for k, v in state.items()):
        raise ValueError("Backbone checkpoint must be a flat tensor state dict or {'state_dict': ...}")
    state = dict(state)
    for name in CLASSIFIER_KEYS[backbone]:
        state.pop(name, None)
    if backbone == "dinov3_convnext_base":
        # timm FeatureListNet wraps the underlying ConvNeXt under `model.`.
        # Accept either its wrapped state dict or the plain timm ConvNeXt state dict.
        expected_keys = set(encoder.state_dict())
        # Classification head may appear with or without the FeatureListNet prefix.
        state = {key: value for key, value in state.items()
                 if not key.startswith("head.") and not key.startswith("model.head.")}
        if not set(state).issubset(expected_keys):
            wrapped = {key if key.startswith("model.") else f"model.{key}": value
                       for key, value in state.items()}
            if set(wrapped).issubset(expected_keys):
                state = wrapped
    encoder.load_state_dict(state, strict=True)
