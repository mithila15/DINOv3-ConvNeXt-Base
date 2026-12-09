import pytest
import torch

timm = pytest.importorskip("timm")
from fsa_study.backbones import DINOv3ConvNeXtBaseFeatures

@pytest.mark.parametrize("feature_mode,expected", [
    ("last", {"reduction_5": (1, 1024, 2, 2)}),
    ("multistage", {
        "reduction_2": (1, 128, 16, 16),
        "reduction_3": (1, 256, 8, 8),
        "reduction_4": (1, 512, 4, 4),
        "reduction_5": (1, 1024, 2, 2),
    }),
])
def test_dinov3_convnext_base_feature_shapes(feature_mode, expected):
    encoder = DINOv3ConvNeXtBaseFeatures(feature_mode).eval()
    with torch.inference_mode():
        outputs = encoder(torch.zeros(1, 3, 64, 64))
    assert {key: tuple(value.shape) for key, value in outputs.items()} == expected


def test_dinov3_convnext_base_has_one_encoder_invocation():
    encoder = DINOv3ConvNeXtBaseFeatures("last").eval()
    calls = {"count": 0}
    handle = encoder.register_forward_hook(lambda *args: calls.__setitem__("count", calls["count"] + 1))
    with torch.inference_mode():
        encoder(torch.zeros(1, 3, 64, 64))
    handle.remove()
    assert calls["count"] == 1
