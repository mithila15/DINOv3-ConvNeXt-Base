"""Pseudo-scale feature and cell-centered RGB adapters for the CVPR 2026 DepthSAM."""
import hashlib
import importlib
import json
import sys
from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from deploy.zoom_compensation import constrain_correction


ASSETS = Path(__file__).with_name("depthsam_assets.json")
# Hash sorted relative Python filenames plus the digest of each file in the two upstream packages.
SOURCE_SHA256 = "7e6af2e42d6a60bcd5ba01047469934c6085111bae208504f3804ef5ca92914b"
MODES = ("same_grid", "pseudo_scale")


class DepthSAMEvidence(NamedTuple):
    image: torch.Tensor
    features: tuple
    base_logits: torch.Tensor | None


def _official_builder(source):
    source = Path(source).resolve(strict=True)
    packages = ("depth_anything_v2", "segment_anything_training")
    digest = hashlib.sha256()
    files = sorted(p for package in packages for p in (source / package).rglob("*.py"))
    for path in files:
        digest.update(path.relative_to(source).as_posix().encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    if digest.hexdigest() != SOURCE_SHA256:
        revision = json.loads(ASSETS.read_text())["source_revision"]
        raise ValueError(f"Expected the DepthSAM Python sources at commit {revision}: {source}")
    for name, module in sys.modules.copy().items():
        if name.split(".")[0] in packages:
            locations = [module.__file__] if getattr(module, "__file__", None) else getattr(module, "__path__", [])
            if not locations or any(not Path(item).resolve().is_relative_to(source) for item in locations):
                raise RuntimeError(f"{name} is already loaded from a different checkout. Start a fresh process.")
    sys.path.insert(0, str(source))
    try:
        factory = importlib.import_module("segment_anything_training.build_DepthSAM")
        edge = importlib.import_module("segment_anything_training.modeling.DepthSAM_edge")
    finally:
        sys.path.pop(0)

    # The released initializer loads an intermediate DAv2 checkpoint from its
    # author's cwd. Rebuild the identical registered modules from upstream
    # classes, then load the full COD state strictly. Keep the original forward.
    class FinalDepthSAM(factory.EdgeDepthSAM):
        def __init__(self):
            nn.Module.__init__(self)
            self.image_encoder = factory.DepthAnythingV2(**factory.model_configs["vitl"])
            transformer = self.image_encoder.pretrained
            transformer.blocks = nn.Sequential(*(edge.MOEAdapter(block) for block in transformer.blocks))
            self.prompt_encoder = factory.PromptEncoder(
                embed_dim=256, image_embedding_size=(256, 256), input_image_size=(512, 512), mask_in_chans=16)
            self.mask_decoder = factory.EdgeDecoder(
                transformer=factory.TwoWayTransformer(depth=2, embedding_dim=256, mlp_dim=2048, num_heads=8),
                transformer_dim=256)
            self.decoder = edge.Decode(256, 256, 256, 256)
            self.register_buffer("pixel_mean", torch.tensor([123.675, 116.28, 103.53]).view(3, 1, 1), persistent=False)
            self.register_buffer("pixel_std", torch.tensor([58.395, 57.12, 57.375]).view(3, 1, 1), persistent=False)

    return FinalDepthSAM


def load_depthsam(source, checkpoint, device="cpu"):
    """Load the released full ViT-L COD checkpoint, with or without a DDP prefix."""
    checkpoint = Path(checkpoint).resolve(strict=True)
    assets = json.loads(ASSETS.read_text())
    if checkpoint.stat().st_size != assets["checkpoint_bytes"]:
        raise ValueError("Unexpected size for the official DepthSAM COD checkpoint")
    with checkpoint.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != assets["checkpoint_sha256"]:
            raise ValueError("Unexpected SHA-256 for the official DepthSAM COD checkpoint")
    factory = _official_builder(source)
    model = factory()
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    if all(key.startswith("module.") for key in state):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True, assign=True)
    return DepthSAMHost(model).to(device)


class DepthSAMHost(nn.Module):
    """One frozen official RGB encoder with reusable multilevel decoder features."""
    def __init__(self, model):
        super().__init__()
        self.model = model.requires_grad_(False)
        self.register_buffer("rgb_mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("rgb_std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1), persistent=False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    def _normalize(self, rgb):
        if rgb.ndim != 4 or tuple(rgb.shape[1:]) != (3, 512, 512) or not rgb.is_floating_point():
            raise ValueError("DepthSAM requires float RGB [0,1] resized to (B,3,512,512)")
        return (rgb - self.rgb_mean) / self.rgb_std

    @torch.no_grad()
    def official(self, rgb):
        normalized = self._normalize(rgb)
        # The official forward only reads optional boxes from these dictionaries.
        return self.model([{} for _ in range(len(rgb))], normalized)

    def decode(self, features, coarse):
        # Match the official per-image prompt/mask decoder ordering exactly.
        proposal, embedding = self.model.decoder(features[3], features[2], features[1], coarse)
        pe = self.model.prompt_encoder.get_dense_pe()
        masks = []
        for prompt, grid in zip(proposal, embedding):
            sparse, dense = self.model.prompt_encoder(points=None, boxes=None, masks=prompt.unsqueeze(0))
            logits, _ = self.model.mask_decoder(image_embeddings=grid.unsqueeze(0), image_pe=pe,
                                                sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense)
            masks.append(logits)
        return torch.cat(masks)

    @torch.no_grad()
    def prepare(self, rgb, *, include_baseline=True):
        x = F.interpolate(self._normalize(rgb), scale_factor=14 / 16, mode="bilinear", align_corners=True)
        _, features = self.model.image_encoder(x)
        features = tuple(features)
        if len(features) != 4 or tuple(features[0].shape[1:]) != (256, 32, 32):
            raise RuntimeError("Unexpected DepthSAM path4 geometry at 512px input")
        base_logits = None
        if include_baseline:
            base_logits = self.decode(features, features[0])
            if tuple(base_logits.shape[1:]) != (1, 512, 512):
                raise RuntimeError("Unexpected official mask geometry")
        return DepthSAMEvidence(rgb.detach(), features, base_logits)


class DepthSAMTransfer(nn.Module):
    """Matched residual projections of path4 followed by RGB logit correction."""
    def __init__(self, host, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Expected one of {MODES}")
        self.host = host
        self.mode = mode

        def branch():
            return nn.Sequential(nn.Conv2d(256, 16, 1), nn.GELU(), nn.Conv2d(16, 256, 1))

        self.adapters = nn.ModuleDict({
            "up": branch(), "down": branch(),
            "rgb": nn.Sequential(nn.Conv2d(6, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 4, 1)),
        })
        for module in self.adapters.values():
            nn.init.zeros_(module[-1].weight)
            nn.init.zeros_(module[-1].bias)

    def adapter_parameters(self):
        return self.adapters.parameters()

    def adapter_state_dict(self):
        return self.adapters.state_dict()

    def load_adapter_state_dict(self, state):
        self.adapters.load_state_dict(state, strict=True)

    def _branch_delta(self, coarse, name, factor):
        branch = self.adapters[name]
        if self.mode == "same_grid":
            return branch(coarse)
        h, w = coarse.shape[-2:]
        size = (max(1, round(h * factor)), max(1, round(w * factor)))
        native = F.interpolate(coarse, size=size, mode="bilinear", align_corners=False)
        return F.interpolate(branch(native), size=(h, w), mode="bilinear", align_corners=False)

    def apply_adapter(self, evidence):
        rgb, features, _ = evidence
        coarse = features[0]
        up = self._branch_delta(coarse, "up", 1.5)
        down = self._branch_delta(coarse, "down", .5)
        # Mean of the three residual branches (main, main+up, main+down).
        full = self.host.decode(features, coarse + (up + down) / 3)
        with torch.no_grad():
            up_effect = full.detach() - self.host.decode(features, coarse + down / 3)
            down_effect = full.detach() - self.host.decode(features, coarse + up / 3)

        context = torch.cat((rgb, full.detach().sigmoid(), up_effect.tanh(), down_effect.tanh()), dim=1)
        pooled = F.avg_pool2d(context, 4, stride=4)
        coefficients = F.interpolate(self.adapters["rgb"](pooled), size=rgb.shape[-2:], mode="bilinear", align_corners=False)
        detail = rgb - F.interpolate(pooled[:, :3], size=rgb.shape[-2:], mode="bilinear", align_corners=False)
        raw = coefficients[:, :1] + (coefficients[:, 1:] * detail).sum(dim=1, keepdim=True)
        correction = constrain_correction(raw, up_effect, down_effect, "cell_centered", cell_size=16)
        return {"full_logits": full, "logits": full + correction, "correction": correction,
                "up_effect": up_effect, "down_effect": down_effect}

    def forward(self, rgb):
        return self.apply_adapter(self.host.prepare(rgb, include_baseline=False))
