"""Post-decoder detail correction for the frozen, single-pass native zoom student."""
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


MODES = ("cell_centered", "scale_orthogonal")


class ZoomEvidence(NamedTuple):
    image: torch.Tensor
    full_logits: torch.Tensor
    up_effect: torch.Tensor
    down_effect: torch.Tensor


def _tiles(x, size):
    """B,C,H,W -> B,C,tile_y,tile_x,pixel; pad only the bottom/right edges."""
    b, c, h, w = x.shape
    padded = F.pad(x, (0, -w % size, 0, -h % size))
    ny, nx = padded.shape[-2] // size, padded.shape[-1] // size
    return padded.reshape(b, c, ny, size, nx, size).transpose(3, 4).reshape(b, c, ny, nx, size * size)


def _tile_center(x, valid, count):
    # The top-left sample is valid even in partial edge tiles. Subtract it
    # before summation to avoid promoting near-constant offsets to directions.
    shifted = (x - x[..., :1]) * valid
    return (shifted - shifted.sum(dim=-1, keepdim=True) / count) * valid


def _remove_direction(x, unit):
    return x - (x * unit).sum(dim=-1, keepdim=True) * unit


def constrain_correction(raw, up_effect, down_effect, mode, cell_size=32, *, report_rank=False):
    """Constrain the native-grid logits, optionally returning per-image rank counts."""
    if mode not in MODES or cell_size < 1:
        raise ValueError("Unknown correction mode or nonpositive cell size")
    if report_rank and mode != "scale_orthogonal":
        raise ValueError("Effective rank applies to scale_orthogonal only")
    if raw.ndim != 4 or raw.shape[1] != 1 or raw.shape != up_effect.shape or raw.shape != down_effect.shape:
        raise ValueError("Correction and both omission effects must share shape B,1,H,W")
    maps = torch.cat((raw.float(), up_effect.detach().float(), down_effect.detach().float()), dim=1)
    if not torch.isfinite(maps).all():
        raise FloatingPointError("Nonfinite correction or branch effect")
    b, _, h, w = maps.shape
    valid = _tiles(torch.ones_like(maps[:1, :1]), cell_size)
    count = valid.sum(dim=-1, keepdim=True)
    correction, up, down = _tile_center(_tiles(maps, cell_size), valid, count).split(1, dim=1)
    if mode == "scale_orthogonal":
        # Pivot by local energy, then use two passes of modified Gram-Schmidt.
        # The absolute threshold is expressed per pixel, the relative threshold
        # in units of the strongest centered branch effect in each tile.
        up_norm = torch.linalg.vector_norm(up, dim=-1, keepdim=True)
        down_norm = torch.linalg.vector_norm(down, dim=-1, keepdim=True)
        first = torch.where(up_norm >= down_norm, up, down)
        second = torch.where(up_norm >= down_norm, down, up)
        norm = torch.maximum(up_norm, down_norm)
        tolerance = torch.maximum(count.sqrt() * 1e-6, norm * 1e-4)
        use_first = norm > tolerance
        q1 = torch.where(use_first, first / norm.clamp_min(1e-12), 0.0)
        rest = _remove_direction(second, q1)
        rest = _remove_direction(_tile_center(rest, valid, count), q1)
        norm = torch.linalg.vector_norm(rest, dim=-1, keepdim=True)
        use_second = use_first & (norm > tolerance)
        q2 = torch.where(use_second, rest / norm.clamp_min(1e-12), 0.0)
        correction = _remove_direction(_remove_direction(correction, q1), q2)
    _, _, ny, nx, _ = correction.shape
    padded = correction.reshape(b, 1, ny, nx, cell_size, cell_size).transpose(3, 4)
    correction = padded.reshape(b, 1, ny * cell_size, nx * cell_size)[:, :, :h, :w]
    if report_rank:
        rank_at_least_one = use_first.flatten(1).sum(dim=1)
        rank_two = use_second.flatten(1).sum(dim=1)
        counts = torch.stack((ny * nx - rank_at_least_one, rank_at_least_one - rank_two, rank_two), dim=1)
        return correction, counts
    return correction


class ZoomCompensation(nn.Module):
    """Freeze the native OS32 student and learn an additive correction to its logits."""

    def __init__(self, frozen_student, mode="scale_orthogonal"):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Choose one of {MODES}")
        cfg = frozen_student.config
        if (frozen_student.baseline or frozen_student.legacy_reference or
                (cfg["generator"], cfg["utilizer"], frozen_student.backbone_name, frozen_student.input_mode,
                 frozen_student.feature_mode, frozen_student.output_stride) !=
                ("native_conv", "mean", "convnext_tiny", "single", "last", 32)):
            raise ValueError("Expected the native_conv__mean last-stage OS32 student")
        self.mode = mode
        self.student = frozen_student.eval().requires_grad_(False)
        # Initialize the two experimental arms identically, without consuming
        # the caller's CPU RNG sequence used for shuffling and augmentation.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(cfg["seed"])
            self.head = nn.Sequential(nn.Conv2d(6, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 4, 1))
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def train(self, mode=True):
        super().train(mode)
        self.student.eval()
        return self

    @torch.no_grad()
    def prepare(self, image):
        """Cache full and leave-one-branch-out predictions from one encoder call."""
        if image.ndim != 4 or image.shape[1] != 3 or min(image.shape[-2:]) < 64:
            raise ValueError("Expected RGB images of shape B,3,H,W with H,W >= 64")
        student = self.student
        main, = student.projected_features(image)
        main, up, down = student.generators[0](main)

        def decode(bank):
            fused = student.utilizers[0](bank)
            prior, _ = student.prior([fused])
            logits, _ = student.last_decoder(fused, prior, image.shape[-2:])
            return logits.float()

        full = decode((main, up, down))
        up_effect = full - decode((main, main, down))
        down_effect = full - decode((main, up, main))
        return ZoomEvidence(image.detach(), full, up_effect, down_effect)

    def compensate(self, evidence, *, report_rank=False):
        image, full, up_effect, down_effect = evidence
        # Learn spatial coefficients on a stride-four grid. Use them to mix
        # original-resolution RGB deviations that were discarded by this pooling.
        context = torch.cat((image, full.sigmoid(), up_effect.tanh(), down_effect.tanh()), dim=1)
        coarse = F.avg_pool2d(context, 4, stride=4, ceil_mode=True, count_include_pad=False)
        size = full.shape[-2:]
        coefficients = F.interpolate(self.head(coarse), size=size, mode="bilinear", align_corners=False)
        detail = image - F.interpolate(coarse[:, :3], size=size, mode="bilinear", align_corners=False)
        raw = coefficients[:, :1] + (coefficients[:, 1:] * detail).sum(dim=1, keepdim=True)
        constrained = constrain_correction(raw, up_effect, down_effect, self.mode, report_rank=report_rank)
        output = {"full_logits": full, "up_effect": up_effect, "down_effect": down_effect}
        if report_rank:
            correction, output["cell_rank_counts"] = constrained
        else:
            correction = constrained
        return {**output, "logits": full + correction, "correction": correction}

    def forward(self, image):
        return self.compensate(self.prepare(image))
