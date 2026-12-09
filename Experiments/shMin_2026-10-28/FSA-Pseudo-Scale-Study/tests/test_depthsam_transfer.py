"""Tests for the matched grid experiment and split/native DepthSAM predictions."""
import os
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from deploy.depthsam_transfer import DepthSAMEvidence, DepthSAMTransfer, load_depthsam


class TinyHost(nn.Module):
    def decode(self, features, coarse):
        logits = .8 * coarse[:, :1] + .2 * coarse[:, 1:2].tanh()
        return F.interpolate(logits, size=(32, 32), mode="bilinear", align_corners=False)


def test_matched_branches_scales_identity_and_gradient():
    torch.manual_seed(3407)
    base = TinyHost()
    models = [DepthSAMTransfer(base, mode) for mode in ("same_grid", "pseudo_scale")]
    models[1].load_adapter_state_dict(models[0].adapter_state_dict())
    coarse = torch.randn(2, 256, 4, 4)
    rgb = torch.rand(2, 3, 32, 32)
    evidence = DepthSAMEvidence(rgb, (coarse,), base.decode((coarse,), coarse))
    grids, hooks = [[], []], []
    for idx, model in enumerate(models):
        for name in ("up", "down"):
            hooks.append(model.adapters[name].register_forward_pre_hook(
                lambda module, args, arm=idx: grids[arm].append(tuple(args[0].shape[-2:]))))
        assert sum(p.numel() for p in model.adapters["rgb"].parameters()) == 948
        out = model.apply_adapter(evidence)
        for key in ("logits", "full_logits"):
            torch.testing.assert_close(out[key], evidence.base_logits, atol=0, rtol=0)
        for key in ("up_effect", "down_effect", "correction"):
            assert out[key].count_nonzero() == 0
        F.binary_cross_entropy_with_logits(out["logits"], rgb[:, :1]).backward()
        for group in ("up", "down", "rgb"):
            grad = model.adapters[group][-1].weight.grad
            assert grad is not None and grad.abs().sum() > 0
    for hook in hooks:
        hook.remove()
    assert grids == [[(4, 4), (4, 4)], [(6, 6), (2, 2)]]
    with torch.no_grad():
        for module in models[0].adapters.values():
            nn.init.normal_(module[-1].weight, std=.05)
        models[1].load_adapter_state_dict(models[0].adapter_state_dict())
        same, pseudo = [m.apply_adapter(evidence) for m in models]
        assert not torch.allclose(same["logits"], pseudo["logits"])
        for out in (same, pseudo):
            for key in ("correction", "up_effect", "down_effect"):
                assert out[key].abs().sum() > 0
            means = out["correction"].reshape(2, 1, 2, 16, 2, 16).mean(dim=(3, 5))
            torch.testing.assert_close(means, torch.zeros_like(means), atol=1e-6, rtol=0)


@pytest.mark.skipif(not (os.getenv("DEPTHSAM_SOURCE") and os.getenv("DEPTHSAM_CHECKPOINT")),
                    reason="requires the official DepthSAM source and released checkpoint")
def test_released_checkpoint_native_logits_and_zero_initialized_transfer():
    device = os.getenv("DEPTHSAM_DEVICE", "cpu")
    host = load_depthsam(Path(os.environ["DEPTHSAM_SOURCE"]), Path(os.environ["DEPTHSAM_CHECKPOINT"]), device)
    rgb = torch.rand(1, 3, 512, 512, generator=torch.Generator().manual_seed(3407)).to(device)
    with torch.no_grad():
        expected = host.official(rgb)
        assert torch.isfinite(expected).all()
        evidence = host.prepare(rgb)
        torch.testing.assert_close(evidence.base_logits, expected, rtol=0, atol=0)
        for mode in ("same_grid", "pseudo_scale"):
            model = DepthSAMTransfer(host, mode).to(device)
            model.train()
            assert not host.training and not host.model.training
            output = model.apply_adapter(evidence)
            torch.testing.assert_close(output["logits"], expected, rtol=0, atol=0)
