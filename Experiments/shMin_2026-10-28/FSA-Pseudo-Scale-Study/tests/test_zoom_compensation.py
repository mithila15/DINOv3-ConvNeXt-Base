import pytest
import torch
from torch.nn import functional as F

from deploy.zoom_branch_effects_core import condition_logits
from deploy.zoom_compensation import MODES, ZoomCompensation, constrain_correction
from fsa_study.model import StudyModel


def test_native_grid_projection_matches_double_precision_including_partial_tiles():
    rng = torch.Generator().manual_seed(3407)
    fields = torch.randn(2, 3, 65, 79, generator=rng)
    raw, up, down = fields.split(1, dim=1)
    raw = (raw + 2 * up - .8 * down).requires_grad_()
    centered = constrain_correction(raw, up, down, "cell_centered")
    orthogonal = constrain_correction(raw, up, down, "scale_orthogonal")
    for b in range(len(raw)):
        for i in range(0, raw.shape[-2], 32):
            for j in range(0, raw.shape[-1], 32):
                tile = (b, 0, slice(i, i + 32), slice(j, j + 32))
                values = raw[tile].detach().double().flatten()
                basis = torch.stack([x[tile].double().flatten() for x in (up, down)], dim=1)
                basis -= basis.mean(dim=0)
                residual = values - values.mean()
                torch.testing.assert_close(centered[tile].flatten().double(), residual, atol=2e-6, rtol=1e-5)
                projected = residual - basis @ (torch.linalg.pinv(basis) @ residual)
                torch.testing.assert_close(orthogonal[tile].flatten().double(), projected, atol=4e-6, rtol=1e-5)
    assert orthogonal.abs().mean() > .5
    assert (orthogonal - centered).abs().mean() > 1
    orthogonal.square().sum().backward()
    assert raw.grad is not None and raw.grad.isfinite().all()


def test_degenerate_zero_collinear_and_single_pixel_tiles_preserve_finite_gradients():
    rng = torch.Generator().manual_seed(7)
    raw = torch.randn(1, 1, 33, 33, generator=rng, requires_grad=True)
    up = torch.randn(1, 1, 33, 33, generator=rng)
    zero = torch.zeros_like(up)
    centered = constrain_correction(raw, zero, zero, "cell_centered")
    no_effect = constrain_correction(raw, zero, zero + 8192, "scale_orthogonal")
    torch.testing.assert_close(centered, no_effect, atol=0, rtol=0)
    one = constrain_correction(raw, up, zero, "scale_orthogonal")
    for second in (3 * up, -up, 5 * up + torch.randn(up.shape, generator=rng) * 1e-7):
        two = constrain_correction(raw, up, second, "scale_orthogonal")
        torch.testing.assert_close(one, two, rtol=2e-6, atol=2e-6)
        assert two[0, 0, -1, -1].item() == 0
    overlap = constrain_correction(up, up, 3 * up, "scale_orthogonal")
    assert overlap.abs().max().item() < 2e-6
    one.square().sum().backward()
    assert raw.grad.isfinite().all() and raw.grad.abs().sum() > 0


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_evidence_fails_explicitly(bad):
    x = torch.ones(1, 1, 33, 15)
    with pytest.raises(FloatingPointError):
        constrain_correction(x, x, x * bad, "scale_orthogonal")


def test_rank_counts_include_degenerate_and_partial_tiles_for_each_image():
    rng = torch.Generator().manual_seed(3407)
    up = torch.zeros(2, 1, 33, 33)
    down = torch.ones_like(up)
    # Rank two in top-left. Right edge is one column wide with rank one.
    up[0, 0, :32] = torch.randn(32, 33, generator=rng)
    down[0, 0, :32, :32] = torch.randn(32, 32, generator=rng)
    down[0, 0, :32, 32] = 3 * up[0, 0, :32, 32]
    raw = torch.randn(up.shape, generator=rng)
    correction, counts = constrain_correction(raw, up, down, "scale_orthogonal", report_rank=True)
    assert counts.dtype == torch.int64 and counts.tolist() == [[2, 1, 1], [4, 0, 0]]
    assert torch.equal(correction, constrain_correction(raw, up, down, "scale_orthogonal"))
    with pytest.raises(ValueError, match="rank"):
        constrain_correction(raw, up, down, "cell_centered", report_rank=True)


def test_shared_frozen_native_student_and_trainable_heads():
    student = StudyModel(generator="native_conv", utilizer="mean", channels=8, seed=3407,
                         backbone="convnext_tiny", feature_mode="last")
    rng_after_student = torch.get_rng_state()
    centered, projected = [ZoomCompensation(student, mode).train() for mode in MODES]
    assert torch.equal(rng_after_student, torch.get_rng_state())
    for layer_a, layer_b in zip(centered.head.parameters(), projected.head.parameters()):
        assert torch.equal(layer_a, layer_b)
    assert all(not m.training for m in student.modules())
    assert all(not p.requires_grad for p in student.parameters())
    assert centered.head.training and projected.head.training
    buffers = {name: buf.clone() for name, buf in student.named_buffers()}

    rng = torch.Generator().manual_seed(19)
    image = torch.rand(2, 3, 65, 79, generator=rng)
    calls = []
    counted = (student.encoder, student.generators[0], student.last_decoder)
    hooks = [m.register_forward_hook(lambda m, args, output: calls.append(m)) for m in counted]
    evidence = centered.prepare(image)
    for model in (projected, centered):
        initial = model.compensate(evidence)
        assert torch.equal(initial["logits"], evidence.full_logits)
        assert initial["correction"].count_nonzero() == 0
        assert "cell_rank_counts" not in initial
    rank_counts = projected.compensate(evidence, report_rank=True)["cell_rank_counts"]
    assert rank_counts.sum(dim=1).tolist() == [9, 9]
    for hook in hooks:
        hook.remove()
    assert [calls.count(m) for m in counted] == [1, 1, 3]

    with torch.no_grad():
        plain = student(image)["logits"]
        comparison = condition_logits(student, image)
    assert torch.equal(evidence.full_logits, plain)
    assert torch.equal(evidence.up_effect, plain - comparison["down_only"])
    assert torch.equal(evidence.down_effect, plain - comparison["up_only"])
    assert not evidence.up_effect.requires_grad and not evidence.full_logits.requires_grad

    target = (image[:, :1] > .5).float()
    for model in (centered, projected):
        optimizer = torch.optim.SGD(model.head.parameters(), lr=1)
        F.binary_cross_entropy_with_logits(model.compensate(evidence)["logits"], target).backward()
        assert model.head[-1].weight.grad.abs().sum() > 0
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        updated = model(image)
        assert updated["correction"].abs().mean() > 0
        assert torch.equal(updated["logits"], updated["full_logits"] + updated["correction"])
        F.binary_cross_entropy_with_logits(updated["logits"], target).backward()
        assert model.head[0].weight.grad.abs().sum() > 0
        assert all(p.grad is None for p in student.parameters())
    assert all(torch.equal(saved, dict(student.named_buffers())[name]) for name, saved in buffers.items())
