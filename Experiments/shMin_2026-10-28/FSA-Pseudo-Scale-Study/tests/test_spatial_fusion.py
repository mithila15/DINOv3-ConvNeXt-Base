"""Regression tests for the uniform-initialized spatial fusion of the fixed 2× and 4× views."""
import torch

from fsa_study.generators import build_generator
from fsa_study.model import StudyModel
from fsa_study.utilizers import build_utilizer


def test_uniform_spatial_weights_receive_gradients_and_become_location_dependent():
    torch.manual_seed(3407)
    features = torch.randn(2, 8, 12, 12)
    bank = build_generator("bilinear_double_up", 8)(features)
    fusion = build_utilizer("asff_uniform", 8)
    weights = fusion.weights(bank)
    assert weights.shape == (2, 3, 1, 12, 12)
    torch.testing.assert_close(weights, torch.full_like(weights, 1 / 3), rtol=0, atol=0)
    torch.testing.assert_close(fusion(bank), build_utilizer("mean", 8)(bank))

    optimizer = torch.optim.SGD(fusion.parameters(), lr=1.0)
    # An identity target on one side and a smoothed target on the other give different
    # locations a reason to select different branches.
    target = torch.cat([bank[0][..., :6], bank[1][..., 6:]], dim=-1)
    loss = (fusion(bank) - target).square().mean()
    loss.backward()
    assert fusion.attention.weight.grad.abs().sum() > 0
    optimizer.step()

    learned_weights = fusion.weights(bank)
    assert learned_weights.std(dim=(-2, -1)).max() > 0
    torch.testing.assert_close(learned_weights.sum(dim=1), torch.ones_like(learned_weights[:, 0]))
    optimizer.zero_grad()
    (fusion(bank) - target).square().mean().backward()
    assert all(projection[0].weight.grad.abs().sum() > 0 for projection in fusion.compress)


def test_spatial_fusion_matches_reference_model_at_initialization_and_reloads_learned_logits():
    common = dict(backbone="convnext_tiny", feature_mode="last", generator="bilinear_double_up",
                  channels=48, seed=3407)
    reference = StudyModel(utilizer="mean", **common).eval()
    spatial = StudyModel(utilizer="asff_uniform", **common).eval()
    assert spatial.metadata["utilizer"]["name"] == "asff_uniform"
    assert spatial.metadata["utilizer"]["bank_order"] == ["main", "bilinear_2x", "bilinear_4x"]
    state = spatial.state_dict()
    for key, value in reference.state_dict().items():
        assert torch.equal(value, state[key]), key
    image = torch.rand(1, 3, 96, 96)
    with torch.inference_mode():
        before = reference(image)
        actual = spatial(image)
        for key in ("logits", "po", "pe"):
            torch.testing.assert_close(actual[key], before[key])
        del reference
        spatial.utilizers[0].attention.bias.copy_(torch.tensor([-1.0, 0.0, 1.0]))
        restored = StudyModel(**spatial.config).eval()
        restored.load_state_dict(spatial.state_dict(), strict=True)
        assert torch.equal(restored.utilizers[0].attention.bias, spatial.utilizers[0].attention.bias)
        torch.testing.assert_close(restored(image)["logits"], spatial(image)["logits"], rtol=0, atol=0)
