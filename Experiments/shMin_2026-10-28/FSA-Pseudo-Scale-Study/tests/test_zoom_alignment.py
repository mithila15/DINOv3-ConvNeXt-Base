import json
from types import SimpleNamespace

import pytest
import torch

import evaluate_zoom_alignment as alignment
from fsa_study.distillation import scale_feature_loss
from fsa_study.engine import _model_config_digest
from run_study import build_parser


def test_per_image_branch_cosine_agrees_with_distillation_loss():
    g = torch.Generator().manual_seed(18)
    student = [[torch.rand((3, 4, 5, 7), generator=g) for _ in range(3)]]
    teacher = [[torch.rand((3, 4, 4, 6), generator=g) for _ in range(3)]]
    scores = alignment.branch_cosines(student, teacher)
    assert scores.shape == (3, 2)
    torch.testing.assert_close(scores.mean(), 1 - scale_feature_loss(student, teacher))


class Teacher:
    def image_pyramid_banks(self, x):
        ones = torch.ones_like(x)
        return [[x, ones, -ones]]


class Student:
    def __call__(self, x, return_features):
        assert return_features and not torch.is_grad_enabled()
        return {"feature_banks": [[x, x, torch.ones_like(x)]]}


def batch(values, ids, datasets):
    return {"image": torch.tensor(values, dtype=torch.float32)[:, None, None, None],
            "id": ids, "dataset": datasets}


def test_image_weighting_across_uneven_batches_and_mixed_datasets():
    batches = [batch([1, -1, 1], ["1", "2", "3"], ["a", "a", "b"]),
               batch([-1], ["4"], ["a"])]
    mapping = {"1": "a", "2": "a", "3": "b", "4": "a"}
    scores = alignment.measure(batches, Teacher(), {"student": Student()}, mapping, "cpu")["student"]
    assert scores == {"a": {"count": 3, "up_cosine": -1 / 3, "down_cosine": -1},
                      "b": {"count": 1, "up_cosine": 1, "down_cosine": -1}}
    with pytest.raises(ValueError, match="every test image"):
        alignment.measure(batches[:1], Teacher(), {"student": Student()}, mapping, "cpu")
    with pytest.raises(ValueError, match="Duplicate or unexpected"):
        alignment.measure(batches * 2, Teacher(), {"student": Student()}, mapping, "cpu")
    with pytest.raises(ValueError, match="Invalid alignment scores"):
        alignment.measure([batch([float("nan")], ["1"], ["a"])], Teacher(), {"s": Student()}, {"1": "a"}, "cpu")


def test_binds_scored_student_to_both_training_teacher_and_segmentation_checkpoint(tmp_path, monkeypatch):
    class TinyModel(torch.nn.Module):
        def __init__(self, **unused):
            super().__init__()
            self.layer = torch.nn.Linear(1, 1)
    monkeypatch.setattr(alignment, "StudyModel", TinyModel)
    monkeypatch.setattr(alignment, "completed", lambda job, action: True)
    job = {"variant": "projection__mean"}
    train = build_parser().parse_args(["train", "--manifest", "m", "--output", str(tmp_path),
                                       "--random-init", "--distill-weight", "0.1"])
    checkpoint = tmp_path / "best.pth"
    evaluate = SimpleNamespace(checkpoint=checkpoint, output=tmp_path, device="cpu")
    config = alignment.training_model_config(train)
    kd = {"checkpoint_sha256": "teacher", "weight": .1, "input_scales": [1., 1.5, .5],
          "frozen": True, "inference_teacher": False}
    run = {"size": train.size, "training_protocol": "full_train", "model_config": config,
           "manifest_sha256": "manifest", "feature_distillation": kd, "planned_optimizer_steps": 10}
    torch.save({"model": TinyModel().state_dict(), "schema_version": 1, "epoch": train.epochs,
                "step": 10, "model_config": config, "model_config_sha256": _model_config_digest(config),
                "manifest_sha256": "manifest", "run_config": run}, checkpoint)
    digest = alignment.sha256_file(checkpoint)
    metrics = {"model_config": config, "manifest_sha256": "manifest", "split": "test",
               "checkpoint_sha256": digest, "datasets": {"camo": {"count": 2}}}
    metric_path = tmp_path / "metrics.json"
    metric_path.write_text(json.dumps(metrics))
    args = (job, train, evaluate, {"content_sha256": "manifest"})
    model, loaded_sha = alignment.load_student(*args, "teacher", {"camo": 2})
    assert not model.training and loaded_sha == digest
    with pytest.raises(ValueError, match="frozen teacher"):
        alignment.load_student(*args, "other", {"camo": 2})
    metric_path.write_text(json.dumps({**metrics, "checkpoint_sha256": "different"}))
    with pytest.raises(ValueError, match="segmentation evaluation"):
        alignment.load_student(*args, "teacher", {"camo": 2})
