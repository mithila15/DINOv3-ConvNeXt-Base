from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
from torch import nn

from deploy import run_escnet_transfer as run


def test_threshold_before_interpolation_and_png_truncation():
    logits = torch.tensor([[[[-1., 0.]]]])
    prediction = run.mask_at_gt(logits, (1, 4))
    assert prediction.dtype == np.uint8
    assert prediction.tolist() == [[0, 85, 170, 255]]
    with pytest.raises(FloatingPointError):
        run.mask_at_gt(torch.full((1, 1, 2, 2), torch.nan), (2, 2))


class TinyDataset:
    def __init__(self, mask):
        self.mask = str(mask)
        self.records = [{"id": f"test/{i}", "dataset": "camo"} for i in range(4)]
        self.epoch = 0

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        image = torch.full((3, 4, 4), 0.35 + i / 10)
        image[:, 0] = 0.9
        return {"image": image, "mask": image[:1], "mask_path": self.mask, **self.records[i]}


class TinyArm(nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.tensor(0.7))

    def forward(self, feature):
        logit = feature.x4 * self.gain
        return [logit] * 4


def evidence(_, image):
    return SimpleNamespace(image=image, x1=image, x2=image, x3=image, x4=image[:, :1], edge=image[:, :1])


def arguments(out):
    return SimpleNamespace(device="cpu", seed=3407, output=out, epochs=2, batch_size=2,
                           eval_batch_size=1, workers=0, lr=1e-4)


def test_interrupted_epoch_resumes_from_paired_checkpoint(tmp_path):
    d = TinyDataset(Path("unused"))
    def arms():
        return {k: TinyArm() for k in run.ARMS}
    a = arguments(tmp_path / "complete")
    a.output.mkdir()
    full = arms()
    history = run.train_models(None, full, d, a, {}, evidence, lambda **k: None)
    a.output = tmp_path / "retry"
    a.output.mkdir()
    def interrupt(**k):
        if k.get("epoch") == 2:
            raise RuntimeError("simulated interruption")
    with pytest.raises(RuntimeError, match="interruption"):
        run.train_models(None, arms(), d, a, {}, evidence, interrupt)
    assert (a.output / ".training-state.pth").exists() and not (a.output / "heads.pth").exists()
    resumed = arms()
    assert run.train_models(None, resumed, d, a, {}, evidence, lambda **k: None) == history
    assert not (a.output / ".training-state.pth").exists()
    for k in run.ARMS:
        torch.testing.assert_close(full[k].gain, resumed[k].gain, atol=0, rtol=0)
    assert run.train_models(None, arms(), d, a, {}, evidence, lambda **k: None) == history


def test_evaluation_resumes_committed_ids_and_checks_model_identity(tmp_path):
    mask = tmp_path / "gt.png"
    assert cv2.imwrite(str(mask), np.eye(5, dtype=np.uint8) * 255)
    test = TinyDataset(mask)
    a = arguments(tmp_path)
    overlap = {"groups": [{"test_id": "test/1"}]}
    host = SimpleNamespace(mask_decoder=lambda features, edge: [features[-1]])
    heads = {k: TinyArm() for k in run.ARMS}
    def interrupt(**k):
        if k.get("evaluated_images") == 1:
            raise RuntimeError("simulated interruption")
    with pytest.raises(RuntimeError, match="interruption"):
        run.evaluate(host, heads, test, a, overlap, "fixture", evidence, interrupt)
    updates = []
    report = run.evaluate(host, heads, test, a, overlap, "fixture", evidence, lambda **k: updates.append(k))
    assert updates[0]["evaluated_images"] == 1
    assert report["all_test"]["counts"] == {"camo": 4}
    assert report["excluding_known_overlap"]["counts"] == {"camo": 3}
    assert (a.output / "per_image_metrics.csv").read_text().count("\n") == 5
    assert report["all_test"]["macro_deltas"]["pseudo_scale_minus_same_grid"]["wF"] == 0
    with pytest.raises(ValueError, match="different identities"):
        run.evaluate(host, heads, test, a, overlap, "different", evidence, lambda **k: None)
