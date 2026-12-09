"""Small paired transfer run, saved-output protocol, and recovery without official weights."""
import json
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from deploy import run_depthsam_transfer as runner
from fsa_study.data import CODDataset


class TinyHost(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Conv2d(3, 1, 1).requires_grad_(False)

    def official(self, image):
        return self.encoder(image)

    def prepare(self, image, *, include_baseline=True):
        return SimpleNamespace(image=image, base_logits=self.official(image))


class TinyArm(nn.Module):
    def __init__(self, host, side):
        super().__init__()
        self.host = host
        self.side = side
        self.head = nn.Conv2d(3, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def apply_adapter(self, evidence):
        delta = self.head(evidence.image * self.side)
        return {"full_logits": evidence.base_logits + 0.5 * delta, "logits": evidence.base_logits + delta}

    def adapter_parameters(self):
        return self.head.parameters()

    def adapter_state_dict(self):
        return self.head.state_dict()

    def load_adapter_state_dict(self, state):
        self.head.load_state_dict(state)


def test_png_uses_official_interpolate_before_sigmoid_and_round():
    logits = torch.tensor([[[[-3.0, 1.5], [.8, -0.25]]]])
    native = F.interpolate(logits, size=(13, 21), mode="bilinear", align_corners=False)
    prob = native.sigmoid()[0, 0].numpy()
    scaled = (prob - prob.min()) / (prob.max() - prob.min() + 1e-8) * 255
    ok, png = cv2.imencode(".png", scaled)
    assert ok
    expected = cv2.imdecode(png, cv2.IMREAD_GRAYSCALE)
    np.testing.assert_array_equal(runner.mask_at_gt(logits, expected.shape), expected)
    assert not runner.mask_at_gt(torch.zeros_like(logits), expected.shape).any()


def data_and_args(tmp_path):
    rows = []
    for split, count in (("train", 2), ("test", 3)):
        for i in range(count):
            ident = f"{split}-{i}"
            rgb = np.random.default_rng(i + 91).integers(256, size=(40, 43, 3), dtype=np.uint8)
            gt = np.zeros((40, 43), dtype=np.uint8)
            if i != 2:
                gt[7:23, 6:21] = 255
            Image.fromarray(rgb).save(tmp_path / f"{ident}.png")
            Image.fromarray(gt).save(tmp_path / f"{ident}-gt.png")
            rows.append(dict(id=ident, split=split, dataset="cod10k" if i < 2 else "camo",
                             image=f"{ident}.png", mask=f"{ident}-gt.png"))
    manifest = {"records": rows}
    train = CODDataset(manifest, tmp_path, "train", 32, runner.SEED)
    test = CODDataset(manifest, tmp_path, "test", 32, runner.SEED, "resize-prediction-to-gt")
    args = SimpleNamespace(output=tmp_path, workers=0, epochs=1, batch_size=1, eval_batch_size=2,
                           lr=.001, device="cpu", resume=False)
    return train, test, args


def test_paired_fit_resume_and_clean_metrics(tmp_path):
    train, test, args = data_and_args(tmp_path)
    host = TinyHost().eval()
    models = {name: TinyArm(host, i + 1) for i, name in enumerate(runner.ARMS)}
    identity = {"test": True}
    def progress(**values):
        pass
    counts = runner.parameter_counts(host, models)
    assert counts["pseudo_scale"] == {"total": 8, "frozen": 4, "trainable": 4}
    assert not any(runner.initial_parity(host, models, train[0]["image"][None]).values())
    history = runner.train_models(host, models, train, args, identity, progress)
    assert len(history) == 1
    assert all(p.grad is None for p in host.parameters())
    ckpt = torch.load(tmp_path / "heads.pth", weights_only=True)
    assert set(ckpt["adapters"]) == set(runner.ARMS)
    for weights in ckpt["adapters"].values():
        assert set(weights) == {"weight", "bias"}
        assert weights["weight"].abs().max() > 0
    args.resume = True
    saved = runner.sha256_file(tmp_path / "heads.pth")
    assert runner.train_models(host, models, train, args, identity, progress) == history
    assert runner.sha256_file(tmp_path / "heads.pth") == saved
    with pytest.raises(ValueError, match="identity"):
        runner.train_models(host, models, train, args, {"changed": True}, progress)
    report = runner.evaluate(host, models, test, args, {"groups": [{"test_id": "test-0"}]}, progress)
    assert report["all_test"]["counts"] == {"camo": 1, "cod10k": 2}
    assert report["excluding_known_overlap"]["counts"] == {"camo": 1, "cod10k": 1}
    assert set(report["all_test"]["macro"]) == set(runner.MODELS)
    assert report["all_test"]["datasets"]["camo"]["official"][runner.BAND_MAE] is None
    assert len((tmp_path / "per_image_metrics.csv").read_text().splitlines()) == 4



def test_run_reports_failure_and_resumes_final_evaluation(tmp_path, monkeypatch):
    from deploy import depthsam_transfer as transfer

    train, test, args = data_and_args(tmp_path)
    args.source = tmp_path
    args.checkpoint = tmp_path / "fake.pth"
    args.manifest = tmp_path / "manifest.json"
    args.output = tmp_path / "out"
    audit = {"groups": [{"test_id": "test-0"}]}
    args.data_root = tmp_path
    def fixture_data(path, data_root=None):
        assert data_root == args.data_root
        return train, test, audit, {}

    monkeypatch.setattr(runner, "datasets", fixture_data)
    monkeypatch.setattr(transfer, "load_depthsam", lambda source, checkpoint, device: TinyHost().eval())
    monkeypatch.setattr(transfer, "DepthSAMTransfer",
                        lambda host, mode: TinyArm(host, runner.ARMS.index(mode) + 1))
    def interrupted(*args, **kwargs):
        raise RuntimeError("simulated evaluation interruption")

    with monkeypatch.context() as patch:
        patch.setattr(runner, "evaluate", interrupted)
        with pytest.raises(RuntimeError, match="interruption"):
            runner.run(args)
    assert json.loads((args.output / "progress.json").read_text())["status"] == "failed"
    assert not (args.output / "summary.json").exists()
    heads_hash = runner.sha256_file(args.output / "heads.pth")
    args.resume = True
    result = runner.run(args)
    assert result["data_root"] == str(tmp_path)
    assert result["artifacts_sha256"]["heads.pth"] == heads_hash
    assert result["status"] == "complete" and not any(result["initial_parity_max_abs"].values())
    assert result["all_test"]["counts"] == {"camo": 1, "cod10k": 2}
    with pytest.raises(FileExistsError):
        runner.run(args)
