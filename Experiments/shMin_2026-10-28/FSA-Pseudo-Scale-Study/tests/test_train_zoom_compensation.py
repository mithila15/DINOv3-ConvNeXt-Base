import argparse
import csv
import json

import numpy as np
from PIL import Image
import pytest
import torch

from deploy import train_zoom_compensation as cli
from fsa_study.data import CODDataset
from fsa_study.model import StudyModel


def _fixture(tmp, monkeypatch):
    source = tmp / "archive"
    source.mkdir()
    rng = np.random.default_rng(346)
    records, refs = [], {}
    for i, split in enumerate(("train", "train", "test", "test", "test")):
        rgb = rng.integers(0, 256, (71, 74, 3), dtype=np.uint8)
        mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
        if i != 4:
            mask[8 + i:47, 19:55] = 255
        image_name, mask_name = f"{i}.png", f"{i}-gt.png"
        Image.fromarray(rgb).save(tmp / image_name)
        Image.fromarray(mask).save(tmp / mask_name)
        records.append({"id": str(i), "dataset": "camo" if i % 2 else "cod10k", "split": split,
                        "image": image_name, "mask": mask_name})
    manifest = {"records": records}
    train = CODDataset(manifest, tmp, "train", 64, cli.SEED)
    test = CODDataset(manifest, tmp, "test", 64, cli.SEED)
    student = StudyModel("native_conv", "mean", channels=4, seed=cli.SEED, backbone="convnext_tiny",
                         feature_mode="last").eval()
    with torch.no_grad():
        for row in test:
            with Image.open(row["mask_path"]) as handle:
                gt = np.asarray(handle)
            # The independent historical forward produces the full comparison.
            prob = student(row["image"].unsqueeze(0))["logits"].sigmoid()
            scores, _ = cli._score(cli._prediction_uint8(prob, gt.shape), gt)
            refs[(row["dataset"], row["id"])] = scores
    overlap = {"groups": [{"test_id": "2"}]}
    monkeypatch.setattr(cli, "source_inputs", lambda src, device: (student, train, test, refs, {"overlap_audit": overlap}))
    args = argparse.Namespace(source_run=source, output=tmp / "results", batch_size=1, eval_batch_size=1,
                              epochs=1, lr=0.001, device="cpu", workers=0, resume=False)
    return args, student, refs


def test_train_and_score_frozen_student_then_resume_failed_evaluation(tmp_path, monkeypatch):
    args, student, refs = _fixture(tmp_path, monkeypatch)
    observed = {}
    # An invalid audit must fail after training and must allow evaluation-only retry.
    for key in refs:
        observed[key] = dict(refs[key])
        refs[key]["S"] += 0.1
    bn = {name: tensor.clone() for name, tensor in student.named_buffers() if "running_mean" in name}
    with pytest.raises(ValueError, match="reproduction failed"):
        cli.run(args)
    folder = args.output
    assert json.loads((folder / "progress.json").read_text())["status"] == "failed"
    assert not (folder / "summary.json").exists()
    assert not (folder / "per_image_metrics.csv").exists()
    checkpoint = folder / "heads.pth"
    saved_hash = cli.sha256_file(checkpoint)
    trained = torch.load(checkpoint, weights_only=True)
    assert trained["epoch"] == 1 and set(trained["heads"]) == set(cli.MODES)
    for state in trained["heads"].values():
        assert torch.count_nonzero(state["2.weight"]) > 0
    assert all(torch.equal(bn[name], value) for name, value in student.named_buffers() if name in bn)
    refs.update(observed)
    args.resume = True
    report = cli.run(args)
    assert report["status"] == "complete"
    assert saved_hash == cli.sha256_file(checkpoint)
    assert set(report["all_test"]["macro"]) == set(cli.MODELS)
    assert sum(report["effective_rank"]["total"]) == 3 * 4  # 3 images, four OS32 tiles per 64x64.
    assert sum(report["effective_rank"]["dataset_counts"]["camo"]) == 4
    assert report["all_test"]["counts"] == {"camo": 1, "cod10k": 2}
    assert report["excluding_known_overlap"]["counts"] == {"camo": 1, "cod10k": 1}
    assert report["excluding_known_overlap"]["datasets"]["cod10k"][cli.BASE][cli.BAND_MAE] is None
    with (folder / "per_image_metrics.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [r["id"] for r in rows] == ["2", "3", "4"]
    assert rows[0]["known_train_overlap"] == "1" and int(rows[0]["contour_pixels"]) > 0
    assert rows[-1]["contour_pixels"] == "0" and rows[-1][f"{cli.BASE}_{cli.BAND_MAE}"] == ""
    assert all(float(rows[0][f"{m}_wF"]) >= 0 for m in cli.MODELS)
    with pytest.raises(FileExistsError, match="Completed"):
        cli.run(args)


def test_pinned_source_rejected_and_contour_band_geometry(tmp_path):
    folder = tmp_path / "results"
    folder.mkdir()
    (folder / "training_commit.txt").write_text("wrong commit")
    with pytest.raises(ValueError, match="source training commit"):
        cli.source_inputs(tmp_path, "cpu")
    mask = np.zeros((17, 17), dtype=bool)
    mask[:, 8:] = True
    band = cli.contour_band(mask)
    assert band[:, 5:11].all() and band.sum() == 17 * 6
    assert not cli.contour_band(np.ones_like(mask)).any()
    diagonal = np.zeros_like(mask)
    diagonal[8, 8] = True
    assert cli.contour_band(diagonal)[10, 10]
    assert not cli.contour_band(diagonal)[10, 11]
