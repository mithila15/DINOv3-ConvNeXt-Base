"""Input provenance and final-receipt tests for the frozen pckPOC diagnostic."""
from collections import Counter
import json

import pytest

from deploy import evaluate_zoom_branch_effects as cli


def test_bundled_teacher_reference_matches_archived_coverage():
    rows = cli.reference_rows(cli.TEACHER_REFERENCE, cli.TEACHER_REFERENCE_SHA)
    assert Counter(dataset for dataset, _ in rows) == cli.EXPECTED_TEST_COUNTS


def test_changed_reference_and_duplicate_ids_fail(tmp_path):
    path = tmp_path / "scores.csv"
    path.write_text("dataset,id,S,wF,MAE\ncamo,id,1,0.5,0\n")
    sha = cli.sha256_file(path)
    path.write_text(path.read_text() + "camo,id,1,0.5,0\n")
    with pytest.raises(ValueError, match="SHA-256"):
        cli.reference_rows(path, sha)
    with pytest.raises(ValueError, match="Duplicate"):
        cli.reference_rows(path, cli.sha256_file(path))


def test_wrong_checkpoint_is_rejected_before_deserialization(tmp_path, monkeypatch):
    path = tmp_path / "best.pth"
    path.write_bytes(b"unrelated checkpoint")
    monkeypatch.setattr(cli.torch, "load", lambda *args, **kwargs: pytest.fail("unverified bytes were loaded"))
    with pytest.raises(ValueError, match="SHA-256"):
        cli.frozen_model(cli.TEACHER, path, {}, None, "cpu")


def test_source_revision_and_plan_must_match_release(tmp_path):
    results = tmp_path / "results"
    plan = results / "plans/zoom-distill/plan.json"
    plan.parent.mkdir(parents=True)
    revision = results / "training_commit.txt"
    revision.write_text("invalid")
    with pytest.raises(ValueError, match="training revision"):
        cli.read_source(tmp_path)
    revision.write_text(cli.TRAINING_COMMIT)
    plan.write_text("{}")
    with pytest.raises(ValueError, match="SHA-256"):
        cli.read_source(tmp_path)


def test_new_result_only_and_failure_receipt(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    with pytest.raises(ValueError, match="outside the source"):
        cli.run_evaluation(source, source / "bad", "cpu", 0)
    output = tmp_path / "output"
    output.mkdir()
    (output / "evaluation_commit.txt").write_text("a" * 40)
    with pytest.raises(FileNotFoundError):
        cli.run_evaluation(source, output, "cpu", 0)
    assert json.loads((output / "progress.json").read_text())["status"] == "failed"
    assert not (output / "branch_effects.json").exists()
    with pytest.raises(FileExistsError):
        cli.run_evaluation(source, output, "cpu", 0)


def test_offline_evaluation_only_requires_unchanged_test_files(tmp_path, monkeypatch):
    from PIL import Image

    record = {"dataset": "camo", "id": "case", "split": "test"}
    for kind, size in (("image", (6, 4)), ("mask", (5, 4))):
        filename = f"{kind}.png"
        Image.new("L", size).save(tmp_path / filename)
        record[kind] = filename
        record[kind + "_sha256"] = cli.sha256_file(tmp_path / filename)
    manifest = {"data_root": str(tmp_path), "records": [record, {"split": "train", "image": "deleted.jpg"}]}
    manifest["content_sha256"] = cli.manifest_digest(manifest)
    monkeypatch.setattr(cli, "MANIFEST_SHA", manifest["content_sha256"])
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    _, dataset, geometry = cli.verified_test_data(path)
    assert (len(dataset), geometry["mismatch_count"]) == (1, 1)
    (tmp_path / "mask.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        cli.verified_test_data(path)
