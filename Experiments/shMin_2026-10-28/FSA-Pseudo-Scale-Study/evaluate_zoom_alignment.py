"""Measure how closely each student's two auxiliary branches match the real RGB scales."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from fsa_study.benchmark import EXPECTED_TEST_COUNTS
from fsa_study.data import CODDataset, load_manifest, sha256_file
from fsa_study.distillation import load_feature_teacher
from fsa_study.engine import (_loader, checkpoint_model_kwargs, seed_everything,
                              training_model_config, validate_checkpoint)
from fsa_study.execution_sources import verify_sources
from fsa_study.model import StudyModel
from fsa_study.overlap import overlap_metadata
from run_plan import completed, read_plan
from run_study import build_parser


def branch_cosines(student_banks, teacher_banks):
    """One channel-vector cosine per image/auxiliary branch, averaged over space."""
    if len(student_banks) != 1 or len(teacher_banks) != 1:
        raise ValueError("Expected a single final-stage feature bank")
    student, teacher = student_banks[0], teacher_banks[0]
    if len(student) != 3 or len(teacher) != 3:
        raise ValueError("Expected main, up and down branches")
    scores = []
    for prediction, target in zip(student[1:], teacher[1:]):
        if prediction.ndim != 4 or target.ndim != 4 or prediction.shape[:2] != target.shape[:2]:
            raise ValueError("Incompatible student and teacher feature dimensions")
        target = F.interpolate(target.float(), size=prediction.shape[-2:], mode="bilinear", align_corners=False)
        cosine = F.cosine_similarity(prediction.float(), target, dim=1, eps=1e-6)
        scores.append(cosine.clamp(-1., 1.).mean(dim=(1, 2)))
    return torch.stack(scores, dim=1)


@torch.inference_mode()
def measure(loader, teacher, students, sample_datasets, device):
    seen = set()
    counts = Counter()
    totals = {name: {} for name in students}
    for batch in loader:
        image = batch["image"].to(device)
        ids, datasets = batch["id"], batch["dataset"]
        if len(ids) != len(image) or len(datasets) != len(image):
            raise ValueError("Alignment batch does not identify every image")
        for identifier, dataset in zip(ids, datasets):
            if identifier in seen or sample_datasets.get(identifier) != dataset:
                raise ValueError(f"Duplicate or unexpected alignment sample: {identifier}")
            seen.add(identifier)
            counts[dataset] += 1
        targets = teacher.image_pyramid_banks(image)
        for name, model in students.items():
            banks = model(image, return_features=True)["feature_banks"]
            scores = branch_cosines(banks, targets).cpu()
            if scores.shape != (len(image), 2) or not torch.isfinite(scores).all():
                raise ValueError(f"Invalid alignment scores: {name}")
            for dataset, (up, down) in zip(datasets, scores.tolist()):
                sums = totals[name].setdefault(dataset, [0., 0.])
                sums[0] += up
                sums[1] += down
    if seen != set(sample_datasets):
        raise ValueError("Alignment did not evaluate every test image")
    return {name: {dataset: {"count": counts[dataset], "up_cosine": up / counts[dataset],
                             "down_cosine": down / counts[dataset]}
                   for dataset, (up, down) in sorted(per_dataset.items())}
            for name, per_dataset in totals.items()}


def load_student(job, train, evaluate, manifest, teacher_sha, dataset_counts):
    name = job["variant"]
    if not completed(job, "train"):
        raise ValueError(f"Student training incomplete: {name}")
    path = Path(evaluate.checkpoint)
    digest = sha256_file(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    validate_checkpoint(checkpoint, manifest)
    model_config, run = checkpoint["model_config"], checkpoint["run_config"]
    kd = run.get("feature_distillation", {})
    if (model_config != training_model_config(train) or run.get("model_config") != model_config
            or run.get("manifest_sha256") != manifest["content_sha256"] or run.get("size") != train.size
            or run.get("training_protocol") != "full_train" or checkpoint.get("epoch") != train.epochs
            or checkpoint.get("step", 0) < 1 or checkpoint["step"] != run.get("planned_optimizer_steps")):
        raise ValueError(f"Student checkpoint does not match the completed zoom-distill plan: {name}")
    if (kd.get("checkpoint_sha256") != teacher_sha or kd.get("weight") != train.distill_weight
            or kd.get("frozen") is not True or kd.get("inference_teacher") is not False
            or kd.get("input_scales") != [1., 1.5, .5]):
        raise ValueError(f"Student checkpoint does not record the planned frozen teacher: {name}")
    metrics = json.loads((Path(evaluate.output) / "metrics.json").read_text())
    counts = {dataset: row["count"] for dataset, row in metrics["datasets"].items()}
    if (metrics.get("checkpoint_sha256") != digest or metrics.get("model_config") != model_config
            or metrics.get("split") != "test" or metrics.get("manifest_sha256") != manifest["content_sha256"]
            or counts != dataset_counts):
        raise ValueError(f"Student checkpoint or test coverage differs from segmentation evaluation: {name}")
    model = StudyModel(**checkpoint_model_kwargs(model_config, StudyModel))
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.to(evaluate.device).eval(), digest


def evaluate_alignment(plan_path):
    plan = read_plan(plan_path)
    if plan.get("phase") != "zoom-distill":
        raise ValueError("Expected the zoom-distill student plan")
    verify_sources(plan, Path(__file__).resolve().parent)
    parser = build_parser()
    jobs = [(job, parser.parse_args(job["train"][2:]), parser.parse_args(job["evaluate"][2:]))
            for job in plan["jobs"]]
    _, train, evaluation = jobs[0]
    for _, _, other in jobs:
        for key in ("manifest", "data_root", "split", "test_geometry", "device", "workers", "batch_size"):
            if getattr(evaluation, key) != getattr(other, key):
                raise ValueError(f"Student evaluations must share {key}")
        if other.training_manifest:
            raise ValueError("Zoom alignment requires the shared training and test manifest")
    manifest, root = load_manifest(evaluation.manifest, data_root=evaluation.data_root)
    dataset = CODDataset(manifest, root, evaluation.split, train.size, train.seed, evaluation.test_geometry)
    samples = {record["id"]: record["dataset"] for record in dataset.records}
    counts = dict(sorted(Counter(samples.values()).items()))
    if counts != EXPECTED_TEST_COUNTS:
        raise ValueError(f"Expected the full four-dataset zoom test split, got {counts}")
    seed_everything(train.seed, train.determinism)
    teacher = load_feature_teacher(train.distill_teacher, manifest, training_model_config(train),
                                   train.training_protocol, train.size, evaluation.device)
    teacher_sha = teacher.metadata["checkpoint_sha256"]
    models, students = {}, {}
    for job, args, evaluate in jobs:
        name = job["variant"]
        models[name], digest = load_student(job, args, evaluate, manifest, teacher_sha, counts)
        students[name] = {"checkpoint_sha256": digest, "teacher_sha256": teacher_sha}
    loader = _loader(dataset, evaluation.batch_size, evaluation.workers, train.seed)
    scores = measure(loader, teacher.model, models, samples, evaluation.device)
    for name, datasets in scores.items():
        students[name]["datasets"] = datasets
    return {"schema_version": 1, "phase": "zoom-distill", "status": "complete", "split": evaluation.split,
            "teacher_sha256": teacher_sha, "manifest_sha256": manifest["content_sha256"],
            "overlap_audit": overlap_metadata(manifest), "dataset_counts": counts,
            "metric": "channel-vector cosine (eps=1e-6), averaged over aligned pixels per image, then images per dataset",
            "teacher_rgb_scales": {"main": 1., "up": 1.5, "down": .5}, "students": students}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    report = evaluate_alignment(args.plan)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as directory:
        temporary = Path(directory) / "alignment.json"
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(args.output)
    print(f"Alignment report: {args.output}")


if __name__ == "__main__":
    main()
