"""Evaluate scale interventions on the three frozen checkpoints from zoom-distill pckPOC."""
import argparse
from collections import Counter
import csv
import gzip
import json
import math
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY))

import torch

from fsa_study.benchmark import EXPECTED_TEST_COUNTS
from fsa_study.data import CODDataset, audit_geometry, manifest_digest, sha256_file
from fsa_study.engine import checkpoint_model_kwargs, seed_everything, validate_checkpoint
from fsa_study.model import StudyModel
from fsa_study.overlap import overlap_metadata

SOURCE_RUN = Path("/home/master/mithila/INS_COD-zoom-distill.pckPOC")
TRAINING_COMMIT = "1434e24a5b1e4f1bf89753b9acc466c4eecb8928"
MANIFEST_SHA = "af2cd10f1a6db6f8c474493c751e860c40009025b35a6cc53d9baaa7f5f9aa7f"
PLAN_SHA = "5e0cc5abf00b5bc00e666e2ff8cbcb95f7f50aab5e60ed757bb2945ba2436408"
TEACHER_REFERENCE = Path(__file__).with_name("reference_zoom_teacher.csv.gz")
TEACHER_REFERENCE_SHA = "9f66c8e078ffe42922ecdce20774e4aa3cfc788c0531808479cd4e769b2c1a73"
TEACHER = "image_pyramid__mean"
CHECKPOINTS = {
    TEACHER: "7f179f33cfcef34c3eec7d4736d4b06fb298fcd24a7cf8c4cc2678ce40c8c9e7",
    "native_conv__mean": "be2b4ecbbbaa2e0a0f025272669980743d8d9032a2463211801c896177fa1c4c",
    "projection__mean": "dfc855c95df1b61ba7baacfed573a52253c935761eb7f2870a82ab545df85bac",
}
# Published metrics.json files bind both each student's complete per-image CSV and its checkpoint.
METRICS_SHA = {
    "native_conv__mean": "20bb3ff7064124d7a68c6be9b7116385e13a71ec48c866572406b3f78213c5cf",
    "projection__mean": "c35777918595ba8c9fed7cdbd0decfe27e72b48d2ab59f8f46e7495be42b0fab",
}
CSV_NAME = "per_image_branch_effects.csv"
GEOMETRY = "resize-prediction-to-gt"
IMAGE_SIZE = 384
EPOCHS = 150
BATCH_SIZE = 4


def verify_file(path, digest):
    if not path.is_file():
        raise FileNotFoundError(f"Required pckPOC input is missing: {path}")
    if sha256_file(path) != digest:
        raise ValueError(f"SHA-256 differs from the archived reference: {path}")


def reference_rows(path, digest):
    verify_file(path, digest)
    opener = gzip.open if path.suffix == ".gz" else open
    rows = {}
    with opener(path, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["dataset"], row["id"]
            values = {k: float(row[k]) for k in ("S", "wF", "MAE")}
            if key in rows or not all(math.isfinite(v) and 0 <= v <= 1 for v in values.values()):
                raise ValueError(f"Duplicate or invalid baseline metric: {path} {key}")
            rows[key] = values
    return rows


def read_source(source):
    results = source / "results"
    if (results / "training_commit.txt").read_text().strip() != TRAINING_COMMIT:
        raise ValueError("Expected the zoom-distill pckPOC training revision")
    verify_file(results / "plans/zoom-distill/plan.json", PLAN_SHA)
    alignment = json.loads((results / "zoom_alignment.json").read_text())
    if (alignment.get("status") != "complete" or alignment.get("phase") != "zoom-distill"
            or alignment["teacher_sha256"] != CHECKPOINTS[TEACHER] or alignment["manifest_sha256"] != MANIFEST_SHA
            or alignment["dataset_counts"] != EXPECTED_TEST_COUNTS or set(alignment["students"]) != set(METRICS_SHA)):
        raise ValueError("Invalid or incomplete pckPOC alignment report")
    checkpoints = {TEACHER: results / "reference/teacher.pth"}
    refs = {TEACHER: reference_rows(TEACHER_REFERENCE, TEACHER_REFERENCE_SHA)}
    configs = {}
    run_root = results / "runs/zoom-distill"
    for name, metrics_sha in METRICS_SHA.items():
        run = run_root / f"{name}__seed3407"
        status = json.loads((run / "status.json").read_text())
        cfg = json.loads((run / "config.json").read_text())
        identity = alignment["students"][name]
        if (status.get("status") != "training_complete" or status["epochs"] != EPOCHS
                or identity["checkpoint_sha256"] != CHECKPOINTS[name] or identity["teacher_sha256"] != CHECKPOINTS[TEACHER]
                or cfg["feature_distillation"]["checkpoint_sha256"] != CHECKPOINTS[TEACHER]
                or cfg["manifest_sha256"] != MANIFEST_SHA):
            raise ValueError(f"Source training or teacher identity mismatch: {name}")
        path = run / "test/metrics.json"
        verify_file(path, metrics_sha)
        metrics = json.loads(path.read_text())
        if metrics["checkpoint_sha256"] != CHECKPOINTS[name] or metrics["model_config"] != cfg["model_config"]:
            raise ValueError(f"Source evaluation does not match training: {name}")
        refs[name] = reference_rows(run / "test/per_image_metrics.csv", metrics["artifacts"]["sha256"]["per_image_metrics.csv"])
        checkpoints[name] = run / "best.pth"
        configs[name] = cfg
    return checkpoints, refs, configs, run_root / "native_conv__mean__seed3407/manifest.json"


def verified_test_data(manifest_path):
    manifest = json.loads(manifest_path.read_text())
    if manifest["content_sha256"] != MANIFEST_SHA or manifest_digest(manifest) != MANIFEST_SHA:
        raise ValueError("Expected the original pckPOC dataset manifest")
    root = Path(manifest["data_root"]).resolve(strict=True)
    dataset = CODDataset(manifest, root, "test", IMAGE_SIZE, 3407, GEOMETRY)
    for record in dataset.records:
        for kind in ("image", "mask"):
            path = (root / record[kind]).resolve(strict=True)
            if not path.is_relative_to(root):
                raise ValueError(f"Test input outside the dataset: {path}")
            verify_file(path, record[f"{kind}_sha256"])
    return manifest, dataset, audit_geometry(manifest, root, "test", GEOMETRY)


def frozen_model(name, path, manifest, config, device):
    verify_file(path, CHECKPOINTS[name])
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    validate_checkpoint(checkpoint, manifest)
    model_config = checkpoint["model_config"]
    run = checkpoint["run_config"]
    if (checkpoint["epoch"] != EPOCHS or run["seed"] != 3407 or run["size"] != IMAGE_SIZE
            or run["model_config"] != model_config or run["manifest_sha256"] != MANIFEST_SHA
            or (config is not None and run != config)):
        raise ValueError(f"Checkpoint training configuration differs from the source run: {name}")
    model = StudyModel(**checkpoint_model_kwargs(model_config, StudyModel))
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.to(device).eval().requires_grad_(False)


def write_json(path, value, *, create=False):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    temporary = Path(stream.name)
    if create:
        try:
            os.link(temporary, path)
        finally:
            temporary.unlink()
    else:
        temporary.replace(path)


def run_evaluation(source, output, device, workers):
    from deploy.zoom_branch_effects_core import measure_branch_effects

    source = source.expanduser().resolve(strict=True)
    if not output.is_absolute() or output.resolve().is_relative_to(source):
        raise ValueError("Choose a separate absolute --output outside the source run")
    output.mkdir(parents=True, exist_ok=True)
    revision = (output / "evaluation_commit.txt").read_text().strip()
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Invalid evaluation_commit.txt")
    report_path, csv_path = output / "branch_effects.json", output / CSV_NAME
    partial = output / (CSV_NAME + ".part")
    if any(p.exists() for p in (report_path, csv_path, partial)):
        raise FileExistsError(f"Evaluation artifacts already exist in {output}; use a fresh output")
    progress_path = output / "progress.json"
    state = {"phase": "zoom-branch-effects", "status": "running", "stage": "verifying inputs",
             "completed_images": 0, "total_images": sum(EXPECTED_TEST_COUNTS.values())}
    write_json(progress_path, state, create=True)

    def progress(done, total):
        state.update(completed_images=done, total_images=total)
        write_json(progress_path, state)

    def runtime_update(runtime):
        active = runtime["device"]
        size = runtime["microbatch_size"]
        state.update(stage=f"Evaluating on {active} (inference batch up to {size})",
                     requested_device=str(device), device=active, microbatch_size=size)
        if "fallback" in runtime:
            state["stage"] += " after CUDA out of memory"
            state["last_fallback"] = runtime["fallback"]
        print(state["stage"], flush=True)
        write_json(progress_path, state)

    try:
        paths, refs, configs, manifest_path = read_source(source)
        for path in paths.values():
            if not path.is_file():
                raise FileNotFoundError(f"Missing original checkpoint: {path}")
        manifest, dataset, geometry = verified_test_data(manifest_path)
        samples = {r["id"]: r["dataset"] for r in dataset.records}
        keys = {(ds, key) for key, ds in samples.items()}
        if Counter(samples.values()) != EXPECTED_TEST_COUNTS or any(set(table) != keys for table in refs.values()):
            raise ValueError("Original benchmark and archived per-image reference coverage disagree")
        seed_everything(3407, "warn")
        state["stage"] = "Loading frozen checkpoints into CPU memory"
        write_json(progress_path, state)
        models = {name: frozen_model(name, path, manifest, configs.get(name), "cpu") for name, path in paths.items()}
        active_device = torch.device(device)
        if active_device.type == "cuda" and not torch.cuda.is_available():
            print(f"{active_device} unavailable; evaluating on CPU", flush=True)
            active_device = torch.device("cpu")
        # The historical evaluation uses batches of four in manifest order. Pageable
        # host buffers also work when CUDA cannot reserve memory for pinned buffers.
        loader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE, num_workers=workers,
                                             pin_memory=False, generator=torch.Generator().manual_seed(3407))
        summary = measure_branch_effects(loader, models, refs, samples, active_device, partial, progress,
                                        runtime_update=runtime_update)
        if summary.get("dataset_counts") != EXPECTED_TEST_COUNTS:
            raise ValueError("Diagnostic did not cover every standard test image")
        partial.rename(csv_path)
        summary.update(schema_version=1, phase="zoom-branch-effects", status="complete",
                       source_run=str(source), source_run_id="pckPOC", training_commit=TRAINING_COMMIT,
                       evaluation_commit=revision, manifest_sha256=MANIFEST_SHA, checkpoint_sha256=CHECKPOINTS,
                       reference_teacher_csv_sha256=TEACHER_REFERENCE_SHA, geometry_audit=geometry,
                       overlap_audit=overlap_metadata(manifest), batch_size=BATCH_SIZE, seed=3407,
                       requested_device=str(device),
                       artifacts={CSV_NAME: sha256_file(csv_path)})
        state.update(status="complete", stage="complete", completed_images=len(dataset))
        write_json(progress_path, state)
        write_json(report_path, summary)
        print(f"Branch effects complete: {report_path}", flush=True)
    except Exception as error:
        state.update(status="failed", error=str(error))
        write_json(progress_path, state)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, default=SOURCE_RUN)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers must be nonnegative")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    run_evaluation(args.source_run, args.output, args.device, args.workers)


if __name__ == "__main__":
    main()
