"""Fit paired post-decoder heads on the archived native_conv student, then score the fixed final epoch."""
import argparse
from collections import Counter, defaultdict
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
import torch
from torch.utils.data import DataLoader

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY))

from deploy import evaluate_zoom_branch_effects as archived
from deploy.zoom_branch_effects_core import (
    DATASET_MEAN_ABS_TOL, METRICS, PER_IMAGE_ATOL, _prediction_uint8, _score,
)
from deploy.zoom_compensation import MODES, ZoomCompensation
from fsa_study.benchmark import EXPECTED_TEST_COUNTS
from fsa_study.data import CODDataset, audit_geometry, sha256_file
from fsa_study.engine import seed_everything, weighted_bce_iou
from fsa_study.execution_sources import source_hashes
from fsa_study.metrics import METRIC_PROTOCOL, official_metrics
from fsa_study.overlap import overlap_metadata
from fsa_study.training_protocol import OFFICIAL_TRAIN_COUNTS, validate_training_protocol

STUDENT = "native_conv__mean"
BASE = "frozen_full"
SEED = 3407
MODELS = (BASE, *MODES)
BAND_MAE = "contour_MAE_3px"


def contour_band(mask):
    """Pixels at Euclidean distance <= 3 from the opposite class, at native GT resolution."""
    if not mask.any() or mask.all():
        return np.zeros_like(mask, dtype=bool)
    return (distance_transform_edt(mask) <= 3) & (distance_transform_edt(~mask) <= 3)


def contour_mae(prediction, target, band):
    from py_sod_metrics.utils import prepare_data

    probability, truth = prepare_data(prediction, target)
    return float(np.mean(np.abs(probability[band] - truth[band])))


def source_inputs(source, device):
    """Require the archived student's identity and files. The teacher is never loaded."""
    results = source / "results"
    if (results / "training_commit.txt").read_text().strip() != archived.TRAINING_COMMIT:
        raise ValueError("Wrong source training commit")
    archived.verify_file(results / "plans/zoom-distill/plan.json", archived.PLAN_SHA)
    run = results / "runs/zoom-distill" / f"{STUDENT}__seed{SEED}"
    metrics_path = run / "test/metrics.json"
    archived.verify_file(metrics_path, archived.METRICS_SHA[STUDENT])
    metrics = json.loads(metrics_path.read_text())
    config = json.loads((run / "config.json").read_text())
    if (metrics["model_config"] != config["model_config"] or
            metrics["checkpoint_sha256"] != archived.CHECKPOINTS[STUDENT] or
            config["feature_distillation"]["checkpoint_sha256"] != archived.CHECKPOINTS[archived.TEACHER]):
        raise ValueError("Archived metric, student, or training identity differs")
    csv_hash = metrics["artifacts"]["sha256"]["per_image_metrics.csv"]
    reference = archived.reference_rows(run / "test/per_image_metrics.csv", csv_hash)
    manifest, test, geometry = archived.verified_test_data(run / "manifest.json")
    validate_training_protocol(manifest, "full_train")
    train = CODDataset(manifest, test.root, "train", archived.IMAGE_SIZE, SEED)
    if (Counter(r["dataset"] for r in train.records) != OFFICIAL_TRAIN_COUNTS or
            Counter(r["dataset"] for r in test.records) != EXPECTED_TEST_COUNTS or
            {(r["dataset"], r["id"]) for r in test.records} != set(reference)):
        raise ValueError("Source train or benchmark coverage differs from the archived experiment")
    for record in train.records:
        for kind in ("image", "mask"):
            path = (train.root / record[kind]).resolve(strict=True)
            if not path.is_relative_to(train.root):
                raise ValueError(f"Training input lies outside the dataset: {path}")
            archived.verify_file(path, record[f"{kind}_sha256"])
    train_geometry = audit_geometry(manifest, train.root, "train", "strict")
    student = archived.frozen_model(STUDENT, run / "best.pth", manifest, config, device)
    provenance = {
        "source_run": str(source), "training_commit": archived.TRAINING_COMMIT,
        "checkpoint_sha256": archived.CHECKPOINTS[STUDENT], "manifest_sha256": archived.MANIFEST_SHA,
        "reference_csv_sha256": csv_hash, "overlap_audit": overlap_metadata(manifest),
        "geometry": {"train": train_geometry, "test": geometry},
    }
    return student, train, test, reference, provenance


def build_models(student, device):
    models = {mode: ZoomCompensation(student, mode).to(device) for mode in MODES}
    # Copy independent storages so both optimizers start at exactly the same point.
    initial = models[MODES[0]].head.state_dict()
    for mode in MODES[1:]:
        models[mode].head.load_state_dict(initial, strict=True)
    return models


def train_heads(models, dataset, *, device, epochs, batch_size, workers, lr, folder, identity, resume, progress):
    optimizers = {mode: torch.optim.Adam(model.head.parameters(), lr=lr) for mode, model in models.items()}
    path = folder / "heads.pth"
    history = []
    if resume and path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["identity"] != identity or state["epoch"] != len(state["history"]):
            raise ValueError("Checkpoint identity or epoch differs; choose a fresh output")
        history = state["history"]
        for mode in MODES:
            models[mode].head.load_state_dict(state["heads"][mode], strict=True)
            optimizers[mode].load_state_dict(state["optimizers"][mode])
    for model in models.values():
        model.train()
    for epoch in range(len(history) + 1, epochs + 1):
        dataset.epoch = epoch
        loader = DataLoader(dataset, batch_size=batch_size, num_workers=workers, shuffle=True,
                            generator=torch.Generator().manual_seed(SEED + epoch))
        totals = Counter()
        progress(stage="training", epoch=epoch, completed_epochs=epoch-1, train_pairs=len(dataset))
        for batch in loader:
            image, mask = batch["image"].to(device), batch["mask"].to(device)
            evidence = models[MODES[0]].prepare(image)
            for mode, model in models.items():
                optimizer = optimizers[mode]
                optimizer.zero_grad(set_to_none=True)
                logits = model.compensate(evidence)["logits"]
                loss = weighted_bce_iou(logits, mask)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite training loss at epoch {epoch}, {mode}")
                loss.backward()
                optimizer.step()
                totals[mode] += float(loss.detach()) * len(image)
        losses = {mode: totals[mode] / len(dataset) for mode in MODES}
        history.append({"epoch": epoch, "mean_training_loss": losses})
        state = {"schema_version": 1, "identity": identity, "epoch": epoch, "history": history,
                 "heads": {mode: model.head.state_dict() for mode, model in models.items()},
                 "optimizers": {mode: optimizer.state_dict() for mode, optimizer in optimizers.items()}}
        temporary = folder / "heads.pth.part"
        torch.save(state, temporary)
        temporary.replace(path)
        progress(completed_epochs=epoch, mean_training_loss=losses)
        print(f"Epoch {epoch}/{epochs} {losses}", flush=True)
    return history


def averages(totals, counts):
    datasets, valid_contour = {}, {}
    for ds, n in sorted(counts.items()):
        valid = totals[ds]["band_images"]
        valid_contour[ds] = {"images": valid, "pixels": totals[ds]["band_pixels"]}
        datasets[ds] = {}
        for name in MODELS:
            values = {m: totals[ds][name][m] / n for m in METRICS}
            values[BAND_MAE] = totals[ds][name][BAND_MAE] / valid if valid else None
            datasets[ds][name] = values
    macro = {}
    for name in MODELS:
        macro[name] = {}
        for metric in (*METRICS, BAND_MAE):
            values = [row[name][metric] for row in datasets.values() if row[name][metric] is not None]
            macro[name][metric] = sum(values) / len(values) if values else None
    pairs = [(MODES[0], BASE), (MODES[1], BASE), (MODES[1], MODES[0])]
    deltas = {f"{a}_minus_{b}": {m: macro[a][m] - macro[b][m] if macro[a][m] is not None else None
                                  for m in (*METRICS, BAND_MAE)} for a, b in pairs}
    return {"counts": dict(sorted(counts.items())), "valid_contours": valid_contour,
            "datasets": datasets, "macro": macro, "macro_deltas": deltas}


@torch.inference_mode()
def evaluate_heads(models, dataset, reference, *, device, batch_size, workers, folder, overlap, progress):
    for model in models.values():
        model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=workers, shuffle=False)
    seen, counts, clean_counts = set(), Counter(), Counter()

    def group():
        return {**{name: Counter() for name in MODELS}, "band_images": 0, "band_pixels": 0}

    totals, clean_totals = defaultdict(group), defaultdict(group)
    abs_sum, abs_max = defaultdict(Counter), defaultdict(Counter)
    ranks_by_dataset = defaultdict(lambda: [0, 0, 0])
    excluded = {record["test_id"] for record in overlap["groups"]}
    path = folder / "per_image_metrics.csv"
    partial = folder / (path.name + ".part")
    fields = ["dataset", "id", "known_train_overlap", "contour_pixels",
              *(f"{name}_{m}" for name in MODELS for m in (*METRICS, BAND_MAE))]
    progress(stage="evaluating", evaluated_images=0, test_pairs=len(dataset))
    with partial.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for batch_index, batch in enumerate(loader):
            evidence = models[MODES[0]].prepare(batch["image"].to(device))
            outputs = {mode: model.compensate(evidence, report_rank=(mode == "scale_orthogonal"))
                       for mode, model in models.items()}
            batch_ranks = outputs["scale_orthogonal"]["cell_rank_counts"].cpu().tolist()
            logits = {BASE: outputs[MODES[0]]["full_logits"], **{m: outputs[m]["logits"] for m in MODES}}
            if not all(torch.isfinite(value).all() for value in logits.values()):
                raise FloatingPointError("Nonfinite evaluation logits")
            probabilities = {name: value.sigmoid() for name, value in logits.items()}
            for index, (ds, key, mask_path) in enumerate(zip(batch["dataset"], batch["id"], batch["mask_path"])):
                if (ds, key) in seen or (ds, key) not in reference:
                    raise ValueError(f"Unexpected test sample: {ds}/{key}")
                seen.add((ds, key))
                counts[ds] += 1
                for rank, n_cells in enumerate(batch_ranks[index]):
                    ranks_by_dataset[ds][rank] += n_cells
                clean_counts[ds] += int(key not in excluded)
                with Image.open(mask_path) as handle:
                    target = (np.asarray(handle.convert("L")) > 0).astype(np.uint8) * 255
                band = contour_band(target > 0)
                n_band = int(band.sum())
                row = {"dataset": ds, "id": key, "known_train_overlap": int(key in excluded), "contour_pixels": n_band}
                groups = [totals[ds]] if key in excluded else [totals[ds], clean_totals[ds]]
                for group_scores in groups:
                    group_scores["band_images"] += int(n_band > 0)
                    group_scores["band_pixels"] += n_band
                for name, prob in probabilities.items():
                    prediction = _prediction_uint8(prob[index:index + 1], target.shape)
                    scores, _ = _score(prediction, target)
                    if n_band:
                        band_error = contour_mae(prediction, target, band)
                        row[f"{name}_{BAND_MAE}"] = band_error
                        for group_scores in groups:
                            group_scores[name][BAND_MAE] += band_error
                    for metric, value in scores.items():
                        row[f"{name}_{metric}"] = value
                        totals[ds][name][metric] += value
                        if key not in excluded:
                            clean_totals[ds][name][metric] += value
                        if name == BASE:
                            delta = abs(value - reference[(ds, key)][metric])
                            if delta > PER_IMAGE_ATOL:
                                raise ValueError(f"Archived full reproduction failed: {key}/{metric} absolute error {delta}")
                            abs_sum[ds][metric] += delta
                            abs_max[ds][metric] = max(abs_max[ds][metric], delta)
                writer.writerow(row)
            if batch_index % 25 == 0 or len(seen) == len(dataset):
                progress(evaluated_images=len(seen))
    if not seen or seen != set(reference):
        raise ValueError("Evaluation does not cover every archived reference row")
    audit = {ds: {"max_abs": dict(abs_max[ds]), "mean_abs": {m: abs_sum[ds][m] / n for m in METRICS}}
             for ds, n in counts.items()}
    if any(max(row["mean_abs"].values()) > DATASET_MEAN_ABS_TOL for row in audit.values()):
        raise ValueError("Archived full reproduction exceeded the dataset mean absolute tolerance")
    primary = averages(totals, counts)
    sensitivity = averages(clean_totals, {ds: n for ds, n in clean_counts.items() if n})
    partial.replace(path)
    rank_counts = {"dataset_counts": dict(sorted(ranks_by_dataset.items())),
                   "total": [sum(values) for values in zip(*ranks_by_dataset.values())],
                   "bins": [0, 1, 2], "unit": "valid OS32 tiles across the full test split"}
    return {"all_test": primary, "excluding_known_overlap": sensitivity, "baseline_reproduction": audit,
            "effective_rank": rank_counts,
            "reproduction_tolerances": {"per_image_abs": PER_IMAGE_ATOL, "per_dataset_mean_abs": DATASET_MEAN_ABS_TOL}}


def run(args):
    source = args.source_run.expanduser().resolve(strict=True)
    output = args.output.expanduser()
    if not output.is_absolute() or output.resolve().is_relative_to(source):
        raise ValueError("Choose an absolute --output outside the source run")
    if args.resume:
        if not output.is_dir() or not (output / "config.json").is_file():
            raise ValueError("--resume requires this experiment's existing output with config.json")
    else:
        output.mkdir(parents=True, exist_ok=False)
    with (output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report = output / "summary.json"
        if report.exists():
            raise FileExistsError(f"Completed report exists: {report}")
        files = source_hashes(STUDY)
        for module in ("train_zoom_compensation", "zoom_compensation", "evaluate_zoom_branch_effects", "zoom_branch_effects_core"):
            key = f"deploy/{module}.py"
            files[key] = sha256_file(STUDY / key)
        identity = {"source_run": str(source), "checkpoint_sha256": archived.CHECKPOINTS[STUDENT],
                    "manifest_sha256": archived.MANIFEST_SHA, "source_sha256": files,
                    "modes": list(MODES), "epochs": args.epochs, "batch_size": args.batch_size,
                    "lr": args.lr, "optimizer": "Adam", "loss": "weighted_bce_iou", "seed": SEED,
                    "selection": "fixed final epoch on training pairs; no test selection"}
        config_path = output / "config.json"
        if args.resume and json.loads(config_path.read_text()) != identity:
            raise ValueError("Source, implementation or training protocol changed since run creation")
        if not args.resume:
            archived.write_json(config_path, identity, create=True)
        state = {"status": "running", "stage": "verifying inputs", "device": str(args.device),
                 "eval_batch_size": args.eval_batch_size, "workers": args.workers}

        def progress(**values):
            state.update(values)
            archived.write_json(output / "progress.json", state)

        progress()
        try:
            seed_everything(SEED)
            official_metrics()
            student, train, test, reference, provenance = source_inputs(source, args.device)
            models = build_models(student, args.device)
            history = train_heads(models, train, device=args.device, workers=args.workers, epochs=args.epochs,
                                  batch_size=args.batch_size, lr=args.lr, folder=output, identity=identity,
                                  resume=args.resume, progress=progress)
            progress(completed_epochs=len(history))
            scores = evaluate_heads(models, test, reference, device=args.device, workers=args.workers,
                                    batch_size=args.eval_batch_size, folder=output,
                                    overlap=provenance["overlap_audit"], progress=progress)
            archive = {name: sha256_file(output / name) for name in ("heads.pth", "per_image_metrics.csv", "config.json")}
            payload = {"schema_version": 1, "phase": "zoom-compensation", "status": "complete",
                       "training": identity, "mean_training_losses": history, "metric_protocol": METRIC_PROTOCOL,
                       "evaluation_device": args.device, "evaluation_batch_size": args.eval_batch_size,
                       "head_parameters": {mode: sum(p.numel() for p in model.head.parameters())
                                           for mode, model in models.items()},
                       "primary_metric": "equal-dataset macro wF",
                       "secondary_metrics": ["S", "MAE"],
                       "contour_diagnostic": "GT-native pixels within Euclidean distance <=3 of the opposite "
                           "binary class inside the image. Empty/full GTs have no valid band. MAE uses the same "
                           "PySODMetrics-prepared uint8 prediction as official MAE, averaged over band pixels "
                           "per image, then valid images per dataset, then datasets with a valid contour.",
                       **provenance, **scores, "artifacts_sha256": archive}
            archived.write_json(report, payload)
            progress(status="complete", stage="complete")
            return payload
        except Exception as error:
            progress(status="failed", error=str(error))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, default=archived.SOURCE_RUN)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=archived.BATCH_SIZE,
                        help="Historical full evaluation used 4; reduce on memory-limited devices.")
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--resume", action="store_true",
                        help="Continue after the last completed epoch, or repeat final evaluation.")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.eval_batch_size) < 1 or args.workers < 0 or not (0 < args.lr < math.inf):
        parser.error("Epochs, batch sizes and finite lr must be positive; workers must be nonnegative")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    payload = run(args)
    print(json.dumps(payload["all_test"]["macro"], indent=2), flush=True)


if __name__ == "__main__":
    main()
