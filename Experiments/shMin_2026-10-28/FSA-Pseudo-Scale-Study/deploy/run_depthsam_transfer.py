"""Fit paired feature-grid and cell-centered RGB adapters on an official frozen DepthSAM."""
import argparse
from collections import Counter
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from importlib.metadata import version
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY))

from deploy.evaluate_zoom_branch_effects import MANIFEST_SHA, write_json
from deploy.train_zoom_compensation import BAND_MAE, contour_band, contour_mae
from deploy.zoom_branch_effects_core import _score
from fsa_study.benchmark import EXPECTED_TEST_COUNTS
from fsa_study.data import CODDataset, audit_geometry, load_manifest, sha256_file
from fsa_study.engine import seed_everything, weighted_bce_iou
from fsa_study.execution_sources import source_hashes
from fsa_study.overlap import overlap_metadata
from fsa_study.training_protocol import OFFICIAL_TRAIN_COUNTS, validate_training_protocol

SEED = 3407
SIZE = 512
ARMS = ("same_grid", "pseudo_scale")
BASE = "official"
MODELS = (BASE, "same_grid_before_rgb", "same_grid", "pseudo_scale_before_rgb", "pseudo_scale")
SCORES = ("wF", "S", "MAE", BAND_MAE)


def datasets(path, data_root=None):
    manifest, root = load_manifest(path, verify_files=True, data_root=data_root)
    if manifest["content_sha256"] != MANIFEST_SHA:
        raise ValueError("Expected the archived full-training COD manifest (pckPOC)")
    validate_training_protocol(manifest, "full_train")
    train = CODDataset(manifest, root, "train", SIZE, SEED)
    test = CODDataset(manifest, root, "test", SIZE, SEED, "resize-prediction-to-gt")
    if (Counter(r["dataset"] for r in train.records) != OFFICIAL_TRAIN_COUNTS or
            Counter(r["dataset"] for r in test.records) != EXPECTED_TEST_COUNTS):
        raise ValueError("Unexpected train or test coverage")
    overlap = overlap_metadata(manifest)
    if overlap["affected_test_count"] != 7:
        raise ValueError("Unexpected cross-split overlap for the archived manifest")
    geometry = audit_geometry(manifest, root, "test", "resize-prediction-to-gt")
    # audit_geometry's default protocol describes the ConvNeXt postprocessing.
    geometry.pop("protocol", None)
    return train, test, overlap, geometry


def mask_at_gt(logits, shape):
    """Match test.py's native logits -> GT grid -> sigmoid -> min-max -> cv2.imwrite PNG."""
    p = F.interpolate(logits.float(), size=shape, mode="bilinear", align_corners=False).sigmoid()
    p = p[0, 0].cpu().numpy()
    if not np.isfinite(p).all():
        raise FloatingPointError("Nonfinite DepthSAM prediction")
    scaled = (p - p.min()) / (p.max() - p.min() + 1e-8)
    return np.rint(scaled * 255).clip(0, 255).astype(np.uint8)


def parameter_counts(host, models):
    frozen = sum(p.numel() for p in host.parameters())
    if any(p.requires_grad for p in host.parameters()):
        raise ValueError("DepthSAM must remain frozen")
    counts = {BASE: {"total": frozen, "frozen": frozen, "trainable": 0}}
    for name, model in models.items():
        n = sum(p.numel() for p in model.adapter_parameters())
        total = sum(p.numel() for p in model.parameters())
        if not n or total != frozen + n or n != sum(p.numel() for p in model.parameters() if p.requires_grad):
            raise ValueError(f"Unexpected trainable parameter count in {name}")
        counts[name] = {"total": total, "frozen": frozen, "trainable": n}
    if counts[ARMS[0]] != counts[ARMS[1]]:
        raise ValueError("Adapters must be parameter matched")
    return counts


@torch.no_grad()
def initial_parity(host, models, image):
    official = host.official(image)
    evidence = host.prepare(image)
    comparisons = {"split_official": evidence.base_logits}
    for name, model in models.items():
        outputs = model.apply_adapter(evidence)
        comparisons[name] = outputs["logits"]
        comparisons[name + "_before_rgb"] = outputs["full_logits"]
    errors = {}
    for name, actual in comparisons.items():
        torch.testing.assert_close(actual, official, rtol=0, atol=0, msg=f"Baseline identity failed: {name}")
        errors[name] = (actual - official).abs().max().item()
    return errors


def train_models(host, models, train, args, identity, progress):
    optimizers = {name: torch.optim.Adam(model.adapter_parameters(), lr=args.lr) for name, model in models.items()}
    heads_path = args.output / "heads.pth"
    history = []
    if args.resume and heads_path.exists():
        state = torch.load(heads_path, map_location="cpu", weights_only=True)
        if state["config"] != identity or state["epoch"] != len(state["history"]):
            raise ValueError("Adapter checkpoint identity or epoch mismatch")
        history = state["history"]
        for name, model in models.items():
            model.load_adapter_state_dict(state["adapters"][name])
            optimizers[name].load_state_dict(state["optimizers"][name])
    for model in models.values():
        model.train()
    for epoch in range(len(history) + 1, args.epochs + 1):
        train.epoch = epoch
        loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                            generator=torch.Generator().manual_seed(SEED + epoch))
        totals = Counter()
        progress(stage="training", epoch=epoch, completed_epochs=epoch - 1, trained_images_this_epoch=0)
        for batch_index, batch in enumerate(loader):
            image, target = batch["image"].to(args.device), batch["mask"].to(args.device)
            with torch.no_grad():
                evidence = host.prepare(image, include_baseline=False)
            for name, model in models.items():
                opt = optimizers[name]
                opt.zero_grad(set_to_none=True)
                logits = model.apply_adapter(evidence)["logits"]
                loss = weighted_bce_iou(logits, target)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite {name} loss")
                loss.backward()
                opt.step()
                totals[name] += loss.item() * len(image)
                del loss, logits
            if (batch_index + 1) % 128 == 0:
                progress(trained_images_this_epoch=min(len(train), (batch_index + 1) * args.batch_size))
        mean_loss = {name: totals[name] / len(train) for name in models}
        history.append(mean_loss)
        state = {"config": identity, "epoch": epoch, "history": history,
                 "adapters": {name: model.adapter_state_dict() for name, model in models.items()},
                 "optimizers": {name: opt.state_dict() for name, opt in optimizers.items()}}
        partial = heads_path.with_suffix(".part")
        torch.save(state, partial)
        partial.replace(heads_path)
        progress(completed_epochs=epoch, trained_images_this_epoch=len(train), mean_training_loss=mean_loss)
        print(f"Epoch {epoch}/{args.epochs} {mean_loss}", flush=True)
    return history


def summarize(records):
    datasets, counts = {}, {}
    for ds in sorted({r["dataset"] for r in records}):
        rows = [r for r in records if r["dataset"] == ds]
        counts[ds] = len(rows)
        datasets[ds] = {}
        for name in MODELS:
            values = {}
            for key in SCORES:
                vals = [r[f"{name}_{key}"] for r in rows if r[f"{name}_{key}"] is not None]
                values[key] = sum(vals) / len(vals) if vals else None
            datasets[ds][name] = values
    macro = {}
    for name in MODELS:
        macro[name] = {}
        for key in SCORES:
            vals = [models[name][key] for models in datasets.values() if models[name][key] is not None]
            macro[name][key] = sum(vals) / len(vals) if vals else None
    pairs = ((ARMS[1], ARMS[0]), (ARMS[1], BASE), (ARMS[0], BASE),
             (ARMS[1], ARMS[1] + "_before_rgb"), (ARMS[0], ARMS[0] + "_before_rgb"))
    deltas = {f"{a}_minus_{b}": {key: macro[a][key] - macro[b][key] if macro[a][key] is not None else None
                                  for key in SCORES} for a, b in pairs}
    return {"counts": counts, "datasets": datasets, "macro": macro, "macro_deltas": deltas}


@torch.inference_mode()
def evaluate(host, models, test, args, overlap, progress):
    for model in models.values():
        model.eval()
    expected = {(r["dataset"], r["id"]) for r in test.records}
    excluded = {group["test_id"] for group in overlap["groups"]}
    seen, records = set(), []
    fields = ["dataset", "id", "known_train_overlap", "contour_pixels"]
    fields.extend(f"{name}_{key}" for name in MODELS for key in SCORES)
    csv_path = args.output / "per_image_metrics.csv"
    partial = csv_path.with_suffix(".csv.part")
    loader = DataLoader(test, shuffle=False, batch_size=args.eval_batch_size, num_workers=args.workers)
    progress(stage="evaluating", evaluated_images=0, test_pairs=len(test))
    with partial.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        for i, batch in enumerate(loader):
            image = batch["image"].to(args.device)
            evidence = host.prepare(image)
            logits = {BASE: evidence.base_logits}
            for name, model in models.items():
                outputs = model.apply_adapter(evidence)
                logits[name + "_before_rgb"] = outputs["full_logits"]
                logits[name] = outputs["logits"]
            for k, (ds, item, mask_path) in enumerate(zip(batch["dataset"], batch["id"], batch["mask_path"])):
                if (ds, item) not in expected or (ds, item) in seen:
                    raise ValueError(f"Unexpected test record {ds}/{item}")
                seen.add((ds, item))
                with Image.open(mask_path) as mask:
                    target = np.asarray(mask.convert("L"))
                band = contour_band(target > 128)
                n = int(band.sum())
                row = {"dataset": ds, "id": item, "known_train_overlap": int(item in excluded), "contour_pixels": n}
                for name, z in logits.items():
                    prediction = mask_at_gt(z[k:k+1], target.shape)
                    scores, _ = _score(prediction, target)
                    scores[BAND_MAE] = contour_mae(prediction, target, band) if n else None
                    row.update({f"{name}_{key}": value for key, value in scores.items()})
                writer.writerow(row)
                records.append(row)
            if i % 20 == 0 or len(records) == len(test):
                progress(evaluated_images=len(records))
    if seen != expected or len(records) != len(test) or not excluded <= {r["id"] for r in records}:
        raise ValueError("Test image or overlap coverage mismatch")
    partial.replace(csv_path)
    filtered = [r for r in records if not r["known_train_overlap"]]
    return {"all_test": summarize(records), "excluding_known_overlap": summarize(filtered)}


def run(args):
    from deploy.depthsam_transfer import ASSETS, DepthSAMTransfer, load_depthsam
    args.output = args.output.expanduser().resolve()
    if args.resume:
        if not (args.output / "config.json").is_file():
            raise FileNotFoundError("--resume requires an existing config.json")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        summary_path = args.output / "summary.json"
        if summary_path.exists():
            raise FileExistsError(f"Final report already exists: {summary_path}")
        state = {"phase": "depthsam-transfer", "status": "running", "device": args.device}
        def progress(**updated):
            state.update(updated)
            write_json(args.output / "progress.json", state)
        progress(stage="checking_inputs")
        try:
            seed_everything(SEED)
            train, test, overlap, geometry = datasets(args.manifest, data_root=getattr(args, "data_root", None))
            source = args.source.expanduser().resolve(strict=True)
            assets = json.loads(ASSETS.read_text())
            if (source / ".git").exists():
                revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
                if revision != assets["source_revision"]:
                    raise ValueError("Official DepthSAM checkout is at a different revision")
            # load_depthsam verifies the source package bytes and the full checkpoint.
            files = source_hashes(STUDY)
            for script in ("run_depthsam_transfer", "depthsam_transfer", "train_zoom_compensation",
                           "zoom_compensation", "zoom_branch_effects_core", "evaluate_zoom_branch_effects"):
                key = f"deploy/{script}.py"
                files[key] = sha256_file(STUDY / key)
            files["deploy/depthsam_assets.json"] = sha256_file(ASSETS)
            identity = {"official_source": assets["source_url"], "official_revision": assets["source_revision"],
                        "checkpoint_sha256": assets["checkpoint_sha256"], "manifest_sha256": MANIFEST_SHA,
                        "implementation_sha256": files, "seed": SEED, "epochs": args.epochs, "lr": args.lr,
                        "batch_size": args.batch_size, "input_size": SIZE, "arms": list(ARMS), "optimizer": "Adam",
                        "selection": "fixed final epoch", "loss": "weighted BCE + weighted IoU on final logits",
                        "input_protocol": "PIL RGB bilinear 512 x 512, [0,1]; ImageNet normalization in frozen host; "
                                          "shared deterministic study flips in training",
                        "test_protocol": "Bilinear logits to original GT; sigmoid; image min-max epsilon 1e-8; rounded "
                                         "uint8 PNG; PySODMetrics; equal image means within each dataset then equal "
                                         "dataset means; contour MAE within 3 native GT pixels of opposite class."}
            config = args.output / "config.json"
            if args.resume and json.loads(config.read_text()) != identity:
                raise ValueError("Run configuration, inputs or implementation changed; use a fresh output")
            if not args.resume:
                write_json(config, identity, create=True)
            progress(stage="loading_checkpoint")
            host = load_depthsam(source, args.checkpoint, args.device)
            models = {name: DepthSAMTransfer(host, mode=name).to(args.device).eval() for name in ARMS}
            models[ARMS[1]].load_adapter_state_dict(models[ARMS[0]].adapter_state_dict())
            params = parameter_counts(host, models)
            image = train[0]["image"][None].to(args.device)
            parity = initial_parity(host, models, image)
            progress(train_pairs=len(train), test_pairs=len(test), initial_parity_max_abs=parity)
            history = train_models(host, models, train, args, identity, progress)
            report = evaluate(host, models, test, args, overlap, progress)
            result = {"schema_version": 1, "phase": "depthsam-transfer", "status": "complete", "training": identity,
                      "parameters": params, "initial_parity_max_abs": parity, "mean_training_losses": history,
                      "measurement_environment": {k: version(k) for k in ("torch", "torchvision", "pysodmetrics", "numpy", "scipy")},
                      "evaluation_device": args.device, "evaluation_batch_size": args.eval_batch_size,
                      "data_root": str(train.root), "overlap_audit": overlap, "test_geometry": geometry, **report,
                      "artifacts_sha256": {name: sha256_file(args.output / name) for name in
                                           ("config.json", "heads.pth", "per_image_metrics.csv")}}
            write_json(summary_path, result)
            progress(status="complete", stage="complete")
            return result
        except Exception as exc:
            progress(status="failed", error=str(exc))
            raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--data-root", type=Path, help="Override the manifest data location with an identical, hash-verified copy")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--eval-batch-size", type=int, default=1)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--resume", action="store_true", help="Continue from the last completed epoch or retry evaluation.")
    args = p.parse_args()
    if min(args.epochs, args.batch_size, args.eval_batch_size) < 1 or args.workers < 0 or not (0 < args.lr < math.inf):
        p.error("Require positive epochs, batch sizes and finite lr, and nonnegative workers")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    result = run(args)
    print(json.dumps(result["all_test"]["macro"], indent=2))


if __name__ == "__main__":
    main()
