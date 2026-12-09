"""Fine-tune three ESCNet mask decoders on the same batches from one frozen encoder."""
import argparse
from collections import Counter
import contextlib
import csv
import fcntl
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
import sqlite3
import sys

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY))

from deploy.evaluate_zoom_branch_effects import MANIFEST_SHA, write_json
from deploy.zoom_branch_effects_core import _score
from fsa_study.benchmark import EXPECTED_TEST_COUNTS
from fsa_study.data import audit_geometry, load_manifest, sha256_file
from fsa_study.engine import seed_everything
from fsa_study.overlap import overlap_metadata
from fsa_study.training_protocol import OFFICIAL_TRAIN_COUNTS, validate_training_protocol

ARMS = ("native", "same_grid", "pseudo_scale")
READOUTS = ("official", *ARMS)
SCORES = ("S", "wF", "MAE")
SIZE = 416
PHASE = "escnet-transfer"
FIELDS = ("dataset", "id", "known_train_overlap", *(f"{name}_{metric}" for name in READOUTS for metric in SCORES))


class EscnetDataset:
    """Match upstream OpenCV decoding and bilinear resize; pair augmentations by sample and epoch."""
    def __init__(self, manifest, root, split, seed):
        self.records = [r for r in manifest["records"] if r["split"] == split]
        self.root, self.split, self.seed, self.epoch = root, split, seed, 0

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        r = self.records[index]
        image = cv2.imread(str(self.root / r["image"]), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot decode {r['image']}")
        shape = image.shape[:2]
        rgb = cv2.cvtColor(cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        mask_path = str(self.root / r["mask"])
        out = {"id": r["id"], "dataset": r["dataset"], "mask_path": mask_path}
        if self.split == "train":
            target = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if target is None or target.shape != shape:
                raise ValueError(f"Training pair geometry mismatch: {r['id']}")
            mask = cv2.resize(target, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
            rng = random.Random(f"{self.seed}:{self.epoch}:{r['id']}")
            if rng.random() < 0.5:
                rgb, mask = np.fliplr(rgb), np.fliplr(mask)
            if rng.random() < 0.2:
                rgb, mask = np.flipud(rgb), np.flipud(mask)
            out["mask"] = torch.from_numpy(mask.copy()).float().div_(255).unsqueeze(0)
        out["image"] = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float().div_(255)
        return out


def load_data(path, root, seed):
    manifest, root = load_manifest(path, data_root=root, verify_files=True)
    validate_training_protocol(manifest, "full_train")
    if manifest["content_sha256"] != MANIFEST_SHA:
        raise ValueError("Expected the archived full-4040 training manifest")
    train = EscnetDataset(manifest, root, "train", seed)
    test = EscnetDataset(manifest, root, "test", seed)
    overlap = overlap_metadata(manifest)
    if (Counter(r["dataset"] for r in train.records) != OFFICIAL_TRAIN_COUNTS or
            Counter(r["dataset"] for r in test.records) != EXPECTED_TEST_COUNTS or
            overlap["affected_test_count"] != 7):
        raise ValueError("Unexpected train/test/overlap coverage")
    geometry = audit_geometry(manifest, root, "test", "resize-prediction-to-gt")
    geometry.pop("protocol", None)  # ESCNet's prediction rule is recorded in config.
    return train, test, overlap, geometry


def normalized(image, device):
    x = image.to(device)
    return (x - x.new_tensor([.485, .456, .406])[None, :, None, None]) / x.new_tensor([.229, .224, .225])[None, :, None, None]


def semantic_loss(predictions, target):
    """Official ESCNet StructureLoss and deep supervision weights; the edge branch is frozen."""
    loss = 0
    for logits, weight in zip(predictions, (.5, .7, .9, 1.1), strict=True):
        z = F.interpolate(logits, size=target.shape[-2:], mode="bilinear", align_corners=False)
        bce = F.binary_cross_entropy_with_logits(z, target, reduction="none").mean(dim=(2, 3))
        pred = z.sigmoid()
        intersection = (pred * target).sum(dim=(2, 3))
        union = (pred + target).sum(dim=(2, 3)) - intersection
        loss = loss + weight * (bce + 1 - (intersection + 1e-6) / (union + 1e-6)).mean()
    return loss


def mask_at_gt(logit, shape):
    """Published test.py: threshold first, resize to GT, then ToPILImage truncates to uint8."""
    if not torch.isfinite(logit).all():
        raise FloatingPointError("Nonfinite ESCNet prediction")
    mask = (logit.float().sigmoid() >= .5).float()
    resized = F.interpolate(mask, size=shape, mode="bilinear", align_corners=True)
    return resized[0, 0].mul(255).to(torch.uint8).cpu().numpy()


def parameter_counts(host, models):
    if any(p.requires_grad for p in host.parameters()):
        raise ValueError("The official backbone, alignment, edge and reference decoder must be frozen")
    total = sum(p.numel() for p in host.parameters())
    mask = sum(p.numel() for p in host.mask_decoder.parameters())
    counts = {"official": {"total": total, "trainable": 0, "frozen": total}}
    for name, model in models.items():
        decoder = sum(p.numel() for p in model.decoder.parameters())
        head = sum(p.numel() for p in model.parameters())
        if mask != decoder or any(not p.requires_grad for p in model.parameters()):
            raise ValueError(f"{name} must train the entire mask decoder and its optional adapter")
        counts[name] = {"total": total - mask + head, "trainable": head, "frozen": total - mask,
                        "mask_decoder": decoder, "added": head - mask}
    if (counts["native"]["added"] != 0 or counts["pseudo_scale"]["added"] <= 0
            or counts["same_grid"] != counts["pseudo_scale"]):
        raise ValueError("Control and pseudo-scale heads must have matched positive additional capacity")
    return counts


@torch.no_grad()
def parity(host, models, image, shared_features):
    evidence = shared_features(host, image)
    _, reference = host(image)
    errors = {}
    for name, head in models.items():
        head.eval()
        errors[name] = 0.0
        for actual, official in zip(head(evidence), reference, strict=True):
            torch.testing.assert_close(actual, official, atol=0, rtol=0, msg=f"{name} differs from official at initialization")
            errors[name] = max(errors[name], (actual - official).abs().max().item())
    return errors


def save_state(path, data):
    tmp = path.with_suffix(path.suffix + ".part")
    torch.save(data, tmp)
    tmp.replace(path)


def train_models(host, models, train, args, identity, shared_features, progress):
    optimizers = {name: torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1.5e-4)
                  for name, head in models.items()}
    state_path = args.output / ".training-state.pth"
    heads_path = args.output / "heads.pth"
    history = []
    if heads_path.is_file():
        state = torch.load(heads_path, map_location="cpu", weights_only=True)
        if state["config"] != identity or len(state["history"]) != args.epochs:
            raise ValueError("Final heads do not match this experiment")
        for name, model in models.items():
            model.load_state_dict(state["arms"][name])
        return state["history"]
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        if state["config"] != identity:
            raise ValueError("Training checkpoint does not match this experiment")
        history = state["history"]
        for name, model in models.items():
            model.load_state_dict(state["arms"][name])
            optimizers[name].load_state_dict(state["optimizers"][name])
        del state
    for head in models.values():
        head.train()
    for epoch in range(len(history) + 1, args.epochs + 1):
        train.epoch = epoch
        seed_everything(args.seed + epoch)
        loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                            generator=torch.Generator().manual_seed(args.seed + epoch))
        totals, n = Counter(), 0
        progress(stage="training", epoch=epoch, completed_epochs=epoch - 1, trained_images_this_epoch=0)
        for batch_index, batch in enumerate(loader):
            x = normalized(batch["image"], args.device)
            target = batch["mask"].to(args.device)
            with torch.no_grad():
                evidence = shared_features(host, x)
            for name, head in models.items():
                optimizer = optimizers[name]
                optimizer.zero_grad(set_to_none=True)
                loss = semantic_loss(head(evidence), target)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite {name} training loss")
                loss.backward()
                optimizer.step()
                totals[name] += loss.item() * len(x)
                del loss
            n += len(x)
            if batch_index % 32 == 0:
                progress(trained_images_this_epoch=n)
        history.append({name: totals[name] / n for name in models})
        checkpoint = {"config": identity, "history": history, "arms": {k: m.state_dict() for k, m in models.items()}}
        if epoch == args.epochs:
            save_state(heads_path, checkpoint)
            state_path.unlink(missing_ok=True)
        else:
            checkpoint["optimizers"] = {k: opt.state_dict() for k, opt in optimizers.items()}
            save_state(state_path, checkpoint)
        progress(completed_epochs=epoch, trained_images_this_epoch=n, mean_training_loss=history[-1])
        print(f"Epoch {epoch}/{args.epochs} {history[-1]}", flush=True)
    return history


def summarize(records):
    counts = Counter(r["dataset"] for r in records)
    by_ds = {}
    for ds in sorted(counts):
        selected = [r for r in records if r["dataset"] == ds]
        by_ds[ds] = {name: {key: sum(r[f"{name}_{key}"] for r in selected) / len(selected) for key in SCORES}
                     for name in READOUTS}
    macro = {name: {key: sum(ds[name][key] for ds in by_ds.values()) / len(by_ds) for key in SCORES} for name in READOUTS}
    pairs = (("pseudo_scale", "same_grid"), ("pseudo_scale", "native"), ("same_grid", "native"),
             ("native", "official"), ("pseudo_scale", "official"))
    deltas = {f"{a}_minus_{b}": {k: macro[a][k] - macro[b][k] for k in SCORES} for a, b in pairs}
    return {"counts": dict(counts), "datasets": by_ds, "macro": macro, "macro_deltas": deltas}


@torch.inference_mode()
def evaluate(host, models, test, args, overlap, heads_sha, shared_features, progress):
    for head in models.values():
        head.eval()
    excluded = {item["test_id"] for item in overlap["groups"]}
    expected = {r["id"]: r["dataset"] for r in test.records}
    if not excluded <= expected.keys() or len(expected) != len(test):
        raise ValueError("Unexpected test IDs")
    # SQLite commits complete image rows atomically. A retry skips already scored image IDs.
    with contextlib.closing(sqlite3.connect(args.output / ".evaluation.sqlite")) as db:
        cache_key = json.dumps({"heads_sha256": heads_sha, "batch_size": args.eval_batch_size, "device": args.device,
                                "torch": str(torch.__version__), "pysodmetrics": version("pysodmetrics")}, sort_keys=True)
        db.execute("CREATE TABLE IF NOT EXISTS model (fingerprint TEXT PRIMARY KEY)")
        db.execute("CREATE TABLE IF NOT EXISTS scores (id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        stored = db.execute("SELECT fingerprint FROM model").fetchall()
        if stored and stored != [(cache_key,)]:
            raise ValueError("Evaluation cache and current model/scoring settings have different identities")
        if not stored:
            db.execute("INSERT INTO model VALUES (?)", (cache_key,))
            db.commit()
        seen = {key for (key,) in db.execute("SELECT id FROM scores")}
        if not seen <= expected.keys():
            raise ValueError("Evaluation cache includes unexpected test IDs")
        remaining = Subset(test, [i for i, r in enumerate(test.records) if r["id"] not in seen])
        loader = DataLoader(remaining, batch_size=args.eval_batch_size, num_workers=args.workers)
        done = len(seen)
        progress(stage="evaluating", completed_epochs=args.epochs, epoch=args.epochs, evaluated_images=done)
        for batch_index, batch in enumerate(loader):
            x = normalized(batch["image"], args.device)
            evidence = shared_features(host, x)
            native_features = [evidence.image, evidence.x1, evidence.x2, evidence.x3, evidence.x4]
            logits = {"official": host.mask_decoder(native_features, evidence.edge)[-1]}
            logits.update({name: head(evidence)[-1] for name, head in models.items()})
            for k, (ds, key, path) in enumerate(zip(batch["dataset"], batch["id"], batch["mask_path"], strict=True)):
                target = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if target is None:
                    raise ValueError(f"Unreadable test target {path}")
                row = {"dataset": ds, "id": key, "known_train_overlap": int(key in excluded)}
                for name, z in logits.items():
                    scores, _ = _score(mask_at_gt(z[k:k+1], target.shape), target)
                    row.update({f"{name}_{m}": scores[m] for m in SCORES})
                db.execute("INSERT INTO scores VALUES (?, ?)", (key, json.dumps(row, allow_nan=False)))
                done += 1
            if batch_index % 16 == 0 or done == len(test):
                db.commit()
                progress(evaluated_images=done)
        records = [json.loads(s) for (s,) in db.execute("SELECT payload FROM scores ORDER BY id")]
    if ({r["id"]: r["dataset"] for r in records} != expected or
            {r["id"] for r in records if r["known_train_overlap"]} != excluded):
        raise ValueError("Evaluated IDs do not match the test split or overlap audit")
    csv_path = args.output / "per_image_metrics.csv"
    tmp = csv_path.with_suffix(".csv.part")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(csv_path)
    return {"all_test": summarize(records), "excluding_known_overlap": summarize([r for r in records if not r["known_train_overlap"]])}


def run(args):
    from deploy.escnet_transfer import build_arm, build_official, shared_features
    from deploy.prepare_escnet_assets import SOURCE_REVISION, CHECKPOINT_SHA256
    args.output = args.output.expanduser().resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    paths = ("deploy/run_escnet_transfer.py", "deploy/escnet_transfer.py", "deploy/prepare_escnet_assets.py",
             "deploy/zoom_branch_effects_core.py", "deploy/evaluate_zoom_branch_effects.py", "fsa_study/benchmark.py",
             "fsa_study/data.py", "fsa_study/engine.py", "fsa_study/metrics.py",
             "fsa_study/generators.py", "fsa_study/utilizers.py", "fsa_study/overlap.py", "fsa_study/training_protocol.py")
    identity = {"phase": PHASE, "official_revision": SOURCE_REVISION, "checkpoint_sha256": CHECKPOINT_SHA256,
                "manifest_sha256": MANIFEST_SHA, "implementation_sha256": {path: sha256_file(STUDY / path) for path in paths},
                "seed": args.seed, "epochs": args.epochs, "input_size": SIZE, "batch_size": args.batch_size, "lr": args.lr,
                "optimizer": "AdamW, fixed LR, weight decay 0.00015", "selection": "fixed final epoch",
                "arms": list(ARMS), "readouts": list(READOUTS), "trainable": "mask decoder in all arms; optional x4 mask-only adapter",
                "input_protocol": "OpenCV RGB/linear resize 416, ToTensor and ImageNet normalize; shared seeded H/V flips in training",
                "loss": "official 4 mask logits with weights .5/.7/.9/1.1; BCE + soft IoU (eps 1e-6)",
                "test_protocol": "official final sigmoid >=0.5, then bilinear align_corners=True resize to original GT, "
                                 "ToPILImage uint8 truncation; PySODMetrics per-image S/wF/MAE; equal-weight four-dataset macro"}
    with (args.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = args.output / "config.json"
        if config.exists():
            if json.loads(config.read_text()) != identity:
                raise ValueError("Stored run configuration differs; use a new output directory")
        else:
            write_json(config, identity, create=True)
        progress_path = args.output / "progress.json"
        state = {"phase": PHASE, "status": "running", "device": args.device}
        def progress(**values):
            state.update(values)
            write_json(progress_path, state)

        summary = args.output / "summary.json"
        if summary.is_file():
            result = json.loads(summary.read_text())
            if result["training"] != identity or result["status"] != "complete":
                raise ValueError("Existing summary does not match this run")
            for name, digest in result["artifacts_sha256"].items():
                if sha256_file(args.output / name) != digest:
                    raise ValueError(f"Completed artifact changed: {name}")
            progress(status="complete", stage="complete", completed_epochs=args.epochs, epoch=args.epochs,
                     test_pairs=sum(result["all_test"]["counts"].values()), evaluated_images=sum(result["all_test"]["counts"].values()))
            return result
        progress(stage="checking_inputs")
        try:
            torch.set_float32_matmul_precision("high")  # upstream config.precisionHigh
            seed_everything(args.seed)
            train, test, overlap, geometry = load_data(args.manifest, args.data_root, args.seed)
            progress(stage="loading_checkpoint", train_pairs=len(train), test_pairs=len(test))
            host = build_official(args.source, args.checkpoint).eval()
            models = {name: build_arm(host, name, seed=args.seed).to(args.device) for name in ARMS}
            host.to(args.device)
            params = parameter_counts(host, models)
            x = normalized(train[0]["image"].unsqueeze(0), args.device)
            errors = parity(host, models, x, shared_features)
            progress(initial_parity_max_abs=errors, parameters=params)
            history = train_models(host, models, train, args, identity, shared_features, progress)
            heads_sha = sha256_file(args.output / "heads.pth")
            report = evaluate(host, models, test, args, overlap, heads_sha, shared_features, progress)
            result = {"schema_version": 1, "phase": PHASE, "status": "complete", "training": identity,
                      "parameters": params, "initial_parity_max_abs": errors, "mean_training_losses": history,
                      "final_adapter_gain": {name: float(head.adapter.gain.detach().cpu()) for name, head in models.items()
                                             if head.adapter is not None},
                      "evaluation_device": args.device, "evaluation_batch_size": args.eval_batch_size,
                      "measurement_environment": {p: version(p) for p in ("torch", "torchvision", "pysodmetrics", "numpy", "scipy")},
                      "data_root": str(test.root), "overlap_audit": overlap, "test_geometry": geometry, **report,
                      "artifacts_sha256": {"heads.pth": heads_sha, "per_image_metrics.csv": sha256_file(args.output / "per_image_metrics.csv"),
                                           "config.json": sha256_file(config)}}
            write_json(summary, result)
            progress(status="complete", stage="complete")
            return result
        except Exception as exc:
            progress(status="failed", error=str(exc))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "checkpoint", "manifest", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, choices=(3407,), default=3407)
    parser.add_argument("--lr", type=float, default=1e-5)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.eval_batch_size) < 1 or args.workers < 0 or not 0 < args.lr < math.inf:
        parser.error("Expected positive epochs/batch sizes/finite learning rate and nonnegative workers")
    cv2.setNumThreads(0)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    result = run(args)
    print(json.dumps(result["all_test"]["macro"], indent=2))


if __name__ == "__main__":
    main()
