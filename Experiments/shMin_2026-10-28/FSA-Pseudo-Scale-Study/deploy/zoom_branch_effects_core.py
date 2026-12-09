"""Inference-only interventions on a trained model's final three-branch feature bank."""
import copy
import csv
import gc
import math
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from fsa_study.metrics import METRIC_PROTOCOL, official_metrics


TEACHER = "image_pyramid__mean"
MODEL_NAMES = (TEACHER, "native_conv__mean", "projection__mean")
CONDITIONS = ("all_main", "up_only", "down_only", "full")
METRICS = ("S", "wF", "MAE")
PER_IMAGE_ATOL = 1e-3
DATASET_MEAN_ABS_TOL = 1e-5
COMPARISONS = ("vs_all_main", "full_vs_condition")
COUNT_FIELDS = tuple(f"{key}_{comparison}" for comparison in COMPARISONS for key in
                     ("corrected", "harmed", "teacher_corrected", "eligible_teacher_fixes", "shared_fixes"))


def _condition_logits(model, image):
    """Yield each decoder output in turn, sharing the frozen feature bank."""
    if model.training or model.feature_mode != "last" or model.config["utilizer"] != "mean":
        raise ValueError("Branch effects require an eval-mode last-stage mean-fusion model")
    if model.input_mode == "image_pyramid":
        bank, = model.image_pyramid_banks(image)
    else:
        main, = model.projected_features(image)
        bank = model.generators[0](main)
    main, up, down = bank
    inputs = {"all_main": (main, main, main), "up_only": (main, up, main),
              "down_only": (main, main, down), "full": (main, up, down)}
    for name, branches in inputs.items():
        feature = model.utilizers[0](branches)
        prior, _ = model.prior([feature])
        logits, _ = model.last_decoder(feature, prior, image.shape[-2:])
        if not torch.isfinite(logits).all():
            raise FloatingPointError(f"Nonfinite {name} segmentation logits")
        yield name, logits
        del feature, prior, logits


def condition_logits(model, image):
    return dict(_condition_logits(model, image))


def _prediction_uint8(probability, shape):
    # Keep the operation order and uint8 truncation used by engine.evaluate_model.
    p = probability.float()
    p = p - p.amin(dim=(-2, -1), keepdim=True)
    p = p / (p.amax(dim=(-2, -1), keepdim=True) + 1e-8)
    p = F.interpolate(p, size=shape, mode="bilinear", align_corners=False)
    return (p[0, 0].cpu().numpy().clip(0, 1) * 255).astype(np.uint8)


def _predict_batch(model, images, target_shapes, device, microbatch_size):
    # Keep original weights on the host even if a transfer fails midway. The
    # temporary device copy is released before processing the next model.
    if device.type == "cuda":
        model = copy.deepcopy(model).to(device)
    predictions = {c: [] for c in CONDITIONS}
    for start in range(0, len(images), microbatch_size):
        chunk = images[start:start + microbatch_size].to(device)
        for condition, logits in _condition_logits(model, chunk):
            probability = logits.sigmoid()
            for i in range(len(chunk)):
                prediction = _prediction_uint8(probability[i:i + 1], target_shapes[start + i])
                predictions[condition].append(prediction)
            del logits, probability
        del chunk
    return predictions


def _cuda_oom(error):
    message = str(error).lower()
    if "cpuallocator" in message:
        return False
    return isinstance(error, torch.cuda.OutOfMemoryError) or any(text in message for text in (
        "cuda out of memory", "cuda error: out of memory", "cudaerrormemoryallocation",
        "cublas_status_alloc_failed", "cudnn_status_alloc_failed"))


def _paired_predictions(models, images, target_shapes, runtime, runtime_update):
    while True:
        device = torch.device(runtime["device"])
        size = runtime["microbatch_size"]
        predictions = {}
        try:
            for name in MODEL_NAMES:
                predictions[name] = _predict_batch(models[name], images, target_shapes, device, size)
        except RuntimeError as error:
            if device.type != "cuda" or not _cuda_oom(error):
                raise
            reason = str(error).splitlines()[0]
        else:
            for counts in runtime["successful_images"].values():
                for start in range(0, len(images), size):
                    length = min(size, len(images) - start)
                    counts[f"{device}/batch{length}"] += length
            return predictions

        # Recompute all models in this batch together, so paired pixel scores
        # always use a common backend and microbatch across the three models.
        del predictions
        gc.collect()
        if torch.cuda.is_initialized():
            try:
                torch.cuda.empty_cache()
            except RuntimeError as error:
                if not _cuda_oom(error):
                    raise
        next_device = "cpu" if size == 1 else str(device)
        fallback = {"model": name, "from_device": str(device), "from_microbatch_size": size,
                    "to_device": next_device, "to_microbatch_size": 1, "reason": reason}
        runtime["fallbacks"].append(fallback)
        runtime.update(device=next_device, microbatch_size=1)
        print(f"CUDA memory allocation failed during {name} inference or prediction resize "
              f"({device}, batch {size}): {reason}. Retrying on {next_device} with batch 1.", flush=True)
        if runtime_update is not None:
            runtime_update({"device": next_device, "microbatch_size": 1, "fallback": fallback})


def _score(prediction, target):
    from py_sod_metrics.utils import prepare_data
    p, gt = prepare_data(prediction, target)
    official = official_metrics()
    scores = {}
    for key, result_key in (("S", "sm"), ("wF", "wfm"), ("MAE", "mae")):
        metric = official[key]
        metric.step(p, gt, normalize=False)
        value = float(metric.get_results()[result_key])
        if not math.isfinite(value):
            raise FloatingPointError(f"Nonfinite {key} for branch intervention")
        scores[key] = value
    return scores, (p >= .5) == gt


def pixel_changes(before, after, teacher_before, teacher_after):
    """Inputs are binary correctness masks for the same image and same intervention."""
    fixed = ~before & after
    teacher_fixed = ~teacher_before & teacher_after
    eligible = teacher_fixed & ~before
    return {"corrected": int(fixed.sum()), "harmed": int((before & ~after).sum()),
            "teacher_corrected": int(teacher_fixed.sum()), "eligible_teacher_fixes": int(eligible.sum()),
            "shared_fixes": int((fixed & teacher_fixed).sum())}


def _with_rates(counts):
    for comparison in COMPARISONS:
        eligible = counts[f"eligible_teacher_fixes_{comparison}"]
        counts[f"shared_fix_rate_{comparison}"] = (
            counts[f"shared_fixes_{comparison}"] / eligible if eligible else None)
    return counts


@torch.inference_mode()
def measure_branch_effects(loader, models, reference_rows, sample_datasets, device, csv_path,
                           progress=None, *, runtime_update=None):
    """Write per-image paired results to a caller-owned staging directory, return summaries."""
    expected = {(dataset, identifier) for identifier, dataset in sample_datasets.items()}
    if not expected or set(models) != set(MODEL_NAMES) or set(reference_rows) != set(MODEL_NAMES):
        raise ValueError("Expected a nonempty test split and the teacher and both students")
    if any(set(rows) != expected for rows in reference_rows.values()):
        raise ValueError("Full-condition reference samples disagree with the test manifest")
    for model in models.values():
        model.cpu()
    runtime = {"device": str(torch.device(device)), "microbatch_size": getattr(loader, "batch_size", None) or 4,
               "fallbacks": [], "successful_images": {name: Counter() for name in MODEL_NAMES}}
    if runtime_update is not None:
        runtime_update({"device": runtime["device"], "microbatch_size": runtime["microbatch_size"]})
    seen = set()
    counts = Counter()
    totals = {name: {} for name in MODEL_NAMES}
    reproduction = {name: {} for name in MODEL_NAMES}
    fields = ("dataset", "id", "model", "condition", *METRICS, "pixels", "foreground_pixels",
              "all_main_wrong", *COUNT_FIELDS)
    with Path(csv_path).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for batch in loader:
            image = batch["image"]
            if any(len(batch[field]) != len(image) for field in ("dataset", "id", "mask_path")):
                raise ValueError("Branch evaluation batch does not identify every image")
            masks = []
            for path in batch["mask_path"]:
                with Image.open(path) as handle:
                    masks.append(np.asarray(handle.convert("L")) > 0)
            shapes = [mask.shape for mask in masks]
            predictions = _paired_predictions(models, image, shapes, runtime, runtime_update)
            for i, (ds, identifier, mask) in enumerate(zip(batch["dataset"], batch["id"], masks)):
                key = (ds, identifier)
                if key not in expected or key in seen:
                    raise ValueError(f"Unexpected or duplicate evaluation sample: {key}")
                seen.add(key)
                counts[ds] += 1
                target = mask.astype(np.uint8) * 255
                n_foreground = int(mask.sum())
                # Process the teacher first so only one student's correctness maps are live at a time.
                for name in MODEL_NAMES:
                    scores, correct = {}, {}
                    for c in CONDITIONS:
                        scores[c], correct[c] = _score(predictions[name][c][i], target)
                    if name == TEACHER:
                        teacher_correct = correct
                    audit = reproduction[name].setdefault(ds, {"sum_abs": Counter(), "max_abs": Counter()})
                    for k in METRICS:
                        delta = abs(scores["full"][k] - float(reference_rows[name][key][k]))
                        if not math.isfinite(delta) or delta > PER_IMAGE_ATOL:
                            raise ValueError(f"Full-condition reproduction failed for {name}/{key}/{k}: {delta}")
                        audit["max_abs"][k] = max(audit["max_abs"][k], delta)
                        audit["sum_abs"][k] += delta
                    dataset = totals[name].setdefault(ds, {c: Counter() for c in CONDITIONS})
                    for c in CONDITIONS:
                        values = dict(scores[c], pixels=int(mask.size), foreground_pixels=n_foreground,
                                      all_main_wrong=int((~correct["all_main"]).sum()))
                        for comparison, before, after in (("vs_all_main", "all_main", c),
                                                          ("full_vs_condition", c, "full")):
                            changes = pixel_changes(correct[before], correct[after],
                                                    teacher_correct[before], teacher_correct[after])
                            values.update({f"{k}_{comparison}": v for k, v in changes.items()})
                        writer.writerow(dict(dataset=ds, id=identifier, model=name, condition=c, **values))
                        dataset[c].update(values)
            if progress is not None:
                progress(len(seen), len(expected))
            del predictions
    if seen != expected:
        raise ValueError("Branch evaluation did not cover every reference sample")

    summary = {}
    for name in MODEL_NAMES:
        datasets = {}
        for ds, n in sorted(counts.items()):
            datasets[ds] = {}
            audit = reproduction[name][ds]
            audit["mean_abs"] = {k: val / n for k, val in audit.pop("sum_abs").items()}
            if max(audit["mean_abs"].values()) > DATASET_MEAN_ABS_TOL:
                raise ValueError(f"Full-condition dataset mean absolute error exceeded tolerance: {name}/{ds}")
            for c, total in totals[name][ds].items():
                values = dict(total, count=n)
                values.update({k: total[k] / n for k in METRICS})
                datasets[ds][c] = _with_rates(values)
        macro = {c: {k: sum(ds[c][k] for ds in datasets.values()) / len(datasets) for k in METRICS}
                 for c in CONDITIONS}
        macro_deltas = {f"{after}_minus_{before}": {k: macro[after][k] - macro[before][k] for k in METRICS}
                        for after, before in (("up_only", "all_main"), ("down_only", "all_main"),
                                              ("full", "up_only"), ("full", "down_only"), ("full", "all_main"))}
        summary[name] = {"datasets": datasets, "macro": macro, "macro_deltas": macro_deltas,
                         "full_reproduction": reproduction[name]}
    return {"conditions": list(CONDITIONS), "dataset_counts": dict(sorted(counts.items())),
            "models": summary, "metric_protocol": METRIC_PROTOCOL, "inference_runtime": runtime,
            "macro_delta_definition": "After minus before across equally weighted dataset means; "
                                      "positive favors after for S and wF, negative favors after for MAE.",
            "full_reproduction_tolerance": {"per_image_absolute": PER_IMAGE_ATOL,
                                            "per_dataset_mean_absolute": DATASET_MEAN_ABS_TOL},
            "pixel_protocol": {"threshold": "PySODMetrics prepared prediction >= 0.5, mask > 0",
                               "vs_all_main": "all_main to the named condition",
                               "full_vs_condition": "named condition to full",
                               "corrected": "wrong to right", "harmed": "right to wrong",
                               "teacher_corrected": "pixels corrected by the same teacher intervention",
                               "eligible_teacher_fixes": "teacher-corrected pixels the model also got wrong before",
                               "shared_fixes": "pixels both models corrected",
                               "shared_fix_rate": "shared_fixes / eligible_teacher_fixes, null for zero denominator",
                               "aggregation": "pixel counts summed per dataset; metric means weighted equally per image and then per dataset"}}
