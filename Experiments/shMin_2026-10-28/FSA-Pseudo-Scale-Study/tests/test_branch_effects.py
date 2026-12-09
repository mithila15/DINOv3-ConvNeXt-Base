import csv
from collections import Counter

import numpy as np
from PIL import Image
import pytest
import torch

from deploy import zoom_branch_effects_core as effects
from fsa_study.engine import evaluate_model
from fsa_study.model import StudyModel


@pytest.mark.parametrize(("generator", "input_mode", "encoder_calls"), [
    ("identity", "image_pyramid", 3), ("projection", "single", 1), ("native_conv", "single", 1)])
@torch.inference_mode()
def test_frozen_cached_bank_matches_intervening_on_original_forward(generator, input_mode, encoder_calls):
    model = StudyModel(backbone="convnext_tiny", feature_mode="last", channels=8, generator=generator,
                       utilizer="mean", input_mode=input_mode, seed=3407).eval()
    x = torch.rand(2, 3, 64, 64)
    calls = []
    hook = model.encoder.register_forward_hook(lambda *args: calls.append(1))
    outputs = effects.condition_logits(model, x)
    hook.remove()
    assert len(calls) == encoder_calls
    for name, indices in zip(effects.CONDITIONS, [(0, 0, 0), (0, 1, 0), (0, 0, 2), (0, 1, 2)]):
        def replace_input(module, args):
            bank, = args
            return ([bank[i] for i in indices],)
        hook = model.utilizers[0].register_forward_pre_hook(replace_input)
        expected = model(x)["logits"]
        hook.remove()
        torch.testing.assert_close(outputs[name], expected, rtol=0, atol=0)


def test_student_credit_only_on_teacher_fixes_with_initial_student_error():
    boolean = lambda values: np.array(values, dtype=bool)
    changes = effects.pixel_changes(boolean([0, 1, 0, 0, 1]), boolean([1, 1, 0, 1, 0]),
                                   boolean([0, 0, 0, 1, 1]), boolean([1, 1, 1, 1, 1]))
    assert changes == {"corrected": 2, "harmed": 1, "teacher_corrected": 3,
                       "eligible_teacher_fixes": 2, "shared_fixes": 1}


def test_benchmark_binary_threshold_uses_prepared_prediction():
    # On this narrow uint8 range the reference's per-image min-max is material.
    p = np.array([[40, 41], [42, 43]], dtype=np.uint8)
    gt = np.full_like(p, 255)
    _, correct = effects._score(p, gt)
    np.testing.assert_array_equal(correct, [[False, False], [True, True]])


@pytest.mark.parametrize("gpu_batch_one_fits", [True, False])
def test_oom_retries_paired_models_and_persists_working_mode(monkeypatch, gpu_batch_one_fits):
    calls = []
    def predict(model, images, shapes, device, size):
        calls.append((model, str(device), size))
        if device.type == "cuda":
            if size > 1 and model == "native_conv__mean":
                raise RuntimeError("CUDA error: out of memory")
            if size == 1 and model == "projection__mean" and not gpu_batch_one_fits:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 32 MiB")
        return (str(device), size)

    monkeypatch.setattr(effects, "_predict_batch", predict)
    models = {n: n for n in effects.MODEL_NAMES}
    state = {"device": "cuda:0", "microbatch_size": 4, "fallbacks": [],
             "successful_images": {n: Counter() for n in models}}
    updates = []
    predictions = effects._paired_predictions(models, range(4), [], state, updates.append)
    device = "cuda:0" if gpu_batch_one_fits else "cpu"
    assert set(predictions.values()) == {(device, 1)}
    assert calls[:2] == [(n, "cuda:0", 4) for n in effects.MODEL_NAMES[:2]]
    assert calls[2:5] == [(n, "cuda:0", 1) for n in effects.MODEL_NAMES]
    assert [v["device"] for v in updates] == (["cuda:0"] if gpu_batch_one_fits else ["cuda:0", "cpu"])
    assert [v["fallback"] for v in updates] == state["fallbacks"]
    calls.clear()
    effects._paired_predictions(models, range(2), [], state, updates.append)
    assert calls == [(n, device, 1) for n in effects.MODEL_NAMES]
    assert state["successful_images"] == {n: {f"{device}/batch1": 6} for n in models}


@pytest.mark.parametrize(("device", "error"), [
    ("cuda:0", RuntimeError("CUDA error: device-side assert triggered")),
    ("cpu", torch.OutOfMemoryError("DefaultCPUAllocator: can't allocate memory"))])
def test_other_failures_are_reported_without_fallback(monkeypatch, device, error):
    def fail(*args):
        raise error
    monkeypatch.setattr(effects, "_predict_batch", fail)
    models = {n: n for n in effects.MODEL_NAMES}
    state = {"device": device, "microbatch_size": 4, "fallbacks": []}
    with pytest.raises(RuntimeError) as caught:
        effects._paired_predictions(models, range(4), [], state, None)
    assert caught.value is error and state["fallbacks"] == []


def test_evaluation_covers_all_cases_and_reproduces_previous_scores(tmp_path):
    x = torch.rand(2, 3, 64, 64, generator=torch.Generator().manual_seed(6))
    models = {name: StudyModel(backbone="convnext_tiny", feature_mode="last", channels=8, seed=3407,
                               generator="identity" if name == effects.TEACHER else name.split("__")[0],
                               input_mode="image_pyramid" if name == effects.TEACHER else "single",
                               utilizer="mean").eval() for name in effects.MODEL_NAMES}
    mask_paths = []
    for i in range(2):
        mask = ((np.indices((37+i, 62+i)).sum(axis=0) % 17) > 6).astype(np.uint8) * 255
        path = tmp_path / f"{i}.png"
        Image.fromarray(mask).save(path)
        mask_paths.append(str(path))
    loader = [{"image": x, "dataset": ["a", "b"], "id": ["a1", "b1"], "mask_path": mask_paths}]
    references = {}
    for name, model in models.items():
        prior = tmp_path / name
        evaluate_model(model, loader, "cpu", official=True, output=prior, save_predictions=False)
        with (prior / "per_image_metrics.csv").open() as stream:
            references[name] = {(r["dataset"], r["id"]): r for r in csv.DictReader(stream)}
    csv_path = tmp_path / "rows.csv"
    progress = []
    samples = {"a1": "a", "b1": "b"}
    report = effects.measure_branch_effects(loader, models, references, samples, "cpu", csv_path,
                                            lambda n, total: progress.append((n, total)))
    assert progress == [(2, 2)] and report["dataset_counts"] == {"a": 1, "b": 1}
    with csv_path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len({(r["model"], r["id"], r["condition"]) for r in rows}) == len(rows) == 24
    for model_name, model_report in report["models"].items():
        for after, before in (("up_only", "all_main"), ("down_only", "all_main"),
                              ("full", "up_only"), ("full", "down_only"), ("full", "all_main")):
            delta = model_report["macro_deltas"][f"{after}_minus_{before}"]
            for metric in effects.METRICS:
                expected = np.mean([v[after][metric] - v[before][metric]
                                    for v in model_report["datasets"].values()])
                assert delta[metric] == pytest.approx(expected)
        for dataset, by_case in model_report["datasets"].items():
            assert by_case["all_main"]["shared_fix_rate_vs_all_main"] is None
            assert by_case["full"]["harmed_full_vs_condition"] == 0
            assert set(model_report["full_reproduction"][dataset]["max_abs"].values()) == {0.0}
            row = by_case["up_only"]
            assert row["shared_fixes_full_vs_condition"] <= row["eligible_teacher_fixes_full_vs_condition"]
            if model_name == effects.TEACHER:
                assert row["shared_fixes_vs_all_main"] == row["corrected_vs_all_main"]
    references[effects.TEACHER][("a", "a1")]["wF"] = -1
    with pytest.raises(ValueError, match="Full-condition reproduction failed"):
        effects.measure_branch_effects(loader, models, references, samples, "cpu", tmp_path / "bad.csv")
    references[effects.TEACHER].pop(("a", "a1"))
    with pytest.raises(ValueError, match="reference samples"):
        effects.measure_branch_effects(loader, models, references, samples, "cpu", tmp_path / "missing.csv")
