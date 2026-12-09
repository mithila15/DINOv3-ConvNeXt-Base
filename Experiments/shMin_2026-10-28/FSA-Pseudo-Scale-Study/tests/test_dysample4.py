"""Single-seed workflow and source-drift checks; no optimizer execution."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from plan_study import main as make_plan
from run_plan import execute_plan, read_plan
from run_study import build_parser
from fsa_study import execution_sources

HERE = Path(__file__).resolve().parents[1]
EXPECTED = ["single", "dysample__mean", "dysample__sk", "native_conv__sk"]


def prepare(tmp_path, extra=(), *, phase="dysample4"):
    make_plan(["--phase", phase, "--backbone", "convnext_tiny", "--feature-mode", "last",
               "--training-protocol", "full_train", "--manifest", str(tmp_path / "manifest.json"),
               "--output", str(tmp_path / "plan"), "--results", str(tmp_path / "runs"),
               "--random-init", *extra])
    return tmp_path / "plan/plan.json"


def test_default_plan_is_exactly_four_fresh_single_seed_jobs(tmp_path):
    path = prepare(tmp_path)
    plan = read_plan(path)
    assert plan["seeds"] == [3407] and plan["run_count"] == 4
    assert [j["variant"] for j in plan["jobs"]] == EXPECTED
    assert plan["execution_source_sha256"] == execution_sources.source_hashes(HERE)
    assert not (tmp_path / "runs").exists()
    for job in plan["jobs"]:
        args = build_parser().parse_args(job["train"][2:])
        assert (args.backbone, args.feature_mode, args.output_stride) == ("convnext_tiny", "last", 32)
        assert (args.epochs, args.batch_size, args.size, args.channels) == (150, 4, 384, 48)
        assert args.seed == 3407 and args.training_protocol == "full_train"
    assert execute_plan(path, dry_run=True, run_command=lambda *a, **k: pytest.fail("executed")) == 0


@pytest.mark.parametrize("seeds", [["3407", "42"], ["3407", "3407"], ["-1"], [str(2**32)]])
def test_low_level_seed_lists_are_explicit_and_validated(tmp_path, seeds):
    if seeds == ["3407", "42"]:
        plan = read_plan(prepare(tmp_path, ["--seeds", *seeds]))
        assert plan["run_count"] == 8 and plan["seeds"] == [3407, 42]
    else:
        with pytest.raises(SystemExit):
            prepare(tmp_path, ["--seeds", *seeds])
        assert not (tmp_path / "plan").exists()


@pytest.mark.parametrize("change", ["edit", "add", "delete"])
def test_source_snapshot_detects_changes_without_touching_outputs(tmp_path, change):
    root = tmp_path / "source"
    (root / "fsa_study").mkdir(parents=True)
    file = root / "fsa_study/engine.py"
    file.write_text("initial")
    plan = {"phase": "dysample4", "jobs": [], "execution_source_sha256": execution_sources.source_hashes(root)}
    if change == "edit":
        file.write_text("modified")
    elif change == "add":
        (root / "run_study.py").write_text("new")
    else:
        file.unlink()
    with pytest.raises(ValueError, match="sources changed"):
        execution_sources.verify_sources(plan, root)


@pytest.mark.parametrize("phase", ["dysample4", "dysample5", "dysample-ablation", "dysample-bilinear",
                                   "dysample-double-up", "dysample-spatial-fusion"])
def test_missing_snapshot_stops_before_any_command(tmp_path, phase):
    path = prepare(tmp_path, phase=phase)
    plan = json.loads(path.read_text())
    del plan["execution_source_sha256"]
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="requires a nonempty"):
        execute_plan(path, run_command=lambda *a, **k: pytest.fail("executed"))


def test_existing_run_with_other_sources_cannot_be_skipped_or_extended(tmp_path):
    path = prepare(tmp_path)
    run = Path(read_plan(path)["jobs"][0]["run"])
    run.mkdir(parents=True)
    config = run / "config.json"
    config.write_text(json.dumps({"source_sha256": {"fsa_study/engine.py": "old"}}))
    before = config.read_bytes()
    with pytest.raises(ValueError, match="different or unrecorded"):
        execute_plan(path, skip_completed=True, run_command=lambda *a, **k: pytest.fail("executed"))
    assert config.read_bytes() == before


def test_source_change_during_stage_stops_before_evaluation(tmp_path, monkeypatch):
    path = prepare(tmp_path)
    plan = read_plan(path)
    snapshot = dict(plan["execution_source_sha256"])
    monkeypatch.setattr(execution_sources, "source_hashes", lambda directory: dict(snapshot))
    calls = []
    def command(argv, **kwargs):
        calls.append(argv)
        if argv == plan["jobs"][0]["train"]:
            snapshot["fsa_study/engine.py"] = "changed during training"
        return SimpleNamespace(returncode=0)
    with pytest.raises(ValueError, match="sources changed"):
        execute_plan(path, run_command=command)
    assert len(calls) == 2  # Initial report and first training stage only.


def test_launcher_prepare_only_and_existing_output_protection(tmp_path):
    manifest, weights = tmp_path / "manifest.json", tmp_path / "weights.pth"
    manifest.write_text("{}")
    weights.write_bytes(b"fixture-not-a-real-model")
    output = tmp_path / "results with spaces"
    env = {**os.environ, "PY": sys.executable, "MANIFEST": str(manifest), "OUTPUT": str(output)}
    env.pop("SEED", None)
    cmd = ["bash", str(HERE / "launch_convnext_dysample4.sh"), "--prepare-only", str(weights)]
    first = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    plan = read_plan(output / "plans/dysample4/plan.json")
    assert plan["run_count"] == 4 and plan["seeds"] == [3407]
    assert all(not Path(j["run"]).exists() for j in plan["jobs"])
    second = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert second.returncode == 2 and "NEW directory" in second.stderr
    env["OUTPUT"] = str(tmp_path / "other")
    env["SEED"] = "3407 42"
    invalid = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert invalid.returncode == 2 and "one integer" in invalid.stderr
    assert not (tmp_path / "other").exists()


def test_main_plan_appends_only_projection_sk_and_supports_running_it_alone(tmp_path):
    manifest = tmp_path / "manifest.json"
    weights = tmp_path / "weights.pth"
    manifest.write_text("{}")
    weights.write_bytes(b"plan-only fixture")

    def launch(script, plan_name, *options):
        output = tmp_path / plan_name
        env = {**os.environ, "PY": sys.executable, "MANIFEST": str(manifest),
               "OUTPUT": str(output), "SEED": "3407"}
        subprocess.run(["bash", str(HERE / script), *options, "--prepare-only", str(weights)],
                       env=env, check=True, capture_output=True, text=True)
        assert not (output / "runs").exists()
        return read_plan(output / "plans" / plan_name / "plan.json")

    def portable_commands(job):
        # Compare the entire command lines, with only their run directories relocated.
        return [[arg.replace(job["run"], "/run") for arg in job[action]]
                for action in ("train", "evaluate", "profile")]

    old = launch("launch_convnext_dysample4.sh", "dysample4")
    main = launch("launch_convnext_dysample5.sh", "dysample5")
    standalone = launch("launch_convnext_dysample5.sh", "projection-sk", "--only-new")
    assert [job["variant"] for job in main["jobs"]] == [*EXPECTED, "projection__sk"]
    assert [portable_commands(job) for job in old["jobs"]] == [portable_commands(job) for job in main["jobs"][:4]]
    assert standalone["run_count"] == 1
    assert portable_commands(standalone["jobs"][0]) == portable_commands(main["jobs"][-1])
    assert old["execution_source_sha256"] == main["execution_source_sha256"] == standalone["execution_source_sha256"]
    for plan in (main, standalone):
        assert plan["seeds"] == [3407]
        assert plan["variant_count"] == plan["run_count"] == len(plan["jobs"])
        args = build_parser().parse_args(plan["jobs"][-1]["train"][2:])
        assert (args.generator, args.utilizer, args.backbone, args.feature_mode) == ("projection", "sk", "convnext_tiny", "last")
        assert (args.seed, args.output_stride, args.epochs, args.batch_size, args.size, args.training_protocol) == (
            3407, 32, 150, 4, 384, "full_train")


def test_branch_ablation_reuses_full_commands_with_one_generator_option_per_job(tmp_path):
    manifest, weights = tmp_path / "manifest.json", tmp_path / "weights.pth"
    manifest.write_text("{}")
    weights.write_bytes(b"plan-only fixture")
    env = {**os.environ, "PY": sys.executable, "MANIFEST": str(manifest), "SEED": "3407"}
    plans = {}
    for phase, options in (("dysample5", []), ("dysample-ablation", ["--branch-ablation"])):
        output = tmp_path / phase
        subprocess.run(["bash", str(HERE / "launch_convnext_dysample5.sh"), "--prepare-only", *options, str(weights)],
                       env={**env, "OUTPUT": str(output)}, check=True, capture_output=True)
        plans[phase] = read_plan(output / "plans" / phase / "plan.json")
        assert not (output / "runs").exists()

    main, ablation = plans["dysample5"], plans["dysample-ablation"]
    full = next(job for job in main["jobs"] if job["variant"] == "dysample__mean")
    assert ablation["run_count"] == ablation["variant_count"] == 2
    assert ablation["seeds"] == [3407]
    assert ablation["execution_source_sha256"] == main["execution_source_sha256"]
    for job, branch in zip(ablation["jobs"], ("up", "down"), strict=True):
        assert job["variant"] == f"dysample_no_{branch}__mean"
        for stage in ("train", "evaluate", "profile"):
            argv = [arg.replace(job["run"], full["run"]) for arg in job[stage]]
            if stage == "train":
                index = argv.index("--generator-options")
                assert json.loads(argv[index + 1]) == {"identity_branch": branch}
                del argv[index:index + 2]
            assert argv == full[stage]
