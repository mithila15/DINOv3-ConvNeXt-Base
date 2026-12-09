"""Verify the single-seed enlargement experiments share the same training protocol."""
import os
from pathlib import Path
import subprocess
import sys

from run_plan import read_plan
from run_study import build_parser


def test_bilinear_launchers_match_learned_up_only(tmp_path):
    launcher = Path(__file__).resolve().parents[1] / "launch_convnext_dysample5.sh"
    manifest, weights = tmp_path / "manifest.json", tmp_path / "weights.pth"
    manifest.write_text("{}")
    weights.write_bytes(b"preparation only")
    env = {**os.environ, "PY": sys.executable, "MANIFEST": str(manifest), "SEED": "3407"}

    def plan(phase, option):
        output = tmp_path / phase
        subprocess.run(["bash", str(launcher), option, "--prepare-only", str(weights)],
                       env={**env, "OUTPUT": str(output)}, check=True, capture_output=True)
        assert not (output / "runs").exists()
        return read_plan(output / "plans" / phase / "plan.json")

    learned = plan("dysample-ablation", "--branch-ablation")
    learned_job = next(j for j in learned["jobs"] if j["variant"] == "dysample_no_down__mean")
    parser = build_parser()
    learned_args = vars(parser.parse_args(learned_job["train"][2:]))
    for key in ("generator", "generator_options", "output"):
        learned_args.pop(key)
    assert learned_args.pop("utilizer") == "mean"
    for phase, switch, generator, utilizer in (
        ("dysample-bilinear", "--fixed-bilinear", "bilinear_no_down", "mean"),
        ("dysample-double-up", "--double-up", "bilinear_double_up", "mean"),
        ("dysample-spatial-fusion", "--spatial-fusion", "bilinear_double_up", "asff_uniform"),
    ):
        fixed = plan(phase, switch)
        job, = fixed["jobs"]
        assert fixed["phase"] == phase and fixed["run_count"] == 1
        assert (job["variant"], job["seed"]) == (f"{generator}__{utilizer}", 3407)
        assert fixed["execution_source_sha256"] == learned["execution_source_sha256"]
        fixed_args = vars(parser.parse_args(job["train"][2:]))
        assert fixed_args.pop("generator") == generator
        assert fixed_args.pop("utilizer") == utilizer
        assert not fixed_args.pop("generator_options")
        fixed_args.pop("output")
        assert fixed_args == learned_args
        for stage in ("evaluate", "profile"):
            assert [arg.replace(job["run"], learned_job["run"]) for arg in job[stage]] == learned_job[stage]
