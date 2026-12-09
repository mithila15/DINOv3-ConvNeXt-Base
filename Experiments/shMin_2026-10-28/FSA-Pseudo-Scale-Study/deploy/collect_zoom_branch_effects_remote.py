"""Server-side status and archive checks for zoom diagnostics and adapter runs."""
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

BASE = Path("/home/master/mithila")
COUNTS = {"camo": 250, "chameleon": 76, "cod10k": 2026, "nc4k": 4121}
CONDITIONS = ["all_main", "up_only", "down_only", "full"]
# Checkpoint identities in the release's zoom_alignment.json.
CHECKPOINTS = {
    "image_pyramid__mean": "7f179f33cfcef34c3eec7d4736d4b06fb298fcd24a7cf8c4cc2678ce40c8c9e7",
    "native_conv__mean": "be2b4ecbbbaa2e0a0f025272669980743d8d9032a2463211801c896177fa1c4c",
    "projection__mean": "dfc855c95df1b61ba7baacfed573a52253c935761eb7f2870a82ab545df85bac",
}
CSV_NAME = "per_image_branch_effects.csv"
ADAPTER_ARTIFACTS = ("config.json", "per_image_metrics.csv", "heads.pth")


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def validate_receipt(results, revision):
    report = json.loads((results / "branch_effects.json").read_text())
    require(report.get("phase") == "zoom-branch-effects" and report.get("status") == "complete"
            and report.get("evaluation_commit") == revision and report.get("source_run_id") == "pckPOC"
            and report.get("source_run") == str(BASE / "INS_COD-zoom-distill.pckPOC")
            and report.get("training_commit") == "1434e24a5b1e4f1bf89753b9acc466c4eecb8928"
            and report.get("manifest_sha256") == "af2cd10f1a6db6f8c474493c751e860c40009025b35a6cc53d9baaa7f5f9aa7f"
            and report.get("checkpoint_sha256") == CHECKPOINTS and report.get("conditions") == CONDITIONS
            and report.get("dataset_counts") == COUNTS,
            "Unexpected evaluation receipt, checkpoint identities or split.")
    path = results / CSV_NAME
    require(path.is_file() and report.get("artifacts") == {CSV_NAME: digest(path)},
            "Missing or mismatched per-image branch diagnostic.")
    # Every evaluated image must have one row for every model and condition.
    tags = {(model, condition): 1 << i for i, (model, condition) in
            enumerate((m, c) for m in CHECKPOINTS for c in CONDITIONS)}
    seen = {name: {} for name in COUNTS}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            tag = tags.get((row["model"], row["condition"]))
            ids = seen.get(row["dataset"])
            image_id = row["id"]
            require(tag is not None and ids is not None and image_id, "Unexpected CSV model, condition or image.")
            previous = ids.get(image_id, 0)
            require(not previous & tag, "Duplicate CSV image/model/condition.")
            ids[image_id] = previous | tag
    complete = sum(tags.values())
    for name, ids in seen.items():
        require(len(ids) == COUNTS[name] and all(bits == complete for bits in ids.values()),
                f"Incomplete CSV coverage for {name}.")


def validate_adapter_run(results, phase):
    report = json.loads((results / "summary.json").read_text())
    config = json.loads((results / "config.json").read_text())
    require(report["phase"] == phase and report["status"] == "complete"
            and report["training"] == config and config["seed"] == 3407
            and report["all_test"]["counts"] == COUNTS
            and report["excluding_known_overlap"]["counts"] == {**COUNTS, "cod10k": COUNTS["cod10k"] - 7},
            f"Unexpected {phase} receipt or test coverage.")
    if phase == "depthsam-transfer":
        require(config["official_revision"] == "87138fd39b4ce214b88b1c0f588884014400c39f"
                and config["checkpoint_sha256"] == "201245b075f532ff4c42a569ae97ea4616837e4fb1227b478c294dd2baf1a045"
                and config["arms"] == ["same_grid", "pseudo_scale"], "Unexpected DepthSAM model or transfer conditions.")
    elif phase == "escnet-transfer":
        require(config["official_revision"] == "14d16160c23a36f29a8cf23cc193d058ddf9c810"
                and config["checkpoint_sha256"] == "4d2d57a61f51d70aad197270dfb68e58e739381d8122e380d7ad8659420bce1f"
                and config["arms"] == ["native", "same_grid", "pseudo_scale"] and config["epochs"] == 20,
                "Unexpected ESCNet model or transfer conditions.")
    else:
        require(report["checkpoint_sha256"] == config["checkpoint_sha256"] == CHECKPOINTS["native_conv__mean"],
                "Unexpected compensation student checkpoint.")
    for name in ADAPTER_ARTIFACTS:
        path = results / name
        require(path.is_file() and digest(path) == report["artifacts_sha256"].get(name),
                f"Missing or mismatched {phase} artifact: {name}")


def pack(root, phase, files):
    tag = f"cod-{phase}-seed3407-" + root.suffix[1:]
    archive = root / (tag + ".tar.gz")
    checksum = root / (archive.name + ".sha256")
    with (root / ".collect.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not archive.exists():
            require(not checksum.exists(), "Existing checksum has no archive.")
            with tempfile.NamedTemporaryFile(dir=root, prefix=".archive.") as tmp:
                subprocess.run(["tar", "-C", str(root), "-czf", tmp.name, "--", *files], check=True)
                os.link(tmp.name, archive)
        elif phase != "zoom-branch-effects":
            subprocess.run(["tar", "-C", str(root), "--compare", "-zf", str(archive), "--", *files],
                           check=True, stdout=sys.stderr)
        sha = digest(archive)
        expected = f"{sha}  {archive.name}\n"
        if checksum.exists():
            require(checksum.read_text() == expected, "Existing checksum differs from the server archive.")
        else:
            with tempfile.NamedTemporaryFile(dir=root, mode="w", prefix=".checksum.") as tmp:
                tmp.write(expected)
                tmp.flush()
                os.link(tmp.name, checksum)
    return {"tag": tag, "sha256": sha}


def main(mode, run_dir=None):
    prefix, _, mode = mode.rpartition("-")
    phases = {"": "zoom-branch-effects", "compensation": "zoom-compensation", "depthsam": "depthsam-transfer",
              "escnet": "escnet-transfer"}
    require(prefix in phases and mode in ("status", "collect"), "Unknown collection mode.")
    phase = phases[prefix]
    adapter_run = phase != "zoom-branch-effects"
    pointer = BASE / ".cod-dysample5" / f"latest-{phase}"
    require(run_dir or pointer.is_file(), f"No {phase} run found. Supply its directory with -RunDir.")
    root = Path(run_dir or pointer.read_text().strip())
    require(root.parent == BASE and root.resolve() == root and root.is_dir()
            and re.fullmatch(rf"INS_COD-{phase}\.[A-Za-z0-9]{{6}}", root.name),
            f"Unexpected evaluation work directory: {root}")
    results = root / "results"
    receipts = root if adapter_run else results
    commit_file = "training_commit.txt" if adapter_run else "evaluation_commit.txt"
    revision = (receipts / commit_file).read_text().strip()
    require(re.fullmatch(r"[0-9a-f]{40}", revision), "Missing run revision.")
    progress_file = results / "progress.json"
    progress = json.loads(progress_file.read_text()) if progress_file.is_file() else {}
    status = progress.get("status", "starting")
    total = sum(COUNTS.values())
    completed = progress.get("evaluated_images" if adapter_run else "completed_images", 0)
    total_field = "test_pairs" if adapter_run else "total_images"
    require(isinstance(completed, int) and 0 <= completed <= total
            and progress.get(total_field, total) == total, "Unexpected image counts in progress file.")
    exit_file = receipts / "runner.exit"
    stage = {"starting": "Starting", "running": progress.get("stage", "Evaluating frozen checkpoints"),
             "complete": "Finalizing evaluation"}.get(status, status)
    activity = f"ESCNet {progress.get('stage', 'setup')}" if phase == "escnet-transfer" else "Evaluation"
    if status == "failed":
        stage = f"{activity} failed: {progress.get('error', 'see run.log')}"
    ready = False
    if exit_file.is_file():
        code = exit_file.read_text().strip()
        if code != "0":
            stage = f"{activity} failed (exit {code}): {progress.get('error', 'see run.log')}"
        else:
            require(status == "complete" and completed == total, "Runner exited without complete image coverage.")
            if adapter_run:
                validate_adapter_run(results, phase)
            else:
                validate_receipt(results, revision)
            ready, stage = True, "Complete"
    elif status != "failed":
        pid = (receipts / "runner.pid").read_text().strip()
        require(pid.isdigit(), "Missing runner PID.")
        runner_workdir = Path("/proc") / pid / "cwd"
        if root not in runner_workdir.resolve().parents and not exit_file.is_file():
            stage = "Runner stopped before writing an exit receipt; see run.log"
    out = dict(root=str(root), commit=revision, stage=stage, ready=ready, completed_images=completed,
               total_images=total, log=str(receipts / "run.log"))
    if phase == "escnet-transfer":
        out["progress"] = progress
        if not ready and (not progress or "failed" in stage.lower()) and (root / "run.log").is_file():
            with (root / "run.log").open("rb") as log:
                end = log.seek(0, os.SEEK_END)
                log.seek(max(0, end - 4096))
                out["log_tail"] = log.read().decode(errors="replace").strip().splitlines()[-4:]
    if ready and mode == "collect":
        if adapter_run:
            files = ["results/" + name for name in ("summary.json", "progress.json", *ADAPTER_ARTIFACTS)]
            files += ["training_commit.txt", "run.log", "runner.exit"]
        else:
            files = ["results/" + name for name in
                     ("branch_effects.json", CSV_NAME, "progress.json", commit_file, "run.log", "runner.exit")]
        out.update(pack(root, phase, files))
    print(json.dumps(out))


if __name__ == "__main__":
    main(*sys.argv[1:])
