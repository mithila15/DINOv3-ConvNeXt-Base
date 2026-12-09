# Collect a single-seed ConvNeXt follow-up on Windows PowerShell 5.1+.
[CmdletBinding()]
param(
    [switch]$StatusOnly,
    [switch]$DownloadOnly,
    [string]$Server = 'master@192.168.1.200',
    [string]$Destination,
    [string]$RunDir,
    [switch]$FixedBilinear,
    [switch]$DoubleUp,
    [switch]$SpatialFusion,
    [switch]$ZoomDistill
)
$ErrorActionPreference = 'Stop'
$Repo = 'sh-min/INS_COD'
$SpatialFusionDigest = 'b643f152f4bb447df34fb423349d31669c97c72f5c1972d26d21661070a51f75'
$ZoomDistillDigest = 'f3cdee0fec20bcf3e3116191b4743a4c888b9981f1b5c1d4af123c42ad54cc52'
if (@($FixedBilinear, $DoubleUp, $SpatialFusion, $ZoomDistill).Where({ $_.IsPresent }).Count -gt 1) {
    throw 'Choose only one of -FixedBilinear, -DoubleUp, -SpatialFusion and -ZoomDistill.'
}
if ($ZoomDistill) {
    $Phase = 'zoom-distill'
    $SourceDigest = $ZoomDistillDigest
    $ReleaseTitle = 'ConvNeXt three-scale zoom teacher distillation'
    $RunSummary = 'Two single-pass students, native spatial scales and same-resolution projections, trained with one frozen three-scale teacher at seed 3407. zoom_alignment.json records feature alignment by test dataset.'
} elseif ($SpatialFusion) {
    $Phase = 'dysample-spatial-fusion'
    $SourceDigest = "$SpatialFusionDigest,$ZoomDistillDigest"
    $ReleaseTitle = 'ConvNeXt spatial fusion of fixed bilinear 2x and 4x features'
    $RunSummary = 'One spatially weighted 2x and 4x bilinear fusion run with uniform initial weights at seed 3407.'
} elseif ($DoubleUp) {
    $Phase = 'dysample-double-up'
    # Accept the historical and current compatible sources for this control.
    $SourceDigest = "395f3d6ccc82c567936ef530850669c38716065b969d7266f354425dc59186e2,$SpatialFusionDigest,$ZoomDistillDigest"
    $ReleaseTitle = 'ConvNeXt fixed bilinear double-up experiment'
    $RunSummary = 'One fixed 2x and 4x bilinear upsampling run at seed 3407.'
} elseif ($FixedBilinear) {
    $Phase = 'dysample-bilinear'
    $Commit = '128512c2ea2c8ce2358e180bc4baabd99dd232e7'
    $SourceDigest = '293c98888ea94b198459cb469f1cc91c7dd4d5e5ef6857f583eb563d51ec048f'
    $ReleaseTitle = 'ConvNeXt fixed bilinear upsampling control'
    $RunSummary = 'One fixed bilinear upsampling control at seed 3407.'
} else {
    $Phase = 'dysample-ablation'
    $Commit = '040558104fd364b90d3813f3fc7ff17f6ded70d3'
    $SourceDigest = '6d9661dcced536ae2c64f6189f6294c7ad0f1ab1edd7ab504149145d0a51b580'
    $ReleaseTitle = 'ConvNeXt DySample branch ablations'
    $RunSummary = 'Two branch ablations at seed 3407.'
}
. (Join-Path $PSScriptRoot 'result_release.ps1')
if ($RunDir -and $RunDir -cnotmatch "^/home/master/mithila/INS_COD-$Phase\.[A-Za-z0-9]{6}\z") {
    throw "RunDir must be the absolute INS_COD-$Phase.XXXXXX work directory."
}
$ssh = Find-Executable 'ssh.exe' "$env:WINDIR\System32\OpenSSH\ssh.exe"
$mode = if ($StatusOnly) { 'status' } else { 'collect' }

$remote = @'
import fcntl, hashlib, json, math, os, re, subprocess, sys, tempfile
from pathlib import Path

base = Path("/home/master/mithila")
mode, phase, accepted_digests = sys.argv[1:4]
variants = {
    "dysample-ablation": {"dysample_no_up__mean", "dysample_no_down__mean"},
    "dysample-bilinear": {"bilinear_no_down__mean"},
    "dysample-double-up": {"bilinear_double_up__mean"},
    "dysample-spatial-fusion": {"bilinear_double_up__asff_uniform"},
    "zoom-distill": {"native_conv__mean", "projection__mean"},
}[phase]
run_count = len(variants)
counts = {"camo": 250, "chameleon": 76, "cod10k": 2026, "nc4k": 4121}
def require(ok, message):
    if not ok: raise SystemExit(message)
def load(path):
    return json.loads(path.read_text())
def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""): h.update(chunk)
    return h.hexdigest()

if len(sys.argv) > 4:
    root = Path(sys.argv[4])
else:
    pointer = base / ".cod-dysample5/latest-log"
    require(pointer.is_file(), f"Missing log pointer: {pointer}")
    log = Path(pointer.read_text().strip())
    root = log.parent.parent
    require(log == root / "results/run.log", f"Unexpected latest-log path: {log}")
require(root.parent == base and re.fullmatch(rf"INS_COD-{phase}\.[A-Za-z0-9]{{6}}", root.name)
        and root.resolve() == root and root.is_dir(),
        f"Expected a {phase} work directory, got {root}. Supply its exact path with -RunDir.")
plans = root/"results"/"plans"/phase
plan = load(plans/"plan.json")
jobs = plan.get("jobs", [])
require(plan.get("phase") == phase and plan.get("seeds") == [3407] and plan.get("run_count") == run_count
        and len(jobs) == run_count and {j.get("variant") for j in jobs} == variants
        and all(j.get("seed") == 3407 for j in jobs), "Unexpected plan, variants or seeds.")
pins = plan.get("execution_source_sha256", {})
require(hashlib.sha256(json.dumps(pins, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        in accepted_digests.split(","), f"This run's planned sources do not match the training revision for {phase}.")
board_path = plans/"leaderboard/leaderboard.json"
board = load(board_path) if board_path.is_file() else {}
progress = board.get("progress", {})
rows = board.get("runs", [])
def complete_row(r):
    coverage = r.get("benchmark_coverage", {})
    return (r.get("seed") == 3407 and r.get("status") == "complete"
            and all(r.get(k) is True for k in ("training_complete","evaluation_complete","profile_complete"))
            and coverage.get("complete") is True and coverage.get("observed_counts") == counts)
ready = (board.get("plan", {}).get("phase") == phase and len(rows) == run_count
         and {r.get("variant") for r in rows} == variants and all(complete_row(r) for r in rows)
         and all(progress.get(k) == run_count for k in ("total_runs","planned_runs","all_stages_complete","benchmark_complete"))
         and board.get("benchmark_coverage", {}).get("complete") is True)
out = dict(root=str(root), progress=progress, ready=ready, log=str(root/"results/run.log"))
if phase == "zoom-distill":
    teacher = load(root/"results/teacher_source.json")
    teacher_run = Path(teacher["checkpoint"]).parent
    if teacher["mode"] == "archived":
        stage = "Using archived teacher"
    else:
        require(teacher["mode"] == "train", "Unknown teacher preparation mode.")
        history = teacher_run/"history.jsonl"
        if (teacher_run/"status.json").is_file():
            stage = "Teacher training complete"
        elif history.is_file():
            lines = history.read_bytes().splitlines(keepends=True)
            epoch = next((json.loads(line)["epoch"] for line in reversed(lines) if line.endswith(b"\n")), 0)
            stage = f"Training three-scale teacher (completed epoch {epoch}/150)"
        else:
            stage = "Preparing three-scale teacher (epoch 1 pending)"
    report_path = root/"results/zoom_alignment.json"
    if report_path.is_file():
        report = load(report_path)
        teacher_sha = report.get("teacher_sha256", "")
        students = report.get("students", {})
        require(report.get("phase") == phase and report.get("status") == "complete"
                and re.fullmatch(r"[a-f0-9]{64}", teacher_sha)
                and report.get("dataset_counts") == counts and set(students) == variants
                and all(s.get("teacher_sha256") == teacher_sha
                        and re.fullmatch(r"[a-f0-9]{64}", s.get("checkpoint_sha256", ""))
                        and set(s.get("datasets", {})) == set(counts) for s in students.values()),
                "Unexpected zoom alignment report or incomplete dataset coverage.")
        for job in jobs:
            scores = students[job["variant"]]["datasets"]
            for name, values in scores.items():
                require(values.get("count") == counts[name]
                        and all(isinstance(values.get(k), (int, float)) and math.isfinite(values[k])
                                for k in ("up_cosine", "down_cosine")),
                        f"Missing alignment scores or unexpected image count: {job['variant']} {name}")
            run = root/"results/runs"/phase/(job["variant"]+"__seed3407")
            require(Path(job["run"]) == run, f"Unexpected planned output: {job['run']}")
            config = load(run/"config.json")
            metrics = load(run/"test/metrics.json")
            require(metrics.get("checkpoint_sha256") == students[job["variant"]]["checkpoint_sha256"],
                    f"Evaluation and alignment checkpoints disagree for {job['variant']}.")
            kd = config.get("feature_distillation", {})
            require(kd.get("checkpoint_sha256") == teacher_sha and kd.get("frozen") is True
                    and kd.get("inference_teacher") is False and kd.get("weight") == .1
                    and kd.get("input_scales") == [1., 1.5, .5],
                    f"Training and alignment teacher provenance disagree for {job['variant']}.")
        stage += "; alignment complete"
    else:
        if ready:
            stage += "; measuring student-to-teacher feature alignment"
        elif any((Path(j["run"])/"config.json").is_file() for j in jobs):
            stage += "; student runs in progress (see progress below)"
        out["ready"] = False
    out["stage"] = stage
if phase in ("dysample-double-up", "dysample-spatial-fusion", "zoom-distill"):
    revision_file = root/"results/training_commit.txt"
    require(revision_file.is_file(), f"Missing training revision: {revision_file}")
    commit = revision_file.read_text().strip()
    require(re.fullmatch(r"[0-9a-f]{40}", commit), "Invalid training revision.")
    out["commit"] = commit
if mode == "status" or not out["ready"]:
    print(json.dumps(out)); sys.exit()
for j in jobs:
    run = root / "results"/"runs"/phase/(j["variant"]+"__seed3407")
    require(Path(j["run"]) == run, f"Unexpected planned output: {j['run']}")
    for name in ("config.json","status.json","test/metrics.json","profile.json"):
        require((run/name).is_file() and (run/name).stat().st_size > 0, f"Missing {run/name}")
    actual = load(run/"config.json").get("source_sha256", {})
    require(all(actual.get(k) == h for k,h in pins.items()), f"Unexpected sources in {run}")
require((plans/"leaderboard/leaderboard.html").is_file(), "Missing HTML leaderboard.")
tag = f"cod-{phase}-seed3407-" + root.name.rsplit(".",1)[1]
archive = root/(tag+".tar.gz")
checksum = root/(archive.name+".sha256")
with (root/".collect-ablation.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    if not archive.exists():
        require(not checksum.exists(), f"Checksum exists without its archive: {checksum}")
        with tempfile.NamedTemporaryFile(dir=root, prefix=".archive.", suffix=".part") as stage:
            subprocess.run(["tar","--exclude=*.pth","--exclude=*.pt","--exclude=*.ckpt","--exclude=predictions",
                            "-C",str(root),"-czf",stage.name,"results"],check=True)
            os.link(stage.name,archive)
    sha = digest(archive)
    expected = sha+"  "+archive.name+"\n"
    if checksum.exists():
        require(checksum.read_text() == expected, "Existing server checksum differs from archive.")
    else:
        with tempfile.NamedTemporaryFile(dir=root, prefix=".sha.", mode="w") as stage:
            stage.write(expected); stage.flush(); os.link(stage.name, checksum)
out.update(tag=tag, sha256=sha)
print(json.dumps(out))
'@

$raw = $remote | & $ssh -T -o ConnectTimeout=15 $Server "python3 - $mode $Phase $SourceDigest $RunDir"
if ($LASTEXITCODE -ne 0) { throw 'Ubuntu result check failed. See the server message above.' }
$state = ($raw -join "`n") | ConvertFrom-Json
if ($DoubleUp -or $SpatialFusion -or $ZoomDistill) {
    $Commit = $state.commit
    if ($Commit -cnotmatch '^[a-f0-9]{40}\z') { throw 'Unexpected training revision from server.' }
}
Write-Host "Run: $($state.root)"
if ($ZoomDistill) { Write-Host "Stage: $($state.stage)" }
Write-Host "Progress: $($state.progress | ConvertTo-Json -Compress)  Ready: $($state.ready)"
Write-Host "Log: $($state.log)"
if ($StatusOnly) { return }
if (!$state.ready) { throw "The $Phase plan is incomplete. Check its progress and run log before collecting." }
Receive-StudyResult -State $state -Phase $Phase -Commit $Commit -Server $Server -Ssh $ssh -Repo $Repo `
    -Destination $Destination -DownloadOnly:$DownloadOnly -ReleaseTitle $ReleaseTitle `
    -ReleaseNotes "$RunSummary Four benchmark datasets. The attached archive contains metrics, logs and profiles. Standard COD10K scores include the seven acknowledged training overlaps."
