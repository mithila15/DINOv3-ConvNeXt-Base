#!/usr/bin/env bash
set -euo pipefail
archive=${1:?Pass the absolute source archive path}
revision=${2:?Pass the full experiment commit}
mode=${3:-branch-effects}
[[ $archive == /* && $revision =~ ^[0-9a-f]{40}$ ]] || { echo 'Invalid source archive or revision.' >&2; exit 2; }
base="$(dirname -- "$archive")/mithila"
state="$base/.cod-dysample5"
source_run="$base/INS_COD-zoom-distill.pckPOC"
rel=Experiments/shMin_2026-10-28/FSA-Pseudo-Scale-Study
case "$mode" in
    branch-effects)
        entry=deploy/evaluate_zoom_branch_effects.py
        inputs=(results/zoom_alignment.json results/reference/teacher.pth
            results/runs/zoom-distill/{projection,native_conv}__mean__seed3407/best.pth)
        ;;
    compensation)
        entry=deploy/train_zoom_compensation.py
        native=results/runs/zoom-distill/native_conv__mean__seed3407
        inputs=(results/training_commit.txt "$native"/{best.pth,config.json,manifest.json}
            "$native"/test/{metrics.json,per_image_metrics.csv})
        ;;
    *) echo "Unknown zoom experiment: $mode" >&2; exit 2 ;;
esac
mkdir -p -- "$state"
exec 9>"$state/seed3407-cuda0.lock"
if ! flock -n 9; then
    echo 'GPU 0 is already in use by a study runner.' >&2
    exit 1
fi
for f in results/plans/zoom-distill/plan.json "${inputs[@]}"; do
    [[ -s "$source_run/$f" ]] || { echo "Missing pckPOC input: $source_run/$f" >&2; exit 1; }
done
# Reuse the environment recorded in both original evaluation commands.
py=$(python3 - "$source_run/results/plans/zoom-distill/plan.json" "$base" <<'PY'
import json, sys
from pathlib import Path
plan = json.loads(Path(sys.argv[1]).read_text())
base = Path(sys.argv[2])
interpreters = {job["evaluate"][0] for job in plan["jobs"]}
allowed = {str(base / name / "bin/python") for name in
           ("INS_COD/.venv/fsa-study-clean", "venv", ".venvs/cod-dysample5")}
if len(interpreters) != 1 or not interpreters <= allowed:
    raise SystemExit("Could not identify the original pckPOC evaluation environment.")
print(interpreters.pop())
PY
)
[[ -x "$py" ]] || { echo "Missing original evaluation Python: $py" >&2; exit 1; }

work=$(mktemp -d "$base/INS_COD-zoom-$mode.XXXXXX")
python3 - "$archive" "$work" <<'PY'
import sys
from zipfile import ZipFile
with ZipFile(sys.argv[1]) as archive:
    archive.extractall(sys.argv[2], (n for n in archive.namelist() if "/results/" not in n))
PY
cd -- "$work/$rel"
results="$work/results"
[[ -f "$entry" ]] || { echo "Missing archived runner: $entry" >&2; exit 1; }
if [[ $mode == compensation ]]; then
    # Training creates results/ itself and refuses an existing output directory.
    receipts="$work"
    printf '%s\n' "$revision" > "$work/training_commit.txt"
else
    mkdir -- "$results"
    receipts="$results"
    printf '%s\n' "$revision" > "$results/evaluation_commit.txt"
fi
# The detached runner inherits the GPU lock (fd 9). Its exit receipt distinguishes a failed run from a live one.
nohup bash -c '
    receipts=$1
    shift
    if command -v nvidia-smi >/dev/null; then
        echo "GPU memory at launch (name, free MiB, total MiB)"
        timeout 5 nvidia-smi --query-gpu=name,memory.free,memory.total --format=csv,noheader,nounits || true
    fi
    PYTHONUNBUFFERED=1 "$@"
    code=$?
    printf "%s\n" "$code" > "$receipts/runner.exit.tmp" && mv -- "$receipts/runner.exit.tmp" "$receipts/runner.exit"
    exit "$code"
' "zoom-$mode" "$receipts" "$py" "$entry" --source-run "$source_run" --output "$results" --device cuda:0 \
    </dev/null >"$receipts/run.log" 2>&1 &
pid=$!
printf '%s\n' "$pid" > "$receipts/runner.pid"
pointer=$(mktemp "$state/.$mode.XXXXXX")
printf '%s\n' "$work" > "$pointer"
mv -- "$pointer" "$state/latest-zoom-$mode"
printf 'Started zoom-%s runner PID %s\nRun: %s\nLog: %s\n' "$mode" "$pid" "$work" "$receipts/run.log"
