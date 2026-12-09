#!/usr/bin/env bash
# Prepare one frozen RGB-pyramid teacher and two single-forward students.
set -euo pipefail
study=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
py=${PY:-/home/master/mithila/INS_COD/.venv/fsa-study-clean/bin/python}
manifest=${MANIFEST:-"$study/results/priority8-full4040-fixed-20261101_200834/manifest.json"}
base=${ZOOM_BASE:-/home/master/mithila}
prepare_only=0
if [[ ${1:-} == --prepare-only ]]; then prepare_only=1; shift; fi
if [[ $# != 1 || ${SEED:-3407} != 3407 ]]; then
    echo 'Usage: bash launch_convnext_zoom_distill.sh [--prepare-only] /absolute/convnext_tiny-983f1562.pth (seed 3407)' >&2
    exit 2
fi
weights=$1
for file in "$py" "$manifest" "$weights"; do
    [[ $file == /* && -s $file ]] || { echo "Missing absolute input file: $file" >&2; exit 2; }
done
stamp=$(TZ=Asia/Seoul date +%Y%m%d_%H%M%S)
out=${OUTPUT:-"$study/results/convnext-zoom-distill-os32-seed3407-$stamp"}
[[ $out == /* ]] || { echo 'OUTPUT must be an absolute new directory' >&2; exit 2; }
resolve=("$py" "$study/deploy/resolve_zoom_teacher.py" --base "$base")
if [[ -n ${ZOOM_TEACHER:-} ]]; then resolve+=(--checkpoint "$ZOOM_TEACHER"); fi
archived=$("${resolve[@]}")
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out"

common=(--seeds 3407 --backbone convnext_tiny --feature-mode last --output-stride 32
        --training-protocol full_train --manifest "$manifest" --backbone-weights "$weights"
        --python "$py" --device "${DEVICE:-cuda:0}" --size 384 --channels 48
        --epochs 150 --batch-size 4 --workers 2 --test-geometry resize-prediction-to-gt)
plan_phase() {
    local phase=$1
    shift
    "$py" "$study/plan_study.py" --phase "$phase" "${common[@]}" "$@" \
        --output "$out/plans/$phase" --results "$out/runs/$phase"
}
if [[ -n $archived ]]; then
    mode=archived
    mkdir -- "$out/reference"
    teacher="$out/reference/teacher.pth"
    cp --reflink=auto -- "$archived" "$teacher"
    # Validate the actual snapshot that the students will read.
    "$py" "$study/deploy/resolve_zoom_teacher.py" --base "$base" --checkpoint "$teacher" >/dev/null
    sha256sum -- "$teacher" > "$out/reference/teacher.sha256"
else
    mode=train
    plan_phase zoom-teacher
    teacher="$out/runs/zoom-teacher/image_pyramid__mean__seed3407/best.pth"
fi
"$py" - "$out/teacher_source.json" "$mode" "$teacher" "$archived" <<'PY'
import json
from pathlib import Path
import sys

path, mode, checkpoint, source = sys.argv[1:]
Path(path).write_text(json.dumps({"mode": mode, "checkpoint": checkpoint, "source": source or None},
                                 indent=2) + "\n")
PY
plan_phase zoom-distill --distill-teacher "$teacher" --distill-weight 0.1
students="$out/plans/zoom-distill"
runner="$students/run_pipeline.sh"
{
    printf '#!/usr/bin/env bash\nset -euo pipefail\n'
    if [[ $mode == train ]]; then
        printf 'bash %q\n' "$out/plans/zoom-teacher/run_all.sh"
    else
        printf 'sha256sum -c %q\n' "$out/reference/teacher.sha256"
    fi
    printf 'bash %q\n' "$students/run_all.sh"
    printf '%q ' "$py" "$study/evaluate_zoom_alignment.py" --plan "$students/plan.json" --output "$out/zoom_alignment.json"
    printf '\n'
} > "$runner"
printf 'Teacher: %s (%s)\nResult root: %s\nLeaderboard: %s\n' "$teacher" "$mode" "$out" "$students/leaderboard/leaderboard.html"
if (( prepare_only )); then
    printf 'Commands only; start with: bash %q\n' "$runner"
    exit 0
fi
PYTHONUNBUFFERED=1 bash "$runner" 2>&1 | tee "$out/run.log"
