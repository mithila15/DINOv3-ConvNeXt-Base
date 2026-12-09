#!/usr/bin/env bash
# One seed for the main comparison or a selected follow-up plan.
set -euo pipefail
STUDY=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PY=${PY:-/home/master/mithila/INS_COD/.venv/fsa-study-clean/bin/python}
MANIFEST=${MANIFEST:-"$STUDY/results/priority8-full4040-fixed-20261101_200834/manifest.json"}
SEED=${SEED:-3407}
PREPARE_ONLY=0
PLAN_NAME=dysample5
PLAN_ARGS=(--phase dysample5)
# The four-case launcher supplies this argument for its original schedule.
if [[ ${1:-} == --original-four ]]; then
    PLAN_NAME=dysample4
    PLAN_ARGS=(--phase dysample4)
    shift
fi
while [[ ${1:-} == --* ]]; do
    case "$1" in
        --prepare-only) PREPARE_ONLY=1 ;;
        --branch-ablation)
            [[ $PLAN_NAME == dysample5 ]] || { echo '--branch-ablation requires its own plan' >&2; exit 2; }
            PLAN_NAME=dysample-ablation
            PLAN_ARGS=(--phase "$PLAN_NAME") ;;
        --fixed-bilinear)
            [[ $PLAN_NAME == dysample5 ]] || { echo '--fixed-bilinear requires its own plan' >&2; exit 2; }
            PLAN_NAME=dysample-bilinear
            PLAN_ARGS=(--phase "$PLAN_NAME") ;;
        --double-up|--spatial-fusion)
            [[ $PLAN_NAME == dysample5 ]] || { echo "$1 requires its own plan" >&2; exit 2; }
            PLAN_NAME="dysample-${1#--}"
            PLAN_ARGS=(--phase "$PLAN_NAME") ;;
        --only-new)
            [[ $PLAN_NAME == dysample5 ]] || { echo '--only-new requires the five-case launcher' >&2; exit 2; }
            PLAN_NAME=projection-sk
            PLAN_ARGS=(--phase selected --generator projection --utilizer sk --pin-sources) ;;
        *) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
    esac
    shift
done
if [[ $# != 1 || $1 != /* ]]; then
    printf '%s\n' 'Usage: bash launch_convnext_dysample5.sh [--prepare-only] [--branch-ablation|--fixed-bilinear|--double-up|--spatial-fusion|--only-new] /absolute/path/to/convnext_tiny-983f1562.pth' >&2
    exit 2
fi
WEIGHTS=$1
if [[ ! $SEED =~ ^[0-9]+$ ]]; then
    printf '%s\n' 'SEED must be one integer, not a list.' >&2
    exit 2
fi
for INPUT in "$PY" "$MANIFEST" "$WEIGHTS"; do
    if [[ $INPUT != /* || ! -s $INPUT ]]; then
        printf 'Required absolute input file missing: %s\n' "$INPUT" >&2
        exit 2
    fi
done
STAMP=$(TZ=Asia/Seoul date +%Y%m%d_%H%M%S)
OUTPUT=${OUTPUT:-"$STUDY/results/convnext-$PLAN_NAME-os32-seed$SEED-$STAMP"}
if [[ $OUTPUT != /* || -e $OUTPUT ]]; then
    printf 'OUTPUT must be an absolute NEW directory: %s\n' "$OUTPUT" >&2
    exit 2
fi
PLAN_DIR="$OUTPUT/plans/$PLAN_NAME"
"$PY" "$STUDY/plan_study.py" \
    "${PLAN_ARGS[@]}" --seeds "$SEED" --backbone convnext_tiny --feature-mode last \
    --output-stride 32 --training-protocol full_train --manifest "$MANIFEST" \
    --backbone-weights "$WEIGHTS" --python "$PY" --device "${DEVICE:-cuda:0}" \
    --size 384 --channels 48 --epochs 150 --batch-size 4 --workers 2 \
    --test-geometry resize-prediction-to-gt \
    --output "$PLAN_DIR" --results "$OUTPUT/runs/$PLAN_NAME"
printf 'Result root: %s\n' "$OUTPUT"
printf 'Leaderboard: %s\n' "$PLAN_DIR/leaderboard/leaderboard.html"
if (( PREPARE_ONLY )); then
    printf 'Commands only; start with: bash %q\n' "$PLAN_DIR/run_all.sh"
    exit 0
fi
PYTHONUNBUFFERED=1 bash "$PLAN_DIR/run_all.sh" 2>&1 | tee "$OUTPUT/run.log"
