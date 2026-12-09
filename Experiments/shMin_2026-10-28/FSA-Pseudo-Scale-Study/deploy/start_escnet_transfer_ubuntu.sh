#!/usr/bin/env bash
set -euo pipefail

rel=Experiments/shMin_2026-10-28/FSA-Pseudo-Scale-Study
manifest=results/priority8-full4040-fixed-20261101_200834/manifest.json
if [[ ${1:-} == --resume-latest ]]; then
    base="$HOME/mithila"
    pointer="$base/.cod-dysample5/latest-escnet-transfer"
    [[ -s $pointer ]] || { echo 'No previous ESCNet run to resume.' >&2; exit 2; }
    work=$(cat -- "$pointer")
    [[ ${work%/*} == "$base" && $work == "$(realpath -e -- "$work")" ]] ||
        { echo 'Invalid ESCNet run pointer.' >&2; exit 2; }
    set -- --resume "$work"
fi
if [[ ${1:?Pass the source archive or --resume} == --resume ]]; then
    work=$(realpath -e -- "${2:?Pass the existing work directory}")
    [[ $(basename -- "$work") =~ ^INS_COD-escnet-transfer\.[a-zA-Z0-9]{6}$ && -s $work/training_commit.txt ]] ||
        { echo 'Invalid ESCNet run directory.' >&2; exit 2; }
    base=$(dirname -- "$work")
    if [[ -f $work/runner.exit && $(cat "$work/runner.exit") == 0 ]]; then
        printf 'ESCNet already completed in %s\n' "$work"
        exit 0
    fi
else
    archive=${1:?Pass the source archive}
    revision=${2:?Pass the full revision}
    [[ $archive == /* && $revision =~ ^[0-9a-f]{40}$ ]] || { echo 'Invalid archive path or revision.' >&2; exit 2; }
    base="$(dirname -- "$archive")/mithila"
fi

state="$base/.cod-dysample5"
assets="$state/escnet-assets"
mkdir -p -- "$assets"
exec 9>"$state/seed3407-cuda0.lock"
flock -n 9 || { echo 'GPU 0 is already reserved by a study. Check -StatusOnly.' >&2; exit 1; }
py=''
for candidate in "$base/INS_COD/.venv/fsa-study-clean/bin/python" "$base/.venvs/cod-dysample5/bin/python" "$base/venv/bin/python"; do
    if [[ -x $candidate ]] && "$candidate" -c 'import cv2, py_sod_metrics, timm, torch, torchvision; assert torch.cuda.is_available()'; then
        py=$candidate
        break
    fi
done
[[ -n $py ]] || { echo 'Cannot find a study Python environment with CUDA.' >&2; exit 1; }

if [[ $1 != --resume ]]; then
    work=$(mktemp -d "$base/INS_COD-escnet-transfer.XXXXXX")
    python3 - "$archive" "$revision" "$work" "$rel" "$manifest" <<'PY'
import json, sys, zipfile
from pathlib import Path
archive, revision, work, study, manifest = sys.argv[1:]
with zipfile.ZipFile(archive) as z:
    if z.comment.decode() != revision:
        raise SystemExit("Source archive does not match the requested revision.")
    wanted = f"{study}/{manifest}"
    data = Path(json.loads(z.read(wanted))["data_root"])
    if not data.is_dir():
        raise SystemExit(f"Dataset directory missing: {data}")
    z.extractall(work, [n for n in z.namelist() if n == wanted or "/results/" not in n])
Path(work, "training_commit.txt").write_text(revision + "\n")
PY
else
    # Preserve older logs across restarts; the active attempt writes its own exit receipt.
    rm -f -- "$work/runner.exit"
fi

cd -- "$work/$rel"
nohup bash -c '
    set -euo pipefail
    py=$1; work=$2; assets=$3; manifest=$4
    finish() {
        code=$?
        printf "%s\n" "$code" > "$work/runner.exit.tmp"
        mv -- "$work/runner.exit.tmp" "$work/runner.exit"
    }
    trap finish EXIT
    printf "\nESCNet start %s\n" "$(date -u -Is)"
    export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
    overlay="$assets/deps-$("$py" -c "import sys; print(sys.implementation.cache_tag)")"
    export PYTHONPATH="$overlay${PYTHONPATH:+:$PYTHONPATH}"
    if ! "$py" -c "import einops, kornia.filters, kornia_rs" 2>/dev/null; then
        installer_path=$PYTHONPATH
        if ! "$py" -m pip --version >/dev/null 2>&1; then
            # Run pip from its universal wheel using the selected CUDA interpreter.
            wheel="$assets/pip-25.3-py3-none-any.whl"
            digest=9655943313a94722b7774661c21049070f6bbb0a1516bf02f7c8d5d9201514cd
            if ! printf "%s  %s\n" "$digest" "$wheel" | sha256sum --check --status 2>/dev/null; then
                url="https://files.pythonhosted.org/packages/44/3c/d717024885424591d5376220b5e836c2d5293ce2011523c9de23ff7bf068/pip-25.3-py3-none-any.whl"
                curl --fail --location --retry 3 --output "$wheel.part" "$url"
                printf "%s  %s\n" "$digest" "$wheel.part" | sha256sum --check --status
                mv -- "$wheel.part" "$wheel"
            fi
            installer_path="$wheel:$installer_path"
        fi
        PYTHONPATH="$installer_path" "$py" -m pip install --disable-pip-version-check --no-deps --only-binary=:all: --upgrade --target "$overlay" einops==0.8.2 kornia==0.8.1 kornia_rs==0.1.9
        "$py" -c "import einops, kornia.filters, kornia_rs"
    fi
    "$py" deploy/prepare_escnet_assets.py "$assets"
    "$py" deploy/run_escnet_transfer.py --source "$assets/ESCNet" --checkpoint "$assets/best-model-retrain.pth" \
        --manifest "$manifest" --output "$work/results" --device cuda:0 --epochs 20 --batch-size 4 --seed 3407
' escnet-transfer "$py" "$work" "$assets" "$manifest" </dev/null >>"$work/run.log" 2>&1 &
pid=$!
printf '%s\n' "$pid" > "$work/runner.pid"
pointer=$(mktemp "$state/.escnet.XXXXXX")
printf '%s\n' "$work" > "$pointer"
mv -- "$pointer" "$state/latest-escnet-transfer"
printf 'ESCNet runner PID %s\nRun: %s\nLog: %s/run.log\n' "$pid" "$work" "$work"
