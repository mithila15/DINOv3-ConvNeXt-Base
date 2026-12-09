#!/usr/bin/env bash
set -euo pipefail
# The Windows bootstrap passes the verified git archive and its full revision.
archive=${1:?Pass the source archive}
revision=${2:?Pass its full commit}
[[ $archive == /* && $revision =~ ^[0-9a-f]{40}$ ]] || { echo 'Invalid archive path or revision.' >&2; exit 2; }
base="$(dirname -- "$archive")/mithila"
state="$base/.cod-dysample5"
assets="$state/depthsam-assets"
rel=Experiments/shMin_2026-10-28/FSA-Pseudo-Scale-Study
manifest=results/priority8-full4040-fixed-20261101_200834/manifest.json
mkdir -p -- "$state"
exec 9>"$state/seed3407-cuda0.lock"
flock -n 9 || { echo 'GPU 0 is already in use by a study run.' >&2; exit 1; }
py=''
for candidate in "$base/INS_COD/.venv/fsa-study-clean/bin/python" "$base/.venvs/cod-dysample5/bin/python" "$base/venv/bin/python"; do
    if [[ -x $candidate ]] && "$candidate" -c 'import torch,torchvision,timm,cv2,py_sod_metrics; assert torch.cuda.is_available()' ; then
        py=$candidate
        break
    fi
done
[[ -n $py ]] || { echo 'Cannot find the previous CUDA study environment.' >&2; exit 1; }
# DepthSAM's complex FFT path JIT-compiles kernels. Expose the matching NVRTC
# builtins installed by pip when the CUDA toolkit is not on the system path.
nvrtc_dir=$("$py" - <<'PY'
from importlib.metadata import distribution, PackageNotFoundError
import torch
major = torch.version.cuda.split(".")[0]
for name in ("nvidia-cuda-nvrtc-cu" + major, "nvidia-cuda-nvrtc"):
    try:
        wheel = distribution(name)
    except PackageNotFoundError:
        continue
    libs = [wheel.locate_file(p) for p in wheel.files or () if p.name.startswith("libnvrtc-builtins.so." + major + ".")]
    if libs:
        print(libs[0].parent)
        break
PY
)
if [[ -n $nvrtc_dir ]]; then export LD_LIBRARY_PATH="$nvrtc_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; fi
"$py" -c 'import torch; x=torch.randn(32,32,device="cuda:0"); torch.fft.ifft2(torch.fft.fft2(x)).abs().sum().item()'
work=$(mktemp -d "$base/INS_COD-depthsam-transfer.XXXXXX")
python3 - "$archive" "$revision" "$work" "$rel" "$manifest" <<'PY'
import json, sys, zipfile
from pathlib import Path
archive, commit, work, study, manifest = sys.argv[1:]
with zipfile.ZipFile(archive) as z:
    if z.comment.decode() != commit:
        raise SystemExit("Source archive has the wrong git revision")
    wanted = f"{study}/{manifest}"
    root = Path(json.loads(z.read(wanted))["data_root"])
    if not root.is_dir():
        raise SystemExit(f"Dataset directory missing: {root}")
    z.extractall(work, [n for n in z.namelist() if n == wanted or "/results/" not in n])
PY
printf '%s\n' "$revision" > "$work/training_commit.txt"
cd -- "$work/$rel"
# Set up source and weights and run training in the same detached, GPU-locked process.
nohup bash -c '
    set -euo pipefail
    py=$1; work=$2; assets=$3; manifest=$4
    finish() {
        code=$?
        printf "%s\n" "$code" > "$work/runner.exit.tmp"
        mv -- "$work/runner.exit.tmp" "$work/runner.exit"
    }
    trap finish EXIT
    export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
    "$py" deploy/prepare_depthsam_assets.py "$assets"
    if ! "$py" -c "import einops" 2>/dev/null; then
        export PYTHONPATH="$assets/python${PYTHONPATH:+:$PYTHONPATH}"
        if ! "$py" -c "import einops" 2>/dev/null; then
            "$py" -m pip install --no-deps --target "$assets/python" einops==0.8.2
        fi
    fi
    "$py" deploy/run_depthsam_transfer.py --source "$assets/DepthSAM" --checkpoint "$assets/DepthSAM.pth" \
        --manifest "$manifest" --output "$work/results" --device cuda:0
' depthsam-transfer "$py" "$work" "$assets" "$manifest" </dev/null >"$work/run.log" 2>&1 &
pid=$!
printf '%s\n' "$pid" > "$work/runner.pid"
pointer=$(mktemp "$state/.depthsam.XXXXXX")
printf '%s\n' "$work" > "$pointer"
mv -- "$pointer" "$state/latest-depthsam-transfer"
printf 'DepthSAM runner PID %s\nRun: %s\nLog: %s/run.log\n' "$pid" "$work" "$work"
