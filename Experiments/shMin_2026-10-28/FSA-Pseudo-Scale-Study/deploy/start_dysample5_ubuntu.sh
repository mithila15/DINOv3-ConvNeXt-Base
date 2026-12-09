#!/usr/bin/env bash
# Run from the verified source archive on the Ubuntu training host.
set -euo pipefail
work=${1:?Pass the absolute directory containing the extracted experiment}
plan=${2:-dysample5}
revision=
launcher=launch_convnext_dysample5.sh
runner=run_all.sh
case "$plan" in
    dysample5) launch_options=() ;;
    dysample-ablation) launch_options=(--branch-ablation) ;;
    dysample-bilinear) launch_options=(--fixed-bilinear) ;;
    dysample-double-up|dysample-spatial-fusion|zoom-distill)
        revision=${3:-}
        [[ $revision =~ ^[0-9a-f]{40}$ ]] || { echo 'Pass the full source commit as the third argument.' >&2; exit 2; }
        if [[ $plan == zoom-distill ]]; then
            launcher=launch_convnext_zoom_distill.sh
            runner=run_pipeline.sh
            launch_options=()
        else
            launch_options=("--${plan#dysample-}")
        fi ;;
    *) printf 'Unknown plan: %s\n' "$plan" >&2; exit 2 ;;
esac
base=$(dirname -- "$work")
export ZOOM_BASE="$base"
rel=Experiments/shMin_2026-10-28/FSA-Pseudo-Scale-Study
cd -- "$work/$rel"
export MANIFEST="$PWD/results/priority8-full4040-fixed-20261101_200834/manifest.json"
export OUTPUT="$work/results" SEED=3407 DEVICE=cuda:0

state="$base/.cod-dysample5"
mkdir -p "$state"
# The background runner inherits fd 9. Repeating the Windows command during a run is safe.
exec 9>"$state/seed3407-cuda0.lock"
if ! flock -n 9; then
    echo 'The seed 3407 run on GPU 0 is already starting or running.'
    if [[ -s "$state/latest-log" ]]; then echo "Last recorded log: $(cat "$state/latest-log")"; fi
    exit 0
fi

python3 - "$MANIFEST" <<'PY'
import json
import sys
from pathlib import Path

with open(sys.argv[1], encoding="utf-8") as f:
    manifest = json.load(f)
root = Path(manifest["data_root"])
if not root.is_dir():
    raise SystemExit(f"Missing dataset directory: {root}")
for sample in manifest["records"]:
    for key in ("image", "mask"):
        path = root / sample[key]
        if not path.is_file():
            raise SystemExit(f"Missing dataset {key}: {path}")
print(f"Dataset: {len(manifest['records'])} image/mask pairs in {root}")
PY

venv="$base/.venvs/cod-dysample5"
study_runtime() {
    "$1" - <<'PY'
from importlib.metadata import version
from pathlib import Path
import einops, py_sod_metrics, timm, torch, torchvision

for line in Path("requirements.txt").read_text().splitlines():
    name, expected = line.split("==")
    if name != "pytest" and version(name).split("+")[0] != expected:
        raise SystemExit(1)
raise SystemExit(0 if torch.version.cuda else 1)
PY
}
PY=
for candidate in "$base/INS_COD/.venv/fsa-study-clean/bin/python" "$base/venv/bin/python" "$venv/bin/python"; do
    if [[ -x "$candidate" ]] && study_runtime "$candidate" >/dev/null 2>&1; then
        PY=$candidate
        break
    fi
done
if [[ -z "$PY" ]]; then
    export PATH="$HOME/.local/bin:$PATH"
    if ! command -v uv >/dev/null; then curl -fsSL https://astral.sh/uv/install.sh | sh; fi
    mkdir -p "$(dirname -- "$venv")"
    if [[ ! -x "$venv/bin/python" ]]; then uv venv --no-project --python 3.12.13 "$venv"; fi
    PY="$venv/bin/python"
    uv pip sync --python "$PY" --require-hashes environment/requirements.lock
fi
export PY
echo "Python: $PY"
"$PY" -c 'import torch; print("GPU:", torch.cuda.get_device_name(0))'

name=convnext_tiny-983f1562.pth
digest=983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d
weights=
for candidate in "$base/INS_COD-github-latest/$rel/weights/$name" "$base/shMin/$rel/weights/$name" "$HOME/.cache/torch/hub/checkpoints/$name" "$state/$name"; do
    if [[ -s "$candidate" ]] && printf '%s  %s\n' "$digest" "$candidate" | sha256sum -c --status; then
        weights=$candidate
        break
    fi
done
if [[ -z "$weights" ]]; then
    weights="$state/$name"
    "$PY" - "$name" "$weights" "$digest" <<'PY'
import sys
from torch.hub import download_url_to_file

name, path, digest = sys.argv[1:]
download_url_to_file("https://download.pytorch.org/models/" + name, path, hash_prefix=digest)
PY
fi

bash "$launcher" "${launch_options[@]}" --prepare-only "$weights"
runner="$OUTPUT/plans/$plan/$runner"
[[ -s "$runner" ]] || { echo "Missing prepared runner: $runner" >&2; exit 1; }
if [[ -n $revision ]]; then
    printf '%s\n' "$revision" > "$OUTPUT/training_commit.txt"
fi
log="$OUTPUT/run.log"
printf '%s\n' "$log" > "$state/latest-log"
nohup env PYTHONUNBUFFERED=1 bash "$runner" </dev/null >"$log" 2>&1 &
printf 'Started runner PID %s\nTo watch: tail -f %s\n' "$!" "$log"
