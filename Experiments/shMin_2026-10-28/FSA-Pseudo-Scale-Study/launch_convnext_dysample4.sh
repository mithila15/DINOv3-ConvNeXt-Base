#!/usr/bin/env bash
# Preserve the four-case workflow and its existing result paths.
set -euo pipefail
STUDY=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "$STUDY/launch_convnext_dysample5.sh" --original-four "$@"
