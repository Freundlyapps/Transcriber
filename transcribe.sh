#!/usr/bin/env bash
# Launcher for transcribe.py: activates the venv and points CTranslate2 at the
# pip-installed cuDNN / cuBLAS libraries so the GPU path works.
set -euo pipefail

VENV="${TRANSCRIBE_VENVS:-$HOME/.venvs}/whisper"
PY="$VENV/bin/python"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ ! -x "$PY" ]]; then
  echo "venv not found at $VENV — run the setup first." >&2
  exit 1
fi

# Bundled NVIDIA libs live under the venv site-packages; expose them to the loader.
SITE="$("$PY" -c 'import site; print(site.getsitepackages()[0])')"
export LD_LIBRARY_PATH="$SITE/nvidia/cudnn/lib:$SITE/nvidia/cublas/lib:${LD_LIBRARY_PATH:-}"

# Demucs (vocal separation) lives in its own venv; expose it for --isolate-vocals.
DEMUCS_PY="${TRANSCRIBE_VENVS:-$HOME/.venvs}/demucs/bin/python"
[[ -x "$DEMUCS_PY" ]] && export DEMUCS_PYTHON="$DEMUCS_PY"

exec "$PY" "$HERE/transcribe.py" "$@"
