#!/usr/bin/env bash
# THE one-command pipeline: IndicConformer transcribe -> Claude reconstruct.
#   pipeline.sh "<file-or-folder>" --mode song|story
set -euo pipefail
VENV="${TRANSCRIBE_VENVS:-$HOME/.venvs}/whisper"
PY="$VENV/bin/python"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SITE="$("$PY" -c 'import site; print(site.getsitepackages()[0])')"
export LD_LIBRARY_PATH="$SITE/nvidia/cudnn/lib:$SITE/nvidia/cublas/lib:${LD_LIBRARY_PATH:-}"
export DEMUCS_PYTHON="${TRANSCRIBE_VENVS:-$HOME/.venvs}/demucs/bin/python"
exec "$PY" "$HERE/pipeline.py" "$@"
