#!/usr/bin/env bash
# Launch the Gradio transcription UI in the whisper venv, with GPU libs and the
# Demucs venv wired up. Open http://localhost:7860 in your browser.
set -euo pipefail

VENV="${TRANSCRIBE_VENVS:-$HOME/.venvs}/whisper"
PY="$VENV/bin/python"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ ! -x "$PY" ]]; then
  echo "venv not found at $VENV — run setup first." >&2
  exit 1
fi

SITE="$("$PY" -c 'import site; print(site.getsitepackages()[0])')"
export LD_LIBRARY_PATH="$SITE/nvidia/cudnn/lib:$SITE/nvidia/cublas/lib:${LD_LIBRARY_PATH:-}"

DEMUCS_PY="${TRANSCRIBE_VENVS:-$HOME/.venvs}/demucs/bin/python"
[[ -x "$DEMUCS_PY" ]] && export DEMUCS_PYTHON="$DEMUCS_PY"

echo "Starting UI at http://localhost:7860  (Ctrl+C to stop)"
exec "$PY" "$HERE/app.py"
