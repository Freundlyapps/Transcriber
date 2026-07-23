#!/usr/bin/env bash
# Bootstrap the Transcribe environment on a new machine.
# Requires: WSL2/Linux, an NVIDIA GPU with working drivers (check: nvidia-smi),
#           python3, and internet. No sudo needed.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENVS="${TRANSCRIBE_VENVS:-$HOME/.venvs}"
MODELS="$VENVS/models_dl"
mkdir -p "$VENVS" "$MODELS"

echo "== checking GPU =="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || {
  echo "WARNING: nvidia-smi failed — GPU may be unavailable; engines will fall back to CPU (slow)."; }

echo "== ensuring pip + virtualenv (no sudo) =="
if ! python3 -m pip --version >/dev/null 2>&1; then
  curl -sS https://bootstrap.pypa.io/get-pip.py | python3 - --user
fi
python3 -m pip install --user --quiet --upgrade virtualenv

echo "== creating whisper venv =="
python3 -m virtualenv "$VENVS/whisper"
"$VENVS/whisper/bin/python" -m pip install -r "$HERE/requirements-whisper.txt"

echo "== creating demucs venv (torch + demucs + conformer deps) =="
python3 -m virtualenv "$VENVS/demucs"
"$VENVS/demucs/bin/python" -m pip install -r "$HERE/requirements-demucs.txt"

echo "== building IndicWhisper (Punjabi) -> CTranslate2 =="
if [ ! -d "$MODELS/indicwhisper_pa_ct2" ]; then
  curl -sSL -o "$MODELS/punjabi_models.zip" \
    "https://indicwhisper.objectstore.e2enetworks.net/punjabi_models.zip"
  "$VENVS/demucs/bin/python" -c \
    "import zipfile; zipfile.ZipFile('$MODELS/punjabi_models.zip').extractall('$MODELS')"
  HF="$MODELS/punjabi_models/whisper-medium-pa_alldata_multigpu"
  env -u LD_LIBRARY_PATH "$VENVS/demucs/bin/ct2-transformers-converter" \
    --model "$HF" --output_dir "$MODELS/indicwhisper_pa_ct2" \
    --copy_files preprocessor_config.json tokenizer_config.json \
    --quantization float16 --force
  env -u LD_LIBRARY_PATH "$VENVS/demucs/bin/python" -c \
    "from transformers import WhisperTokenizerFast; WhisperTokenizerFast.from_pretrained('$HF').save_pretrained('$MODELS/indicwhisper_pa_ct2')"
else
  echo "   already built, skipping."
fi

cat <<EOF

============================================================
Setup complete. Two more one-time steps:

1) IndicConformer is a GATED HuggingFace model. Accept its terms at
   https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual
   then log in (token cached for both venvs):
     $VENVS/demucs/bin/hf auth login

2) Install the 'claude' CLI (Claude Code) — the reconstruction step
   (clean.py / pipeline.py) shells out to 'claude -p'.

Then try:
   ./pipeline.sh "<a-song-file-or-folder>" --mode song
   ./ui.sh    # http://localhost:7860
============================================================
EOF
