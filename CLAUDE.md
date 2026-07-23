# CLAUDE.md

Guidance for Claude Code (and humans) working in this repo.

## What this is

A local, GPU-accelerated pipeline for transcribing **Punjabi/Hindi** audio (songs and
spoken stories) and turning it into clean text — built for assembling a **personal,
non-commercial** Punjabi text corpus to train a personal song/story-writer LLM.
The audio being transcribed is the **user's own recordings**; the reconstruction step
is **transcription clean-up of user-owned audio**, not reproduction from memory.

Pipeline: **audio → (Demucs vocal isolation for songs) → IndicConformer ASR (dual view) →
Claude reconstruction → clean Punjabi text**.

## Environment (not in the repo)

Two Python venvs live **outside** the repo (default `~/.venvs`, override with
`$TRANSCRIBE_VENVS`). They are large (~5 GB) and are recreated by `setup.sh`, never committed.

- `~/.venvs/whisper` — `faster-whisper` + `ctranslate2` (+ CUDA 12 libs) + `gradio`. Runs the
  Whisper/IndicWhisper engines and the UI. **No torch here** (kept lean).
- `~/.venvs/demucs` — `torch` (CUDA 13) + `demucs` + `transformers` + `silero-vad` +
  `onnxruntime` + `ctranslate2`. Runs Demucs and IndicConformer via subprocess.

Models (also outside repo, in `~/.venvs/models_dl`): IndicWhisper CT2 (built by `setup.sh`);
IndicConformer + HF Whisper caches download on first use.

Launchers export `LD_LIBRARY_PATH` (so CTranslate2 finds cuDNN/cuBLAS) and `DEMUCS_PYTHON`
(so `engine.py` can call the demucs venv). **Always run via the `.sh` launchers**, not bare python.

## Commands

```bash
./setup.sh                                             # one-time bootstrap on a new machine
./pipeline.sh "<file-or-folder>" --mode song|story     # THE pipeline: transcribe + reconstruct -> corpus/
./transcribe.sh "<file-or-folder>" --lang pa           # raw transcription CLI (Whisper engine)
./ui.sh                                                 # Gradio UI at http://localhost:7860
python3 clean.py "<txt-or-folder>" --mode song|story   # AI reconstruction of existing transcripts
```

Extra bootstrap after `setup.sh`:
- IndicConformer is a **gated** HF model → run once: `~/.venvs/demucs/bin/hf auth login`
  (accept terms at https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual first).
- Install the `claude` CLI (Claude Code) — the reconstruction step shells out to `claude -p`.

## Architecture

- `engine.py` — shared core: `separate_vocals`, `load_model`, `build_kwargs`, `transcribe`,
  `transcribe_conformer` (subprocess → demucs venv), `run_one`. Both CLI and UI import this.
- `conformer_infer.py` — **runs inside the demucs venv**. Loads IndicConformer, VAD- or
  window-chunks audio, prints JSON segments to stdout. (Stdout may have `FRAME_DURATION_MS`
  warnings before the JSON — the parser takes the **last** stdout line.)
- `transcribe.py` / `transcribe.sh` — raw transcription CLI (Whisper engine).
- `app.py` / `ui.sh` — Gradio UI with an **Engine** selector (IndicConformer default).
- `clean.py` — reconstruction via `claude -p`. Modes `song`/`story`. Supports `--multi`
  (cross-reference several transcripts of the same item).
- `pipeline.py` / `pipeline.sh` — the end-to-end corpus tool.

## Key facts / gotchas (learned the hard way)

- **Best Punjabi engine = IndicConformer.** IndicWhisper is worse on songs; Whisper large-v3
  is near-garbage on Punjabi (use it only for English/other languages). Multi-*engine* mixing
  HURTS (noisy engines drag reconstruction down).
- **Dual-VIEW** (same engine, two chunkings) HELPS: `chunk=window` captures the song's start,
  `chunk=vad` captures the middle — complementary evidence. `pipeline.py` runs both and feeds
  both to reconstruction.
- **Anti-drift prompt** (in `clean.py` `SONG_RULES`): keep garbled words to the SOUND, don't
  smooth them into common words. This is what recovers `muklawa`, `naroi`, `koonj lukoi`, etc.
- **Hard limit:** Claude reconstructs *text*, not audio. If the ASR replaces a word with a
  different valid-sounding word (e.g. `rann`→`ang`), the info is gone and unrecoverable from
  text. Coherent natural Punjabi is achievable; guaranteed verbatim lyrics are not. Output
  varies run-to-run where the model must guess.
- **Copyright framing:** `clean.py` frames the task as *correcting the user's ASR transcript
  of their own recording* (personal use). This is accurate and clears false refusals. Do NOT
  add jailbreaks; the honest framing is what's appropriate.
- **Read Gurmukhi** in Notepad/VS Code/browser — the terminal mangles conjunct characters.
- No system `ffmpeg` needed (PyAV bundles it). `unzip` binary may be absent — use python `zipfile`.
- WSL2: `localhost:7860` (the UI) is reachable from the Windows browser directly.

## Conventions

- Match the existing code style (stdlib argparse CLIs, small focused functions, `log=print`
  callbacks so the UI can capture output).
- Keep torch OUT of the whisper venv. Anything needing torch/transformers goes in the demucs
  venv and is invoked via subprocess with `LD_LIBRARY_PATH` stripped (so torch uses its own
  bundled CUDA libs).
