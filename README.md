# Transcribe — local Punjabi/Hindi audio → clean text

A local, GPU-accelerated pipeline for transcribing Punjabi/Hindi audio (songs and spoken
stories) into clean text, for building a **personal** Punjabi text corpus. Runs entirely on
your own machine (NVIDIA GPU) — no cloud, no API keys except the local `claude` CLI.

**Pipeline:** audio → (Demucs vocal isolation for songs) → IndicConformer ASR (dual view) →
Claude reconstruction → clean Punjabi text.

## Requirements

- WSL2 or Linux, an NVIDIA GPU (~8 GB VRAM is enough), `python3`, internet.
- The [`claude`](https://claude.com/claude-code) CLI installed and logged in (for the
  reconstruction step).
- A free HuggingFace account (IndicConformer is a gated model).

## Setup (new machine)

```bash
git clone <this-repo> && cd Transcribe
./setup.sh                 # creates venvs in ~/.venvs, builds IndicWhisper
~/.venvs/demucs/bin/hf auth login   # accept model terms first (see setup output)
```

Venvs and models live in `~/.venvs` (override with `TRANSCRIBE_VENVS`), **outside** the repo.

## Usage

```bash
# End-to-end: transcribe + reconstruct -> corpus/
./pipeline.sh "/path/to/song.mp3" --mode song
./pipeline.sh "/path/to/album-folder" --mode song
./pipeline.sh "/path/to/stories-folder" --mode story

# Cheaper/faster reconstruction for bulk:
./pipeline.sh "<folder>" --mode song --claude-model claude-haiku-4-5-20251001

# Raw transcription only (no Claude step):
./pipeline.sh "<folder>" --mode song --raw-only

# Interactive UI (pick engine, toggle Demucs, single/batch):
./ui.sh      # then open http://localhost:7860
```

Outputs land in `corpus/` (clean text) and `corpus/raw/` (raw ASR, for hand-correcting).

## What to expect

- **IndicConformer** is the best Punjabi engine (the pipeline uses it by default).
- On **stories/speech** the results are strong. On **sung songs** you get coherent, mostly-correct
  Punjabi — a good draft, but not guaranteed verbatim (the ASR mishears some words, and where the
  sound is lost even Claude can't recover the exact word). Keep the raw transcripts for spot-fixing.

See `CLAUDE.md` for architecture, internals, and the reasoning behind the design.
