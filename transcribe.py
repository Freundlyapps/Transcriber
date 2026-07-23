#!/usr/bin/env python3
"""Local audio/video transcription CLI (faster-whisper large-v3).

Thin command-line wrapper over engine.py. Handles a single file or a folder
(batch, capped for safety) and writes .txt/.srt/.vtt/.json next to each input.

Examples:
  transcribe.sh recording.mp3 --lang pa                 # speech, Punjabi
  transcribe.sh song.mp3 --lang pa --isolate-vocals --song-mode
  transcribe.sh /mnt/e/Audio/ --lang hi --formats txt srt
"""
import argparse
import gc
import sys
import time
from pathlib import Path

import engine


def collect_inputs(target: Path, max_files: int):
    if target.is_file():
        return [target]
    if target.is_dir():
        files = sorted(p for p in target.iterdir()
                       if p.is_file() and p.suffix.lower() in engine.AUDIO_EXTS)
        if not files:
            print(f"No audio files found in {target}", file=sys.stderr)
            sys.exit(2)
        if len(files) > max_files:
            print(f"Found {len(files)} files; processing first {max_files} "
                  f"(raise with --max-files). Skipping the rest.", flush=True)
            files = files[:max_files]
        return files
    print(f"Path not found: {target}", file=sys.stderr)
    sys.exit(2)


def main():
    ap = argparse.ArgumentParser(description="Local Whisper large-v3 transcription")
    ap.add_argument("path", help="Audio/video file OR a folder of them")
    ap.add_argument("--lang", default=None,
                    help="Language code (hi=Hindi, pa=Punjabi, ur=Urdu, en=English, ...). "
                         "Omit to auto-detect per file.")
    ap.add_argument("--formats", nargs="+", default=["txt", "srt", "vtt", "json"],
                    choices=["txt", "srt", "vtt", "json"], help="Output formats")
    ap.add_argument("--max-files", type=int, default=10, help="Batch safety cap (default 10)")
    ap.add_argument("--delay", type=float, default=3.0,
                    help="Seconds to pause between files in a batch (default 3)")
    ap.add_argument("--beam-size", type=int, default=5, help="Beam search width (default 5)")
    ap.add_argument("--words", action="store_true",
                    help="Include word-level timestamps in JSON (slower)")
    ap.add_argument("--isolate-vocals", action="store_true",
                    help="Separate vocals with Demucs before transcribing (best for songs). "
                         "Keeps <name>.vocals.wav next to the source.")
    ap.add_argument("--demucs-model", default="htdemucs",
                    help="Demucs model (default htdemucs; htdemucs_ft = slower/better)")
    ap.add_argument("--song-mode", action="store_true",
                    help="Anti-repetition decoding for sung/music audio")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--model", default="large-v3", help="Whisper model (default large-v3)")
    args = ap.parse_args()

    inputs = collect_inputs(Path(args.path), args.max_files)

    model = engine.load_model(args.model, args.device)
    mode = "song" if args.song_mode else "speech"
    demucs_device = "cpu" if args.device == "cpu" else "cuda"
    print(f"Processing {len(inputs)} file(s) in {mode} mode. Outputs: {', '.join(args.formats)}",
          flush=True)

    def log(msg):
        print(("  " + msg) if not msg.startswith("---") else ("\n" + msg), flush=True)

    ok = 0
    for i, audio in enumerate(inputs):
        try:
            engine.run_one(
                audio, engine_kind="whisper", whisper_model=model, mode=mode,
                lang=args.lang, formats=args.formats, isolate_vocals=args.isolate_vocals,
                demucs_model=args.demucs_model, words=args.words, beam_size=args.beam_size,
                demucs_device=demucs_device, model_name=args.model, log=log,
            )
            ok += 1
        except Exception as e:
            print(f"  ERROR on {audio.name}: {e}", file=sys.stderr, flush=True)
        if i < len(inputs) - 1:
            gc.collect()
            time.sleep(args.delay)

    print(f"\nFinished: {ok}/{len(inputs)} succeeded.", flush=True)


if __name__ == "__main__":
    main()
