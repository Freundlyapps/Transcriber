#!/usr/bin/env python3
"""THE pipeline: IndicConformer transcribe -> Claude reconstruct. One command.

Always uses IndicConformer (best Punjabi engine). For songs it isolates vocals
with Demucs first. Then Claude reconstructs coherent Punjabi. Final text lands
in the corpus folder.

Usage:
  pipeline.sh "song.mp3" --mode song
  pipeline.sh "/mnt/e/Didar Sandhu/<album>" --mode song
  pipeline.sh "/mnt/e/Stories" --mode story
"""
import argparse
import sys
from pathlib import Path

import engine
import clean  # build_prompt, run_claude, make_ctx


def collect(target: Path):
    if target.is_file():
        return [target]
    if target.is_dir():
        return sorted(p for p in target.iterdir()
                      if p.is_file() and p.suffix.lower() in engine.AUDIO_EXTS)
    print(f"Not found: {target}", file=sys.stderr)
    sys.exit(2)


def main():
    ap = argparse.ArgumentParser(description="IndicConformer + Claude corpus pipeline")
    ap.add_argument("path", help="Audio file OR folder")
    ap.add_argument("--mode", choices=["song", "story"], required=True)
    ap.add_argument("--lang", default="pa")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "corpus"),
                    help="Corpus output folder (default: <repo>/corpus)")
    ap.add_argument("--max-files", type=int, default=50)
    ap.add_argument("--claude-model", default=None,
                    help="Model for reconstruction (e.g. claude-haiku-4-5-20251001 for cheap bulk)")
    ap.add_argument("--raw-only", action="store_true", help="Transcribe only, skip Claude step")
    args = ap.parse_args()

    files = collect(Path(args.path))[: args.max_files]
    out_dir = Path(args.out)
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)

    print(f"Pipeline: IndicConformer -> Claude | {len(files)} file(s) | mode={args.mode}", flush=True)
    ok = 0
    for i, audio in enumerate(files, 1):
        print(f"\n[{i}/{len(files)}] {audio.name}", flush=True)
        try:
            log = lambda m: print("   " + m, flush=True)
            # 1) isolate vocals once (songs only)
            decode = audio
            if args.mode == "song":
                decode = engine.separate_vocals(audio, "htdemucs", "cuda", log=log)
            # 2) DUAL-VIEW IndicConformer: window (captures start) + vad (captures middle).
            #    The two views give complementary phonetic evidence for reconstruction.
            blocks = []
            for chunk in ("window", "vad"):
                segs, _ = engine.transcribe_conformer(
                    decode, args.lang, decoding="rnnt", chunk=chunk, log=lambda m: None)
                text = "\n".join(s["text"].strip() for s in segs if s["text"].strip())
                blocks.append(f"--- Transcript from conformer-{chunk} ---\n{text}")
                print(f"   [conformer-{chunk}] {len([s for s in segs if s['text'].strip()])} lines", flush=True)
            combined = "\n\n".join(blocks)
            (out_dir / "raw" / f"{audio.stem}.txt").write_text(combined + "\n", encoding="utf-8")
            if not combined.replace("-", "").strip():
                print("   (empty transcript, skipped)", flush=True)
                continue
            if args.raw_only:
                ok += 1
                continue
            # 3) reconstruct with Claude from BOTH views (anti-drift prompt)
            ctx = clean.make_ctx(audio)
            print(f"   [claude] reconstructing from 2 views [ctx: {ctx}] ...", flush=True)
            final = clean.run_claude(clean.build_prompt(args.mode, ctx, 2), combined, args.claude_model)
            dest = out_dir / f"{audio.stem}.txt"
            dest.write_text(final + "\n", encoding="utf-8")
            print(f"   -> {dest}", flush=True)
            ok += 1
        except Exception as e:
            print(f"   ERROR: {e}", file=sys.stderr, flush=True)

    print(f"\nDone: {ok}/{len(files)}. Corpus in {out_dir}  (raw transcripts in {out_dir}/raw)", flush=True)


if __name__ == "__main__":
    main()
