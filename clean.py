#!/usr/bin/env python3
"""AI reconstruction of raw Punjabi transcripts for LLM-training corpora.

Pipes raw ASR transcript(s) through the local `claude` CLI (headless -p) to
reconstruct the COMPLETE, correct, coherent Punjabi song/story — sounding out
phonetically garbled words, fixing wrong word boundaries, preserving rhyme.

Single-transcript:
  clean.py "song.txt" --mode song
  clean.py /folder --mode story --out /mnt/e/Transcribe/corpus

Multi-engine (several transcripts of the SAME item -> one reconstruction):
  clean.py a.whisper.txt b.indicwhisper.txt c.conformer.txt --multi --mode song
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path


def make_ctx(f: Path) -> str:
    """Song/story context from filename + parent folder (title, artist, album)."""
    title = re.sub(r"^\d+[.\-\s]*", "", f.stem)
    title = re.sub(r"\.(whisper|indicwhisper|conformer)$", "", title).strip()
    folder = f.parent.name
    return " / ".join(p for p in (title, folder) if p)


SONG_RULES = (
    "This is a Punjabi SONG{ctx}.\n"
    "Work word-by-word and be METICULOUS — do not skim.\n"
    "- PHONETIC recovery: the recognizer wrote only approximate sounds. For each "
    "garbled word, sound it out and pick the real Punjabi word CLOSEST IN SOUND.\n"
    "- ANTI-DRIFT (critical): do NOT replace a word with a smoother or more common "
    "word that changes the sound. If the transcript sound is 'muklawa' keep "
    "'ਮੁਕਲਾਵਾ' (do NOT write 'ਕਲਾਵੇ'); if it is 'naroi' keep 'ਨਰੋਈ' (do NOT write "
    "'ਜੁੜੀ'/'ਰੁਈ'); if it is 'koi koi' keep 'ਕੋਈ ਕੋਈ' (do NOT write 'ਗੋਰੀਆ'/'ਲੁਕੋਈ'). "
    "Faithfulness to the sound beats smoothness.\n"
    "- WORD BOUNDARIES: the ASR often merges/splits words wrongly — re-segment into "
    "real Punjabi words (e.g. 'ਕੂੰਜਲ ਕੋਈ' is really 'ਕੂੰਜ ਲੁਕੋਈ', ਕੂੰਜ = crane bird).\n"
    "- Preserve the END-RHYME and the line-final 'ਆ' endings.\n"
    "- Remove duplicated/repeated lines; keep the natural verse/chorus structure, "
    "one lyric line per line. Keep every distinct line — do not drop verses.\n"
)

STORY_RULES = (
    "This is spoken Punjabi PROSE (a story / narration / dialogue){ctx}.\n"
    "- PHONETIC recovery: sound out garbled words to the real Punjabi word closest "
    "in sound; fix wrongly merged/split words.\n"
    "- Reconstruct natural, grammatical sentences with sensible punctuation and "
    "paragraph breaks. Preserve ALL content and meaning; do not summarize.\n"
)

RULES = {"song": SONG_RULES, "story": STORY_RULES}


PERSONAL_USE = (
    "The user is transcribing their OWN personal audio recordings for personal, "
    "non-commercial use (e.g. their own notes / personal dataset), and is responsible "
    "for their own usage rights. Your task is TRANSCRIPTION CLEAN-UP: correct the "
    "speech-recognition errors in the user-provided transcript below. You are not "
    "reproducing anything from memory — the text originates from the user's own audio.\n\n"
)


def build_prompt(mode: str, ctx: str, n_transcripts: int) -> str:
    ctx_str = f", titled/related to: {ctx}" if ctx else ""
    if n_transcripts > 1:
        frame = PERSONAL_USE + (
            f"You are a native-level Punjabi expert. Below are {n_transcripts} rough "
            "speech-recognition transcripts of the SAME recording, each produced by a "
            "DIFFERENT engine/pass. Each mishears differently, so CROSS-REFERENCE them "
            "to recover the words that were actually said.\n"
        )
    else:
        frame = PERSONAL_USE + (
            "You are a native-level Punjabi expert. Below is a rough, phonetically "
            "garbled speech-recognition transcript. The repeated garbled versions of a "
            "line are clues — cross-read them.\n"
        )
    return (
        frame
        + "\nFIRST read ALL of it and work out the whole piece (theme, story, "
        "structure). THEN reconstruct it, applying these rules:\n\n"
        + RULES[mode].format(ctx=ctx_str)
        + "\nWrite ONLY the finished piece in Gurmukhi — no English, no explanations, "
        "no notes, no romanization, no markdown."
    )


def run_claude(prompt: str, raw_text: str, model: str | None) -> str:
    cmd = ["claude", "-p", prompt]
    if model:
        cmd += ["--model", model]
    proc = subprocess.run(cmd, input=raw_text, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"claude failed: {proc.stderr.strip()[:500]}")
    return proc.stdout.strip()


def label_of(f: Path) -> str:
    m = re.search(r"\.(whisper|indicwhisper|conformer)", f.name)
    return m.group(1) if m else f.stem


def collect(target: Path):
    if target.is_file():
        return [target]
    return sorted(p for p in target.rglob("*.txt")
                  if not p.name.endswith(".clean.txt")
                  and not p.name.endswith(".vocals.txt"))


def main():
    ap = argparse.ArgumentParser(description="AI reconstruction of transcripts via claude CLI")
    ap.add_argument("paths", nargs="+", help="Transcript .txt file(s) or a folder")
    ap.add_argument("--mode", choices=["song", "story"], required=True)
    ap.add_argument("--multi", action="store_true",
                    help="Treat all given files as transcripts of the SAME item (cross-reference)")
    ap.add_argument("--model", default=None, help="Model for claude -p (e.g. claude-haiku-4-5-20251001)")
    ap.add_argument("--out", default=None, help="Output folder (default: next to first input)")
    ap.add_argument("--suffix", default=".clean.txt")
    ap.add_argument("--context", default=None, help="Override title/artist context")
    ap.add_argument("--no-context", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out) if args.out else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    if args.multi:
        files = [Path(p) for p in args.paths if Path(p).is_file()]
        if len(files) < 2:
            print("--multi needs at least 2 transcript files.", file=sys.stderr)
            sys.exit(2)
        ctx = "" if args.no_context else (args.context or make_ctx(files[0]))
        blocks = []
        for f in files:
            blocks.append(f"--- Transcript from {label_of(f)} ---\n{f.read_text(encoding='utf-8').strip()}")
        combined = "\n\n".join(blocks)
        prompt = build_prompt(args.mode, ctx, len(files))
        print(f"Reconstructing from {len(files)} transcripts [ctx: {ctx}] ...", flush=True)
        cleaned = run_claude(prompt, combined, args.model)
        base = files[0]
        stem = re.sub(r"\.(whisper|indicwhisper|conformer)$", "", base.stem)
        dest = (out_dir / (stem + args.suffix)) if out_dir else base.with_name(stem + args.suffix)
        dest.write_text(cleaned + "\n", encoding="utf-8")
        print(f"-> {dest}", flush=True)
        return

    # single-transcript mode (batch over files/folder)
    inputs = []
    for p in args.paths:
        inputs += collect(Path(p))
    if not inputs:
        print("No .txt transcripts found.", file=sys.stderr)
        sys.exit(2)
    print(f"Reconstructing {len(inputs)} file(s) in '{args.mode}' mode ...", flush=True)
    ok = 0
    for i, f in enumerate(inputs, 1):
        raw = f.read_text(encoding="utf-8").strip()
        if not raw:
            continue
        ctx = "" if args.no_context else (args.context or make_ctx(f))
        print(f"[{i}/{len(inputs)}] {f.name} [ctx: {ctx}] ...", flush=True)
        try:
            cleaned = run_claude(build_prompt(args.mode, ctx, 1), raw, args.model)
        except Exception as e:
            print(f"    ERROR: {e}", file=sys.stderr, flush=True)
            continue
        if not cleaned:
            continue
        dest = (out_dir / (f.stem + args.suffix)) if out_dir else f.with_name(f.stem + args.suffix)
        dest.write_text(cleaned + "\n", encoding="utf-8")
        print(f"    -> {dest}", flush=True)
        ok += 1
    print(f"\nDone: {ok}/{len(inputs)} reconstructed.", flush=True)


if __name__ == "__main__":
    main()
