#!/usr/bin/env python3
"""IndicConformer inference bridge — RUNS INSIDE THE DEMUCS VENV (torch present).

Called as a subprocess by engine.py. Loads ai4bharat/indic-conformer-600m-multilingual,
VAD-chunks the audio for timestamps, transcribes each chunk, and prints JSON to stdout:

  {"language": "pa", "duration": 123.4, "segments": [{"start":.., "end":.., "text":".."}]}

Logs go to stderr so stdout stays clean JSON.

Usage:
  python conformer_infer.py --audio FILE --lang pa --decoding rnnt [--no-vad]
"""
import argparse
import json
import sys

import numpy as np
import soundfile as sf
import torch

TARGET_SR = 16000


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def load_audio_mono16k(path: str):
    """Load audio as a float32 mono torch tensor at 16 kHz. Returns (tensor[N], duration_s)."""
    data, sr = sf.read(path, dtype="float32", always_2d=True)  # (samples, channels)
    mono = data.mean(axis=1)  # downmix
    wav = torch.from_numpy(np.ascontiguousarray(mono))
    if sr != TARGET_SR:
        import julius  # present in the demucs venv (demucs dependency)
        wav = julius.resample_frac(wav, sr, TARGET_SR)
    duration = wav.shape[-1] / TARGET_SR
    return wav.contiguous(), duration


def vad_chunks(wav: torch.Tensor):
    """Return list of (start_s, end_s) speech regions via silero-vad. Falls back to whole clip."""
    try:
        from silero_vad import load_silero_vad, get_speech_timestamps
        vad = load_silero_vad()
        ts = get_speech_timestamps(
            wav, vad, sampling_rate=TARGET_SR,
            threshold=0.3,                 # lower => catch quieter intro/sung parts
            max_speech_duration_s=25, min_silence_duration_ms=300,
            speech_pad_ms=300,             # pad so words aren't clipped at chunk edges
            return_seconds=False,
        )
        if ts:
            return [(t["start"] / TARGET_SR, t["end"] / TARGET_SR) for t in ts]
        log("[conformer] VAD found no speech; using whole clip")
    except Exception as e:
        log(f"[conformer] VAD unavailable ({e}); using whole clip")
    return [(0.0, wav.shape[-1] / TARGET_SR)]


def window_chunks(duration: float, win: float = 26.0, overlap: float = 1.5):
    """Fixed overlapping windows covering the ENTIRE clip (nothing dropped, incl. intro)."""
    regions = []
    t = 0.0
    step = max(1.0, win - overlap)
    while t < duration:
        regions.append((t, min(t + win, duration)))
        t += step
    return regions


def to_text(out) -> str:
    """Normalize model output (str / list / dict) to a string."""
    if isinstance(out, str):
        return out
    if isinstance(out, dict):
        for k in ("text", "transcription", "0"):
            if k in out:
                return to_text(out[k])
        return str(out)
    if isinstance(out, (list, tuple)):
        return " ".join(to_text(x) for x in out)
    return str(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--lang", default="pa")
    ap.add_argument("--decoding", default="rnnt", choices=["rnnt", "ctc"])
    ap.add_argument("--model", default="ai4bharat/indic-conformer-600m-multilingual")
    ap.add_argument("--no-vad", action="store_true", help="Transcribe whole file as one segment")
    ap.add_argument("--chunk", default="vad", choices=["vad", "window"],
                    help="vad = silence-based; window = fixed overlapping windows (full coverage)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"[conformer] loading {args.model} on {device} ...")
    from transformers import AutoModel
    model = AutoModel.from_pretrained(args.model, trust_remote_code=True)
    model = model.to(device).eval()

    wav, duration = load_audio_mono16k(args.audio)
    log(f"[conformer] audio {duration:.1f}s @ {TARGET_SR}Hz")

    if args.no_vad:
        regions = [(0.0, duration)]
    elif args.chunk == "window":
        regions = window_chunks(duration)
    else:
        regions = vad_chunks(wav)
    log(f"[conformer] {len(regions)} region(s), chunk={args.chunk}, decoding={args.decoding}")

    segments = []
    with torch.no_grad():
        for (a, b) in regions:
            i0, i1 = int(a * TARGET_SR), int(b * TARGET_SR)
            chunk = wav[i0:i1]
            if chunk.numel() < TARGET_SR * 0.1:  # skip <0.1s slivers
                continue
            inp = chunk.unsqueeze(0).to(device)  # [1, N]
            try:
                out = model(inp, args.lang, args.decoding)
            except Exception as e:
                log(f"[conformer] segment {a:.1f}-{b:.1f}s failed: {e}")
                continue
            text = to_text(out).strip()
            if text:
                segments.append({"start": round(a, 3), "end": round(b, 3), "text": text})
            log(f"[conformer] [{a:6.1f}->{b:6.1f}] {text}")

    print(json.dumps(
        {"language": args.lang, "duration": round(duration, 3), "segments": segments},
        ensure_ascii=False,
    ))


if __name__ == "__main__":
    main()
