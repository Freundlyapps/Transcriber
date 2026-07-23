#!/usr/bin/env python3
"""Shared transcription engine used by both the CLI (transcribe.py) and the
Gradio UI (app.py).

Two modes:
  - "speech"  : normal decoding (stories, dialogue, narration) -> cleanest text
  - "song"    : anti-repetition decoding for sung/music audio -> no loops

Optional Demucs vocal isolation (runs in its own venv via DEMUCS_PYTHON) can be
applied before transcription, which helps for songs.
"""
import gc
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

AUDIO_EXTS = {
    ".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".wma",
    ".mp4", ".mkv", ".mov", ".webm", ".m4b", ".aiff", ".amr", ".3gp",
}


# ---------------------------------------------------------------- formatting

def fmt_ts(seconds: float, sep: str = ",") -> str:
    """Format seconds as HH:MM:SS<sep>mmm (SRT uses ',', VTT uses '.')."""
    if seconds < 0:
        seconds = 0.0
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def _write_txt(path: Path, segments):
    with open(path, "w", encoding="utf-8") as f:
        for seg in segments:
            f.write(seg["text"].strip() + "\n")


def _write_srt(path: Path, segments):
    with open(path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, 1):
            f.write(f"{i}\n")
            f.write(f"{fmt_ts(seg['start'], ',')} --> {fmt_ts(seg['end'], ',')}\n")
            f.write(seg["text"].strip() + "\n\n")


def _write_vtt(path: Path, segments):
    with open(path, "w", encoding="utf-8") as f:
        f.write("WEBVTT\n\n")
        for seg in segments:
            f.write(f"{fmt_ts(seg['start'], '.')} --> {fmt_ts(seg['end'], '.')}\n")
            f.write(seg["text"].strip() + "\n\n")


def _write_json(path: Path, segments, info, audio_path: Path, model_name: str):
    data = {
        "audio": str(audio_path),
        "language": info.language,
        "language_probability": round(info.language_probability, 4),
        "duration": round(info.duration, 3),
        "model": model_name,
        "segments": segments,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def write_outputs(out_base: Path, segments, info, formats, model_name="large-v3"):
    """Write requested formats using out_base's stem. Returns list of paths."""
    stem = out_base.with_suffix("")
    written = []
    for fmt in formats:
        out = Path(f"{stem}.{fmt}")
        if fmt == "json":
            _write_json(out, segments, info, out_base, model_name)
        elif fmt == "txt":
            _write_txt(out, segments)
        elif fmt == "srt":
            _write_srt(out, segments)
        elif fmt == "vtt":
            _write_vtt(out, segments)
        written.append(out)
    return written


# ---------------------------------------------------------------- separation

def separate_vocals(audio: Path, model_name: str, device: str, log=print) -> Path:
    """Isolate vocals with Demucs (its own venv) -> <stem>.vocals.wav beside source."""
    demucs_py = os.environ.get("DEMUCS_PYTHON")
    if not demucs_py or not Path(demucs_py).exists():
        raise RuntimeError("Demucs not available (DEMUCS_PYTHON unset/missing). "
                           "Install the demucs venv first.")
    tmp = tempfile.mkdtemp(prefix="demucs_")
    log(f"[separate] Demucs {model_name} on {device} ...")
    # Clean env so torch uses its OWN bundled CUDA libs (not the whisper venv's).
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    cmd = [demucs_py, "-m", "demucs", "-n", model_name, "--two-stems", "vocals",
           "-d", device, "-o", tmp, str(audio)]
    subprocess.run(cmd, check=True, env=env)
    produced = Path(tmp) / model_name / audio.stem / "vocals.wav"
    if not produced.exists():
        shutil.rmtree(tmp, ignore_errors=True)
        raise RuntimeError(f"Demucs did not produce expected file: {produced}")
    dest = audio.with_name(audio.stem + ".vocals.wav")
    shutil.move(str(produced), str(dest))
    shutil.rmtree(tmp, ignore_errors=True)
    log(f"[separate] vocals saved: {dest.name}")
    return dest


# ---------------------------------------------------------------- conformer

class Info:
    """Minimal stand-in for faster-whisper's info object (for non-Whisper engines)."""
    def __init__(self, language, duration, language_probability=1.0):
        self.language = language
        self.duration = duration
        self.language_probability = language_probability


CONFORMER_MODEL = "ai4bharat/indic-conformer-600m-multilingual"


def transcribe_conformer(audio: Path, lang: str, decoding="rnnt", chunk="window",
                         no_vad=False, model_id=CONFORMER_MODEL, log=print):
    """Run IndicConformer in the Demucs venv (subprocess). Returns (segments, Info)."""
    demucs_py = os.environ.get("DEMUCS_PYTHON")
    if not demucs_py or not Path(demucs_py).exists():
        raise RuntimeError("IndicConformer needs the demucs venv (DEMUCS_PYTHON unset/missing).")
    script = Path(__file__).parent / "conformer_infer.py"
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)  # let torch use its own bundled CUDA libs
    cmd = [demucs_py, str(script), "--audio", str(audio), "--lang", lang or "pa",
           "--decoding", decoding, "--chunk", chunk, "--model", model_id]
    if no_vad:
        cmd.append("--no-vad")
    log(f"[conformer] IndicConformer ({decoding}) ...")
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        tail = (proc.stderr or "").strip()[-1000:]
        raise RuntimeError(f"IndicConformer failed:\n{tail}")
    for line in (proc.stderr or "").strip().splitlines()[-6:]:
        log(line)
    lines = (proc.stdout or "").strip().splitlines()
    if not lines:
        raise RuntimeError("IndicConformer produced no output")
    data = json.loads(lines[-1])
    return data["segments"], Info(data["language"], data["duration"])


# ---------------------------------------------------------------- model / decode

def load_model(model_name: str, device: str = "auto", log=print):
    """Load a faster-whisper model. device: auto|cuda|cpu. Returns the model."""
    from faster_whisper import WhisperModel

    def _load(dev, ctype):
        log(f"Loading {model_name} on {dev} ({ctype}) ...")
        return WhisperModel(model_name, device=dev, compute_type=ctype)

    if device in ("auto", "cuda"):
        try:
            return _load("cuda", "int8_float16")
        except Exception as e:
            if device == "cuda":
                raise
            log(f"GPU unavailable ({e}); falling back to CPU.")
    return _load("cpu", "int8")


def build_kwargs(lang, mode: str, beam_size: int = 5, words: bool = False) -> dict:
    """Decoding params. mode: 'speech' (clean) or 'song' (anti-repetition)."""
    kwargs = dict(
        language=lang or None,             # None => auto-detect
        task="transcribe",
        beam_size=beam_size,
        vad_filter=True,                   # skip long silences
        vad_parameters={"min_silence_duration_ms": 500},
        word_timestamps=words,
        condition_on_previous_text=(mode != "song"),
    )
    if mode == "song":
        kwargs.update(
            no_repeat_ngram_size=3,            # block 3-gram loops
            repetition_penalty=1.05,           # gently discourage repeats
            compression_ratio_threshold=2.2,   # fail+retry over-repetitive segments
            temperature=[0.0, 0.2, 0.4],       # capped ladder: avoid high-temp garble
        )
    return kwargs


def transcribe(model, decode_path: Path, kwargs: dict, words: bool = False, log=print):
    """Run transcription. Returns (segments_list, info)."""
    seg_iter, info = model.transcribe(str(decode_path), **kwargs)
    segments = []
    for seg in seg_iter:
        item = {"start": round(seg.start, 3), "end": round(seg.end, 3), "text": seg.text}
        if words and seg.words:
            item["words"] = [
                {"start": round(w.start, 3), "end": round(w.end, 3),
                 "word": w.word, "probability": round(w.probability, 4)}
                for w in seg.words
            ]
        segments.append(item)
        log(f"[{fmt_ts(seg.start, '.')} -> {fmt_ts(seg.end, '.')}] {seg.text.strip()}")
    return segments, info


def run_one(audio: Path, *, engine_kind="whisper", whisper_model=None, mode="speech",
            lang=None, formats=("txt", "srt", "json"), isolate_vocals=False,
            demucs_model="htdemucs", words=False, beam_size=5, decoding="rnnt",
            chunk="window", demucs_device="cuda", model_name="large-v3",
            conformer_model=CONFORMER_MODEL, log=print) -> dict:
    """Full per-file pipeline: (optional) separate -> transcribe -> write outputs.

    engine_kind: 'whisper' (needs whisper_model) or 'conformer' (IndicConformer).
    Returns dict: {segments, info, outputs (list[Path]), vocals (Path|None), text (str), elapsed}.
    """
    t0 = time.perf_counter()
    log(f"--- {audio.name} ---")
    decode_path = audio
    vocals = None
    if isolate_vocals:
        vocals = separate_vocals(audio, demucs_model, demucs_device, log=log)
        decode_path = vocals

    if engine_kind == "conformer":
        segments, info = transcribe_conformer(
            decode_path, lang or "pa", decoding=decoding, chunk=chunk,
            model_id=conformer_model, log=log)
        used_model = conformer_model
    else:
        if whisper_model is None:
            raise RuntimeError("whisper engine requires whisper_model")
        kwargs = build_kwargs(lang, mode, beam_size=beam_size, words=words)
        segments, info = transcribe(whisper_model, decode_path, kwargs, words=words, log=log)
        used_model = model_name

    if not segments:
        log("(no speech detected)")

    outputs = write_outputs(audio, segments, info, formats, model_name=used_model)
    for o in outputs:
        log(f"wrote {o.name}")

    text = "\n".join(s["text"].strip() for s in segments)
    elapsed = time.perf_counter() - t0
    speed = info.duration / elapsed if elapsed > 0 else 0
    log(f"done in {elapsed:.1f}s ({speed:.1f}x realtime)")
    gc.collect()
    return {"segments": segments, "info": info, "outputs": outputs,
            "vocals": vocals, "text": text, "elapsed": elapsed}
