#!/usr/bin/env python3
"""Gradio UI for local Punjabi/Hindi transcription.

Drop one or many audio files, pick a mode (Speech/Story or Song), optionally
isolate vocals with Demucs, and get transcripts + downloadable .txt/.srt/.vtt/.json.

Launch via ui.sh (sets the GPU library paths and the Demucs venv).
"""
import gc
import os
import shutil
import tempfile
import time
from pathlib import Path

import gradio as gr

import engine

MODEL_NAME = "large-v3"
MAX_FILES = 10  # batch safety cap
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"  # all UI transcripts land here
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LANGS = {
    "Auto-detect": None,
    "Punjabi (pa)": "pa",
    "Hindi (hi)": "hi",
    "Urdu (ur)": "ur",
    "English (en)": "en",
}
MODES = {"Speech / Story": "speech", "Song / Music": "song"}
INDICWHISPER_PATH = os.environ.get(
    "TRANSCRIBE_INDICWHISPER",
    os.path.expanduser("~/.venvs/models_dl/indicwhisper_pa_ct2"),
)
ENGINES = {
    "Whisper large-v3 (general)": {"kind": "whisper", "model": "large-v3"},
    "IndicWhisper medium (Punjabi)": {"kind": "whisper", "model": INDICWHISPER_PATH},
    "IndicConformer 600M (Punjabi/Hindi)": {"kind": "conformer", "model": None},
}

_MODELS = {}  # cache faster-whisper models by name/path


def get_model(name, log):
    if name not in _MODELS:
        _MODELS[name] = engine.load_model(name, "auto", log=log)
    return _MODELS[name]


def transcribe_ui(files, engine_label, mode_label, lang_label, do_stem, demucs_model,
                  decoding, chunk, formats, words, progress=gr.Progress(track_tqdm=False)):
    """Generator: yields (status_log, transcript, download_files) as it works."""
    logs = []

    def log(msg):
        logs.append(msg)

    def status():
        return "\n".join(logs)

    if not files:
        yield "Please add at least one audio file.", "", None
        return
    if not formats:
        formats = ["txt"]

    paths = [Path(f) for f in files]
    if len(paths) > MAX_FILES:
        log(f"{len(paths)} files given; processing first {MAX_FILES} (safety cap).")
        paths = paths[:MAX_FILES]

    cfg = ENGINES.get(engine_label, {"kind": "whisper", "model": "large-v3"})
    engine_kind = cfg["kind"]
    whisper_model_name = cfg["model"]
    mode = MODES.get(mode_label, "speech")
    lang = LANGS.get(lang_label)
    demucs_device = "cuda"

    log(f"Engine: {engine_label} | mode: {mode} | language: {lang or 'auto'} "
        f"| isolate vocals: {do_stem} | formats: {', '.join(formats)}")
    yield status(), "", None

    model = None
    if engine_kind == "whisper":
        if "/" in str(whisper_model_name) and not os.path.isdir(str(whisper_model_name)):
            log(f"Model not found: {whisper_model_name}\n"
                f"(IndicWhisper may not be converted yet.)")
            yield status(), "", None
            return
        log(f"Loading model '{whisper_model_name}' (first use)...")
        yield status(), "", None
        try:
            model = get_model(whisper_model_name, log)
        except Exception as e:
            log(f"ERROR loading model: {e}")
            yield status(), "", None
            return
    else:
        if not lang:
            lang = "pa"
            log("IndicConformer needs a language; defaulting to Punjabi (pa).")

    workdir = Path(tempfile.mkdtemp(prefix="transcribe_ui_"))
    all_outputs = []
    transcript_parts = []

    for i, src in enumerate(paths):
        progress((i) / len(paths), desc=f"{src.name} ({i+1}/{len(paths)})")
        # Copy upload into a clean working dir keeping its real name.
        work_audio = workdir / src.name
        try:
            shutil.copy2(src, work_audio)
        except Exception:
            work_audio = src  # fall back to the upload path itself

        log("")
        try:
            result = engine.run_one(
                work_audio, engine_kind=engine_kind, whisper_model=model, mode=mode,
                lang=lang, formats=formats, isolate_vocals=do_stem,
                demucs_model=demucs_model, words=words, decoding=decoding, chunk=chunk,
                demucs_device=demucs_device, model_name=MODEL_NAME, log=log,
            )
            # Copy every output into the fixed OUTPUT_DIR so files are easy to find.
            to_save = list(result["outputs"])
            if do_stem and result["vocals"]:
                to_save.append(result["vocals"])
            for p in to_save:
                dest = OUTPUT_DIR / Path(p).name
                try:
                    shutil.copy2(p, dest)
                    all_outputs.append(str(dest))
                except Exception:
                    all_outputs.append(str(p))
            log(f"saved to {OUTPUT_DIR}")
            header = f"### {src.name}"
            transcript_parts.append(f"{header}\n\n{result['text'] or '(no speech detected)'}")
        except Exception as e:
            log(f"ERROR on {src.name}: {e}")
            transcript_parts.append(f"### {src.name}\n\n_ERROR: {e}_")
        gc.collect()
        yield status(), "\n\n---\n\n".join(transcript_parts), all_outputs

    progress(1.0, desc="Done")
    log(f"\nFinished {len(paths)} file(s).")
    yield status(), "\n\n---\n\n".join(transcript_parts), all_outputs


with gr.Blocks(title="Punjabi/Hindi Transcriber") as demo:
    gr.Markdown(
        "# 🎙️ Local Transcriber — Punjabi / Hindi\n"
        "Whisper **large-v3** on your GPU. Choose **Speech** for stories/dialogue, "
        "**Song** for music (with optional Demucs vocal isolation)."
    )
    with gr.Row():
        with gr.Column(scale=1):
            files = gr.File(
                label="Audio files (single or batch, max 10)",
                file_count="multiple",
                file_types=["audio", "video"],
            )
            engine_sel = gr.Dropdown(
                list(ENGINES), value="IndicConformer 600M (Punjabi/Hindi)", label="Engine",
                info="IndicConformer/IndicWhisper = Punjabi/Hindi (use these). Whisper = other languages only.",
            )
            mode = gr.Radio(list(MODES), value="Speech / Story", label="Mode (Whisper only)")
            lang = gr.Dropdown(list(LANGS), value="Punjabi (pa)", label="Language")
            with gr.Accordion("Options", open=True):
                do_stem = gr.Checkbox(
                    label="Isolate vocals with Demucs (recommended for songs)",
                    value=False,
                )
                demucs_model = gr.Dropdown(
                    ["htdemucs", "htdemucs_ft"], value="htdemucs",
                    label="Demucs model (ft = slower, cleaner)",
                )
                decoding = gr.Dropdown(
                    ["rnnt", "ctc"], value="rnnt",
                    label="Conformer decoding (rnnt = cleaner, ctc = more complete on songs)",
                )
                chunk = gr.Dropdown(
                    ["window", "vad"], value="window",
                    label="Conformer chunking (window = captures full song incl. start; vad = silence-based)",
                )
                formats = gr.CheckboxGroup(
                    ["txt", "srt", "vtt", "json"], value=["txt", "srt", "json"],
                    label="Output formats",
                )
                words = gr.Checkbox(label="Word-level timestamps in JSON (Whisper only)", value=False)
            run = gr.Button("Transcribe", variant="primary")
        with gr.Column(scale=2):
            transcript = gr.Markdown(label="Transcript")
            downloads = gr.Files(label="Outputs (also saved to E:\\Transcribe\\outputs\\)")
            status = gr.Textbox(label="Log", lines=12, max_lines=12, autoscroll=True)

    # Auto-suggest vocal isolation when Song mode is picked.
    def on_mode(m):
        return gr.update(value=(MODES.get(m) == "song"))
    mode.change(on_mode, inputs=mode, outputs=do_stem)

    run.click(
        transcribe_ui,
        inputs=[files, engine_sel, mode, lang, do_stem, demucs_model, decoding, chunk, formats, words],
        outputs=[status, transcript, downloads],
    )


if __name__ == "__main__":
    demo.queue().launch(server_name="0.0.0.0", server_port=7860, inbrowser=False)
