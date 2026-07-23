the UI runs as long as that terminal process is alive. To relaunch it anytime (e.g., after a reboot), just run /mnt/e/Transcribe/ui.sh.
http://localhost:7860

##

One command builds your corpus:
/mnt/e/Transcribe/pipeline.sh "<file-or-folder>" --mode song    # songs
/mnt/e/Transcribe/pipeline.sh "<file-or-folder>" --mode story   # stories

##

How to use it

# Single Punjabi file → writes .txt .srt .vtt .json next to it
/mnt/e/Transcribe/transcribe.sh /mnt/e/Audio/clip.mp3 --lang pa

# Single Hindi file, only text + subtitles
/mnt/e/Transcribe/transcribe.sh /mnt/e/Audio/clip.m4a --lang hi --formats txt srt

# Batch a folder (auto-caps at 10 files, 3s pause between each)
/mnt/e/Transcribe/transcribe.sh /mnt/e/Audio/ --lang hi

# Auto-detect language (omit --lang)
/mnt/e/Transcribe/transcribe.sh /mnt/e/Audio/clip.wav

Handy flags: --max-files 20 (raise the batch cap), --delay 5 (longer pause between files), --words (word-level timestamps in JSON), --device cpu (force CPU).

Two harmless notes

- The onnxruntime ... GPU device discovery failed line is co runtime probing WSL's sysfs; it falls back cleanly andWhisper itself still runs on CUDA (proven by the forced-cuda success).

##

Why the venv is in /home/sdxsd/.venvs/ and not the project:

1. Speed. Your project sits on /mnt/e — a Windows NTFS drive accessed through WSL's drvfs layer. A venv is thousands of small files plus 2.6 GB of CUDA .so libraries. On drvfs that's much slower both to install and to load at runtime. On the Linux-native filesystem (/home), it's fast.
2. Reliability. drvfs handles Unix symlinks, exec bits, and file permissions poorly — venvs can misbehave or fail to activate there.
3. Cleanliness. Keeps 2.6 GB off your E: drive and out of anything you'd back up or commit. The project stays as just two small scripts.

You never need to see or touch the venv — transcribe.sh already knows its path and activates it for you. That's the whole point of the launcher.

If you'd genuinely prefer everything in one folder, I can relocate it into the project (e.g. /mnt/e/Transcribe/.venv) and update the launcher — but I'd recommend against it for the speed/reliability reasons above.