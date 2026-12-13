# Hand Gesture Recognition — Interactive Instructor Intro

A real-time computer vision application originally developed and tested in September 2026 by Ahmad Atef Hasan Alomari (according to the author's account). This is a portable edition of the recovered original Python source, not a new replacement project. The original gesture algorithms, visual effects, sequencing and audio timing are retained.

## Features

- Real-time webcam hand landmark detection for up to two hands using MediaPipe.
- Index-finger circle recognition and a circle-signature animation.
- Two-hand alignment followed by a vertical screen-rift effect.
- Energy-core charging followed by a horizontal tear effect.
- Cinematic overlays, animated presenter introductions and optional audio.
- Configurable camera, mirroring, orientation, display mode and starting stage.

## How the gestures work

| Stage | Interaction |
| --- | --- |
| Circle signature | Point the index finger and trace a large closed circle within four seconds. |
| Vertical rift | Bring two open palms close together, hold for 2.5 seconds, then separate vertically. |
| Energy core | Bring both hands close together for 5.5 seconds, then move them apart to reveal the horizontal tear. |

The program uses hand centers, screen-relative distance thresholds, finger positions, elapsed time and a multi-stage state machine. It applies visual effects to live camera frames. Press **Q** to exit.

## Installation (Windows)

Use Python 3.11 (64-bit), a webcam, and a desktop graphical session.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe instructor_intro_final_audio_timing.py --mute
```

On macOS/Linux, use `python3.11 -m venv .venv` and `.venv/bin/python` for the equivalent commands. Grant camera access if prompted.

## Launch options

```powershell
.venv\Scripts\python.exe instructor_intro_final_audio_timing.py --camera 1 --fullscreen --rotate --mute
.venv\Scripts\python.exe instructor_intro_final_audio_timing.py --stage energy --mute
```

- `--camera 0`: default webcam; try 1 for an external camera.
- `--rotate`: rotate the camera 180 degrees.
- `--no-mirror`: disable horizontal mirroring.
- `--fullscreen`: use full-screen mode, otherwise windowed.
- `--stage circle|rift|energy`: choose the first stage, useful for independently demonstrating a gesture.
- `--mute`: disable audio; recommended when audio assets are missing.
- `--audio-dir PATH`: override the optional audio directory.

The original audio files were not recovered. To enable voice playback, place authorized audio files named `guest_one.mp3`, `guest_two.mp3`, and `ahmad_intro.mp3` inside an `audio/` directory beside the script. Missing files are skipped. Do not upload private recordings without permission.

## Repository structure

- `instructor_intro_final_audio_timing.py` — recovered original application, adapted for portability
- `settings.py` — argument parser and portable launch configuration
- `requirements.txt` — Python package versions
- `test_settings.py` — configuration unit tests

## Verification

```powershell
.venv\Scripts\python.exe -m unittest -v
```

The author reports testing the original program. During preparation of this portable edition, Python syntax compilation and four configuration unit tests passed. Webcam, sound and full graphical execution of the adapted version remain unverified in the current environment. No recognition accuracy or FPS benchmark is claimed.

## Provenance and privacy

Original creation: September 2026. Portability and documentation were prepared with AI assistance in December 2026. The recovered source is preserved privately unchanged. This public-ready copy changes machine-specific configuration, masks other presenters' displayed names, and omits voice recordings; the gesture and rendering logic remains in the application.

No webcam recording or upload is implemented; frames are processed locally.
