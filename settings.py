"""Portable launch settings for the recovered instructor-intro application."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Gesture-controlled instructor intro")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default 0)")
    parser.add_argument("--rotate", action="store_true", help="Rotate the camera 180 degrees")
    parser.add_argument("--no-mirror", action="store_true", help="Disable horizontal mirroring")
    parser.add_argument("--fullscreen", action="store_true", help="Run fullscreen")
    parser.add_argument("--audio-dir", type=Path, default=ROOT / "audio", help="Optional local MP3 directory")
    parser.add_argument("--mute", action="store_true", help="Disable audio playback")
    parser.add_argument("--stage", choices=["circle", "rift", "energy"], default="circle", help="Start at a selected gesture stage")
    args = parser.parse_args(argv)
    if args.camera < 0:
        parser.error("--camera must be zero or greater")
    return args
