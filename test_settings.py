"""Tests for new portable launch settings; no webcam or external packages required."""
import unittest
import contextlib
import io
from pathlib import Path
from settings import parse_args, ROOT

class SettingsTests(unittest.TestCase):
    def test_defaults(self):
        options = parse_args([])
        self.assertEqual(options.camera, 0)
        self.assertFalse(options.rotate)
        self.assertFalse(options.fullscreen)
        self.assertFalse(options.mute)
        self.assertEqual(options.stage, "circle")
        self.assertEqual(options.audio_dir, ROOT / "audio")
    def test_flags(self):
        options = parse_args(["--camera", "1", "--fullscreen", "--no-mirror", "--rotate", "--mute", "--stage", "energy", "--audio-dir", "samples"])
        self.assertEqual(options.camera, 1)
        self.assertEqual(options.stage, "energy")
        self.assertTrue(all([options.fullscreen, options.no_mirror, options.rotate, options.mute]))
        self.assertEqual(options.audio_dir, Path("samples"))
    def test_invalid_camera(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["--camera", "-1"])
    def test_invalid_stage(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["--stage", "invalid"])

if __name__ == "__main__":
    unittest.main()
