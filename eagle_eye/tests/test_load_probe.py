import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "eagle_eye/src"), str(ROOT / "eagle_eye/scripts")]
from load_probe import preload
from score_online import score
from summarize_load import summarize


class LoadTests(unittest.TestCase):
    def test_memory_guard_before_camera_or_video(self):
        with patch.object(Path, "read_text", return_value="MemAvailable: 100 kB\n"), \
                patch("load_probe.cv2.VideoCapture") as opener:
            with self.assertRaises(MemoryError):
                preload("clip.mp4", 0, 900)
            opener.assert_not_called()

    def test_sampling_excludes_preload_and_cleanup(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            video = dict(video_id="stress", frames=60, fixture_repeats=2, loop_monotonic=[10, 12])
            (root/"timing.json").write_text(json.dumps({"videos": [video]}))
            row = " RAM 101/200MB CPU [10%@100,30%@100] EMC_FREQ 40% GR3D_FREQ 60% tj@57C VDD_IN 18300mW\n"
            (root/"tegrastats.log").write_text("9 preload\n10.1 first partial\n11" + row + "13 cleanup\n")
            result = summarize(root)
            self.assertEqual(result["samples"], 1)
            self.assertEqual(result["cpu_pct"]["mean"], 20)
            self.assertEqual(result["vdd_in_w"]["peak"], 18.3)
            self.assertEqual(result["loop_fps"], 30)
            with self.assertRaisesRegex(ValueError, "Repeated stress"):
                score(root, [])
