from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "eagle_eye/src"), str(ROOT / "eagle_eye/service")]

from live_metrics import LiveMetrics
from sessions import cooling_metrics


class LiveMetricsTests(unittest.TestCase):
    def test_source_clock_and_catch_up_are_separate(self):
        metrics = LiveMetrics()
        metrics.capture(1000)
        self.assertIsNone(metrics.complete(10, 1))
        for second, count in enumerate([25, 35, 30, 30, 30, 30], 1):
            for _ in range(30):
                metrics.capture(metrics.last_ms + 1000 / 30)
            processed = 1 + second * 30 - (5 if second == 1 else 0)
            h = metrics.complete(10 + second, processed)
            self.assertEqual(h["fps"], count)
            self.assertEqual(h["capture_fps"], 30)
            self.assertEqual(h["peak_backlog"], 5)
            self.assertEqual(h["gaps"], 0)
        self.assertEqual(h["fps_5s"], 31)
        self.assertEqual(h["window_s"], 5)
        self.assertEqual(h["capture_fps_5s"], 30)
        self.assertEqual(h["backlog"], 0)

    def test_timestamp_gaps_and_invalid_source_clock(self):
        metrics = LiveMetrics()
        metrics.capture(500)
        metrics.complete(0, 1)
        metrics.capture(550)
        metrics.capture(617)
        sample = metrics.complete(1, 3)
        self.assertEqual(sample["new_gaps"], 1)
        self.assertEqual(sample["max_interval_ms"], 67)
        metrics.capture(650)
        self.assertEqual(metrics.complete(2, 4)["new_gaps"], 0)
        metrics.capture(640)
        sample = metrics.complete(3, 5)
        for key in ("gaps", "new_gaps", "capture_fps", "capture_fps_5s"):
            self.assertIsNone(sample[key])

    def test_hwmon_by_name_not_enumeration_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for slot, kind in [("hwmon8", "pwm_tach"), ("hwmon2", "soctherm_oc")]:
                (root / slot).mkdir()
                (root / slot / "name").write_text(kind)
            (root / "hwmon8/rpm").write_text("4110")
            for i in range(1, 4):
                (root / "hwmon2" / f"oc{i}_event_cnt").write_text(str(i))
            self.assertEqual(cooling_metrics(root), {"fan_rpm": 4110, "oc1": 1, "oc2": 2, "oc3": 3})

