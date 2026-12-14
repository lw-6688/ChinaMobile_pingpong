from pathlib import Path
import json
import sys
import tempfile
import time
import types
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "eagle_eye/src")]

from analysis_tap import (AnalysisTap, canonical_quad, long_axis_vertical, order_quad,
                          quad_from_hull)


def person(cx, foot_y=380, wrist=None):
    joints = [[cx, 150, 0.9] for _ in range(17)]
    joints[5] = [cx - 40, 150, 0.95]
    joints[6] = [cx + 40, 150, 0.95]
    joints[11] = [cx - 30, 260, 0.9]
    joints[12] = [cx + 30, 260, 0.9]
    joints[15] = [cx - 25, foot_y, 0.9]
    joints[16] = [cx + 25, foot_y, 0.9]
    if wrist:
        joints[9] = [wrist[0], wrist[1], 0.9]
        joints[7] = [wrist[0] - 30, wrist[1] + 20, 0.8]
    return joints


def wait_until(predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


class QuadTests(unittest.TestCase):
    def test_order_quad_starts_top_left_and_is_clockwise(self):
        points = np.array([[900, 500], [100, 500], [900, 100], [100, 100]], np.float32)
        quad = order_quad(points)
        self.assertEqual(quad.tolist(), [[100, 100], [900, 100], [900, 500], [100, 500]])

    def test_canonical_rotation_and_axis_hint(self):
        quad = [[10, 20], [90, 15], [95, 60], [5, 65]]
        self.assertEqual(canonical_quad(quad, False), quad)
        self.assertEqual(canonical_quad(quad, True), [quad[1], quad[2], quad[3], quad[0]])
        self.assertTrue(long_axis_vertical("0"))
        self.assertFalse(long_axis_vertical("45°"))
        self.assertFalse(long_axis_vertical("90"))

    def test_box_fallback(self):
        quad = quad_from_hull(None, [10, 20, 110, 70])
        self.assertEqual(quad.tolist(), [[10, 20], [110, 20], [110, 70], [10, 70]])


class AnalysisTapTests(unittest.TestCase):
    def make_tap(self, folder, sampler=None, angle="90"):
        video = types.SimpleNamespace(video_id="cam", width=1000, height=600, fps=30.0)
        return AnalysisTap(folder, video, angle=angle, pose_every=2, topdown_every=2,
                           pose_sampler=sampler)

    def test_records_pose_and_topdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []

            def sampler(index, rgb, callback):
                calls.append(index)
                callback([person(100), person(900)])

            tap = self.make_tap(tmp, sampler)
            try:
                solution = types.SimpleNamespace(
                    trajectory=[(0, 150, 220, 0.9)],
                    table_boxes=[(0, np.array([100, 100, 900, 500]), 1000, 600)],
                    surfaces=[(0, np.array([[100, 100], [900, 100], [900, 500], [100, 500]],
                                           np.float32))])
                tap.track(0, 150, 220, 0.9)
                frame = np.zeros((600, 1000, 3), np.uint8)
                frame[..., 1] = 120
                tap.frame(0, frame, solution)
                self.assertTrue(wait_until(lambda: tap.stats()["topdown"] >= 1))
                self.assertTrue(wait_until(lambda: tap.stats()["pose"] >= 1))
                records = [json.loads(line) for line in
                           (Path(tmp) / "analysis.jsonl").read_text().splitlines()]
                self.assertEqual([row["t"] for row in records], ["meta", "track", "table", "pose"])
                self.assertEqual(records[0]["video_id"], "cam")
                self.assertEqual(records[0]["angle"], "90")
                self.assertEqual(records[2]["q"], [[100, 100], [900, 100], [900, 500], [100, 500]])
                self.assertEqual(records[3]["f"], 0)
                self.assertEqual(len(records[3]["p"]), 2)
                image = cv2.imdecode(np.frombuffer((Path(tmp) / "topdown.jpg").read_bytes(),
                                                   np.uint8), cv2.IMREAD_COLOR)
                self.assertIsNotNone(image)
                self.assertEqual(image.shape[:2], (356, 640))
                self.assertEqual(calls, [0])
            finally:
                tap.close()
            self.assertTrue(tap.stats()["table_ready"])

    def test_track_dedupe_and_filters(self):
        with tempfile.TemporaryDirectory() as tmp:
            tap = self.make_tap(tmp)
            try:
                tap.track(5, 10, 10, 0.9)
                tap.track(5, 11, 10, 0.9)
                tap.track(4, 11, 10, 0.9)
                tap.track(6, 12, 10, 0.3)
                tap.track(7, 12, 10, 0.8)
                self.assertEqual(tap.stats()["track"], 2)
                self.assertEqual(tap.last_track_frame, 7)
                rows = [json.loads(line) for line in
                        (Path(tmp) / "analysis.jsonl").read_text().splitlines()]
                self.assertEqual([(row["f"], row["x"]) for row in rows[1:]], [(5, 10.0), (7, 12.0)])
            finally:
                tap.close()

    def test_pose_error_does_not_stick_pending(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []

            def sampler(index, rgb, callback):
                calls.append(index)
                callback(None, RuntimeError("pose failed"))
                return True

            tap = self.make_tap(tmp, sampler)
            try:
                solution = types.SimpleNamespace(trajectory=[], table_boxes=[], surfaces=[])
                frame = np.zeros((600, 1000, 3), np.uint8)
                tap.frame(0, frame, solution)
                tap.frame(1, frame, solution)
                tap.frame(2, frame, solution)
                self.assertEqual(tap.stats()["pose_errors"], 2)
                self.assertEqual(calls, [0, 2])
            finally:
                tap.close()

    def test_vertical_angle_rotates_canonical_corners(self):
        with tempfile.TemporaryDirectory() as tmp:
            tap = self.make_tap(tmp, angle="0")
            try:
                solution = types.SimpleNamespace(
                    trajectory=[], surfaces=[],
                    table_boxes=[(0, np.array([100, 100, 900, 500]), 1000, 600)])
                tap.frame(0, np.zeros((600, 1000, 3), np.uint8), solution)
                table = [json.loads(line) for line in
                         (Path(tmp) / "analysis.jsonl").read_text().splitlines()
                         if json.loads(line)["t"] == "table"][0]
                self.assertEqual(table["q"], [[900, 100], [900, 500], [100, 500], [100, 100]])
            finally:
                tap.close()


if __name__ == "__main__":
    unittest.main()
