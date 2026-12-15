from pathlib import Path
import json
import math
import sys
import tempfile
import time
import types
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "eagle_eye/src")]

from analysis_tap import (AnalysisTap, TABLE_ASPECT, _aspect_ratio_vote,
                          canonical_quad, find_table_quad, long_axis_vertical,
                          order_quad)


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


def wait_until(predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def table_frame(width=1000, height=600, quad=None):
    if quad is None:
        quad = [(100, 100), (900, 100), (900, 500), (100, 500)]
    bgr = np.full((height, width, 3), 45, np.uint8)
    pts = np.int32(quad)
    cv2.fillConvexPoly(bgr, pts, (190, 120, 80))
    cv2.polylines(bgr, [pts], True, (245, 245, 245), 8, cv2.LINE_AA)
    cv2.line(bgr, ((quad[0][0] + quad[3][0]) // 2, (quad[0][1] + quad[3][1]) // 2),
             ((quad[1][0] + quad[2][0]) // 2, (quad[1][1] + quad[2][1]) // 2),
             (245, 245, 245), 6, cv2.LINE_AA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def synthetic_rectangle(width=1000, height=600):
    focal = 1200.0
    intrinsic = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]], np.float64)
    rvec = np.array([1.15, 0.15, 0.35], np.float64)
    rotation, _ = cv2.Rodrigues(rvec)
    translation = np.array([0.1, 0.0, 6.2], np.float64)
    half_l, half_w = 2.74 / 2, 1.525 / 2
    world = np.array([[-half_l, -half_w, 0], [half_l, -half_w, 0],
                      [half_l, half_w, 0], [-half_l, half_w, 0]], np.float64)
    camera = (rotation @ world.T).T + translation
    projected = (intrinsic @ camera.T).T
    points = projected[:, :2] / projected[:, 2:3]
    return points


class QuadTests(unittest.TestCase):
    def test_order_quad_starts_top_left_and_is_clockwise(self):
        points = np.array([[900, 500], [100, 500], [900, 100], [100, 100]], np.float32)
        quad = order_quad(points)
        self.assertEqual(quad.tolist(), [[100, 100], [900, 100], [900, 500], [100, 500]])

    def test_axis_hint_parsing(self):
        self.assertTrue(long_axis_vertical("0"))
        self.assertTrue(long_axis_vertical("0度"))
        self.assertFalse(long_axis_vertical("45°"))
        self.assertFalse(long_axis_vertical("90"))

    def test_canonical_uses_angle_prior(self):
        quad = np.array([[100, 100], [900, 100], [900, 500], [100, 500]], np.float64)
        vertical = canonical_quad(quad, "0", 1000, 600)
        # long edge (physical length) must run along canonical edge 0 -> 1 (vertical here)
        self.assertEqual(vertical[0][0], vertical[1][0])
        horizontal = canonical_quad(quad, "90", 1000, 600)
        self.assertEqual(horizontal[0][1], horizontal[1][1])
        self.assertAlmostEqual(np.hypot(*(horizontal[1] - horizontal[0])), 800.0)
        self.assertAlmostEqual(np.hypot(*(horizontal[2] - horizontal[1])), 400.0)

    def test_aspect_vote_identifies_long_axis(self):
        quad = synthetic_rectangle()
        if cv2.contourArea(quad.astype(np.float32)) < 0:
            quad = quad[::-1]
        ratio = _aspect_ratio_vote(quad, 1000, 600)
        self.assertIsNotNone(ratio)
        self.assertAlmostEqual(ratio, TABLE_ASPECT, delta=0.25)
        rolled = np.roll(quad, -1, axis=0)
        rolled_ratio = _aspect_ratio_vote(rolled, 1000, 600)
        self.assertIsNotNone(rolled_ratio)
        self.assertLess(rolled_ratio, 1.0)
        canonical = canonical_quad(rolled, "45", 1000, 600)
        self.assertIsNotNone(_aspect_ratio_vote(canonical, 1000, 600))
        self.assertAlmostEqual(_aspect_ratio_vote(canonical, 1000, 600), TABLE_ASPECT, delta=0.25)

    def test_find_table_quad_on_drawn_frame(self):
        rgb = table_frame()
        result = find_table_quad(rgb, [100, 100, 900, 500])
        self.assertIsNotNone(result)
        quad = result["quad"]
        self.assertTrue(cv2.isContourConvex(np.int32(quad)))
        self.assertLess(abs(quad[:, 0].min() - 100), 15)
        self.assertLess(abs(quad[:, 0].max() - 900), 15)
        self.assertLess(abs(quad[:, 1].min() - 100), 15)
        self.assertLess(abs(quad[:, 1].max() - 500), 15)

    def test_find_table_quad_rejects_unrelated_scene(self):
        rgb = np.full((600, 1000, 3), 70, np.uint8)
        self.assertIsNone(find_table_quad(rgb, [100, 100, 900, 500]))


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
                return True

            tap = self.make_tap(tmp, sampler, angle="90")
            try:
                frame = table_frame()
                box = np.array([100, 100, 900, 500], np.float32)
                for index in (0, 1, 2):
                    solution = types.SimpleNamespace(
                        trajectory=[(index, 150, 220, 0.9)],
                        table_boxes=[(index, box, 1000, 600)], surfaces=[])
                    tap.track(index, 150, 220, 0.9)
                    tap.frame(index, frame, solution)
                    time.sleep(0.12)
                self.assertTrue(wait_until(lambda: tap.stats()["table_ready"]))
                self.assertTrue(wait_until(lambda: tap.stats()["pose"] >= 1))
                records = [json.loads(line) for line in
                           (Path(tmp) / "analysis.jsonl").read_text().splitlines()]
                kinds = {row["t"] for row in records}
                self.assertEqual(kinds, {"meta", "track", "table", "pose"})
                table = next(row for row in records if row["t"] == "table")
                quad = np.array(table["q"], np.float64)
                self.assertLess(abs(quad[:, 0].min() - 100), 15)
                self.assertLess(abs(quad[:, 0].max() - 900), 15)
                self.assertLess(abs(quad[:, 1].min() - 100), 15)
                self.assertLess(abs(quad[:, 1].max() - 500), 15)
                self.assertFalse((Path(tmp) / "topdown.jpg").exists())
                self.assertEqual(calls, [0, 2])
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

    def test_consensus_ignores_outlier_quad(self):
        with tempfile.TemporaryDirectory() as tmp:
            tap = self.make_tap(tmp)
            try:
                base = np.array([[100, 100], [900, 100], [900, 500], [100, 500]], np.float64)
                tap.candidates.extend([
                    (base, 2.0),
                    (base + np.array([2, 1]), 1.9),
                    (base + np.array([-3, 2]), 2.1),
                    (base + np.array([400, 0]), 2.5),
                ])
                consensus = tap._consensus()
                self.assertIsNotNone(consensus)
                quad, votes = consensus
                self.assertEqual(votes, 3)
                self.assertLess(abs(quad[0][0] - 100), 5)
            finally:
                tap.close()

    def test_locked_duplicate_does_not_rewrite_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            tap = self.make_tap(tmp, angle="90")
            try:
                frame = table_frame()
                box = np.array([100, 100, 900, 500], np.float32)
                for index in range(12):
                    solution = types.SimpleNamespace(
                        trajectory=[], table_boxes=[(index, box, 1000, 600)], surfaces=[])
                    tap.frame(index, frame, solution)
                    time.sleep(0.12)
                self.assertTrue(wait_until(lambda: tap.stats()["table_votes"] >= 2, timeout=5.0))
                rows = [json.loads(line) for line in
                        (Path(tmp) / "analysis.jsonl").read_text().splitlines()
                        if json.loads(line)["t"] == "table"]
                self.assertEqual(len(rows), 1)
            finally:
                tap.close()


if __name__ == "__main__":
    unittest.main()
