from pathlib import Path
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "eagle_eye/src"),
    str(ROOT / "submission/src/participant/pingpang"),
    str(ROOT / "archive/preliminary/participant/pingpang"),  # Official core types
]
from core.types import Landing
from online_landings import OnlineLandings, rebound
from visual_review import VisualReview


class OnlineTests(unittest.TestCase):
    def setUp(self):
        self.boxes = [(0, (20, 80, 200, 140), 1920, 1080)]
        self.track = [(i, 60 + i * 8, y, .9)
                      for i, y in enumerate((100, 94, 91, 95, 101, 94, 91))]
        self.anchor = Landing(0, 60, 100)
        self.stream = OnlineLandings(SimpleNamespace(width=1920, height=1080), True)

    def test_small_arc(self):
        result = rebound(self.anchor, 4, self.track, self.boxes, 1920)
        self.assertEqual(result.frame_id, 4)
        self.assertIsNone(rebound(None, 4, self.track, self.boxes, 1920))
        self.assertIsNone(rebound(self.anchor, 4, self.track, [], 1920))
        self.assertIsNone(rebound(self.anchor, 4, self.track[2:], self.boxes, 1920))
        self.track[2] = (2, 50, 91, .95)
        self.assertIsNone(rebound(self.anchor, 4, self.track, self.boxes, 1920))

    def test_early_and_no_duplicate(self):
        view = SimpleNamespace(trajectory=self.track, table_boxes=self.boxes)
        hit = Landing(4, 92, 101)
        self.assertEqual(self.stream.adaptive_step(view, [hit], 2, False), (hit, "early"))
        self.assertIsNone(self.stream.adaptive_step(view, [hit], 4, False))
        self.assertIsNone(self.stream.adaptive_step(view, [hit], 7, False))

    def test_deceleration_is_rechecked(self):
        view = SimpleNamespace(trajectory=[(i, x, y, .94)
                                          for i, (x, y) in enumerate(zip((50, 75, 100, 110, 120),
                                                                          (60, 85, 100, 105, 107)))],
                               table_boxes=self.boxes)
        hit = Landing(2, 100, 100)
        self.assertIsNone(self.stream.adaptive_step(view, [hit], 2, False))
        self.assertEqual(self.stream.adaptive_step(view, [hit], 5, False), (hit, "review"))

    def test_oblique_motion(self):
        view = SimpleNamespace(trajectory=[(i, 60 + 20*i, y, .94)
                                          for i, y in enumerate((60, 85, 100, 105, 107))],
                               table_boxes=self.boxes)
        hit = Landing(2, 100, 100)
        self.assertEqual(self.stream.adaptive_step(view, [hit], 2, False), (hit, "motion"))
        self.assertIsNone(self.stream.adaptive_step(view, [hit], 5, False))

    def test_ordered_review(self):
        review = VisualReview(self.stream.video, None)
        future = Future()
        review.pending.append((self.anchor, "occlusion", future, 0))
        review.pending.append((Landing(5, 10, 20), "motion", None, 1))
        self.assertEqual(list(review.ready()), [])
        future.set_result(True)
        self.assertEqual([item[0].frame_id for item in review.ready()], [0, 5])
        self.assertEqual(list(review.ready(flush=True)), [])

    def test_timed_review_blocks_later_publication(self):
        with ThreadPoolExecutor(max_workers=1) as pool:
            review = VisualReview(self.stream.video, pool)
            def confirm(view, frame):
                return frame == 0
            future = review._schedule(confirm, None, 0)
            review.pending.append((self.anchor, "occlusion", future, 0))
            later = Landing(5, 15, 20)
            review.submit(SimpleNamespace(trajectory=[]), self.stream, 5, (later, "motion"), {5: 1})
            self.assertEqual([x[0] for x in review.ready(flush=True)], [self.anchor, later])
            first, second = review.timings
            self.assertTrue(first["accepted"])
            self.assertGreaterEqual(first["work_ms"], 0)
            self.assertGreaterEqual(first["queue_ms"], 0)
            self.assertEqual(second["check"], "ordered_wait")
            self.assertGreaterEqual(second["wait_ms"], 0)
            self.assertFalse(review.waiting)

    def test_rejected_review_and_bounded_frames(self):
        review = VisualReview(self.stream.video, None)
        for i in range(100):
            review.remember(i, object())
        self.assertEqual(sorted(review.frames), list(range(88, 100)))
        future = Future()
        future.set_result(False)
        review.pending.append((self.anchor, "motion", future, 0))
        review.pending.append((Landing(7, 10, 20), "motion", None, 1))
        self.assertEqual([item[0].frame_id for item in review.ready()], [7])
        self.assertEqual(review.counts["rejected_motion"], 1)

    def test_torso_rejects_outside_first_observation(self):
        review = VisualReview(self.stream.video, None)
        view = SimpleNamespace(_pose_at=Mock())
        outside = [(np.zeros(2), 50, -.2), (np.ones(2), 80, -.1)]
        with patch("visual_review.torso_regions", return_value=outside):
            self.assertFalse(review._torso(view, 15, np.zeros(2), np.ones(2)))
        self.assertEqual(view._pose_at.call_count, 1)

    def test_refresh_needs_distinct_frames_and_does_not_mutate_history(self):
        review = VisualReview(self.stream.video, None, refresh_surface=True)
        hull = np.array([[0, 0], [180, 0], [180, 170], [0, 170]], np.float32)
        track = [(0, 10, 95, .9), (6, 70, 100, .9), (7, 80, 90, .9), (8, 90, 80, .9)]
        points = {f: (x, y) for f, x, y, _ in track}
        solution = SimpleNamespace(trajectory=track, surfaces=[(6, hull)], table_boxes=self.boxes,
                                   motion_params={"motion_noise": 2})
        with patch("visual_review.find_surface", return_value=hull) as locate:
            review.remember(6, object())
            self.assertIsNone(review._refresh(solution, 6, points))
            locate.assert_not_called()
            review.remember(8, object())
            self.assertEqual(review._refresh(solution, 6, points).frame_id, 6)
            self.assertEqual(len(solution.surfaces), 1)
            self.assertIsNone(review._refresh(solution, 6, {**points, 4: (40, 90)}))
            locate.assert_called_once()


if __name__ == "__main__":
    unittest.main()
