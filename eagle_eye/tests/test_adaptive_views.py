"""CPU checks against the release detector, including reused output buffers."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "eagle_eye/src"),
    str(ROOT / "submission/src/participant/pingpang"),
    str(ROOT / "archive/preliminary/participant/pingpang"),  # Official core types
]
from adaptive_views import AdaptiveDetector, POLICIES, cached_gap_fill
from participant import ball_vote_detector
from participant.exposure_recovery import ExposureRetry


class FakeEngine:
    def __init__(self):
        self.output = np.zeros((1, 3, 288, 512), np.float32)
        self.calls = 0

    def __call__(self, array):
        self.calls += 1
        self.output.fill(0)
        for channel in range(3):
            # Decode a synthetic frame number and mirror direction.
            red = array[0, 3 * channel, 0]
            flipped = red[0] > red[-1]
            frame = round(float((red.min() * .229 + .485) * 255))
            x = 200 + frame + channel + int(flipped)
            score = (.95, .75, .71, .20, .93, .12, .12)[frame % 7]
            if flipped and frame % 7 == 3:
                score = .91
            self.output[0, channel, 80, 511 - x if flipped else x] = score
        return self.output


def run(policy, length, early=False):
    original, mirror = FakeEngine(), FakeEngine()
    cls = AdaptiveDetector if policy else ExposureRetry
    extra = dict(policy=policy, early_retry=early) if policy else {}
    detector = cls(original, "test.onnx", mode="gap_fill", reflected_infer=mirror,
                   input_buffer=np.empty((1, 9, 288, 512), np.float32), **extra)
    detector._reflected = lambda a: mirror(a)[0, ..., ::-1].copy()
    try:
        points = []
        for index in range(length):
            image = np.full((288, 512, 3), index, np.uint8)
            image[:, -1] += 1
            point = detector.detect(image, 1920, 1080)
            if point is not None:
                points.append(point)
            assert len(detector.pending) <= 2
            if policy:
                assert len(detector.windows) <= 2
        points.extend(detector.flush())
        assert not detector.flush()
        if policy in ("budget", "burst"):
            rate = 3 if policy == "budget" else 4
            assert 0 <= detector.mirror_credit <= rate * 10
            assert detector.mirrors * 10 <= rate * (10 + max(0, length - 1))
        detector.reset()
        assert not detector.pending and detector.previous is None
        if policy:
            assert not detector.mirrors and not detector.limited_targets
        return points, original.calls, mirror.calls
    finally:
        detector.pool.shutdown()


class AdaptiveTests(unittest.TestCase):
    def test_priority_borrows_only_for_sustained_descent(self):
        detector = object.__new__(AdaptiveDetector)
        detector.policy = "priority"
        detector.width, detector.height = 1920, 1080
        detector.pending = {3: {}}
        detector.windows = {end: () for end in (3, 4, 5)}
        detector._supported = lambda target: True
        for heights, expected in [((12, 18, 24), [4, 5]), ((12, 18, 15), [])]:
            with self.subTest(heights=heights):
                filled = []
                detector._fill = lambda target, only: filled.append(only)
                detector.recent = [{"frame_id": f, "y": y} for f, y in enumerate(heights)]
                detector.mirror_credit = detector.priority_passes = detector.limited_targets = 0
                detector._cascade(3, detector.pending[3])
                self.assertEqual(filled, expected)
                self.assertEqual(detector.mirror_credit, -10 * len(expected))
                self.assertEqual(detector.priority_passes, len(expected))
                self.assertEqual(detector.limited_targets, 1)

    def test_cached_vote_order_and_incremental_mirrors(self):
        for columns in ((3, 4, 5, 6, 7, 8), (0, 5, 23, 24, 23, 4), (0, 0, 0, 0, 0, 0)):
            votes, cache = {}, {}
            for channel, x in zip((2, 1, 0, 4, 3, 5), columns):
                heat = np.zeros((16, 32), dtype=np.float32)
                if x:
                    heat[5, x] = .73 if channel == 1 else .9
                votes[channel] = heat
                self.assertEqual(cached_gap_fill(votes, cache, 1920, 1080),
                                 ball_vote_detector.fuse(votes, 1920, 1080, "gap_fill"))

    def test_full_mirror_cache_equivalence(self):
        for early in (False, True):
            self.assertEqual(run("continuity", 24, early), run("cached", 24, early))

    def test_baseline(self):
        for length in (0, 1, 2, 3, 21):
            with self.subTest(length=length):
                self.assertEqual(run(None, length)[0], run("deferred", length)[0])

    def test_early_exit(self):
        for policy in POLICIES:
            with self.subTest(policy=policy):
                points, calls, mirrors = run(policy, 21)
                early_points, early_calls, early_mirrors = run(policy, 21, True)
                self.assertGreater(calls, 21)
                self.assertEqual((points, calls), (early_points, early_calls))
                self.assertLessEqual(early_mirrors, mirrors)
                frames = [p["frame_id"] for p in points]
                self.assertEqual(frames, sorted(set(frames)))
                self.assertTrue(all(0 <= f < 21 for f in frames))


if __name__ == "__main__":
    unittest.main()
