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
from adaptive_views import AdaptiveDetector, POLICIES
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
        detector.reset()
        assert not detector.pending and detector.previous is None
        return points, original.calls, mirror.calls
    finally:
        detector.pool.shutdown()


class AdaptiveTests(unittest.TestCase):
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
