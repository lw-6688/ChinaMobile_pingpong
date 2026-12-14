import os
from pathlib import Path
import sys
from threading import Event
import time
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "eagle_eye/src")]

from stream_tap import StreamTap


class FakeWriter:
    def __init__(self, release, started):
        self.release = release
        self.started = started
        self.frames = []

    def isOpened(self):
        return True

    def write(self, frame):
        self.started.set()
        self.release.wait(5)
        self.frames.append(int(frame[0, 0, 0]))

    def release(self):
        pass


def wait_until(predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


class StreamTapTests(unittest.TestCase):
    def test_sync_only_marks_target_and_later_encoder_frames(self):
        seen = []
        class Writer:
            def isOpened(self):
                return True

            def write(self, frame):
                seen.append(int(frame[45, 45, 2]))

            def release(self):
                pass

        tap = StreamTap("rtmp://test/eagle", overlay_ms=200, fps=10,
                        writer_factory=lambda *args: Writer())
        try:
            frame = np.zeros((100, 100, 3), np.uint8)
            tap.offer(frame)
            tap.offer(frame)
            tap.mark(1, 45, 45)
            tap.offer(frame)
            tap.offer(frame)
            self.assertTrue(wait_until(lambda: len(seen) == 2))
            self.assertEqual(seen, [0, 255])
            self.assertEqual(tap.stats()["late"], 0)
            tap.mark(0, 50, 50)
            tap.offer(frame)
            self.assertTrue(wait_until(lambda: len(seen) == 3))
            self.assertEqual(tap.stats()["late"], 1)
            self.assertEqual(tap.stats()["max_late_frames"], 2)
            self.assertFalse(frame.any())
        finally:
            tap.close()

    def test_track_draws_synced_ball_trail_without_touching_input(self):
        seen = []
        class Writer:
            def isOpened(self):
                return True

            def write(self, frame):
                seen.append(frame.copy())

            def release(self):
                pass

        with patch.dict(os.environ, {"EAGLE_OVERLAY_TRAIL": "1"}):
            tap = StreamTap("rtmp://test/eagle", overlay_ms=200, fps=10,
                            writer_factory=lambda *args: Writer())
        try:
            frame = np.zeros((100, 100, 3), np.uint8)
            tap.track(1, 20, 20, 0.9)
            tap.track(2, 40, 20, 0.9)
            tap.track(2, 99, 99, 0.2)
            for _ in range(4):
                tap.offer(frame)
            self.assertTrue(wait_until(lambda: len(seen) == 2))
            self.assertEqual(int(seen[0][20, 20, 1]), 0)
            self.assertGreater(int(seen[1][20, 20, 1]), 0)
            self.assertFalse(frame.any())
            self.assertEqual(tap.stats()["tracked"], 2)
            self.assertEqual(tap.stats()["late"], 0)
        finally:
            tap.close()

    def test_track_is_hidden_by_default(self):
        seen = []
        class Writer:
            def isOpened(self):
                return True

            def write(self, frame):
                seen.append(frame.copy())

            def release(self):
                pass

        with patch.dict(os.environ, {"EAGLE_OVERLAY_TRAIL": "0"}):
            tap = StreamTap("rtmp://test/eagle", overlay_ms=200, fps=10,
                            writer_factory=lambda *args: Writer())
        try:
            frame = np.zeros((100, 100, 3), np.uint8)
            tap.track(1, 20, 20, 0.9)
            tap.track(2, 40, 20, 0.9)
            for _ in range(4):
                tap.offer(frame)
            self.assertTrue(wait_until(lambda: len(seen) == 2))
            self.assertFalse(seen[0].any())
            self.assertFalse(seen[1].any())
            self.assertFalse(frame.any())
            self.assertEqual(tap.stats()["tracked"], 0)
            self.assertEqual(tap.stats()["late"], 0)
        finally:
            tap.close()

    def test_bounded_queue_drops_instead_of_blocking(self):
        release, started = Event(), Event()
        tap = StreamTap("rtmp://test/eagle", queue_size=1,
                        writer_factory=lambda width, height: FakeWriter(release, started))
        try:
            tap.offer(np.zeros((4, 4, 3), np.uint8))
            self.assertTrue(started.wait(2))
            tap.offer(np.ones((4, 4, 3), np.uint8))
            tap.offer(np.full((4, 4, 3), 2, np.uint8))
            self.assertTrue(wait_until(lambda: tap.counts["dropped"] == 1))
            release.set()
            self.assertTrue(wait_until(lambda: tap.counts["written"] == 2))
            self.assertEqual(tap.counts["offered"], 3)
            self.assertIsNone(tap.error)
        finally:
            release.set()
            tap.close()

    def test_unopened_writer_disables_the_tap(self):
        tap = StreamTap("rtmp://test/eagle", writer_factory=lambda width, height: None)
        try:
            tap.offer(np.zeros((4, 4, 3), np.uint8))
            self.assertTrue(wait_until(lambda: tap.error is not None))
            tap.offer(np.zeros((4, 4, 3), np.uint8))
            self.assertEqual(tap.counts["written"], 0)
            self.assertEqual(tap.counts["dropped"], 0)
        finally:
            tap.close()
        self.assertIn("GStreamer", tap.error)

    def test_close_without_frames(self):
        tap = StreamTap("rtmp://test/eagle", writer_factory=lambda width, height: None)
        tap.close()
        self.assertEqual(tap.counts["offered"], 0)
        self.assertIsNone(tap.error)


if __name__ == "__main__":
    unittest.main()
