from pathlib import Path
import sys
from threading import Event
import time
import unittest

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
