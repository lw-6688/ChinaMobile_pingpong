"""Frame rates for a live pipeline, without averaging away gaps or catch-up."""
from collections import deque
from math import isfinite


class LiveMetrics:
    def __init__(self):
        self.last_ms = None
        self.captured = 0
        self.gaps = 0
        self.worst_ms = 0.0
        self.peak_backlog = 0
        self.history = deque(maxlen=6)
        self.snapshot = (0, None, 0, 0)

    def capture(self, timestamp_ms):
        # Single producer. Publish the count and its timestamp together.
        if not isfinite(timestamp_ms) or timestamp_ms <= 0:
            self.gaps = None
        elif self.last_ms is not None and self.gaps is not None:
            interval = timestamp_ms - self.last_ms
            if interval <= 0:
                self.gaps = None
            else:
                self.worst_ms = max(self.worst_ms, interval)
                self.gaps += int(interval > 50)
        self.last_ms = timestamp_ms
        self.captured += 1
        self.snapshot = (self.captured, timestamp_ms, self.gaps, self.worst_ms)

    def complete(self, now, processed):
        # Single consumer. Start measuring after model and camera warm-up.
        captured, stamp, gaps, worst = self.snapshot
        backlog = max(0, captured - processed)
        self.peak_backlog = max(self.peak_backlog, backlog)
        sample = (now, processed, captured, stamp, gaps)
        if not self.history:
            self.history.append(sample)
            return None
        previous = self.history[-1]
        if now - previous[0] < 1:
            return None
        self.history.append(sample)
        oldest = self.history[0]

        def capture_fps(start):
            if gaps is None or stamp is None or start[3] is None:
                return None
            if stamp <= start[3]:
                return 0.0
            return round((captured - start[2]) * 1000 / (stamp - start[3]), 2)

        def inference_fps(start):
            return round((processed - start[1]) / (now - start[0]), 2)

        return dict(captured=captured, processed=processed, gaps=gaps,
                    new_gaps=None if gaps is None else gaps - previous[4],
                    max_interval_ms=round(worst, 2) if gaps is not None else None,
                    fps=inference_fps(previous), capture_fps=capture_fps(previous),
                    fps_5s=inference_fps(oldest), capture_fps_5s=capture_fps(oldest),
                    window_s=round(now - oldest[0], 2), backlog=backlog,
                    peak_backlog=self.peak_backlog)
