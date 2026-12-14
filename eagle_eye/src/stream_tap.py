"""Optional H.264 tap for LAN playback; drops frames instead of backpressuring."""

import os
from collections import deque
from math import ceil
from queue import Empty, Full, Queue
from threading import Event, Thread

import cv2

DEFAULT_PIPELINE = (
    "appsrc is-live=true do-timestamp=true ! "
    "video/x-raw,format=BGR,width={width},height={height},framerate={fps}/1 ! "
    "queue max-size-buffers=2 leaky=downstream ! "
    "videoconvert ! video/x-raw,format=BGRx ! "
    "nvvidconv ! video/x-raw(memory:NVMM),width={out_width},height={out_height},format=NV12 ! "
    "nvv4l2h264enc bitrate={bitrate} iframeinterval={fps} idrinterval={fps} insert-sps-pps=true "
    "preset-level=1 control-rate=1 ! "
    "h264parse config-interval=1 ! flvmux streamable=true ! "
    "rtmpsink location={url} sync=false"
)


class StreamTap:
    """Encode offered RGB frames on a bounded queue; inference never waits."""

    def __init__(self, url, bitrate=2_500_000, fps=30, target_height=None, queue_size=3,
                 pipeline=None, writer_factory=None, overlay_ms=0):
        self.url = url
        self.bitrate = bitrate
        self.fps = fps
        self.target_height = target_height
        self.template = pipeline or os.environ.get("STREAM_PIPELINE", DEFAULT_PIPELINE)
        # Keep the delay on the encoder thread only. A missing frame never
        # changes another frame's index, even when the queue overflows.
        self.delay = ceil(overlay_ms * fps / 1000)
        self.frames = Queue(maxsize=queue_size + self.delay)
        self.landings = deque()
        self.track_points = deque()
        self.show_trail = os.environ.get("EAGLE_OVERLAY_TRAIL", "0") == "1"
        self.trail_frames = max(4, round(self.fps * 0.8))
        self.stopping = Event()
        self.counts = {"offered": 0, "written": 0, "dropped": 0, "tracked": 0}
        if self.delay:
            self.counts.update(markers=0, late=0, max_late_frames=0)
        self.error = None
        self.writer_factory = writer_factory or self._open_writer
        self.thread = Thread(target=self._run, name="stream-encoder", daemon=True)
        self.thread.start()

    def _output_size(self, width, height):
        if not self.target_height or height <= self.target_height:
            return width, height
        scale = self.target_height / height
        return max(2, round(width * scale / 2) * 2), self.target_height

    def _pipeline(self, width, height):
        out_width, out_height = self._output_size(width, height)
        return self.template.format(width=width, height=height, fps=self.fps,
                                    out_width=out_width, out_height=out_height,
                                    bitrate=self.bitrate, url=self.url)

    def _open_writer(self, width, height):
        return cv2.VideoWriter(self._pipeline(width, height), cv2.CAP_GSTREAMER, 0,
                               self.fps, (width, height))

    def offer(self, frame):
        self.counts["offered"] += 1
        if self.error is not None:
            return
        try:
            self.frames.put_nowait((self.counts["offered"] - 1, frame))
        except Full:
            self.counts["dropped"] += 1

    def mark(self, index, x, y):
        if self.delay:
            self.landings.append((index, round(x), round(y)))

    def track(self, index, x, y, confidence=1.0):
        if self.delay and self.show_trail and confidence >= 0.6:
            self.track_points.append((index, round(x), round(y)))
            self.counts["tracked"] += 1
            while len(self.track_points) > 512:
                self.track_points.popleft()

    def _overlay(self, index, frame, active, trail):
        future = deque()
        for _ in range(len(self.track_points)):
            target, x, y = self.track_points.popleft()
            if target > index:
                future.append((target, x, y))
            else:
                trail.append((target, x, y))
        self.track_points.extend(future)
        trail[:] = [point for point in trail
                    if index - self.trail_frames <= point[0] <= index]
        for _ in range(len(self.landings)):
            target, x, y = self.landings.popleft()
            if target > index:
                self.landings.append((target, x, y))
                continue
            age = index - target
            self.counts["markers"] += 1
            self.counts["late"] += int(age > 0)
            self.counts["max_late_frames"] = max(age, self.counts["max_late_frames"])
            active.append((target, x, y))
        painted = False

        def copy_once():
            nonlocal frame, painted
            if not painted:
                frame = frame.copy()  # never draw on the detector's input
                painted = True
            return frame

        points = sorted(trail, key=lambda point: point[0])
        if points and index - points[-1][0] <= 5:
            copy_once()
            for first, second in zip(points, points[1:]):
                if second[0] - first[0] > 5:
                    continue
                age = index - first[0]
                fade = max(0.0, 1.0 - age / self.trail_frames)
                color = (int(35 + 25 * fade), int(95 + 140 * fade), int(85 + 155 * fade))
                cv2.line(frame, (first[1], first[2]), (second[1], second[2]), color,
                         2 if fade < 0.5 else 3, cv2.LINE_AA)
            x, y = points[-1][1], points[-1][2]
            cv2.circle(frame, (x, y), 8, (25, 55, 40), -1, cv2.LINE_AA)
            cv2.circle(frame, (x, y), 5, (70, 245, 165), -1, cv2.LINE_AA)
        remaining = []
        for target, x, y in active:
            age = index - target
            if age >= self.fps:
                continue
            remaining.append((target, x, y))
            copy_once()
            radius = 14 + min(20, age * 2)
            cv2.circle(frame, (x, y), radius, (22, 30, 36), 7, cv2.LINE_AA)
            cv2.circle(frame, (x, y), radius, (28, 230, 255), 4, cv2.LINE_AA)
            cv2.circle(frame, (x, y), 6, (30, 60, 255), -1, cv2.LINE_AA)
        active[:] = remaining
        return frame

    def _pin(self):
        spec = os.environ.get("STREAM_THREAD_CPUS")
        if not spec or not hasattr(os, "sched_setaffinity"):
            return
        try:
            cpus = set()
            for part in spec.split(","):
                start, _, end = part.partition("-")
                cpus.update(range(int(start), int(end or start) + 1))
            os.sched_setaffinity(0, cpus)
        except Exception:
            pass

    def _run(self):
        self._pin()
        writer = None
        delayed, active, trail = deque(), [], []
        try:
            while True:
                if self.stopping.is_set() and self.frames.empty():
                    if not delayed:
                        break
                    index, frame = delayed.popleft()
                else:
                    try:
                        index, frame = self.frames.get(timeout=0.2)
                    except Empty:
                        continue
                    if self.delay:
                        delayed.append((index, frame))
                        if index - delayed[0][0] < self.delay:
                            continue
                        index, frame = delayed.popleft()
                if self.delay:
                    frame = self._overlay(index, frame, active, trail)
                if writer is None:
                    height, width = frame.shape[:2]
                    try:
                        writer = self.writer_factory(width, height)
                    except Exception as exc:
                        self.error = f"{type(exc).__name__}: {exc}"
                        return
                    if writer is None or not writer.isOpened():
                        self.error = "cannot open the GStreamer writer"
                        return
                try:
                    writer.write(frame)
                except Exception as exc:
                    self.error = f"{type(exc).__name__}: {exc}"
                    return
                self.counts["written"] += 1
        finally:
            if writer is not None:
                try:
                    writer.release()
                except Exception:
                    pass

    def stats(self):
        return {**self.counts, "error": self.error}

    def close(self):
        self.stopping.set()
        self.thread.join(timeout=2)
