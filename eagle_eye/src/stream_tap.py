"""Optional H.264 tap for LAN playback; drops frames instead of backpressuring."""

import os
from queue import Empty, Full, Queue
from threading import Event, Thread

import cv2

DEFAULT_PIPELINE = (
    "appsrc is-live=true do-timestamp=true ! "
    "video/x-raw,format=BGR,width={width},height={height},framerate={fps}/1 ! "
    "queue max-size-buffers=2 leaky=downstream ! "
    "videoconvert ! video/x-raw,format=BGRx ! "
    "nvvidconv ! video/x-raw(memory:NVMM),width={out_width},height={out_height},format=NV12 ! "
    "nvv4l2h264enc bitrate={bitrate} iframeinterval={fps} insert-sps-pps=true "
    "preset-level=1 control-rate=1 ! "
    "h264parse config-interval=1 ! flvmux streamable=true ! "
    "rtmpsink location={url} sync=false"
)


class StreamTap:
    """Encode offered RGB frames on a bounded queue; inference never waits."""

    def __init__(self, url, bitrate=2_500_000, fps=30, target_height=None, queue_size=3,
                 pipeline=None, writer_factory=None):
        self.url = url
        self.bitrate = bitrate
        self.fps = fps
        self.target_height = target_height
        self.template = pipeline or os.environ.get("STREAM_PIPELINE", DEFAULT_PIPELINE)
        self.frames = Queue(maxsize=queue_size)
        self.stopping = Event()
        self.counts = {"offered": 0, "written": 0, "dropped": 0}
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
            self.frames.put_nowait(frame)
        except Full:
            self.counts["dropped"] += 1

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
        try:
            while not self.stopping.is_set():
                try:
                    frame = self.frames.get(timeout=0.2)
                except Empty:
                    continue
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
