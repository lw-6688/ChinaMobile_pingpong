"""Compare Eagle Eye deployment paths on the existing Jetson replay harness."""

import argparse
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
import json
import os
from pathlib import Path
from queue import Empty, Full, Queue
import sys
from threading import Event
from time import perf_counter
from typing import NamedTuple

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"participant"/"pingpang"))
LOCAL = os.getenv("EAGLE_EXTERNAL_BENCHMARK") != "1"
if LOCAL:
    import local_runner as benchmark
else:
    import benchmark
import cv2
import numpy as np
import onnxruntime as ort

# Keep model execution local, including on machines with telemetry enabled.
ort.disable_telemetry_events()

from input_transform import MODES, build_transform, select_profile
from live_metrics import LiveMetrics
from jetson_ball_runtime import trt_ball
from participant import ball_detector, ball_vote_detector, exposure_recovery
from participant.exposure_recovery import ExposureRetry
from stream_tap import StreamTap


BOARD_DIR = Path(benchmark.__file__).resolve().parent
SMALL_ENGINE = BOARD_DIR / "ball-384x216-fp16.engine"
PAIR_ENGINE = BOARD_DIR / "ball-384x216-b2-fp16.engine"
FULL_ENGINE = BOARD_DIR / "ball-fp16.engine"
FRAME_SIZES = {"1080p": (1920, 1080), "720p": (1280, 720)}


class PreparedBallFrame(NamedTuple):
    rgb: np.ndarray
    ball_input: np.ndarray


class StageTimes:
    def __init__(self):
        self.samples = defaultdict(list)

    def record(self, stage, elapsed):
        self.samples[stage].append(elapsed * 1000)

    @contextmanager
    def measure(self, stage):
        started = perf_counter()
        try:
            yield
        finally:
            self.record(stage, perf_counter() - started)

    def summary(self):
        return {stage: {"calls": len(samples), "mean_ms": float(np.mean(samples)),
                        "p95_ms": float(np.quantile(samples, 0.95))}
                for stage, samples in sorted(self.samples.items())}


def normalize(frame, size, transform):
    interpolation, lut = transform
    resized = cv2.resize(frame, size, interpolation=interpolation)
    return np.ascontiguousarray(cv2.LUT(resized, lut).transpose(2, 0, 1))


def center(heat, width, height):
    mask = heat > ball_detector.SCORE_TH
    if not np.any(mask):
        return None
    ys, xs = np.nonzero(mask)
    weight = heat[mask].astype(np.float64)
    total = weight.sum()
    heat_height, heat_width = heat.shape
    return {"x": float(xs @ weight / total) * width / heat_width,
            "y": float(ys @ weight / total) * height / heat_height,
            "conf": float(weight.max())}


def cpu_wrist_review(threads):
    class CpuWristReview(benchmark.CpuWristReview):
        def __init__(self, model_path):
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            self.session = ort.InferenceSession(
                str(model_path), sess_options=options, providers=["CPUExecutionProvider"],
            )
            self.input_name = self.session.get_inputs()[0].name
            size = benchmark.pose_streaming_trial.POSE_SIZE
            self.input = np.full((1, 3, size, size), 114, dtype=np.float32)
            self.session.run(None, {self.input_name: self.input})

    return CpuWristReview


@contextmanager
def pair_engine(path, record, graph):
    with trt_ball(path, batch_size=2, record=record, graph=graph) as (forward, inputs, _):
        def infer():
            inputs[1] = inputs[0, ..., ::-1]
            results = forward(inputs)
            return results[0].copy(), results[1, ..., ::-1].copy()

        yield infer, inputs[:1]


class BatchedDetector(ExposureRetry):
    """Pair both views of each window while keeping the existing vote/retry rules."""

    def __init__(self, *args, infer_pair, **kwargs):
        self.infer_pair = infer_pair
        super().__init__(*args, **kwargs)

    def detect(self, frame, width, height):
        history = self._buf[-3:]
        self.frame += 1
        self.width, self.height = width, height
        self._buf.append(self._normalize(frame))
        self._buf = self._buf[-3:]
        np.concatenate(self._buf, axis=0, out=self._input_buffer[0])
        original, reflected = self.infer_pair()

        target = self.frame - 2
        for channel in range(3):
            source = target + channel
            if source >= 0:
                votes = self.pending.setdefault(source, {})
                votes[channel] = original[channel]
                votes[channel + 3] = reflected[channel]
        if target < 0:
            return None
        point = ball_vote_detector.fuse(self.pending.pop(target), width, height, self.mode)
        if point is not None:
            point["frame_id"] = target
        elif target >= 1 and len(history) == 3 and target - self.last_retry >= 5:
            point = self.recover(history, target, width, height)
        if point is not None and point["conf"] >= .75:
            self.previous = point
        return point


def configure_camera(decoder, width, height, raw, buffers=2):
    if not decoder.isOpened():
        raise RuntimeError("Cannot open the RealSense RGB camera")
    settings = ((cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV")),
                (cv2.CAP_PROP_FRAME_WIDTH, width), (cv2.CAP_PROP_FRAME_HEIGHT, height),
                (cv2.CAP_PROP_FPS, 30), (cv2.CAP_PROP_CONVERT_RGB, int(not raw)),
                (cv2.CAP_PROP_BUFFERSIZE, buffers))
    for prop, value in settings:
        if not decoder.set(prop, value):
            raise RuntimeError(f"Camera rejected property {prop}={value}")
    if decoder.get(cv2.CAP_PROP_FPS) != 30:
        raise RuntimeError("Camera did not negotiate 30 FPS")
    if decoder.get(cv2.CAP_PROP_BUFFERSIZE) != buffers:
        raise RuntimeError("Unexpected V4L2 buffer count")
    for _ in range(5):
        if not decoder.grab():
            raise RuntimeError("Frame unavailable during camera warm-up")


def camera_stats(timestamps):
    if len(timestamps) < 2 or timestamps[0] <= 0 or min(np.diff(timestamps)) <= 0:
        return {"timestamp_gaps_available": False}
    periods = np.diff(timestamps)
    expected_period_ms = 1000 / 30
    source_intervals = np.maximum(1, np.rint(periods / expected_period_ms)).astype(int)
    return {"timestamp_gaps_available": True,
            "timestamp_observed_fps": (len(timestamps) - 1) * 1000 / (timestamps[-1] - timestamps[0]),
            "interval_p95_ms": float(np.quantile(periods, .95)),
            "gaps_over_1_5_frame_intervals": int(np.sum(periods > 1.5 * expected_period_ms)),
            "gap_end_indexes": (np.flatnonzero(source_intervals > 1) + 1).tolist(),
            "max_interval_ms": float(np.max(periods)),
            "estimated_unread_frames": int(np.sum(source_intervals - 1))}


def one_ahead_frames(read, detect, count, decode_ahead):
    with ExitStack() as workers:
        compute = workers.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="ball"))
        if decode_ahead:
            decode = workers.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="decode"))

            def submit_detection(image):
                return compute.submit(lambda: detect(image.result()))

            pending = submit_detection(decode.submit(read, 0))
            for index in range(count):
                next_image = decode.submit(read, index + 1) if index + 1 < count else None
                item = pending.result()
                if next_image is not None:
                    pending = submit_detection(next_image)
                yield item
        else:
            def read_and_detect(index):
                return detect(read(index))

            pending = compute.submit(read_and_detect, 0)
            for index in range(count):
                item = pending.result()
                if index + 1 < count:
                    pending = compute.submit(read_and_detect, index + 1)
                yield item


def queued_frames(read, detect, count, depth, stages, read_depth=None):
    """Run ordered I/O and inference ahead of intermittent CPU work."""
    decoded = Queue(maxsize=read_depth or depth)
    ready = Queue(maxsize=depth)
    stopping = Event()

    def put(queue, value):
        while not stopping.is_set():
            try:
                queue.put(value, timeout=.05)
                return True
            except Full:
                continue
        return False

    def take(queue, upstream):
        while not stopping.is_set():
            try:
                return queue.get(timeout=.05)
            except Empty:
                if upstream.done():
                    upstream.result()
                    try:
                        return queue.get_nowait()
                    except Empty as error:
                        raise RuntimeError("Frame producer ended before its expected frame count") from error
        return None

    def decode_all():
        for index in range(count):
            if stopping.is_set() or not put(decoded, (read(index), perf_counter())):
                break

    def detect_all(decode):
        for _ in range(count):
            item = take(decoded, decode)
            if item is None:
                break
            rgb, read_at = item
            if not put(ready, (detect(rgb), read_at)):
                break

    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="frame-stage") as pool:
        decode = pool.submit(decode_all)
        compute = pool.submit(detect_all, decode)
        try:
            for _ in range(count):
                item, read_at = take(ready, compute)
                stages.record("read_complete_to_cpu_start", perf_counter() - read_at)
                yield item
        finally:
            stopping.set()


def pipeline_clip(solution, video_id, angle, relative, start_frame, frame_count, *,
                  decode_ahead, size, camera_index, camera_raw, stages, track_path, queue_depth, prepare_ahead,
                  ball_size, transform, source_video=None, online=None, online_path=None, adaptive_delay=False,
                  read_depth=None, camera_buffers=2, visual_review=False, inject=False, repeats=1,
                  refresh_surface=False, stream_url=None, stream_bitrate=2_500_000,
                  stream_height=None, analysis=False, analysis_pose_every=15,
                  analysis_topdown_every=4):
    """Overlap ordered frame I/O, detection and CPU postprocessing."""
    live = camera_index is not None
    width, height = size
    if inject:
        from load_probe import preload
        fixture = preload(benchmark.DATA / relative, start_frame, frame_count)
        if repeats > 1:
            # A synthetic timeline must not silently match a single clip's labels.
            video_id = f"stress_{video_id}_x{repeats}"
            frame_count *= repeats
    path = f"/dev/video{camera_index}" if live else str(benchmark.DATA / relative)
    video = source_video or benchmark.VideoMeta(video_id, path, angle, 30, width, height, frame_count)
    begin = perf_counter()
    decoder = cv2.VideoCapture(camera_index, cv2.CAP_V4L2) if live else cv2.VideoCapture(video.path)
    detector = solution.detector
    detect = detector.detect
    events = []
    timestamps = []
    point = None
    wait_seconds = 0.0
    stages.samples.clear()
    profile = None
    arrivals = deque(maxlen=64)
    online_count = 0
    tap = StreamTap(stream_url, stream_bitrate, target_height=stream_height,
                    overlay_ms=int(os.environ.get("EAGLE_OVERLAY_MS", "0"))) if stream_url else None
    heartbeat = os.environ.get("EAGLE_HEARTBEAT")
    metrics = LiveMetrics() if live and heartbeat else None
    if online:
        from online_landings import OnlineLandings, process_online_frame
        stream = OnlineLandings(video, adaptive_delay)
    analysis_tap = None
    if analysis and online:
        from analysis_tap import AnalysisTap

        def pose_sampler(index, rgb, callback):
            if stream.visual is None:
                return False
            return stream.visual.sample_pose(solution, index, rgb, callback)

        analysis_tap = AnalysisTap(online_path.parent, video, angle=angle,
                                   pose_every=analysis_pose_every,
                                   topdown_every=analysis_topdown_every,
                                   pose_sampler=pose_sampler)
    last_track_seen = -1

    def emit_track(points):
        nonlocal last_track_seen
        if tap is None and analysis_tap is None:
            return
        seen = last_track_seen
        fresh = []
        for frame_id, x, y, confidence in points:
            if frame_id > seen:
                seen = frame_id
            if frame_id > last_track_seen and confidence >= 0.6:
                fresh.append((frame_id, x, y, confidence))
        last_track_seen = max(last_track_seen, seen)
        for frame_id, x, y, confidence in sorted(fresh):
            if tap is not None:
                tap.track(frame_id, x, y, confidence)
            if analysis_tap is not None:
                analysis_tap.track(frame_id, x, y, confidence)

    def read(index):
        nonlocal transform, profile
        with stages.measure("camera_read" if live else "file_decode"):
            available, pixels = decoder.read()
        if live and not available:
            import time
            for attempt in range(3):
                time.sleep(0.05 * (attempt + 1))
                available, pixels = decoder.read()
                if available:
                    print(f"Camera recovered after {attempt+1} retries", flush=True)
                    break
        if not available:
            raise RuntimeError(f"Unexpected frame in {video_id} at {start_frame + index}")
        if online:
            arrivals.append((index, perf_counter()))
        if live:
            timestamps.append(decoder.get(cv2.CAP_PROP_POS_MSEC))
            if metrics:
                metrics.capture(timestamps[-1])
            age = perf_counter() - timestamps[-1] / 1000
            if 0 <= age < 30:
                stages.record("capture_to_read", age)
            if inject:
                # Keep actual USB/V4L2 capture and decode. Only substitute the BGR pixels.
                pixels = fixture[index % len(fixture)]
        if camera_raw:
            if pixels.size != width * height * 2:
                raise RuntimeError(f"Unexpected camera YUYV size {pixels.shape}")
            with stages.measure("color_conversion"):
                rgb = cv2.cvtColor(pixels.reshape(height, width, 2), cv2.COLOR_YUV2RGB_YUY2)
        else:
            expected_size = (height, width) if live or source_video is not None else (1080, 1920)
            if pixels.shape[:2] != expected_size:
                raise RuntimeError(f"Unexpected image dimensions {pixels.shape} in {video_id}")
            if tap is not None:
                tap.offer(pixels)
            with stages.measure("color_conversion"):
                rgb = cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)
        if not live and source_video is None and size != FRAME_SIZES["1080p"]:
            with stages.measure("simulated_downscale"):
                rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        if prepare_ahead:
            with stages.measure("ball_normalize"):
                if transform is None:
                    profile = select_profile(cv2.resize(rgb, ball_size, interpolation=cv2.INTER_LINEAR))
                    transform = build_transform(profile["mode"], ball_detector._BYTE_LUT)
                return PreparedBallFrame(rgb, normalize(rgb, ball_size, transform))
        return rgb

    def detect_frame(frame):
        rgb = frame.rgb if isinstance(frame, PreparedBallFrame) else frame
        with stages.measure("ball_step"):
            return rgb, detect(frame, width, height)

    def ready_point(_rgb, _width, _height):
        return point

    def log_point(observation):
        track.write(json.dumps({"frame_id": start_frame + observation["frame_id"],
                                "x": observation["x"], "y": observation["y"],
                                "confidence": observation["conf"]}) + "\n")

    def decide(target, index, tail=False):
        with stages.measure("online_motion"):
            result = stream.step(solution, target, tail)
        if stream.visual:
            stream.visual.submit(solution, stream, target, result, arrivals)
            for event, kind, read_at in stream.visual.ready():
                publish(event, kind, read_at, index, tail)
        elif result is not None:
            event, kind = result
            publish(event, kind, dict(arrivals.copy())[event.frame_id], index, tail)

    def publish(event, kind, read_at, index, tail):
        nonlocal online_count
        if online == "only":
            events.append(event)
        online_count += 1
        if tap is not None:
            tap.mark(event.frame_id, event.x, event.y)
        elapsed_ms = (perf_counter() - read_at) * 1000
        row = {**event.to_dict(), "video_id": video_id, "kind": kind, "tail": tail,
               "frame_id": start_frame + event.frame_id, "emit_frame": start_frame + index,
               "read_to_decision_ms": round(elapsed_ms, 3)}
        if live:
            age = perf_counter() * 1000 - timestamps[event.frame_id]
            if 0 <= age - elapsed_ms < 30000:
                row["capture_to_decision_ms"] = round(age, 3)
        output.write(json.dumps(row) + "\n")
        output.flush()
        if "capture_to_decision_ms" in row:
            stages.record("capture_to_flush", perf_counter() - timestamps[event.frame_id] / 1000)

    try:
        if live:
            configure_camera(decoder, width, height, camera_raw, camera_buffers)
        elif not decoder.isOpened() or (start_frame and not decoder.set(cv2.CAP_PROP_POS_FRAMES, start_frame)):
            raise RuntimeError(f"Cannot seek to {start_frame} in {video.path}")
        solution.reset(video)
        detector.detect = ready_point
        loop_start = perf_counter()
        frames = (queued_frames(read, detect_frame, frame_count, queue_depth, stages, read_depth) if queue_depth else
                  one_ahead_frames(read, detect_frame, frame_count, decode_ahead))
        with closing(frames), ExitStack() as files:
            # Online-only keeps a bounded history. Stream observations before eviction.
            track = None
            if track_path is not None and online == "only":
                track = files.enter_context((track_path / f"{video_id}-track.jsonl").open("w", encoding="utf-8"))
            if online:
                output = files.enter_context(online_path.open("a", encoding="utf-8"))
                if visual_review:
                    from visual_review import VisualReview
                    worker = files.enter_context(ThreadPoolExecutor(max_workers=1))
                    stream.visual = VisualReview(video, worker, refresh_surface)
            for index in range(frame_count):
                wait = perf_counter()
                rgb, point = next(frames)
                wait_seconds += perf_counter() - wait
                if track is not None and point is not None:
                    log_point(point)
                metadata = {"video_id": video_id, "frame_id": index, "width": video.width,
                            "height": video.height, "pts": index / video.fps}
                with stages.measure("cpu_frame_processing"):
                    if online == "only":
                        process_online_frame(solution, rgb, metadata)
                    else:
                        events.extend(solution.process_frame(rgb, metadata))
                    if online:
                        emit_track(solution.trajectory)
                        if analysis_tap is not None:
                            analysis_tap.frame(index, rgb, solution)
                        if stream.visual:
                            stream.visual.remember(index, rgb)
                        decide(index - stream.delay, index)
                if live:
                    now = perf_counter()
                    payload = metrics.complete(now, index + 1) if metrics else None
                    if payload:
                        payload["stream"] = tap.stats() if tap else {}
                        Path(heartbeat + ".tmp").write_text(json.dumps(payload))
                        os.replace(heartbeat + ".tmp", heartbeat)
                    age = perf_counter() - timestamps[index] / 1000
                    if 0 <= age < 30:
                        stages.record("capture_to_processed", age)
            finish_begin = perf_counter()
            if online:
                # All inference tasks have completed. Append the two remaining
                # detector observations once, then score only unvisited targets.
                for d in detector.flush():
                    if track is not None:
                        log_point(d)
                    solution.trajectory.append((d["frame_id"], d["x"], d["y"], d["conf"]))
                emit_track(solution.trajectory)
                for target in range(max(0, frame_count - stream.delay), frame_count - 2):
                    decide(target, frame_count - 1, tail=True)
                if stream.visual:
                    for event, kind, read_at in stream.visual.ready(flush=True):
                        publish(event, kind, read_at, frame_count - 1, True)
            if online != "only":
                events.extend(solution.finish_video(video))
        finished = perf_counter()
    finally:
        detector.detect = detect
        if analysis_tap is not None:
            analysis_tap.close()
        if tap is not None:
            tap.close()
        decoder.release()

    rows = []
    for event in events:
        if not (0 <= event.frame_id < frame_count and 0 <= event.x < video.width and 0 <= event.y < video.height):
            raise RuntimeError(f"Invalid landing in {video_id}: {event}")
        rows.append({**event.to_dict(), "video_id": video_id, "frame_id": event.frame_id + start_frame})
    if track_path is not None and online != "only":
        with (track_path / f"{video_id}-track.jsonl").open("w", encoding="utf-8") as track:
            for frame_id, x, y, confidence in solution.trajectory:
                track.write(json.dumps({"frame_id": frame_id + start_frame, "x": x, "y": y,
                                        "confidence": confidence}) + "\n")
    elapsed = finished - begin
    stats = {"video_id": video_id, "angle": angle, "source": video.path, "first_frame": start_frame,
             "last_frame": start_frame + frame_count - 1, "frames": frame_count, "events": len(rows),
             "seconds": elapsed, "frame_loop_seconds": finish_begin - loop_start,
             "finish_seconds": finished - finish_begin, "wait_seconds": wait_seconds,
             "fps": frame_count / elapsed, "size": [width, height],
             "stages": stages.summary()}
    if profile is not None:
        stats["input_profile"] = profile
    if live:
        stats["camera"] = camera_stats(timestamps)
        stats["loop_monotonic"] = [loop_start, finished]
        if inject:
            stats["injected_bgr"] = relative
            stats["fixture_frames"] = len(fixture)
            stats["fixture_repeats"] = repeats
        for stage in ("capture_to_read", "capture_to_processed", "capture_to_flush"):
            values = stages.samples.get(stage)
            if values:
                stats["stages"][stage].update(median_ms=float(np.median(values)),
                                               max_ms=float(max(values)), p99_ms=float(np.quantile(values, .99)))
    if tap is not None:
        stats["stream"] = tap.stats()
    if analysis_tap is not None:
        stats["analysis"] = analysis_tap.stats()
    if online:
        stats["online_events"] = online_count
        if stream.visual:
            stats["visual_review"] = dict(stream.visual.counts)
            stats["review_timings"] = stream.visual.timings
    if hasattr(detector, "mirrors"):
        stats["mirror_windows"] = detector.mirrors
        if detector.policy in ("budget", "burst", "priority"):
            stats["mirror_limited_targets"] = detector.limited_targets
        if detector.policy == "priority":
            stats["priority_passes"] = detector.priority_passes
    print(json.dumps({key: value for key, value in stats.items() if key != "stages"}), flush=True)
    return rows, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("reference", "batch", "pipeline", "batch-pipeline",
                                            "three-stage", "batch-three-stage"))
    parser.add_argument("--start", type=int, help="override the initial frame for each clip")
    parser.add_argument("--clip-offset", type=int, default=0, help="shift each Nano replay start by N frames")
    parser.add_argument("--manifest", type=Path, help="run every video using its manifest geometry and FPS")
    parser.add_argument("--angles", nargs="+", choices=("0", "45", "90"), default=["0", "45", "90"])
    parser.add_argument("--frames", type=int)
    parser.add_argument("--size", choices=FRAME_SIZES, default="1080p",
                        help="camera mode, or a lossless downscale of original replay frames")
    parser.add_argument("--ball-input", choices=("384x216", "512x288"), default="512x288",
                        help="run the selected fixed-shape ball engine")
    from adaptive_views import POLICIES
    parser.add_argument("--views", choices=("both",) + POLICIES, default="both",
                        help="main window policy, exposure recovery still uses both views")
    parser.add_argument("--early-retry", action="store_true",
                        help="skip the second exposure pass when the first fails")
    parser.add_argument("--camera-index", type=int, help="read V4L2 RGB camera instead of video files")
    parser.add_argument("--inject-rally", action="store_true",
                        help="stress only: replace each captured BGR image with an in-memory rally frame")
    parser.add_argument("--stress-video", help="inject one complete 1080p public clip by manifest ID")
    parser.add_argument("--pose-dir", type=Path, help="opt in to a split TensorRT/CPU pose model")
    parser.add_argument("--refresh-surface", action="store_true", help="check table evidence for occluded turns")
    parser.add_argument("--rally-repeats", type=int, default=1, choices=range(1, 11),
                        help="repeat injected frames on a continuous synthetic timeline")
    parser.add_argument("--camera-buffers", type=int, choices=range(2, 13), default=2)
    parser.add_argument("--camera-raw", action="store_true", help="convert YUYV directly to RGB")
    parser.add_argument("--save-track", action="store_true", help="save replay ball observations for comparison")
    parser.add_argument("--online", choices=("audit", "only"),
                        help="write online.jsonl immediately, with or without offline review")
    parser.add_argument("--adaptive-delay", action="store_true", help="choose 4, 6 or 9 frames of lookahead")
    parser.add_argument("--visual-review", action="store_true", help="check ambiguous contacts using recent images")
    parser.add_argument("--read-depth", type=int, choices=range(1, 17), help="override the decode queue depth")
    parser.add_argument("--queue-depth", type=int, choices=range(1, 9),
                        help="decouple the three stages with bounded queues of this depth")
    parser.add_argument("--cuda-graph", action="store_true", help="replay inference and transfers as a CUDA Graph")
    parser.add_argument("--prepare-ahead", action="store_true", help="normalize ball input on the decode thread")
    parser.add_argument("--input-transform", choices=(*MODES, "auto"), default="raw",
                        help="ball-only RGB correction. auto selects a fixed profile on the first frame")
    parser.add_argument("--stream-rtmp", help="also encode every camera frame to this RTMP URL")
    parser.add_argument("--stream-bitrate", type=int, default=2_500_000,
                        help="H.264 bitrate for the stream tap")
    parser.add_argument("--stream-size", choices=("1080p", "720p", "540p"), default="720p",
                        help="downscale the stream on the GPU; inference keeps its own frames")
    parser.add_argument("--analysis", action="store_true",
                        help="write trajectory, table, pose sidecars and a top-down table view")
    parser.add_argument("--analysis-pose-every", type=int, default=15,
                        help="sample one pose frame every N processed frames")
    parser.add_argument("--analysis-topdown-every", type=int, default=4,
                        help="refresh the rectified top-down frame every N processed frames")
    parser.add_argument("--pose-threads", type=int, choices=range(1, 9),
                        help="set the CPU pose pool size and disable worker spinning")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.pose_dir or args.refresh_surface) and not args.visual_review:
        parser.error("pose-dir and refresh-surface require visual-review")
    if args.stress_video:
        if not args.inject_rally or args.frames is not None or args.start is not None or args.clip_offset:
            parser.error("stress-video requires inject-rally and a complete clip")
        folder = BOARD_DIR / "public-data"
        clips = json.loads((folder / "manifest.json").read_text())["videos"]
        match = [v for v in clips if v["video_id"] == args.stress_video]
        if len(match) != 1 or (match[0]["width"], match[0]["height"]) != FRAME_SIZES["1080p"]:
            parser.error("expected a unique 1080p public video")
        clip = match[0]
        args.angles = [clip["angle"].rstrip("度")]
        args.frames = clip["n_frames"]
        benchmark.CLIPS = ((clip["video_id"], args.angles[0], str(folder / clip["path"]), 0),)
    if args.rally_repeats != 1 and not args.inject_rally:
        parser.error("rally-repeats requires inject-rally")
    if args.visual_review and (args.online != "only" or not args.adaptive_delay):
        parser.error("visual-review requires --online only --adaptive-delay")
    if args.adaptive_delay and not args.online:
        parser.error("adaptive-delay requires online mode")
    if args.read_depth and not args.queue_depth:
        parser.error("read-depth requires queue-depth")
    if args.clip_offset:
        if args.start is not None or args.manifest is not None or args.camera_index is not None:
            parser.error("clip-offset requires default Nano starts")
        if any(clip[3] + args.clip_offset < 0 for clip in benchmark.CLIPS):
            parser.error("clip-offset would seek before frame zero")
        benchmark.CLIPS = tuple((*clip[:3], clip[3] + args.clip_offset) for clip in benchmark.CLIPS)
    if (args.frames is not None and args.frames < 1) or (args.start is not None and args.start < 0):
        parser.error("frames must be positive and start must be nonnegative")
    pipelined = args.variant.endswith(("pipeline", "three-stage"))
    if not pipelined and (args.size != "1080p" or args.camera_index is not None):
        parser.error("camera and alternate resolution require a pipeline variant")
    if args.camera_raw and args.camera_index is None:
        parser.error("camera-raw requires camera-index")
    if args.save_track and (not pipelined or args.camera_index is not None):
        parser.error("save-track requires lossless file replay in a pipeline variant")
    if args.online and not pipelined:
        parser.error("online requires a pipeline")
    if args.stream_rtmp and not pipelined:
        parser.error("stream-rtmp requires a pipeline variant")
    if args.stream_rtmp and args.camera_raw:
        parser.error("stream-rtmp does not support camera-raw")
    if args.queue_depth is not None and not args.variant.endswith("three-stage"):
        parser.error("queue-depth requires a three-stage variant")
    if args.analysis and not args.online:
        parser.error("analysis requires online mode")
    if args.analysis_pose_every < 1 or args.analysis_topdown_every < 1:
        parser.error("analysis intervals must be positive")
    if args.prepare_ahead and not args.variant.endswith("three-stage"):
        parser.error("prepare-ahead requires a three-stage variant")
    if args.input_transform == "auto" and not (args.prepare_ahead and args.ball_input == "512x288"):
        parser.error("auto requires --prepare-ahead --ball-input 512x288")
    if args.ball_input == "512x288" and args.variant.startswith("batch"):
        parser.error("the prebuilt paired engine uses 384x216")
    if args.views != "both" and args.variant.startswith("batch"):
        parser.error("conditional views require separate engines")
    if args.early_retry and args.views == "both":
        parser.error("early-retry requires an adaptive view policy")
    ball_size = (512, 288) if args.ball_input == "512x288" else (384, 216)
    ball_engine = FULL_ENGINE if args.ball_input == "512x288" else SMALL_ENGINE
    runner = benchmark
    if args.manifest is not None:
        if args.start is not None or args.frames is not None or args.camera_index is not None or args.size != "1080p":
            parser.error("manifest playback uses complete videos at their source size and frame rate")
        if not LOCAL:
            import benchmark_manifest
            runner = benchmark_manifest
    if args.camera_index is not None:
        if len(args.angles) != 1 or args.start is not None:
            parser.error("camera replay requires one angle and no start frame")
        if not args.inject_rally:
            benchmark.CLIPS = (("live_camera", args.angles[0], "", 0),)
    if args.inject_rally and (args.camera_index is None or args.camera_raw or args.size != "1080p"
                              or args.online != "only" or args.angles[0] not in ("0", "45", "90")):
        parser.error("inject-rally requires a 1080p BGR camera and online-only mode with a Nano angle")
    if args.start is not None:
        benchmark.CLIPS = tuple((*clip[:3], args.start) for clip in benchmark.CLIPS)
    if LOCAL:
        pass
    elif args.manifest is None:
        sys.argv[1:] = ["--frames", str(args.frames or 450), "--angles", *args.angles, "--output", str(args.output)]
    else:
        sys.argv[1:] = ["--manifest", str(args.manifest), "--output", str(args.output)]

    stages = StageTimes()
    view_names = iter(("original", "reflected"))

    def small_ball(_original):
        view = next(view_names)
        return trt_ball(ball_engine,
                        record=lambda stage, elapsed: stages.record(f"trt_{view}_{stage}", elapsed),
                        graph=args.cuda_graph and not args.variant.startswith("batch"), image_size=ball_size)

    auto_profile = args.input_transform == "auto"
    transform = build_transform("raw" if auto_profile else args.input_transform, ball_detector._BYTE_LUT)

    def normalize_measured(frame):
        if isinstance(frame, PreparedBallFrame):
            return frame.ball_input
        with stages.measure("ball_normalize"):
            return normalize(frame, ball_size, transform)

    runner.trt_ball = small_ball
    ball_detector.BallDetector._normalize = staticmethod(normalize_measured)
    exposure_recovery.centroid = ball_vote_detector.centroid
    if args.pose_threads is not None and not LOCAL:
        runner.CpuWristReview = cpu_wrist_review(args.pose_threads)
    if pipelined:
        def replay_pipeline(*values, size=FRAME_SIZES[args.size], source_video=None):
            return pipeline_clip(*values, decode_ahead=args.variant.endswith("three-stage"),
                                 size=size, camera_index=args.camera_index,
                                 camera_raw=args.camera_raw, stages=stages,
                                 track_path=args.output if args.save_track else None, queue_depth=args.queue_depth,
                                 prepare_ahead=args.prepare_ahead, ball_size=ball_size, source_video=source_video,
                                 transform=None if auto_profile else transform,
                                 online=args.online, online_path=args.output / "online.jsonl",
                                 adaptive_delay=args.adaptive_delay, read_depth=args.read_depth,
                                 camera_buffers=args.camera_buffers, visual_review=args.visual_review,
                                 inject=args.inject_rally, repeats=args.rally_repeats,
                                 refresh_surface=args.refresh_surface,
                                 stream_url=args.stream_rtmp, stream_bitrate=args.stream_bitrate,
                                 stream_height=int(args.stream_size.rstrip("p")),
                                 analysis=args.analysis,
                                 analysis_pose_every=args.analysis_pose_every,
                                 analysis_topdown_every=args.analysis_topdown_every)

        if args.manifest is None:
            runner.run_clip = replay_pipeline
        else:
            def replay_manifest_clip(solution, video):
                return replay_pipeline(solution, video.video_id, video.angle, video.path, 0, video.n_frames,
                                       size=(video.width, video.height), source_video=video)

            runner.run_clip = replay_manifest_clip

    if LOCAL:
        if not pipelined:
            parser.error("Local replay requires three-stage or pipeline")
        return benchmark.execute(args,replay_pipeline,stages)
    prepare = runner.prepare_ball

    def prepare_candidate(solution, context):
        prepare(solution, context)
        context.info["ball_execution"] = args.variant
        if args.pose_dir:
            context.info["pose"] = "RTMO-S TensorRT FP16 convolutions + ONNX Runtime CPU decoder"
        context.info["pose_threads"] = 1 if args.pose_dir else (args.pose_threads or 2)
        context.info["source_mode"] = ("camera_yuyv" if args.camera_raw else "camera_bgr") if args.camera_index is not None else "file_replay"
        context.info["queue_depth"] = args.queue_depth
        context.info["cuda_graph"] = args.cuda_graph
        context.info["prepare_ahead"] = args.prepare_ahead
        context.info["ball_input"] = args.ball_input
        context.info["input_transform"] = args.input_transform
        context.info["save_track"] = args.save_track
        context.info["views"] = args.views
        context.info["early_retry"] = args.early_retry
        context.info["online"] = args.online
        context.info["adaptive_delay"] = args.adaptive_delay
        context.info["visual_review"] = args.visual_review
        context.info["refresh_surface"] = args.refresh_surface
        context.info["stream_rtmp"] = bool(args.stream_rtmp)
        context.info["analysis"] = args.analysis
        context.info["read_depth"] = args.read_depth or args.queue_depth
        if args.camera_index is not None:
            context.info["camera_buffers"] = args.camera_buffers
            if args.inject_rally:
                context.info["source_mode"] = "camera_with_injected_rally"
        if args.views != "both":
            context.info["ball"] = f"TensorRT FP16, {args.views} with dual exposure retry"

    runner.prepare_ball = prepare_candidate
    with ExitStack() as resources:
        if args.pose_dir:
            from jetson_pose import split_review
            runner.CpuWristReview = split_review(benchmark.CpuWristReview, args.pose_dir, resources)
        if args.variant.startswith("batch"):
            infer_pair, pair_input = resources.enter_context(
                pair_engine(PAIR_ENGINE, lambda stage, elapsed: stages.record(f"trt_pair_{stage}", elapsed),
                            args.cuda_graph)
            )

            def detector(*args, **kwargs):
                kwargs["input_buffer"] = pair_input
                return BatchedDetector(*args, infer_pair=infer_pair, **kwargs)

            runner.solution_v6.VotingBallDetector = detector
        elif args.views != "both":
            from functools import partial
            from adaptive_views import AdaptiveDetector
            runner.solution_v6.VotingBallDetector = partial(AdaptiveDetector, policy=args.views,
                                                           early_retry=args.early_retry)
        runner.main()


if __name__ == "__main__":
    main()
