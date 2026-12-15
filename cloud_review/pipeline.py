"""Video analysis pipeline and sidecar parsing for cloud post-match review."""

import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .geometry import TABLE_ASPECT, classify_landing, table_homography, valid_quad
from .kinematics import SKELETON_EDGES, PlayerTracker, parse_person


def _read_jsonl(path):
    with Path(path).open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except (ValueError, TypeError):
                yield None
                continue
            yield record if isinstance(record, dict) else None


def load_sidecar(analysis_path=None, online_path=None, width=1920.0, height=1080.0):
    meta = {}
    quad = None
    table_frame = None
    ball = {}
    errors = 0
    if analysis_path:
        for record in _read_jsonl(analysis_path):
            if record is None:
                errors += 1
                continue
            kind = record.get("t")
            if kind == "meta":
                for key in ("video_id", "angle"):
                    if key in record:
                        meta[key] = record[key]
                for key in ("w", "h", "fps"):
                    if key in record:
                        try:
                            meta[key] = float(record[key])
                        except (TypeError, ValueError):
                            pass
            elif kind == "table":
                try:
                    quad_width = float(record.get("w", width))
                    quad_height = float(record.get("h", height))
                except (TypeError, ValueError):
                    quad_width, quad_height = width, height
                if quad_width <= 1 or quad_height <= 1:
                    quad_width, quad_height = width, height
                candidate = record.get("q")
                if valid_quad(candidate, quad_width, quad_height):
                    quad = [[float(point[0]), float(point[1])] for point in candidate]
                    table_frame = record.get("f")
                else:
                    errors += 1
            elif kind == "track":
                try:
                    frame = int(record.get("f"))
                    x, y = float(record.get("x")), float(record.get("y"))
                except (TypeError, ValueError):
                    errors += 1
                    continue
                if math.isfinite(x) and math.isfinite(y) and frame not in ball:
                    ball[frame] = (x, y)
    landings = []
    seen = set()
    if online_path:
        for record in _read_jsonl(online_path):
            if record is None:
                errors += 1
                continue
            try:
                frame = int(record.get("frame_id"))
                x, y = float(record.get("x")), float(record.get("y"))
            except (TypeError, ValueError):
                errors += 1
                continue
            if not (math.isfinite(x) and math.isfinite(y)):
                errors += 1
                continue
            key = (frame, round(x, 1), round(y, 1))
            if key in seen:
                continue
            seen.add(key)
            landings.append((frame, x, y))
    landings.sort()
    ball_points = [(frame, *ball[frame]) for frame in sorted(ball)]
    return {
        "meta": meta,
        "quad": quad,
        "table_frame": table_frame,
        "ball_points": ball_points,
        "landings": landings,
        "errors": errors,
    }


def _notify(progress, stage, processed, total):
    if progress is not None:
        progress(stage, processed, total)


def _atomic_json(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def analyze_video(video_path, output_dir, estimator, *, analysis_path=None, online_path=None,
                  stride=2, max_frames=None, swing_threshold=5.0, min_samples=2,
                  render_overlay=False, progress=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stride = max(1, int(stride))
    if max_frames is not None:
        max_frames = max(1, int(max_frames))
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    if not math.isfinite(fps) or fps <= 0:
        fps = 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if width <= 0 or height <= 0:
        capture.release()
        raise RuntimeError("Cannot determine video dimensions")
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total_frames <= 0:
        total_frames = 0
    effective_total = total_frames or None
    if max_frames is not None:
        effective_total = min(effective_total, max_frames) if effective_total else max_frames
    _notify(progress, "loading_sidecar", 0, effective_total)
    sidecar = load_sidecar(analysis_path, online_path, width, height)
    matrix = table_homography(sidecar["quad"]) if sidecar["quad"] else None
    tracker = PlayerTracker(
        fps, width, height, matrix=matrix, min_samples=min_samples,
        swing_threshold=swing_threshold)
    warnings = list(estimator.info.get("warnings", []))
    model_providers = []
    for values in estimator.info.get("providers_used", {}).values():
        model_providers.extend(values)
    if not any(name in ("CUDAExecutionProvider", "TensorrtExecutionProvider")
               for name in model_providers):
        warnings.append("pose inference is running without a CUDA/TensorRT provider")
    if analysis_path and matrix is None:
        warnings.append("no valid table quad in analysis sidecar; movement uses image space")
    if sidecar["errors"]:
        warnings.append(f"ignored {sidecar['errors']} invalid sidecar records")
    poses_path = output_dir / "poses.jsonl"
    poses_handle = poses_path.open("w", encoding="utf-8")
    meta_record = {
        "t": "meta",
        "w": width,
        "h": height,
        "fps": round(fps, 3),
        "stride": stride,
        "video_id": sidecar["meta"].get("video_id", ""),
        "angle": sidecar["meta"].get("angle", ""),
        "model": estimator.info,
    }
    poses_handle.write(json.dumps(meta_record, separators=(",", ":"), ensure_ascii=False) + "\n")
    frame_index = 0
    pose_frames = 0
    truncated = False
    try:
        while max_frames is None or frame_index < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % stride == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                detections = estimator.detect(rgb)
                parsed = []
                time_s = frame_index / fps
                for detection in detections:
                    person = parse_person(
                        detection["keypoints"], frame_index, time_s, width,
                        score=detection.get("score", 1.0))
                    if person is not None:
                        parsed.append(person)
                tracked = tracker.update(frame_index, parsed)
                pose_frames += 1
                row = {
                    "t": "pose",
                    "f": frame_index,
                    "p": [{
                        "id": person["track_id"],
                        "k": [[round(float(x), 1), round(float(y), 1), round(float(score), 2)]
                              for x, y, score in person["joints"]],
                    } for person in tracked],
                }
                poses_handle.write(json.dumps(row, separators=(",", ":")) + "\n")
                if pose_frames % 30 == 0:
                    poses_handle.flush()
            frame_index += 1
            if frame_index % max(1, stride * 10) == 0:
                _notify(progress, "analyzing", frame_index, effective_total)
        if max_frames is not None and frame_index >= max_frames:
            truncated = True
    finally:
        capture.release()
        poses_handle.close()
    if truncated:
        warnings.append(f"analysis stopped at max_frames={max_frames}")
    _notify(progress, "finalizing", frame_index, effective_total)
    result = tracker.finalize(ball_points=sidecar["ball_points"])
    landings = [classify_landing(matrix, frame, x, y)
                for frame, x, y in sidecar["landings"]]
    landing_counts = {
        "count": len(landings),
        "classified": sum(1 for item in landings if item["side"] is not None),
        "left": sum(1 for item in landings if item["side"] == "left"),
        "right": sum(1 for item in landings if item["side"] == "right"),
    }
    for side in ("left", "right"):
        if not result["players"][side].get("present"):
            warnings.append(f"no stable player track assigned to the {side} side")
    report = {
        "ok": True,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "video": {
            "width": width,
            "height": height,
            "fps": round(fps, 3),
            "frame_count": total_frames or None,
            "frames_read": frame_index,
            "duration_s": round(frame_index / fps, 2),
            "pose_frames": pose_frames,
            "stride": stride,
            "pose_hz": round(fps / stride, 2),
            "max_frames": max_frames,
        },
        "model": estimator.info,
        "source": {
            "analysis_sidecar": bool(analysis_path),
            "online_sidecar": bool(online_path),
            "video_id": sidecar["meta"].get("video_id", ""),
            "angle": sidecar["meta"].get("angle", ""),
            "table_ready": matrix is not None,
            "table_quad": sidecar["quad"],
            "table_frame": sidecar["table_frame"],
            "table_aspect": round(TABLE_ASPECT, 4),
            "ball_points": len(sidecar["ball_points"]),
            "sidecar_errors": sidecar["errors"],
        },
        "landings": {**landing_counts, "events": landings},
        "players": result["players"],
        "swings": result["swings"],
        "extra_tracks": result["extra_tracks"],
        "tracks_seen": result["tracks_seen"],
        "warnings": warnings,
        "artifacts": {"report": "report.json", "poses": poses_path.name},
    }
    overlay_path = output_dir / "overlay.mp4"
    if render_overlay:
        _notify(progress, "rendering_overlay", frame_index, effective_total)
        try:
            track_sides = {
                result["players"][side]["track_id"]: side
                for side in ("left", "right")
                if result["players"][side].get("present")
            }
            render_overlay_video(video_path, poses_path, overlay_path, fps, width, height,
                                 track_sides=track_sides, swings=result["swings"])
            report["artifacts"]["overlay"] = overlay_path.name
        except Exception as exc:
            warnings.append(f"overlay rendering failed: {exc}")
            try:
                overlay_path.unlink()
            except OSError:
                pass
    report["warnings"] = warnings
    _atomic_json(output_dir / "report.json", report)
    _notify(progress, "done", frame_index, effective_total)
    return report


def _next_pose_record(handle):
    for line in handle:
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict) and record.get("t") == "pose":
            return record
    return None


def render_overlay_video(video_path, poses_path, output_path, fps, width, height,
                         track_sides=None, swings=None):
    track_sides = track_sides or {}
    swings_by_frame = {}
    for event in swings or []:
        swings_by_frame.setdefault(int(event["f"]), []).append(event)
    palette = [(80, 220, 80), (60, 160, 255), (255, 160, 60), (200, 120, 255),
               (80, 220, 220), (255, 220, 80)]
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError("Cannot reopen source video for overlay")
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (int(width), int(height)))
    if not writer.isOpened():
        capture.release()
        raise RuntimeError("Cannot open overlay video writer")
    frame_index = 0
    try:
        with Path(poses_path).open("r", encoding="utf-8", errors="replace") as handle:
            current = _next_pose_record(handle)
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                while current is not None and int(current.get("f", -1)) < frame_index:
                    current = _next_pose_record(handle)
                if current is not None and int(current.get("f", -1)) == frame_index:
                    for person in current.get("p", []):
                        track_id = person.get("id")
                        joints = person.get("k", [])
                        color = palette[(int(track_id or 0) - 1) % len(palette)]
                        for first, second in SKELETON_EDGES:
                            if first >= len(joints) or second >= len(joints):
                                continue
                            x1, y1, c1 = joints[first]
                            x2, y2, c2 = joints[second]
                            if c1 >= 0.35 and c2 >= 0.35:
                                cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)),
                                         color, 2, cv2.LINE_AA)
                        for x, y, score in joints:
                            if score >= 0.5:
                                cv2.circle(frame, (int(x), int(y)), 3, color, -1, cv2.LINE_AA)
                        label = track_sides.get(track_id, str(track_id))
                        if joints:
                            cv2.putText(frame, str(label), (int(joints[5][0]), int(joints[5][1]) - 8),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
                for event in swings_by_frame.get(frame_index, []):
                    x, y = event.get("wrist_px", [0, 0])
                    cv2.circle(frame, (int(x), int(y)), 16, (30, 60, 255), 3, cv2.LINE_AA)
                    text = f"{event.get('side', '')} {event.get('arm', '')} {event.get('speed_sw_s', 0)}"
                    cv2.putText(frame, text, (int(x) + 12, int(y) - 12),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 60, 255), 2, cv2.LINE_AA)
                writer.write(frame)
                frame_index += 1
    finally:
        capture.release()
        writer.release()
    return output_path
