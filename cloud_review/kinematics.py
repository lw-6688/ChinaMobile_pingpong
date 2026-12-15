"""Dense pose tracking, kinematics and heuristic swing events."""

from bisect import bisect_left
import math

import numpy as np

from .geometry import TABLE_LENGTH, TABLE_WIDTH, project

SKELETON_EDGES = (
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12),
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2),
    (1, 3), (2, 4),
)
SIDES = ("left", "right")
ARMS = (("left", 5, 7, 9), ("right", 6, 8, 10))


def _finite(value):
    return value is not None and isinstance(value, (int, float)) and math.isfinite(value)


def _mean(values):
    usable = [float(value) for value in values if _finite(value)]
    return sum(usable) / len(usable) if usable else None


def _round(value, digits=3):
    return round(float(value), digits) if _finite(value) else None


def _angle_deg(first, middle, last):
    ax, ay = first[0] - middle[0], first[1] - middle[1]
    bx, by = last[0] - middle[0], last[1] - middle[1]
    length = math.hypot(ax, ay) * math.hypot(bx, by)
    if length < 1e-6:
        return None
    cosine = max(-1.0, min(1.0, (ax * bx + ay * by) / length))
    return math.degrees(math.acos(cosine))


def parse_person(keypoints, frame, time_s, frame_width, score=1.0):
    joints = np.asarray(keypoints, dtype=np.float64)
    if joints.shape != (17, 3) or not np.isfinite(joints).all():
        return None
    left_shoulder, right_shoulder = joints[5], joints[6]
    torso_conf = float(np.mean(joints[[5, 6, 11, 12], 2]))
    shoulder_width = float(math.hypot(right_shoulder[0] - left_shoulder[0],
                                      right_shoulder[1] - left_shoulder[1]))
    if left_shoulder[2] < 0.4 or right_shoulder[2] < 0.4 or torso_conf < 0.45:
        return None
    if not math.isfinite(shoulder_width) or shoulder_width < max(6.0, 0.004 * frame_width):
        return None
    shoulder_mid = ((left_shoulder[0] + right_shoulder[0]) / 2.0,
                    (left_shoulder[1] + right_shoulder[1]) / 2.0)
    hips_ok = joints[11, 2] >= 0.35 and joints[12, 2] >= 0.35
    hip_mid = ((joints[11, 0] + joints[12, 0]) / 2.0,
               (joints[11, 1] + joints[12, 1]) / 2.0) if hips_ok else shoulder_mid
    ankles_ok = joints[15, 2] >= 0.35 and joints[16, 2] >= 0.35
    ankle_mid = ((joints[15, 0] + joints[16, 0]) / 2.0,
                 (joints[15, 1] + joints[16, 1]) / 2.0) if ankles_ok else None
    features = {}
    if ankles_ok:
        stance = math.hypot(joints[15, 0] - joints[16, 0],
                            joints[15, 1] - joints[16, 1]) / shoulder_width
        if math.isfinite(stance) and 0.2 <= stance <= 5.0:
            features["stance"] = stance
        if hips_ok:
            crouch = (ankle_mid[1] - hip_mid[1]) / shoulder_width
            if math.isfinite(crouch) and -1.0 <= crouch <= 5.0:
                features["crouch"] = crouch
    if hips_ok:
        lean = (shoulder_mid[0] - hip_mid[0]) / shoulder_width
        if math.isfinite(lean) and abs(lean) <= 2.0:
            features["lean"] = lean
    knees = []
    for hip, knee, ankle in ((11, 13, 15), (12, 14, 16)):
        if joints[hip, 2] >= 0.35 and joints[knee, 2] >= 0.35 and joints[ankle, 2] >= 0.35:
            angle = _angle_deg(joints[hip], joints[knee], joints[ankle])
            if angle is not None:
                knees.append(angle)
    if knees:
        features["knee_bend_deg"] = sum(knees) / len(knees)
    rotation = math.degrees(math.atan2(right_shoulder[1] - left_shoulder[1],
                                       right_shoulder[0] - left_shoulder[0]))
    if math.isfinite(rotation):
        while rotation > 180.0:
            rotation -= 360.0
        while rotation <= -180.0:
            rotation += 360.0
        features["shoulder_rotation_deg"] = rotation
    return {
        "frame": int(frame),
        "t": float(time_s),
        "score": float(score),
        "joints": joints,
        "shoulder_width": shoulder_width,
        "torso_conf": torso_conf,
        "shoulder_mid": shoulder_mid,
        "hip_mid": hip_mid,
        "anchor": hip_mid if hips_ok else shoulder_mid,
        "features": features,
    }


class PlayerTracker:
    """Greedy nearest-anchor tracker with per-player report generation."""

    def __init__(self, fps, width, height, matrix=None, min_samples=2,
                 swing_threshold=5.0, swing_merge_s=0.25, match_sw=3.0,
                 ball_window_s=0.25):
        self.fps = float(fps)
        self.width = float(width)
        self.height = float(height)
        self.matrix = matrix
        self.min_samples = max(1, int(min_samples))
        self.swing_threshold = float(swing_threshold)
        self.swing_merge_s = float(swing_merge_s)
        self.match_sw = float(match_sw)
        self.ball_window_s = float(ball_window_s)
        self.tracks = {}
        self.next_id = 1
        self.sampled_frames = 0

    def update(self, frame, people):
        self.sampled_frames += 1
        active = []
        for track in self.tracks.values():
            if (frame - track["last_frame"]) / self.fps <= 2.0:
                active.append(track)
        pairs = []
        for det_index, person in enumerate(people):
            for track in active:
                last = track["samples"][-1]
                scale = max(1.0, (last["shoulder_width"] + person["shoulder_width"]) / 2.0)
                distance = math.hypot(person["anchor"][0] - last["anchor"][0],
                                      person["anchor"][1] - last["anchor"][1])
                ratio = distance / scale
                if ratio <= self.match_sw:
                    pairs.append((ratio, track["id"], det_index))
        pairs.sort()
        used_tracks, used_dets = set(), set()
        assigned = [None] * len(people)
        for _, track_id, det_index in pairs:
            if track_id in used_tracks or det_index in used_dets:
                continue
            person = dict(people[det_index])
            person["track_id"] = track_id
            track = self.tracks[track_id]
            track["samples"].append(person)
            track["last_frame"] = frame
            assigned[det_index] = person
            used_tracks.add(track_id)
            used_dets.add(det_index)
        for det_index, person in enumerate(people):
            if det_index in used_dets:
                continue
            track_id = self.next_id
            self.next_id += 1
            person = dict(person)
            person["track_id"] = track_id
            self.tracks[track_id] = {"id": track_id, "samples": [person], "last_frame": frame}
            assigned[det_index] = person
        stale = [track_id for track_id, track in self.tracks.items()
                 if (frame - track["last_frame"]) / self.fps > 5.0
                 and len(track["samples"]) < self.min_samples]
        for track_id in stale:
            self.tracks.pop(track_id, None)
        if len(self.tracks) > 64:
            removable = sorted((track for track in self.tracks.values() if track["id"] not in used_tracks),
                               key=lambda track: (len(track["samples"]), track["last_frame"]))
            for track in removable[:len(self.tracks) - 64]:
                self.tracks.pop(track["id"], None)
        return [person for person in assigned if person is not None]

    def _valid_tracks(self):
        tracks = [track for track in self.tracks.values()
                  if len(track["samples"]) >= self.min_samples]
        def score(track):
            return len(track["samples"]) * (_mean(s["torso_conf"] for s in track["samples"]) or 0.0)
        return sorted(tracks, key=score, reverse=True)

    def _select_sides(self, valid):
        sides = {side: None for side in SIDES}
        used = set()
        if self.matrix is not None:
            candidates = []
            for track in valid:
                votes = {side: 0 for side in SIDES}
                seen = 0
                for sample in track["samples"]:
                    position = project(self.matrix, *sample["anchor"])
                    if position is None:
                        continue
                    u, v = position
                    if not (math.isfinite(u) and math.isfinite(v)):
                        continue
                    if -0.5 <= u <= 1.5 and -0.5 <= v <= 1.5:
                        seen += 1
                        votes["left" if u < 0.5 else "right"] += 1
                if seen:
                    side = "left" if votes["left"] >= votes["right"] else "right"
                    score = len(track["samples"]) * (_mean(s["torso_conf"] for s in track["samples"]) or 0.0)
                    candidates.append((score, side, track))
            candidates.sort(key=lambda item: -item[0])
            for _, side, track in candidates:
                if sides[side] is None and track["id"] not in used:
                    sides[side] = track
                    used.add(track["id"])
            if sides["left"] is not None or sides["right"] is not None:
                return sides
        if not valid:
            return sides
        if len(valid) >= 2:
            chosen = valid[:2]
            chosen = sorted(chosen, key=lambda track: _median(
                [sample["anchor"][0] for sample in track["samples"]]))
            sides["left"], sides["right"] = chosen[0], chosen[1]
        else:
            only = valid[0]
            x = _median([sample["anchor"][0] for sample in only["samples"]])
            side = "left" if x < self.width / 2.0 else "right"
            sides[side] = only
        return sides

    def _movement(self, samples):
        counts = [[0] * 12 for _ in range(7)]
        if self.matrix is not None:
            valid = []
            for sample in samples:
                position = project(self.matrix, *sample["anchor"])
                if position is None:
                    continue
                u, v = position
                if not (math.isfinite(u) and math.isfinite(v)):
                    continue
                if -0.5 <= u <= 1.5 and -0.5 <= v <= 1.5:
                    valid.append((sample["t"], u, v))
                    cu, cv = min(1.0, max(0.0, u)), min(1.0, max(0.0, v))
                    counts[min(6, int(cv * 7))][min(11, int(cu * 12))] += 1
            distance = move_time = max_speed = 0.0
            previous = None
            us, vs = [], []
            for time_s, u, v in valid:
                us.append(u)
                vs.append(v)
                if previous is not None:
                    dt = time_s - previous[0]
                    if 0 < dt <= 1.0:
                        step = math.hypot((u - previous[1]) * TABLE_LENGTH,
                                          (v - previous[2]) * TABLE_WIDTH)
                        speed = step / dt
                        if 0.02 <= step <= 3.0 and speed <= 12.0:
                            distance += step
                            move_time += dt
                            max_speed = max(max_speed, speed)
                previous = (time_s, u, v)
            return {
                "space": "table",
                "distance_m": round(distance, 2),
                "speed_mps": round(distance / move_time, 2) if move_time > 0 else None,
                "max_speed_mps": round(max_speed, 2) if max_speed > 0 else None,
                "span_u_m": round((max(us) - min(us)) * TABLE_LENGTH, 2) if us else None,
                "span_v_m": round((max(vs) - min(vs)) * TABLE_WIDTH, 2) if vs else None,
                "heatmap": {"u_bins": 12, "v_bins": 7, "counts": counts},
            }
        valid = []
        scales = [sample["shoulder_width"] for sample in samples if sample["shoulder_width"] > 0]
        scale = _mean(scales) or 1.0
        for sample in samples:
            x, y = sample["anchor"]
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            valid.append((sample["t"], x, y))
            nx = min(1.0, max(0.0, x / self.width))
            ny = min(1.0, max(0.0, y / self.height))
            counts[min(6, int(ny * 7))][min(11, int(nx * 12))] += 1
        distance = move_time = max_speed = 0.0
        previous = None
        for time_s, x, y in valid:
            if previous is not None:
                dt = time_s - previous[0]
                if 0 < dt <= 1.0:
                    step = math.hypot(x - previous[1], y - previous[2]) / scale
                    speed = step / dt
                    if 0.02 <= step <= 40.0 and speed <= 40.0:
                        distance += step
                        move_time += dt
                        max_speed = max(max_speed, speed)
            previous = (time_s, x, y)
        return {
            "space": "image",
            "distance_sw": round(distance, 2),
            "speed_sw_s": round(distance / move_time, 2) if move_time > 0 else None,
            "max_speed_sw_s": round(max_speed, 2) if max_speed > 0 else None,
            "heatmap": {"x_bins": 12, "y_bins": 7, "counts": counts},
            "scale_sw_px": round(scale, 2),
        }

    def _swings(self, side, track, ball_frames, ball_positions):
        samples = track["samples"]
        count = len(samples)
        if count < 3:
            return []
        events = []
        for arm, shoulder_index, elbow_index, wrist_index in ARMS:
            speeds = [None] * count
            for index in range(1, count - 1):
                before, middle, after = samples[index - 1], samples[index], samples[index + 1]
                wrist_before = before["joints"][wrist_index]
                wrist_after = after["joints"][wrist_index]
                wrist_middle = middle["joints"][wrist_index]
                if wrist_before[2] < 0.4 or wrist_after[2] < 0.4 or wrist_middle[2] < 0.4:
                    continue
                dt = after["t"] - before["t"]
                if not (0 < dt <= 1.0):
                    continue
                scale = _mean((before["shoulder_width"], middle["shoulder_width"],
                               after["shoulder_width"]))
                if not scale:
                    continue
                distance = math.hypot(wrist_after[0] - wrist_before[0],
                                      wrist_after[1] - wrist_before[1])
                speeds[index] = distance / dt / scale
            for index in range(1, count - 1):
                current = speeds[index]
                if current is None or current < self.swing_threshold:
                    continue
                left = speeds[index - 1] if speeds[index - 1] is not None else -1.0
                right = speeds[index + 1] if speeds[index + 1] is not None else -1.0
                if not (current >= left and current > right):
                    continue
                if speeds[index - 1] is None and speeds[index + 1] is None:
                    continue
                sample = samples[index]
                joints = sample["joints"]
                wrist = joints[wrist_index]
                elbow = joints[elbow_index]
                shoulder = joints[shoulder_index]
                width = sample["shoulder_width"]
                shoulder_mid = sample["shoulder_mid"]
                elbow_angle = (_angle_deg(shoulder, elbow, wrist)
                               if elbow[2] >= 0.35 and shoulder[2] >= 0.4 else None)
                event = {
                    "side": side,
                    "track_id": track["id"],
                    "f": int(sample["frame"]),
                    "t": round(sample["t"], 3),
                    "arm": arm,
                    "speed_sw_s": round(current, 2),
                    "wrist_height_sw": round((shoulder_mid[1] - wrist[1]) / width, 2),
                    "wrist_offset_sw": round((wrist[0] - shoulder_mid[0]) / width, 2),
                    "elbow_deg": _round(elbow_angle, 1),
                    "shoulder_rotation_deg": _round(
                        sample["features"].get("shoulder_rotation_deg"), 1),
                    "wrist_px": [round(float(wrist[0]), 1), round(float(wrist[1]), 1)],
                    "_shoulder_width": width,
                }
                events.append(event)
        events.sort(key=lambda item: item["t"])
        merged = []
        for event in events:
            if merged and event["t"] - merged[-1]["t"] <= self.swing_merge_s:
                if event["speed_sw_s"] > merged[-1]["speed_sw_s"]:
                    merged[-1] = event
            else:
                merged.append(event)
        window = max(1, int(round(self.ball_window_s * self.fps)))
        for event in merged:
            width = event.pop("_shoulder_width")
            event["ball_distance_sw"] = None
            event["near_ball"] = None
            if ball_frames:
                index = bisect_left(ball_frames, event["f"])
                candidates = []
                for offset in (index - 1, index):
                    if 0 <= offset < len(ball_frames):
                        delta = abs(ball_frames[offset] - event["f"])
                        if delta <= window:
                            candidates.append((delta, ball_positions[offset]))
                if candidates:
                    delta, (bx, by) = min(candidates, key=lambda item: item[0])
                    distance = math.hypot(bx - event["wrist_px"][0],
                                          by - event["wrist_px"][1]) / max(1.0, width)
                    event["ball_distance_sw"] = round(distance, 2)
                    event["near_ball"] = bool(distance <= 2.5)
                    event["ball_frame_delta"] = int(delta)
        return merged

    def finalize(self, ball_points=None):
        valid = self._valid_tracks()
        sides = self._select_sides(valid)
        ball_points = sorted(ball_points or [], key=lambda item: item[0])
        ball_frames = [item[0] for item in ball_points]
        ball_positions = [(item[1], item[2]) for item in ball_points]
        players = {}
        all_swings = []
        selected_ids = set()
        for side in SIDES:
            track = sides.get(side)
            if track is None:
                players[side] = {"present": False}
                continue
            selected_ids.add(track["id"])
            samples = track["samples"]
            posture = {
                "stance": _round(_mean(s["features"].get("stance") for s in samples)),
                "crouch": _round(_mean(s["features"].get("crouch") for s in samples)),
                "lean": _round(_mean(s["features"].get("lean") for s in samples)),
                "knee_bend_deg": _round(_mean(s["features"].get("knee_bend_deg") for s in samples), 1),
            }
            rotations = [s["features"].get("shoulder_rotation_deg") for s in samples
                         if _finite(s["features"].get("shoulder_rotation_deg"))]
            posture["shoulder_rotation_deg"] = {
                "mean": round(sum(rotations) / len(rotations), 1),
                "range": round(max(rotations) - min(rotations), 1),
            } if rotations else None
            swings = self._swings(side, track, ball_frames, ball_positions)
            arm_counts = {"left": 0, "right": 0}
            for event in swings:
                arm_counts[event["arm"]] += 1
            dominant = None
            if arm_counts["left"] != arm_counts["right"]:
                dominant = "left" if arm_counts["left"] > arm_counts["right"] else "right"
            players[side] = {
                "present": True,
                "track_id": track["id"],
                "samples": len(samples),
                "first_frame": int(samples[0]["frame"]),
                "last_frame": int(samples[-1]["frame"]),
                "confidence": _round(_mean(s["torso_conf"] for s in samples), 2),
                "posture": posture,
                "movement": self._movement(samples),
                "swings": len(swings),
                "dominant_arm": dominant,
                "peak_wrist_speed_sw_s": max((e["speed_sw_s"] for e in swings), default=None),
                "swing_arm_counts": arm_counts,
            }
            all_swings.extend(swings)
        all_swings.sort(key=lambda item: (item["t"], item["side"]))
        extra = [track for track in valid if track["id"] not in selected_ids]
        return {
            "players": players,
            "swings": all_swings,
            "extra_tracks": len(extra),
            "tracks_seen": len(valid),
            "sampled_frames": self.sampled_frames,
        }


def _median(values):
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return 0.0
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0
