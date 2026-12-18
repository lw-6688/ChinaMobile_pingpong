"""Defer reflected windows until a weak middle vote actually needs them."""
from collections import deque
from math import hypot

import numpy as np

from participant import ball_vote_detector
from participant.ball_detector import IN_W, SCORE_TH
from participant.exposure_recovery import ExposureRetry

CASCADE_THRESHOLDS = {"cascade": .75, "balanced": .85, "refine": .90, "continuity": .85,
                      "budget": .85, "cached": .85, "burst": .85, "priority": .85}
POLICIES = ("deferred", "supported", "original", *CASCADE_THRESHOLDS)
CACHED_POLICIES = ("cached", "burst", "priority")
CREDIT_RATES = {"budget": 3, "burst": 4, "priority": 4}


def cached_gap_fill(votes, cache, width, height):
    """Match gap_fill's cluster and tie order without stacking or rescanning old maps."""
    for channel, heat in votes.items():
        if channel not in cache:
            cache[channel] = ball_vote_detector.centroid(heat, width, height)
    middle = cache.get(1)
    if middle and middle["conf"] >= .75:
        return middle
    points = [cache[k] for k in votes if cache[k] is not None]
    if len(points) < 2:
        return middle
    def close(a, b):
        return np.hypot(a["x"] - b["x"], a["y"] - b["y"]) <= 8 * width / IN_W
    groups = ([p for p in points if close(p, anchor)] for anchor in points)
    best = max(groups, key=lambda group: (len(group), sum(p["conf"] for p in group)))
    if len(best) < 2:
        return middle
    total = sum(p["conf"] for p in best)
    center = {axis: sum(p[axis] * p["conf"] for p in best) / total for axis in ("x", "y")}
    center["conf"] = max(p["conf"] for p in best)
    if middle is None:
        return center
    if close(center, middle):
        return {**middle, "conf": max(middle["conf"], center["conf"])}
    return middle


class AdaptiveDetector(ExposureRetry):
    def __init__(self, *args, policy, early_retry=False, **kwargs):
        self.policy = policy  # BallDetector.__init__ calls reset().
        super().__init__(*args, **kwargs)
        if self.mode != "gap_fill" or policy not in POLICIES:
            raise ValueError("Adaptive views require gap_fill voting and a known policy")
        self.early_retry = early_retry
        self.mirror_input = np.empty_like(self._input_buffer)

    def reset(self):
        super().reset()
        self.windows = {}
        self.mirrors = 0
        self.mirror_credit = CREDIT_RATES.get(self.policy, 0) * 10
        self.limited_targets = 0
        self.priority_passes = 0
        self.recent = deque(maxlen=3)

    def _fill(self, target, only=None):
        # A window ending at k contributes to k-2, k-1, k. Inference buffers
        # are reused, so retain copies only until all three votes are consumed.
        for end, window in self.windows.items():
            if end < target or window is None or (only is not None and end != only):
                continue
            np.concatenate(window, axis=0, out=self.mirror_input[0, ..., ::-1])
            reflected = self._reflected(self.mirror_input)
            self.mirrors += 1
            self.windows[end] = None
            for channel in range(3):
                fid = end - 2 + channel
                if fid in self.pending:
                    self.pending[fid][channel + 3] = reflected[channel]

    def _supported(self, target):
        if any(heat.max() > SCORE_TH for heat in self.pending[target].values()):
            return True
        following = self.pending.get(target + 1, {}).get(1)
        return (self.previous is not None and self.previous["frame_id"] == target - 1
                and following is not None and following.max() >= .75)

    def _cascade(self, target, votes):
        cache = {}
        def fuse():
            if self.policy in CACHED_POLICIES:
                return cached_gap_fill(votes, cache, self.width, self.height)
            return ball_vote_detector.fuse(votes, self.width, self.height, self.mode)
        point = fuse()
        following = self.pending.get(target + 1, {}).get(1)
        protect = False
        if self.policy in ("continuity", "budget", *CACHED_POLICIES) and len(self.recent) == 3:
            # Allow a short gap after a sustained descent, even if the
            # unreflected detector has lost the ball in all three windows.
            a, b, c = self.recent
            protect = (target - c["frame_id"] <= 2 and c["frame_id"] - a["frame_id"] == 2
                       and min(b["y"] - a["y"], c["y"] - b["y"]) > 4 * self.height / 1080)
        # The first observation after occlusion can support a missing predecessor.
        if not (protect or self._supported(target) or (following is not None and following.max() >= .75)):
            return point
        threshold = CASCADE_THRESHOLDS[self.policy]
        for end in (target + 1, target + 2, target):
            if point is not None and point["conf"] >= threshold:
                break
            if self.windows.get(end) is not None:
                if self.policy in CREDIT_RATES:
                    # Credit is measured in tenths of an extra inference.
                    # Never discard an input frame or its primary inference.
                    if self.mirror_credit < 10:
                        # Borrow up to two extra passes after a sustained descent.
                        if self.policy != "priority" or not protect or self.mirror_credit < -10:
                            self.limited_targets += 1
                            break
                        self.priority_passes += 1
                    self.mirror_credit -= 10
                self._fill(target, only=end)
                point = fuse()
        return point

    def _resolve(self, target):
        votes = self.pending[target]
        if 1 in votes and votes[1].max() >= .75:
            point = ball_vote_detector.centroid(votes[1], self.width, self.height)
        elif self.policy in CASCADE_THRESHOLDS:
            point = self._cascade(target, votes)
        else:
            if self.policy == "deferred" or (self.policy == "supported" and self._supported(target)):
                self._fill(target)
            point = ball_vote_detector.fuse(votes, self.width, self.height, self.mode)
        del self.pending[target]
        self.windows.pop(target, None)
        if point is not None:
            point["frame_id"] = target
        return point

    def detect(self, frame, width, height):
        history = self._buf
        rate = CREDIT_RATES.get(self.policy)
        if rate:
            self.mirror_credit = min(10 * rate, self.mirror_credit + rate)
        self.frame += 1
        self.width, self.height = width, height
        self._buf = history[-2:] + [self._normalize(frame)]
        np.concatenate(self._buf, axis=0, out=self._input_buffer[0])
        original = self._infer(self._input_buffer)[0].copy()
        target = self.frame - 2
        if self.policy != "original":
            self.windows[self.frame] = self._buf
        for channel in range(3):
            fid = target + channel
            if fid >= 0:
                votes = self.pending.setdefault(fid, {})
                votes[channel] = original[channel]
                if self.policy == "deferred":
                    # Reserve the baseline's insertion order for tie breaking.
                    # _fill populates all slots before fuse or recover sees them.
                    votes[channel + 3] = None
        if target < 0:
            return None
        point = self._resolve(target)
        if point is None and target >= 1 and target - self.last_retry >= 5:
            point = self.recover(history, target, width, height)
        if point is not None and point["conf"] >= .75:
            self.previous = point
            self.recent.append(point)
        return point

    def flush(self):
        points = [self._resolve(fid) for fid in sorted(self.pending)]
        return [point for point in points if point is not None]

    def recover(self, history, frame, width, height):
        if not self.early_retry and self.policy != "priority":
            return super().recover(history, frame, width, height)
        # Same acceptance tests as ExposureRetry. On a single GPU, don't run
        # the enhanced reflection if the first view already fails the pair.
        last = self.previous
        if last is not None and last["frame_id"] != frame - 1:
            last = None
        pending = self.pending.get(frame + 1)
        after = None
        if pending:
            if self.policy in CACHED_POLICIES:
                after = cached_gap_fill(pending, {}, width, height)
            else:
                after = ball_vote_detector.fuse(pending, width, height, "gap_fill")
        if after is not None and after["conf"] < .75:
            after = None
        if (last is None and after is None) or not self.enhance(history):
            return None
        self.last_retry = frame
        if self.policy == "priority":
            self.mirror_credit = max(-20, self.mirror_credit - 10)
        a = ball_vote_detector.centroid(self._infer(self.retry_input)[0, 1], width, height)
        if a is None or a["conf"] < .75:
            return None
        np.copyto(self.mirror_input, self.retry_input[..., ::-1])
        if self.policy == "priority":
            self.mirror_credit = max(-20, self.mirror_credit - 10)
        b = ball_vote_detector.centroid(self._reflected(self.mirror_input)[1], width, height)
        scale = width / IN_W
        if b is None or b["conf"] < .75 or hypot(a["x"] - b["x"], a["y"] - b["y"]) > 4 * scale:
            return None
        x, y = (a["x"] + b["x"]) / 2, (a["y"] + b["y"]) / 2
        if last is not None and after is not None:
            ax, ay = (last["x"] + after["x"]) / 2, (last["y"] + after["y"]) / 2
            limit = 12 * scale
        else:
            neighbor = last or after
            ax, ay = neighbor["x"], neighbor["y"]
            limit = 29 * scale
        if hypot(x - ax, y - ay) > limit:
            return None
        return {"frame_id": frame, "x": x, "y": y, "conf": max(a["conf"], b["conf"])}
