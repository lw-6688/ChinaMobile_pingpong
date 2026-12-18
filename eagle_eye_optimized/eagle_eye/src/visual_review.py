"""Bounded visual confirmation for uncertain online contact events."""
from collections import Counter, deque
from copy import copy
from time import perf_counter

import numpy as np

from participant.body_occlusion_trial import CHECK_OFFSETS, exits_torso, torso_regions
from participant.corner_contact_trial import boundaries, crosses_corner
from participant.gap_reappearance_trial import recover_reappearances
from participant.partial_track import supported_inside
from participant.pose_streaming_trial import MIN_APPROACH, MIN_IMPULSE, resize_pose_view, turn_impulse
from participant.surface_filter import find_surface


class VisualReview:
    def __init__(self, video, pool, refresh_surface=False):
        self.video = video
        self.pool = pool
        self.refresh_surface = refresh_surface
        self.frames = {}
        self.pending = deque()
        self.counts = Counter()
        self.last_sent = -100
        self.timings = []
        self.waiting = {}

    def _schedule(self, fn, view, frame, *args):
        timing = {"frame": frame, "check": fn.__name__.lstrip("_")}
        self.timings.append(timing)
        submitted = perf_counter()

        def review():
            started = perf_counter()
            accepted = fn(view, frame, *args)
            ended = perf_counter()
            timing.update(queue_ms=round(1000 * (started - submitted), 2),
                          work_ms=round(1000 * (ended - started), 2), accepted=bool(accepted))
            return accepted

        return self.pool.submit(review)

    def remember(self, index, rgb):
        self.frames[index] = rgb
        self.frames.pop(index - 12, None)

    def corner_surface(self, view, target):
        # If a single recent silhouette supports an edge contact, estimate
        # a second silhouette from a different frame already in the buffer.
        points = {f: np.array([x, y]) for f, x, y, c in view.trajectory if c >= .75}
        if not all(f in points for f in range(target-3, target+4)):
            return
        a, b, c = (points[f] for f in (target-1, target, target+1))
        if not a[1] < b[1] < c[1]:
            return
        near = [(f, hull) for f, hull in view.surfaces if abs(f-target) <= 23]
        if sum(crosses_corner(row, a, b, c, self.video.width / 1920)
               for row in boundaries(near)) != 1:
            return
        boxes = [(f, box) for f, box, _, _ in view.table_boxes if box is not None and abs(f-target) <= 15]
        if not boxes:
            return
        _, box = min(boxes, key=lambda p: abs(p[0]-target))
        for index in (target, target-1, target+1):
            if index in self.frames and all(index != f for f, _ in near):
                hull = find_surface(self.frames[index], box)
                if hull is not None:
                    view.surfaces = near + [(index, hull)]
                    self.counts["extra_surfaces"] += 1
                break

    def _torso(self, view, frame, center, velocity):
        cache, observations = {}, []
        for offset in CHECK_OFFSETS:
            poses = view._pose_at(frame + offset, cache, self.video)
            regions = list(torso_regions(poses, center + offset * velocity))
            if not regions:
                return False
            # exits_torso requires a nonnegative signed distance at the
            # first observation. Other people in the image cannot rescue it.
            if not observations and all(distance < 0 for _, _, distance in regions):
                return False
            observations.append(regions)
        return exits_torso(observations)

    def _wrist(self, view, frame, center, after):
        at = view._nearby_wrists(frame, center, self.video)
        if not at:
            return True
        following = view._nearby_wrists(frame + 1, after, self.video)
        return not any(side == side2 and np.linalg.norm(s-s2) <= .6 * length
                       and d-d2 >= MIN_APPROACH * length
                       for side, s, length, d in at for side2, s2, _, d2 in following)

    def _refresh(self, solution, target, points):
        """Complete sparse surface evidence only after a valid gap and rising track."""
        prior = max((f for f in points if f < target), default=None)
        if prior is None or not 4 <= target - prior - 1 <= 8:
            return None
        y, first, second = (points[target + i][1] for i in range(3))
        noise = solution.motion_params["motion_noise"]
        if min(y - first, first - second) < noise * self.video.width / 1920:
            return None
        boxes = [(abs(t - target), box) for t, box, _, _ in solution.table_boxes
                 if box is not None and abs(t - target) <= 15]
        if not boxes:
            return None
        box = min(boxes, key=lambda item: item[0])[1]
        evidence = list(solution.surfaces)
        used = {f for f, _ in evidence}
        center = tuple(map(float, points[target]))
        for f in (target, target + 2, target - 2):
            if f in used or f not in self.frames:
                continue
            hull = find_surface(self.frames[f], box)
            self.counts["reappearance_surface_checks"] += 1
            if hull is None:
                continue
            evidence.append((f, hull))
            if supported_inside(target, center, evidence, margin=0):
                candidates = recover_reappearances([], solution.trajectory, evidence, self.video.width, noise)
                return next((p for p in candidates if p.frame_id == target), None)
        return None

    @staticmethod
    def _extract_pose(solution, index, image, video):
        review = getattr(solution, "review", None)
        if review is None:
            return None
        if hasattr(solution, "_pose_at"):
            view = copy(solution)
            view.occlusion_frames = {index: image}
            view.occlusion_recent = {}
            return view._pose_at(index, {}, video)
        height, width = image.shape[:2]
        review.input.fill(114)
        review.input[0, :, :height, :width] = image[..., ::-1].transpose(2, 0, 1)
        boxes, poses = review.session.run(None, {review.input_name: review.input})
        people = poses[0, boxes[0, :, 4] >= .45].copy()
        people[..., :2] *= (video.width / width, video.height / height)
        return people

    def sample_pose(self, solution, index, rgb, callback):
        """Run one pose sample on the review worker thread, serialized with checks."""
        if getattr(solution, "review", None) is None:
            return False

        def job():
            try:
                people = self._extract_pose(solution, index, resize_pose_view(rgb), self.video)
                callback(people)
            except Exception as exc:
                callback(None, exc)

        self.pool.submit(job)
        return True

    def submit(self, solution, stream, target, result, arrivals):
        future = None
        points = {f: np.array([x, y]) for f, x, y, c in solution.trajectory if c >= .75}
        if result is None:
            if target not in points or (stream.anchor and target-stream.anchor.frame_id < 6):
                return
            if target-1 in points or not all(target+i in points for i in (1, 2)):
                return
            candidates = recover_reappearances([], solution.trajectory, solution.surfaces,
                                               self.video.width, solution.motion_params["motion_noise"])
            event = next((p for p in candidates if p.frame_id == target), None)
            if event is None and self.refresh_surface:
                event = self._refresh(solution, target, points)
            if event is None or not all(target+i in self.frames for i in CHECK_OFFSETS):
                return
            view = copy(solution)
            view.occlusion_frames = {target+i: resize_pose_view(self.frames[target+i]) for i in CHECK_OFFSETS}
            view.occlusion_recent = {}
            future = self._schedule(self._torso, view, target, points[target], points[target+1]-points[target])
            kind = "occlusion"
            self.counts["torso_checks"] += 1
        else:
            event, kind = result
            f = event.frame_id
            # Check sudden upward accelerations without a clear incoming descent.
            if (all(i in points for i in range(f-2, f+2)) and f in self.frames and f+1 in self.frames
                    and points[f-2][1] >= points[f][1] > points[f+1][1]
                    and turn_impulse(points[f-1], points[f], points[f+1], self.video.width) >= MIN_IMPULSE):
                view = copy(solution)
                view.review_frames = {i: resize_pose_view(self.frames[i]) for i in (f, f+1)}
                view.recent_frames = {}
                future = self._schedule(self._wrist, view, f, points[f], points[f+1])
                self.counts["wrist_checks"] += 1
        self.pending.append((event, kind, future, dict(arrivals.copy())[event.frame_id]))
        if future is None and len(self.pending) > 1:
            self.waiting[id(event)] = perf_counter()

    def ready(self, flush=False):
        # Keep publication ordered. Backpressure prevents unbounded pose jobs.
        while self.pending:
            event, kind, future, read_at = self.pending[0]
            if future is not None:
                if not flush and len(self.pending) < 4 and not future.done():
                    break
                if not future.result():
                    self.counts["rejected_" + kind] += 1
                    self.pending.popleft()
                    continue
            self.pending.popleft()
            queued = self.waiting.pop(id(event), None)
            if queued is not None:
                self.timings.append({"frame": event.frame_id, "check": "ordered_wait",
                                     "wait_ms": round(1000 * (perf_counter() - queued), 2)})
            if event.frame_id - self.last_sent >= 3:
                self.last_sent = event.frame_id
                yield event, kind, read_at
