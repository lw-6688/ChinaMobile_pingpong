"""Causal landing output from the ordered CPU stage of the board pipeline."""
from copy import copy
from types import SimpleNamespace

from core.types import Landing
from participant.corner_contact_trial import recover_corner_contacts
from participant.solution_v6 import Solution as MotionSolution


def rebound(anchor, target, track, boxes, width):
    """Require a second small arc with consistent horizontal motion near the table."""
    if anchor is None or not 4 <= target - anchor.frame_id <= 6:
        return None
    scale = width / 1920
    points = {f: (x, y) for f, x, y, c in track if c >= .75}
    stop = target + (3 if target + 2 in points else 2)
    frames = range(anchor.frame_id, stop)
    if any(f not in points for f in frames):
        return None
    x, y = points[target]
    if abs(y - anchor.y) > 14 * scale:
        return None
    if not any(box is not None and abs(at - target) <= 21 and
               box[0] <= x <= box[2] and box[1] - 12 * scale <= y <= box[3]
               for at, box, _, _ in boxes):
        return None
    # The image y axis points down. Check both the intervening apex and
    # the upward departure after this turn. Reject reversals and track jumps.
    apex = min(points[f][1] for f in range(anchor.frame_id + 1, target))
    before = points[target - 1][1]
    after = points[target + 1][1]
    rise = y - min(after, points.get(target + 2, (0, after))[1])
    if (min(anchor.y, y) - apex < 4 * scale or y <= before or y <= after
            or rise < 4 * scale or 2 * y - before - after < 6 * scale):
        return None
    speed = (x - anchor.x) / (target - anchor.frame_id)
    if not 2 * scale <= abs(speed) <= 45 * scale:
        return None
    for f in range(anchor.frame_id + 1, stop):
        step = points[f][0] - points[f - 1][0]
        if step * speed <= 0 or abs(step - speed) > 4 * scale + .35 * abs(speed):
            return None
    return Landing(target, x, y)


class OnlineLandings:
    # Two frames for detector voting, then four for motion evidence.
    delay = 6

    def __init__(self, video, adaptive=False):
        self.video = video
        self.adaptive = adaptive
        self.anchor = None
        self.last_regular = -100
        self.deferred = set()
        self.visual = None

    def step(self, solution, target, tail=False):
        if target < (-2 if self.adaptive else 0):
            return None
        # The detector worker may already be ahead. Only use points actually
        # consumed by the CPU. Never flush the shared detector in a snapshot.
        view = copy(solution)
        view.detector = SimpleNamespace(flush=lambda: ())
        view.trajectory = [p for p in solution.trajectory[-24:] if p[0] >= target - 16]
        if not self.adaptive and not any(p[0] == target for p in view.trajectory):
            return None
        view.table_boxes = solution.table_boxes[-3:]
        view.surfaces = solution.surfaces[-3:]
        regular = MotionSolution.finish_video(view, self.video)
        if self.adaptive:
            return self.adaptive_step(view, regular, target, tail)
        event = next((p for p in regular if p.frame_id == target), None)
        after = [y for f, _, y, c in view.trajectory if target < f <= target + 2 and c >= .75]
        if event is not None and len(after) == 2 and event.y < after[0] < after[1]:
            event = None
        if event is not None and target - self.last_regular >= 6:
            self.last_regular = target
            if self.anchor is not None and target - self.anchor.frame_id <= 2:
                return None
            self.anchor = event
            return event, "motion"
        if any(abs(p.frame_id - target) <= 2 for p in regular):
            return None
        event = rebound(self.anchor, target, view.trajectory, view.table_boxes, self.video.width)
        if event is not None:
            self.anchor = event
            return event, "rebound"
        return None

    def adaptive_step(self, view, regular, target, tail):
        points = {f: y for f, _, y, c in view.trajectory if c >= .75}
        xs = {f: x for f, x, _, c in view.trajectory if c >= .75}
        scale = self.video.width / 1920
        # A glancing corner contact need not reverse direction in the image.
        late = target - 3
        if target in points and not any(abs(e.frame_id - target) < 6 for e in regular):
            if self.visual:
                self.visual.corner_surface(view, target)
            regular = recover_corner_contacts(regular, view.trajectory, view.surfaces,
                                              self.video.width, view.motion_params["motion_noise"])
        # Re-evaluate ambiguous decelerations after future competing peaks have
        # had time to appear. Do not issue a correction for an emitted frame.
        candidates = {p.frame_id: p for p in regular}
        review = late in self.deferred
        self.deferred.discard(late)
        for f in (late, target, target + 2):
            if f == late and not review:
                continue
            if f not in points or (self.anchor and f <= self.anchor.frame_id + 2):
                continue
            event = candidates.get(f)
            if event is None or f - self.last_regular < 6:
                continue
            y = points[f]
            if f > target:
                # Early exit for a clear turn with two outgoing observations.
                if (tail or not all(t in points for t in range(f - 2, f + 3))
                        or max(abs(xs[f] - xs[f-1]), abs(xs[f+1] - xs[f])) > 50 * scale
                        or min(y - points[f - 1], y - points[f + 1]) < 5 * scale
                        or min(y - points[f - 2], y - points[f + 2]) < 10 * scale):
                    continue
            elif f == target and not tail and all(t in points for t in range(f - 2, f + 3)):
                # Perspective can preserve positive image-space y velocity
                # across a bounce. Wait only if lateral motion also brakes.
                incoming = abs(xs[f] - xs[f-2])
                outgoing = abs(xs[f+2] - xs[f])
                if y < points[f+1] < points[f+2] and incoming > 20 * scale and outgoing < .65 * incoming:
                    self.deferred.add(f)
                    continue
            self.anchor, self.last_regular = event, f
            return event, "early" if f > target else ("review" if f < target else "motion")
        if self.anchor and not any(abs(p.frame_id - target) <= 2 for p in regular):
            event = rebound(self.anchor, target, view.trajectory, view.table_boxes, self.video.width)
            if event is not None:
                self.anchor = event
                return event, "rebound"
        return None


def process_online_frame(solution, rgb, metadata):
    """Bypass clip-only pose/image caches and bound rolling motion history."""
    MotionSolution.process_frame(solution, rgb, metadata)
    del solution.trajectory[:-24]
    del solution.table_boxes[:-3]
    del solution.surfaces[:-3]
    solution.motion_evidence.transitions.pop(metadata["frame_id"] - 32, None)
