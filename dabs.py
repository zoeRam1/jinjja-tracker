"""Recognise dabs and half dabs from body landmarks.

Points are MediaPipe Pose landmarks in camera pixels. Distances are measured in
shoulder widths, so it works at any distance from the camera. "Left" and "Right"
are the person's own sides.
"""
from dataclasses import dataclass

import numpy as np

NOSE = 0
SHOULDER = {"Left": 11, "Right": 12}
ELBOW = {"Left": 13, "Right": 14}
WRIST = {"Left": 15, "Right": 16}
OTHER_SIDE = {"Left": "Right", "Right": "Left"}
ARM_POINTS = (11, 12, 13, 14, 15, 16)


def angle_at(a, b, c):
    """Angle in degrees at point b, between b→a and b→c."""
    u, v = a - b, c - b
    lengths = np.linalg.norm(u) * np.linalg.norm(v)
    if lengths == 0:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v) / lengths, -1, 1))))


def distance_to_segment(p, a, b):
    """Shortest distance from point p to the line segment a–b."""
    t = np.clip(np.dot(p - a, b - a) / max(np.dot(b - a, b - a), 1e-9), 0, 1)
    return float(np.linalg.norm(p - (a + t * (b - a))))


@dataclass
class Body:
    middle: np.ndarray       # point between the shoulders
    width: float             # shoulder width in pixels
    left: np.ndarray         # unit direction toward the person's left
    up: np.ndarray           # unit direction toward the person's head


def find_body(points, visibility=None):
    """Measure the shoulders. None if the arms or shoulders can't be seen clearly."""
    if visibility is not None and min(visibility[i] for i in ARM_POINTS) < 0.5:
        return None
    left_shoulder, right_shoulder = points[SHOULDER["Left"]], points[SHOULDER["Right"]]
    width = float(np.linalg.norm(left_shoulder - right_shoulder))
    if width == 0:
        return None
    middle = (left_shoulder + right_shoulder) / 2
    left = (left_shoulder - right_shoulder) / width
    up = np.array([left[1], -left[0]])         # at right angles to the shoulders
    nose_seen = visibility is None or visibility[NOSE] >= 0.3
    if nose_seen:
        if np.dot(points[NOSE] - middle, up) < 0:
            up = -up                           # point toward the nose
    elif up[1] > 0:
        up = -up                               # point toward the top of the image
    return Body(middle, width, left, up)


def dab_pose(points, visibility=None):
    """Return the straight arm's side ("Left"/"Right") if this is a dab, otherwise None.

    A dab is one arm straight and raised diagonally outward, with the other arm
    folded across the face.
    """
    points = np.asarray(points, float)[:, :2]
    body = find_body(points, visibility)
    if body is None:
        return None
    nose_seen = visibility is None or visibility[NOSE] >= 0.3
    head = points[NOSE] if nose_seen else body.middle + 0.55 * body.width * body.up

    for side in ("Left", "Right"):
        outward = body.left if side == "Left" else -body.left
        shoulder, elbow, wrist = (points[j[side]] for j in (SHOULDER, ELBOW, WRIST))
        reach = wrist - shoulder
        raised = np.degrees(np.arctan2(np.dot(reach, body.up), np.dot(reach, outward)))
        arm_straight = (angle_at(shoulder, elbow, wrist) >= 140
                        and np.linalg.norm(reach) >= 0.9 * body.width
                        and 5 <= raised <= 85)

        bent = OTHER_SIDE[side]
        shoulder, elbow, wrist = (points[j[bent]] for j in (SHOULDER, ELBOW, WRIST))
        arm_folded = (angle_at(shoulder, elbow, wrist) <= 100
                      and np.dot(elbow - body.middle, body.up) >= -0.25 * body.width
                      and np.dot(wrist - body.middle, body.up) >= 0
                      and np.dot(wrist - body.middle, outward) >= -0.25 * body.width
                      and distance_to_segment(head, elbow, wrist) <= 0.6 * body.width)

        if arm_straight and arm_folded:
            return side
    return None


@dataclass
class DabEvent:
    kind: str       # "dab" (fast), "slow" (dab done slowly) or "half" (fast two-arm sweep)
    side: str       # dab: the straight arm. half: the side both arms swept toward
    speed: float    # fastest wrist speed, in shoulder widths per second
    time: float


@dataclass
class Sample:
    time: float
    wrists: np.ndarray      # both wrists relative to the shoulders, in shoulder widths
    sideways: np.ndarray    # how far each wrist is toward the person's left


def speeds(samples, value):
    """How fast value(sample) changes, measured across two frames to smooth out jitter."""
    result = []
    for i in range(1, len(samples)):
        a, b = samples[max(0, i - 2)], samples[i]
        if b.time > a.time:
            result.append((value(b) - value(a)) / (b.time - a.time))
    return result


class DabDetector:
    """Feed it one frame at a time with update(). It returns a DabEvent when one happens.

    Wrist movement is measured relative to the shoulders, so walking or leaning
    doesn't count as fast.
    """
    history_seconds = 0.45   # wrist movement remembered for the speed checks
    confirm_frames = 2       # frames in a row the dab pose must be seen
    release_seconds = 0.25   # time out of the dab pose before the next dab can count
    max_gap = 0.25           # a longer gap in tracking forgets the old movement
    sweep_seconds = 0.35     # a half-dab sweep must happen within this time
    swipe_travel = 0.35      # how far each wrist must move sideways (shoulder widths)
    half_delay = 0.12        # wait this long in case the sweep turns into a full dab
    half_cooldown = 0.3      # gap after any event before a half dab can count
    after_dab = 0.6          # ignore sweeps this soon after a dab (arms dropping back)

    def __init__(self, min_speed=3.0, half_min_speed=2.0):
        self.min_speed = min_speed            # wrist speed for a fast dab
        self.half_min_speed = half_min_speed  # sideways wrist speed for a half dab
        self.history = []
        self.speed = 0.0              # current wrist speed, for the on-screen meter
        self.pose_side = None         # straight arm of the dab pose in this frame
        self.pose_frames = 0
        self.dab_counted = False      # stays True until you leave the dab pose
        self.last_dab_seen = -1e9
        self.last_event = -1e9
        self.waiting_half = None      # a half dab waiting for half_delay to pass
        self.sweep_counted = None     # side of a sweep already counted, until the wrists stop
        self.sweep_start = -1e9       # sweeps only use movement after this time
        self.sweep_info = None        # (side, distance, speed) for the --debug readout

    def update(self, points, visibility, now):
        body = None if points is None else find_body(np.asarray(points, float)[:, :2], visibility)
        if body is None:
            self.history, self.speed, self.pose_side, self.pose_frames = [], 0.0, None, 0
            self.sweep_info = None
            if now - self.last_dab_seen > self.release_seconds:
                self.dab_counted = False
            return self.release_half(now)

        self.remember(points, body, now)
        recent = speeds(self.history[-3:], lambda s: s.wrists)
        self.speed = float(np.linalg.norm(recent[-1], axis=1).max()) if recent else 0.0
        if self.sweep_counted and recent:
            self.check_sweep_finished(now)

        side = dab_pose(points, visibility)
        self.pose_frames = self.pose_frames + 1 if side is not None and side == self.pose_side else int(side is not None)
        self.pose_side = side
        if side is not None:
            self.last_dab_seen = now
        elif now - self.last_dab_seen > self.release_seconds:
            self.dab_counted = False

        if side is not None and not self.dab_counted and self.pose_frames >= self.confirm_frames:
            return self.count_dab(side, now)

        sweep = self.find_sweep(now)
        if (sweep and side is None and not self.dab_counted and self.waiting_half is None
                and now - self.last_event >= self.half_cooldown):
            self.waiting_half = DabEvent("half", sweep[0], sweep[1], now)
            self.sweep_counted = sweep[0]
            self.last_event = now
        return self.release_half(now)

    def remember(self, points, body, now):
        wrists = (np.asarray(points, float)[[WRIST["Left"], WRIST["Right"]], :2] - body.middle) / body.width
        if self.history and now - self.history[-1].time > self.max_gap:
            self.history = []
        self.history.append(Sample(now, wrists, wrists @ body.left))
        self.history = [s for s in self.history if now - s.time <= self.history_seconds]

    def count_dab(self, side, now):
        self.dab_counted = True
        self.waiting_half = None                  # that sweep was part of this dab
        self.sweep_counted, self.sweep_start = None, now
        self.last_event = now
        peak = max((float(np.linalg.norm(v, axis=1).max())
                    for v in speeds(self.history, lambda s: s.wrists)), default=0.0)
        return DabEvent("dab" if peak >= self.min_speed else "slow", side, peak, now)

    def find_sweep(self, now):
        """Return (side, speed) if both wrists just swept fast toward the same side."""
        self.sweep_info = None
        start = max(self.sweep_start, self.last_dab_seen + self.after_dab)
        samples = [s for s in self.history if now - s.time <= self.sweep_seconds and s.time >= start]
        if len(samples) < 3:
            return None
        sideways = np.array([s.sideways for s in samples])    # rows: frames, columns: wrists
        found = None
        for side, sign in (("Left", 1), ("Right", -1)):
            position = sideways * sign
            furthest_back = position.argmin(axis=0)            # for each wrist
            distance = float((position[-1] - position[furthest_back, [0, 1]]).min())
            moving = [v * sign for v in speeds(samples[int(furthest_back.min()):], lambda s: s.sideways)]
            speed = float(np.max(moving, axis=0).min()) if moving else 0.0
            if self.sweep_info is None or distance > self.sweep_info[1]:
                self.sweep_info = (side, distance, speed)
            if distance >= self.swipe_travel and speed >= self.half_min_speed and side != self.sweep_counted:
                found = side, speed
        return found

    def check_sweep_finished(self, now):
        sign = 1 if self.sweep_counted == "Left" else -1
        velocity = speeds(self.history[-3:], lambda s: s.sideways)[-1] * sign
        if velocity.max() < 0.5 * self.half_min_speed:
            self.sweep_counted, self.sweep_start = None, now

    def release_half(self, now):
        if self.waiting_half and now - self.waiting_half.time >= self.half_delay:
            event, self.waiting_half = self.waiting_half, None
            event.time = now
            return event
        return None
