"""Camera-free regression tests. Run: python -m unittest discover -s tests -v."""
import itertools
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dab_tracking as app  # noqa: E402
from dabs import DabDetector, dab_pose  # noqa: E402

# Raw (unmirrored) camera pixels for a person facing the camera: their right
# shoulder appears on the image's left. Shoulder width is 200 px.
BASE = {0: (640, 190), 11: (740, 300), 12: (540, 300), 23: (720, 600), 24: (560, 600)}
ARMS_DOWN = {13: (750, 420), 15: (755, 530), 14: (530, 420), 16: (525, 530)}
LEFT_DAB = {13: (860, 220), 15: (980, 140),     # left arm straight, up and out
            14: (470, 230), 16: (660, 150)}     # right arm folded across the face
T_POSE = {13: (860, 300), 15: (980, 300), 14: (420, 300), 16: (300, 300)}
# Half dab: both arms swung toward the person's left, the right arm across the chest.
SWIPE_LEFT = {13: (860, 260), 15: (980, 220), 14: (600, 380), 16: (820, 330)}
ARMS_UP = {13: (820, 200), 15: (880, 90), 14: (460, 200), 16: (400, 90)}


def pose(arms):
    p = np.zeros((33, 2))
    for i, xy in {**BASE, **arms}.items():
        p[i] = xy
    for elbow, wrist, fingers in ((13, 15, (17, 19, 21)), (14, 16, (18, 20, 22))):
        along = (p[wrist] - p[elbow]) / np.linalg.norm(p[wrist] - p[elbow])
        across = np.array([-along[1], along[0]])
        for finger, offset in zip(fingers, (-12, 0, 14)):   # pinky, index, thumb
            p[finger] = p[wrist] + 38 * along + offset * across
    return p


def mirror(points):
    """The same pose done with the other arm."""
    flipped = points * [-1, 1] + [1280, 0]
    for a, b in ((11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22), (23, 24)):
        flipped[[a, b]] = flipped[[b, a]]
    return flipped


def motion(start, end, seconds, fps=30, hold=0.5):
    """Linear move from start to end, then hold. Yields (time, points)."""
    steps = max(1, round(seconds * fps))
    for i in range(steps + 1):
        yield i / fps, start + (end - start) * i / steps
    for i in range(1, round(hold * fps)):
        yield (steps + i) / fps, end


def run_detector(frames, detector=None, visibility=None):
    detector = detector or DabDetector()
    vis = np.ones(33) if visibility is None else visibility
    return [e for t, p in frames if (e := detector.update(p, vis, t)) is not None]


class PoseTests(unittest.TestCase):
    def test_dab_is_recognized_for_either_arm(self):
        self.assertEqual(dab_pose(pose(LEFT_DAB)), "Left")
        self.assertEqual(dab_pose(mirror(pose(LEFT_DAB))), "Right")

    def test_other_poses_are_not_dabs(self):
        for name, arms in (("down", ARMS_DOWN), ("T", T_POSE), ("up", ARMS_UP)):
            with self.subTest(name):
                self.assertIsNone(dab_pose(pose(arms)))

    def test_dab_survives_scale_translation_and_small_tilt(self):
        angle = np.radians(12)
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        for transformed in (pose(LEFT_DAB) * 0.4 + [300, 50],
                            (pose(LEFT_DAB) - 640) @ rotation.T + 640):
            self.assertEqual(dab_pose(transformed), "Left")

    def test_straight_arm_must_be_straight_and_raised(self):
        bent = pose({**LEFT_DAB, 15: (860, 330)})
        lowered = pose({**LEFT_DAB, 13: (860, 360), 15: (980, 420)})
        self.assertIsNone(dab_pose(bent))
        self.assertIsNone(dab_pose(lowered))

    def test_folded_arm_must_cover_the_face(self):
        away = pose({**LEFT_DAB, 14: (420, 260), 16: (380, 140)})
        self.assertIsNone(dab_pose(away))

    def test_hidden_arm_landmarks_reject_the_pose(self):
        visibility = np.ones(33)
        visibility[16] = 0.1
        self.assertIsNone(dab_pose(pose(LEFT_DAB), visibility))

    def test_buried_face_with_low_nose_visibility_still_counts(self):
        visibility = np.ones(33)
        visibility[0] = 0.05
        self.assertEqual(dab_pose(pose(LEFT_DAB), visibility), "Left")


class DetectorTests(unittest.TestCase):
    def test_fast_dab_fires_once(self):
        events = run_detector(motion(pose(ARMS_DOWN), pose(LEFT_DAB), 0.2))
        self.assertEqual([(e.kind, e.side) for e in events], [("dab", "Left")])
        self.assertGreater(events[0].speed, 6)

    def test_slow_dab_is_reported_as_slow(self):
        events = run_detector(motion(pose(ARMS_DOWN), pose(LEFT_DAB), 1.5))
        self.assertEqual([(e.kind, e.side) for e in events], [("slow", "Left")])
        self.assertLess(events[0].speed, 3)

    def test_fast_right_arm_dab(self):
        events = run_detector(motion(mirror(pose(ARMS_DOWN)), mirror(pose(LEFT_DAB)), 0.25))
        self.assertEqual([(e.kind, e.side) for e in events], [("dab", "Right")])

    def test_fast_arm_swing_without_dab_does_not_fire(self):
        frames = list(motion(pose(ARMS_DOWN), pose(T_POSE), 0.15))
        frames += [(t + 1, p) for t, p in motion(pose(T_POSE), pose(ARMS_UP), 0.15)]
        self.assertEqual(run_detector(frames), [])

    def test_walking_into_a_held_dab_is_not_fast(self):
        # The whole body moves quickly but the arms stay still relative to the shoulders.
        start = pose(LEFT_DAB) - [500, 0]
        frames = [(t, p) for t, p in motion(start, pose(LEFT_DAB), 0.2)]
        events = run_detector(frames)
        self.assertEqual([e.kind for e in events], ["slow"])

    def test_back_to_back_dabs_need_a_release(self):
        detector = DabDetector()
        down, dab = pose(ARMS_DOWN), pose(LEFT_DAB)
        frames = list(motion(down, dab, 0.2))
        frames += [(t + 1.0, p) for t, p in motion(dab, mirror(dab), 0.1)]  # straight into other side
        frames += [(t + 2.0, p) for t, p in motion(mirror(dab), down, 0.2)]
        frames += [(t + 3.0, p) for t, p in motion(down, dab, 0.2)]
        sides = [e.side for e in run_detector(frames, detector)]
        self.assertEqual(sides, ["Left", "Left"])

    def test_lost_tracking_resets_history(self):
        detector = DabDetector()
        vis = np.ones(33)
        detector.update(pose(ARMS_DOWN), vis, 0.0)
        detector.update(None, None, 0.1)
        events = [detector.update(pose(LEFT_DAB), vis, 0.2 + i / 30) for i in range(5)]
        fired = [e for e in events if e]
        self.assertEqual([e.kind for e in fired], ["slow"])

    def test_threshold_is_configurable(self):
        frames = list(motion(pose(ARMS_DOWN), pose(LEFT_DAB), 1.5))
        self.assertEqual(run_detector(frames, DabDetector(min_speed=1.0))[0].kind, "dab")


class HalfDabTests(unittest.TestCase):
    def kinds(self, frames, detector=None):
        return [(e.kind, e.side) for e in run_detector(frames, detector)]

    def test_swipe_pose_is_not_a_full_dab(self):
        self.assertIsNone(dab_pose(pose(SWIPE_LEFT)))

    def test_fast_swipe_either_way_is_a_half_dab(self):
        self.assertEqual(self.kinds(motion(pose(ARMS_DOWN), pose(SWIPE_LEFT), 0.2)),
                         [("half", "Left")])
        self.assertEqual(self.kinds(motion(mirror(pose(ARMS_DOWN)), mirror(pose(SWIPE_LEFT)), 0.2)),
                         [("half", "Right")])

    def test_slow_swipe_is_ignored(self):
        self.assertEqual(self.kinds(motion(pose(ARMS_DOWN), pose(SWIPE_LEFT), 1.2)), [])

    def test_swipe_left_then_right_and_back_down(self):
        left, right, down = pose(SWIPE_LEFT), mirror(pose(SWIPE_LEFT)), pose(ARMS_DOWN)
        frames = list(motion(down, left, 0.2))
        frames += [(t + 1.0, p) for t, p in motion(left, right, 0.25)]
        frames += [(t + 2.0, p) for t, p in motion(right, down, 0.8)]   # relaxed return doesn't count
        self.assertEqual(self.kinds(frames), [("half", "Left"), ("half", "Right")])

    def test_full_dab_is_not_also_a_half_dab(self):
        down, dab = pose(ARMS_DOWN), pose(LEFT_DAB)
        for seconds in (0.1, 0.2, 0.3):
            with self.subTest(seconds=seconds):
                self.assertEqual(self.kinds(motion(down, dab, seconds)), [("dab", "Left")])

    def test_one_arm_swipe_is_not_a_half_dab(self):
        self.assertEqual(self.kinds(motion(pose(ARMS_DOWN), pose(T_POSE), 0.15)), [])
        one_arm = {**ARMS_DOWN, 13: SWIPE_LEFT[13], 15: SWIPE_LEFT[15]}
        self.assertEqual(self.kinds(motion(pose(ARMS_DOWN), pose(one_arm), 0.15)), [])

    def test_small_fast_sweep_is_a_half_dab(self):
        # Both wrists move about half a shoulder width sideways in 0.15 s, no crossing over.
        small = {**ARMS_DOWN, 13: (790, 410), 15: (855, 510), 14: (580, 410), 16: (625, 510)}
        self.assertIsNone(dab_pose(pose(small)))
        self.assertEqual(self.kinds(motion(pose(ARMS_DOWN), pose(small), 0.15)), [("half", "Left")])
        self.assertEqual(self.kinds(motion(pose(ARMS_DOWN), pose(small), 0.8)), [])   # too slow

    def test_back_and_forth_small_sweeps_each_count(self):
        left = {**ARMS_DOWN, 13: (790, 410), 15: (855, 510), 14: (580, 410), 16: (625, 510)}
        right = {k: (x - 160, y) for k, (x, y) in left.items()}
        a, b = pose(left), pose(right)
        frames, start = [], 0.0
        for src, dst in ((pose(ARMS_DOWN), a), (a, b), (b, a), (a, b)):
            frames += [(start + t, p) for t, p in motion(src, dst, 0.15, hold=0.2)]
            start = frames[-1][0] + 1 / 30
        self.assertEqual(self.kinds(frames),
                         [("half", "Left"), ("half", "Right"), ("half", "Left"), ("half", "Right")])

    def test_dropping_arms_fast_after_a_dab_is_not_a_half_dab(self):
        down, dab = pose(ARMS_DOWN), pose(LEFT_DAB)
        frames = list(motion(down, dab, 0.2))
        frames += [(t + 1.0, p) for t, p in motion(dab, down, 0.12, hold=1.0)]
        self.assertEqual(self.kinds(frames), [("dab", "Left")])

    def test_tiny_jitter_is_not_a_half_dab(self):
        jitter = {k: (x + 25, y) for k, (x, y) in ARMS_DOWN.items()}
        self.assertEqual(self.kinds(motion(pose(ARMS_DOWN), pose(jitter), 0.05)), [])

    def test_moving_the_whole_body_sideways_is_not_a_half_dab(self):
        self.assertEqual(self.kinds(motion(pose(ARMS_DOWN) - [400, 0], pose(ARMS_DOWN), 0.15)), [])


class PopTests(unittest.TestCase):
    def test_each_huss_looks_different_and_avoids_the_others(self):
        import random
        rng, pops = random.Random(1), []
        for i in range(4):
            pops.append(app.make_pop(i, (900, 250), 1280, 720, i * 0.1, pops, rng))
        colors = [p.color for p in pops]
        self.assertTrue(all(a != b for a, b in zip(colors, colors[1:])))
        self.assertEqual(len({p.angle for p in pops}), 4)
        for a, b in itertools.combinations(pops, 2):
            self.assertGreater(np.hypot(a.x - b.x, a.y - b.y), 60)

    def test_huss_is_drawn_then_expires(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        pop = app.Pop(640, 300, 10, 2.0, app.GOLD, born=0.0)
        self.assertTrue(app.draw_pop(frame, pop, 0.3))
        self.assertGreater(frame.sum(), 0)
        blank = np.zeros_like(frame)
        self.assertFalse(app.draw_pop(blank, pop, app.POP_LIFE + 0.01))
        self.assertEqual(blank.sum(), 0)

    def test_huss_at_the_screen_edge_does_not_crash(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        for x, y in ((0, 0), (1280, 720), (-500, 300)):
            app.draw_pop(frame, app.Pop(x, y, 15, 2.6, app.MINT, born=0.0), 0.05)


class AppTests(unittest.TestCase):
    def landmarks(self, points):
        return [SimpleNamespace(x=x / 1280, y=y / 720, z=0.0, visibility=0.99) for x, y in points]

    def run_app(self, start, end):
        frames = [p * [1, 0.6] for _, p in motion(pose(start), pose(end), 0.2, hold=0.4)]
        results = [SimpleNamespace(pose_landmarks=[self.landmarks(p)])
                   for p in frames]
        clock = (i / 60 for i in itertools.count())
        image = np.zeros((720, 1280, 3), np.uint8)
        with patch.object(cv2, "VideoCapture") as capture, \
             patch.object(app, "create_landmarker") as create, \
             patch.object(app, "download_model", return_value=b"model"), \
             patch.dict(sys.modules, {"mediapipe": SimpleNamespace(
                 Image=lambda **kw: kw, ImageFormat=SimpleNamespace(SRGB=1))}), \
             patch.object(app.time, "perf_counter", side_effect=lambda: next(clock)), \
             patch.object(cv2, "namedWindow"), patch.object(cv2, "resizeWindow"), \
             patch.object(cv2, "imshow") as show, \
             patch.object(cv2, "waitKey", side_effect=[-1] * (len(results) - 1) + [ord("q")]), \
             patch.object(cv2, "getWindowProperty", return_value=1), \
             patch.object(cv2, "destroyAllWindows") as destroy, \
             patch.object(app, "play_huss") as play, \
             patch("builtins.print") as printed:
            camera = capture.return_value
            camera.isOpened.return_value = True
            camera.read.return_value = (True, image)
            detector = create.return_value.__enter__.return_value
            detector.detect_for_video.side_effect = results
            self.assertEqual(app.run([]), 0)
            self.assertEqual(show.call_count, len(results))
            camera.release.assert_called_once()
            destroy.assert_called_once()
        lines = [str(c.args[0]) for c in printed.call_args_list if c.args]
        return play.call_count, lines

    def test_camera_loop_plays_one_sound_per_fast_dab_and_cleans_up(self):
        plays, lines = self.run_app(ARMS_DOWN, LEFT_DAB)
        self.assertEqual(plays, 1)
        self.assertEqual([line.split()[0] for line in lines if "!" in line], ["DAB!"])

    def test_camera_loop_plays_one_sound_per_half_dab(self):
        plays, lines = self.run_app(ARMS_DOWN, SWIPE_LEFT)
        self.assertEqual(plays, 1)
        self.assertTrue(any(line.startswith("HALF DAB! left swipe") for line in lines), lines)


if __name__ == "__main__":
    unittest.main()
