"""Camera-free tests. Run: python -m unittest discover -s tests -v."""
import itertools
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hand_tracking as app  # noqa: E402


def hand(x, y):
    """21 pixel points spread over a hand-sized area, index fingertip at the top."""
    xy = np.array([(x + 8 * (i % 5), y + 10 * (i // 5)) for i in range(21)])
    xy[app.INDEX_TIP] = (x + 20, y - 30)
    return xy


def face():
    xy = np.full((478, 2), 600)
    xy[app.CHIN], xy[app.JAW] = (640, 420), (560, 380)
    return xy


def tip_at(x, y):
    """A hand whose index fingertip is at (x, y)."""
    xy = hand(0, 0)
    xy[app.INDEX_TIP] = (x, y)
    return xy


def landmarks(xy):
    """Unmirrored 0–1 landmarks, as MediaPipe returns them, that land on xy in the mirrored frame."""
    return [SimpleNamespace(x=1 - x / 1279, y=y / 719) for x, y in xy]


class DrawingTests(unittest.TestCase):
    def test_to_pixels_mirrors_x(self):
        xy = np.array([[100, 200], [1200, 50]])
        np.testing.assert_array_equal(app.to_pixels(landmarks(xy), 1280, 720), xy)

    def test_to_pixels_gives_none_when_nothing_found(self):
        self.assertIsNone(app.to_pixels([], 1280, 720))

    def test_index_fingertip_draws(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        xy = hand(900, 500)
        app.draw_hand(frame, "Left", xy)
        tip = xy[app.INDEX_TIP]
        self.assertEqual(tuple(frame[tip[1], tip[0]]), app.MINT)

    def test_chin_and_jaw_draw_at_their_face_points(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        app.draw_face(frame, face())
        self.assertEqual(tuple(frame[420, 640]), app.CORAL)
        self.assertEqual(tuple(frame[380, 560]), app.SKY)

    def test_status_lists_what_was_found(self):
        self.assertEqual(app.status_text(None, {}), "NO PERSON")
        self.assertEqual(app.status_text(face(), {"Left": hand(0, 0)}), "FACE  +  LEFT HAND")


class TouchTests(unittest.TestCase):
    # A fingertip within 23 px of a point is touching it.

    def test_is_touching(self):
        self.assertTrue(app.is_touching((0, 0), (0, 23)))
        self.assertFalse(app.is_touching((0, 0), (0, 24)))

    def test_any_fingertip_can_touch_the_chin_or_jaw(self):
        self.assertEqual(app.touched_points(face(), [(645, 425)]), {"CHIN"})
        self.assertEqual(app.touched_points(face(), [(900, 600), (565, 385)]), {"JAW"})
        self.assertEqual(app.touched_points(face(), [(640, 470)]), set())

    def test_one_fingertip_near_both_points_touches_both(self):
        xy = face()
        xy[app.JAW] = (620, 410)   # jaw 22 px from the chin
        self.assertEqual(app.touched_points(xy, [(630, 415)]), {"CHIN", "JAW"})

    def test_two_fingertips_touch_both_points(self):
        self.assertEqual(app.touched_points(face(), [(640, 420), (560, 380)]), {"CHIN", "JAW"})

    def test_no_face_or_no_fingertips_means_no_touch(self):
        self.assertEqual(app.touched_points(None, [(640, 420)]), set())
        self.assertEqual(app.touched_points(face(), []), set())

    def test_a_touch_plays_once_when_it_starts(self):
        self.assertEqual(app.sounds_to_play(set(), {"CHIN"}), ["CHIN"])
        self.assertEqual(app.sounds_to_play({"CHIN"}, {"CHIN"}), [])
        self.assertEqual(app.sounds_to_play({"CHIN"}, set()), [])
        self.assertEqual(app.sounds_to_play({"CHIN"}, {"JAW"}), ["JAW"])

    def test_both_points_touched_plays_only_jinjja(self):
        self.assertEqual(app.sounds_to_play(set(), {"CHIN", "JAW"}), ["JINJJA"])
        self.assertEqual(app.sounds_to_play({"CHIN"}, {"CHIN", "JAW"}), ["JINJJA"])
        self.assertEqual(app.sounds_to_play({"CHIN", "JAW"}, {"CHIN", "JAW"}), [])
        self.assertEqual(app.sounds_to_play({"CHIN", "JAW"}, {"CHIN"}), [])

    def test_touched_point_turns_gold(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        app.draw_face(frame, face(), {"CHIN"})
        self.assertEqual(tuple(frame[420, 640]), app.GOLD)
        self.assertEqual(tuple(frame[380, 560]), app.SKY)

    def test_sound_files_exist(self):
        for path in app.SOUNDS.values():
            self.assertTrue(path.exists(), path)


class FakeProcess:
    def __init__(self, name):
        self.name, self.running = name, True

    def poll(self):
        return None if self.running else 0

    def terminate(self):
        self.running = False


class SoundTests(unittest.TestCase):
    def setUp(self):
        self.started, self.playing = [], {}
        fake_start = lambda name: self.started.append(FakeProcess(name)) or self.started[-1]
        patcher = patch.object(app, "start_sound", side_effect=fake_start)
        patcher.start()
        self.addCleanup(patcher.stop)

    def play(self, name):
        return app.play_sound(self.playing, name)

    def test_jinjja_stops_a_chin_or_jaw_sound_still_playing(self):
        self.play("CHIN")
        self.play("JAW")
        self.assertTrue(self.play("JINJJA"))
        chin, jaw, jinjja = self.started
        self.assertFalse(chin.running)
        self.assertFalse(jaw.running)
        self.assertTrue(jinjja.running)

    def test_chin_and_jaw_stay_silent_while_jinjja_plays(self):
        self.play("JINJJA")
        self.assertFalse(self.play("CHIN"))
        self.assertFalse(self.play("JAW"))
        self.assertEqual([p.name for p in self.started], ["JINJJA"])

    def test_a_sound_cannot_start_again_while_it_is_still_playing(self):
        for name in ("JINJJA", "CHIN", "JAW"):
            self.playing.clear()
            self.started.clear()
            self.assertTrue(self.play(name))
            self.assertFalse(self.play(name))
            self.assertEqual(len(self.started), 1, name)

    def test_a_sound_can_play_again_once_it_has_finished(self):
        self.play("JINJJA")
        self.started[0].running = False
        self.assertTrue(self.play("JINJJA"))

    def test_chin_and_jaw_can_overlap_each_other(self):
        self.play("CHIN")
        self.assertTrue(self.play("JAW"))
        self.assertTrue(all(p.running for p in self.started))

    def test_ignored_sounds_are_not_queued(self):
        self.play("JINJJA")
        self.play("CHIN")
        self.started[0].running = False             # jinjja finishes
        self.assertEqual(len(self.started), 1)      # chin didn't start on its own


class AppTests(unittest.TestCase):
    def test_camera_loop_runs_and_cleans_up(self):
        everything = SimpleNamespace(face_landmarks=landmarks(face()),
                                     left_hand_landmarks=landmarks(tip_at(640, 420)),   # on the chin
                                     right_hand_landmarks=landmarks(hand(300, 500)))
        nothing = SimpleNamespace(face_landmarks=[], left_hand_landmarks=[], right_hand_landmarks=[])
        results = [everything, nothing] * 2
        clock = (i / 60 for i in itertools.count())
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
             patch.object(app, "start_sound") as play, \
             patch("builtins.print"):
            camera = capture.return_value
            camera.isOpened.return_value = True
            camera.read.return_value = (True, np.zeros((720, 1280, 3), np.uint8))
            create.return_value.__enter__.return_value.detect_for_video.side_effect = results
            self.assertEqual(app.run([]), 0)
            self.assertEqual(show.call_count, len(results))
            camera.release.assert_called_once()
            destroy.assert_called_once()
            create.return_value.__exit__.assert_called_once()
            self.assertEqual([c.args[0] for c in play.call_args_list], ["CHIN", "CHIN"])   # each new touch


if __name__ == "__main__":
    unittest.main()
