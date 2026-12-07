import argparse
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

import cv2
import numpy as np

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/holistic_landmarker/"
             "holistic_landmarker/float16/1/holistic_landmarker.task")
WINDOW = "Jinjja Tracking"
FOLDER = Path(__file__).resolve().parent
SOUNDS = {"CHIN": FOLDER / "sounds/chin.MP3", "JAW": FOLDER / "sounds/jaw.MP3", "JINJJA": FOLDER / "sounds/jinjja.MP3"}

# Face landmark numbers
CHIN = 152    # bottom of the chin
JAW = 172     # on the jawline

# Hand landmark numbers
INDEX_TIP = 8

# Colours are (blue, green, red), as OpenCV expects.
MINT, VIOLET, CORAL, SKY = (185, 255, 65), (255, 160, 210), (110, 120, 255), (255, 200, 90)
WHITE, DARK = (245, 247, 250), (25, 20, 18)
HAND_COLOR = {"Left": MINT, "Right": VIOLET}
GOLD = (60, 200, 255)


# ---------- Model ----------

def download_model():
    """Download Google's holistic model straight into memory. Nothing is saved to disk."""
    print("Downloading the holistic model ...", flush=True)
    with urllib.request.urlopen(MODEL_URL, timeout=30) as response:
        return response.read()


def create_landmarker(model):
    import mediapipe as mp
    vision = mp.tasks.vision
    options = vision.HolisticLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model),
        running_mode=vision.RunningMode.VIDEO)
    return vision.HolisticLandmarker.create_from_options(options)


def to_pixels(landmarks, width, height):
    """MediaPipe gives 0–1 fractions of the unmirrored picture. Turn them into
    whole pixels on the mirrored frame. Returns None when nothing was found."""
    if not landmarks:
        return None
    position = np.array([(p.x, p.y) for p in landmarks])
    return np.column_stack(((1 - position[:, 0]) * (width - 1),
                            position[:, 1] * (height - 1))).round().astype(int)


# ---------- Touches ----------

def is_touching(a, b):
    # True when points a and b are no more than 23 pixels apart
    return np.linalg.norm(np.subtract(a, b)) <= 23


def touched_points(face_xy, fingertips):
    # Which of "CHIN" and "JAW" any index fingertip is touching right now
    touched = set()
    if face_xy is None or fingertips is None:
        return touched

    for tip in fingertips:
        if is_touching(tip, face_xy[CHIN]):
            touched.add("CHIN")
        if is_touching(tip, face_xy[JAW]):
            touched.add("JAW")

    return touched


def sounds_to_play(touching):
    if "CHIN" in touching and "JAW" in touching:
        return ["JINJJA"]
    # Otherwise, play the sound of the point that was just touched.
    return sorted(touching)

# ---------- Sound ----------

def start_sound(name):
    """Start chin.MP3, jaw.MP3 or jinjja.MP3"""
    return subprocess.Popen(["afplay", str(SOUNDS[name])]) if SOUNDS[name].exists() else None


def is_playing(playing, name):
    """playing maps each sound's name to the afplay process that last played it."""
    process = playing.get(name)
    return process is not None and process.poll() is None


def play_sound(playing, name):
    """Play a sound, unless it's still playing already, or it's chin or jaw while JINJJA plays.
    JINJJA takes priority and stops any chin or jaw sound. Returns whether it started."""
    if is_playing(playing, name) or (name != "JINJJA" and is_playing(playing, "JINJJA")):
        return False
    if name == "JINJJA":
        for other in ("CHIN", "JAW"):
            if is_playing(playing, other):
                playing[other].terminate()
    playing[name] = start_sound(name)
    return True


# ---------- Drawing ----------

def label(frame, text, x, y, color=MINT, scale=0.52):
    """Text on a dark box with a coloured edge."""
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    w, h = tw + 24, th + baseline + 20
    x = int(np.clip(x, 0, frame.shape[1] - w))
    y = int(np.clip(y, 0, frame.shape[0] - h))
    box = frame[y:y + h, x:x + w]
    box[:] = box * 0.18 + np.array(DARK) * 0.82
    cv2.rectangle(frame, (x, y), (x + 2, y + h - 1), color, -1)
    cv2.putText(frame, text, (x + 12, y + th + 9), cv2.FONT_HERSHEY_SIMPLEX, scale, WHITE, 1, cv2.LINE_AA)


def draw_point(frame, point, color, text=None):
    x, y = np.round(point).astype(int)
    cv2.circle(frame, (x, y), 9, DARK, -1, cv2.LINE_AA)
    cv2.circle(frame, (x, y), 6, color, -1, cv2.LINE_AA)
    if text:
        cv2.putText(frame, text, (x + 12, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 1.2, DARK, 4, cv2.LINE_AA)
        cv2.putText(frame, text, (x + 12, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 1.2, WHITE, 1, cv2.LINE_AA)


def draw_hand(frame, side, hand_xy):
    # A dot on the index fingertip, labelled LEFT or RIGHT
    draw_point(frame, hand_xy[INDEX_TIP], HAND_COLOR[side])


def draw_face(frame, face_xy, touching=()):
    # Dots on the chin and the jaw. A touched point turns gold
    draw_point(frame, face_xy[CHIN], GOLD if "CHIN" in touching else CORAL, "CHIN")
    draw_point(frame, face_xy[JAW], GOLD if "JAW" in touching else SKY, "JAW")


def status_text(face_xy, hands):
    found = (["FACE"] if face_xy is not None else []) + [f"{side.upper()} HAND" for side in hands]
    return "  +  ".join(found) if found else "NO PERSON"


# ---------- App ----------

def run(argv=None):
    parser = argparse.ArgumentParser(description="Track hands, index fingertips, chin and jaw")
    parser.add_argument("--camera", type=int, default=0, help="which camera to use")
    args = parser.parse_args(argv)

    camera = None
    try:
        import mediapipe as mp
        with create_landmarker(download_model()) as landmarker:
            camera = cv2.VideoCapture(args.camera)
            if not camera.isOpened():
                raise RuntimeError(f"Can't open camera {args.camera}. In System Settings > "
                                   "Privacy & Security > Camera, allow your terminal app.")
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW, 1280, 720)

            touching = set()    # points touched in the last frame
            playing = {}        # sound name -> its afplay process
            last_ms = 0
            fps, previous = 0.0, time.perf_counter()
            print("Make sure your face and both hands are in view. Press Q to quit.")

            while True:
                ok, picture = camera.read()
                if not ok:
                    raise RuntimeError(f"Lost camera {args.camera}.")
                now = time.perf_counter()
                height, width = picture.shape[:2]

                # MediaPipe needs RGB colour and ever-increasing timestamps.
                rgb = cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)
                last_ms = max(last_ms + 1, int(now * 1000))
                result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), last_ms)

                frame = cv2.flip(picture, 1)       # mirror, so it moves like a mirror
                face_xy = to_pixels(result.face_landmarks, width, height)
                # Each hand's 21 points in pixels, or None if that hand wasn't found.
                left_hand_xy = to_pixels(result.left_hand_landmarks, width, height)
                right_hand_xy = to_pixels(result.right_hand_landmarks, width, height)

                # Keep only the hands that were found, keyed by side: {"Left": points, "Right": points}.
                hands = {}
                if left_hand_xy is not None:
                    hands["Left"] = left_hand_xy
                if right_hand_xy is not None:
                    hands["Right"] = right_hand_xy

                # The index fingertip of each hand that was found.
                fingertips = []
                for hand_xy in hands.values():
                    fingertips.append(hand_xy[INDEX_TIP])
                touching = touched_points(face_xy, fingertips)
                for name in sounds_to_play(touching):
                    played = play_sound(playing, name)
                    print(f"{name} touched" + ("" if played else "  (ignored)"))
                for side, hand_xy in hands.items():
                    draw_hand(frame, side, hand_xy)
                if face_xy is not None:
                    draw_face(frame, face_xy, touching)

                frame_time = time.perf_counter() - previous
                previous += frame_time
                fps = 0.9 * fps + 0.1 / max(frame_time, 1e-6) if fps else 1 / max(frame_time, 1e-6)
                label(frame, "Jinjja Tracking", 20, 20)
                label(frame, f"{fps:04.1f} FPS", width - 146, 20, scale=0.48)
                label(frame, f"{status_text(face_xy, hands)}  /  Q TO EXIT", 20, height - 70, scale=0.44)

                cv2.imshow(WINDOW, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    return 0
    except KeyboardInterrupt:
        return 0
    except Exception as error:
        print(f"Tracking: {error}", file=sys.stderr)
        return 1
    finally:
        if camera is not None:
            camera.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(run())
