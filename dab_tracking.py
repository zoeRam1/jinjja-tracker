"""Watch the webcam, and play a HUSS whenever you dab or half dab."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import random
import subprocess
import sys
import time
import urllib.request

import cv2
import numpy as np

from dabs import DabDetector, SHOULDER, WRIST

FOLDER = Path(__file__).resolve().parent
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_full/float16/1/pose_landmarker_full.task")
HUSS_FILES = sorted((FOLDER / "sounds").glob("huss*.wav"))
WINDOW = "Dab Tracking"

# Colours are (blue, green, red), as OpenCV expects.
MINT, VIOLET, GOLD, CORAL, SKY = (185, 255, 65), (255, 160, 210), (60, 200, 255), (110, 120, 255), (255, 200, 90)
WHITE, GREY, DARK = (245, 247, 250), (150, 150, 150), (25, 20, 18)
HAND_COLOR = {"Left": MINT, "Right": VIOLET}
HAND_POINTS = {"Left": (15, 17, 19, 21), "Right": (16, 18, 20, 22)}   # wrist, pinky, index, thumb
HUSS_COLORS = (GOLD, MINT, CORAL, VIOLET, SKY)
POP_LIFE = 1.0    # seconds each HUSS stays on screen


# ---------- Model ----------

def download_model():
    """Download Google's pose model straight into memory. Nothing is saved to disk."""
    print("Downloading the pose model ...", flush=True)
    with urllib.request.urlopen(MODEL_URL, timeout=30) as response:
        return response.read()


def create_landmarker(model):
    import mediapipe as mp
    vision = mp.tasks.vision
    options = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model),
        running_mode=vision.RunningMode.VIDEO)
    return vision.PoseLandmarker.create_from_options(options)


# ---------- Sound ----------

def play_huss(number):
    """Play the HUSS files in turn: 1, 2, ... 6, then 1 again.

    afplay comes with macOS. Popen starts it without waiting, so the video never pauses.
    """
    if HUSS_FILES:
        subprocess.Popen(["afplay", str(HUSS_FILES[number % len(HUSS_FILES)])])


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


def draw_hands(frame, xy, visibility, dab_side=None):
    """A box with bracketed corners around each hand. The dabbing hand turns gold."""
    height, width = frame.shape[:2]
    shoulder_width = np.linalg.norm(xy[SHOULDER["Left"]] - xy[SHOULDER["Right"]])
    for side, ids in HAND_POINTS.items():
        if visibility[ids[0]] < 0.5:
            continue
        points = xy[list(ids)].astype(float)
        wrist, fingers = points[0], points[1:].mean(axis=0)
        center = wrist + 0.9 * (fingers - wrist)
        half = max(1.4 * np.linalg.norm(points - center, axis=1).max(), 0.22 * shoulder_width, 28)
        x0, y0 = np.maximum(center - half, 0).astype(int)
        x1, y1 = np.minimum(center + half, (width - 1, height - 1)).astype(int)
        if x1 <= x0 or y1 <= y0:
            continue
        color = GOLD if side == dab_side else HAND_COLOR[side]
        cv2.rectangle(frame, (x0, y0), (x1, y1), color, 1, cv2.LINE_AA)
        for x, y, dx, dy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
            cv2.line(frame, (x, y), (x + 16 * dx, y), color, 3, cv2.LINE_AA)
            cv2.line(frame, (x, y), (x, y + 16 * dy), color, 3, cv2.LINE_AA)
        text = side + ("  /  DAB" if side == dab_side else "")
        label(frame, text, x0, y0 - 42 if y0 >= 100 else y1 + 8, color)


def draw_speed_meter(frame, speed, threshold, x, y, w=240, h=14):
    """Bar showing wrist speed. The white tick in the middle is the speed a dab needs."""
    fill = int(w * min(speed / (2 * threshold), 1))
    cv2.rectangle(frame, (x, y), (x + w, y + h), DARK, -1)
    cv2.rectangle(frame, (x, y), (x + fill, y + h), GOLD if speed >= threshold else MINT, -1)
    cv2.line(frame, (x + w // 2, y - 4), (x + w // 2, y + h + 4), WHITE, 2)


def draw_big_text(frame, text, x, y, scale, color):
    thick = 3
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, scale, DARK, thick + 6, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, scale, color, thick, cv2.LINE_AA)


@dataclass
class Pop:
    """One HUSS on screen."""
    x: float
    y: float
    angle: float
    size: float
    color: tuple
    born: float


def make_pop(count, hand, width, height, now, others=(), rng=random):
    """A new HUSS near the hand (or the upper middle), away from HUSSes already showing.

    count picks the colour, so two in a row never match.
    """
    if hand is None:
        hand = (rng.uniform(0.3, 0.7) * width, rng.uniform(0.3, 0.55) * height)
    taken = [(p.x, p.y - 50 * (now - p.born)) for p in others]

    def space_around(spot):    # text is wide, so side-by-side gaps count for less
        return min((np.hypot((spot[0] - x) / 2.5, spot[1] - y) for x, y in taken), default=1e9)

    spots = [(np.clip(hand[0] + rng.uniform(-240, 240), 0.15 * width, 0.85 * width),
              np.clip(hand[1] - 20 + rng.uniform(-130, 130), 0.18 * height, 0.85 * height))
             for _ in range(20)]
    x, y = max(spots, key=space_around)
    return Pop(float(x), float(y), rng.uniform(-18, 18), rng.uniform(1.8, 2.6),
               HUSS_COLORS[count % len(HUSS_COLORS)], now)


def draw_pop(frame, pop, now):
    """Draw a HUSS: it pops in big, floats up and fades. Returns False once it's gone."""
    age = now - pop.born
    if age >= POP_LIFE:
        return False
    size = pop.size * (1 + 0.6 * max(0, 1 - age / 0.12))   # starts 60% bigger, shrinks fast
    opacity = min(1, (POP_LIFE - age) / 0.4)                 # fades over the last 0.4 s
    thick = max(2, round(3 * size))

    # Draw the word on its own small image, plus a mask of where the word is.
    (tw, th), baseline = cv2.getTextSize("HUSS", cv2.FONT_HERSHEY_DUPLEX, size, thick)
    pad = thick + 8
    w, h = tw + 2 * pad, th + baseline + 2 * pad
    word, mask = np.zeros((h, w, 3), np.uint8), np.zeros((h, w), np.uint8)
    for image, outline, fill in ((word, DARK, pop.color), (mask, 255, 255)):
        cv2.putText(image, "HUSS", (pad, pad + th), cv2.FONT_HERSHEY_DUPLEX, size, outline, thick + 6, cv2.LINE_AA)
        cv2.putText(image, "HUSS", (pad, pad + th), cv2.FONT_HERSHEY_DUPLEX, size, fill, thick, cv2.LINE_AA)

    # Tilt it, onto a square big enough that the corners don't get cut off.
    square = int(np.hypot(w, h)) + 2
    tilt = cv2.getRotationMatrix2D((w / 2, h / 2), pop.angle, 1)
    tilt[:, 2] += ((square - w) / 2, (square - h) / 2)
    word = cv2.warpAffine(word, tilt, (square, square))
    mask = cv2.warpAffine(mask, tilt, (square, square))

    # Blend it onto the frame, floating upward as it ages. Skip any part off screen.
    left, top = int(pop.x) - square // 2, int(pop.y - 50 * age) - square // 2
    x0, y0 = max(0, left), max(0, top)
    x1, y1 = min(frame.shape[1], left + square), min(frame.shape[0], top + square)
    if x1 > x0 and y1 > y0:
        inside = (slice(y0 - top, y1 - top), slice(x0 - left, x1 - left))
        weight = mask[inside][..., None] / 255 * opacity
        area = frame[y0:y1, x0:x1]
        area[:] = area * (1 - weight) + word[inside] * weight
    return True


def describe(event):
    what = "SWIPE" if event.kind == "half" else "ARM"
    return f"{event.side.upper()} {what}  /  {event.speed:.1f} SHOULDERS/S"


# ---------- App ----------

def run(argv=None):
    parser = argparse.ArgumentParser(description="Play a HUSS when you dab")
    parser.add_argument("--camera", type=int, default=0, help="which camera to use")
    parser.add_argument("--min-speed", type=float, default=3.0,
                        help="wrist speed for a dab, in shoulder widths per second")
    parser.add_argument("--half-min-speed", type=float, default=2.0,
                        help="sideways wrist speed for a half dab")
    parser.add_argument("--debug", action="store_true", help="show the half-dab sweep numbers")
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

            detector = DabDetector(args.min_speed, args.half_min_speed)
            dabs = halves = 0
            best = 0.0
            pops = []
            slow_dab = None
            last_ms = 0
            fps, previous = 0.0, time.perf_counter()
            print("Stand back so your upper body and arms are in view. Press Q to quit.")

            while True:
                ok, picture = camera.read()
                if not ok:
                    raise RuntimeError(f"Lost camera {args.camera}.")
                now = time.perf_counter()
                height, width = picture.shape[:2]

                # Find the body. MediaPipe needs RGB colour and ever-increasing timestamps.
                rgb = cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)
                last_ms = max(last_ms + 1, int(now * 1000))
                result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), last_ms)

                frame = cv2.flip(picture, 1)       # mirror, so it moves like a mirror
                hands = None
                if result.pose_landmarks:
                    body = result.pose_landmarks[0]
                    position = np.array([(p.x, p.y) for p in body])      # 0–1 across the picture
                    visibility = np.array([p.visibility for p in body])
                    event = detector.update(position * (width, height), visibility, now)
                    hands = np.column_stack(((1 - position[:, 0]) * (width - 1),   # mirrored
                                             position[:, 1] * (height - 1))).round().astype(int)
                    draw_hands(frame, hands, visibility, detector.pose_side)
                else:
                    event = detector.update(None, None, now)

                if event:
                    if event.kind == "slow":
                        print("Slow dab: " + describe(event).lower())
                        slow_dab = event
                    else:
                        print(("DAB! " if event.kind == "dab" else "HALF DAB! ") + describe(event).lower())
                        if event.kind == "dab":
                            dabs += 1
                        else:
                            halves += 1
                        best = max(best, event.speed)
                        play_huss(dabs + halves - 1)
                        hand = None
                        if hands is not None and visibility[WRIST[event.side]] >= 0.5:
                            hand = hands[WRIST[event.side]]
                        pops.append(make_pop(dabs + halves, hand, width, height, now, pops))

                pops = [pop for pop in pops if draw_pop(frame, pop, now)]
                if slow_dab and now - slow_dab.time < 1.2:
                    text = "too slow - snap it!"
                    text_width = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 1.4, 3)[0][0]
                    draw_big_text(frame, text, (width - text_width) // 2, height - 180, 1.4, WHITE)
                    label(frame, describe(slow_dab), width // 2 - 220, height - 155, GREY)

                frame_time = time.perf_counter() - previous
                previous += frame_time
                fps = 0.9 * fps + 0.1 / max(frame_time, 1e-6) if fps else 1 / max(frame_time, 1e-6)
                status = ("NO PERSON" if not result.pose_landmarks
                          else "DAB POSE" if detector.pose_side else "READY")
                label(frame, "DAB TRACKING", 20, 20)
                label(frame, f"{fps:04.1f} FPS", width - 146, 20, scale=0.48)
                label(frame, f"DABS {dabs:02d}  /  HALF {halves:02d}  /  BEST {best:.1f} SHOULDERS/S",
                      20, 70, GOLD, scale=0.48)
                label(frame, "WRIST SPEED", 20, height - 110, scale=0.44)
                draw_speed_meter(frame, detector.speed, args.min_speed, 30, height - 66)
                label(frame, f"{status}  /  Q TO EXIT", 290, height - 80, scale=0.44)
                if args.debug and detector.sweep_info:
                    side, distance, speed = detector.sweep_info
                    label(frame, f"SWEEP {side.upper()}  /  DISTANCE {distance:.2f} OF {detector.swipe_travel:.2f}"
                                 f"  /  SPEED {speed:.1f} OF {detector.half_min_speed:.1f}",
                          width - 560, 70, GREY, scale=0.44)

                cv2.imshow(WINDOW, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    return 0
    except KeyboardInterrupt:
        return 0
    except Exception as error:
        print(f"Dab tracking: {error}", file=sys.stderr)
        return 1
    finally:
        if camera is not None:
            camera.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(run())
