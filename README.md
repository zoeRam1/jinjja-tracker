# Jinjja tracking

Tracks both hands, the index fingertips, the chin and the jaw from your webcam. Uses MediaPipe's pretrained Holistic Landmarker, one model that finds the body (33 points), the face (478 points) and each hand (21 points).

## Run

Use Python 3.12. From this folder:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python hand_tracking.py
```

Or double-click `Start.command` on macOS after installing the dependencies.

The app downloads Google's holistic model (about 14 MB) into memory each time it starts, so it needs an internet connection and never saves the model to your computer.

Keep your face and both hands in the frame. Press Q or Escape to quit. Allow camera access for your terminal app if prompted.

## What you see

- A dot on each index fingertip (hand point 8), LEFT (mint) or RIGHT (violet).
- **CHIN** (coral) and **JAW** (sky blue) dots, from the 478-point face mesh: point 152 (bottom of the chin) and point 136 (on the jawline). Change `CHIN` and `JAW` at the top of `hand_tracking.py` to track other face points.
- Touch your chin or jaw with either index fingertip to play `chin.MP3` or `jaw.MP3` (sound needs macOS). The touched point turns gold. Each touch plays once; move your finger away to play it again. Touch your chin and your jaw at the same time, with either or both index fingers, to play `jinjja.MP3`. It plays once when the second point is touched, and again only after you let go of one. Jinjja takes priority: it cuts off any chin or jaw sound still playing, and chin and jaw touches stay silent while it plays. A sound can't start again while it's still playing, so nothing doubles up. Nothing is queued. A touch counts within 23 pixels (set in `is_touching` in `hand_tracking.py`). The camera can't judge depth, so a finger held just in front of the point counts too.
- The status in the bottom corner lists what was found, such as FACE + LEFT HAND + RIGHT HAND.

## Options

- `--camera 1`: uses another camera.

## Files

- `hand_tracking.py`: model loading, camera loop and drawing.
- `tests/`: camera-free tests.
