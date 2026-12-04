# Dab tracking

Detects when you **dab fast** (one arm snaps straight out diagonally upward while the other folds across your face) and when you **half dab** (both arms swipe fast to one side). Uses MediaPipe's pretrained Pose Landmarker to track your shoulders, elbows and wrists. Geometric rules recognise the dab pose, and a wrist-speed check decides whether it was fast enough.

## Run

Use Python 3.12. From this folder:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python dab_tracking.py
```

Or double-click `Start.command` on macOS after installing the dependencies.

The app downloads Google's pose model (about 9 MB) into memory each time it starts, so it needs an internet connection and never saves the model to your computer.

Stand back so your head, shoulders and both arms are in the frame. Press Q or Escape to quit. Allow camera access for your terminal app if prompted.

## What you see

- **Full dab** (shows **HUSS**): dab pose reached with wrists moving at least `--min-speed` (default 3 shoulder widths per second). Each one adds to the counter, can set a new best speed, and plays the next "HUSS" from the `sounds` folder.
- **Half dab** (also shows **HUSS**): both arms swept fast to the same side (left or right). Small sweeps count: each wrist needs to move about a third of a shoulder width. Also plays a "HUSS". If the sweep ends in a full dab pose, it counts as a full dab instead. Sweeping back the other way counts as another half dab, but dropping your arms after a full dab doesn't.
- Each HUSS pops up next to the hand that made the move, with its own colour, tilt and size. It floats up and fades after a second, and quick dabs stack up rather than replacing each other.
- **too slow - snap it!**: correct pose, but you moved into it too slowly.
- Corner-bracket boxes around each hand, like the hand-tracking app. The straight arm's hand turns gold while you hold a dab.
- A live wrist-speed meter. The white tick marks the speed a dab needs.

Speed is measured relative to your shoulders, so walking or leaning doesn't count. You need to drop out of the pose briefly before the next dab counts.

## Options

- `--min-speed 4`: makes it harder to count a dab (try 2 if dabs aren't registering).
- `--half-min-speed 1.5`: makes half dabs easier to trigger (default 2). Higher values make them harder.
- `--debug`: shows your current sweep's direction, distance and speed next to the half-dab thresholds.
- `--camera 1`: uses another camera.

Each dab plays the next file in `sounds/` (`huss1.wav` to `huss6.wav`), in order, looping. To change the sounds, replace those files; you can add more or fewer. Sound needs macOS.

## Files

- `dab_tracking.py`: model loading, camera loop and drawing.
- `dabs.py`: dab pose rules and fast-dab detection. No camera or model needed.
- `sounds/`: one WAV file per HUSS, cut from the original `HUSSHUSS.mp3` recording.
- `tests/`: camera-free tests.

## Check

```bash
python -m unittest discover -s tests -v
```

Fast arm motion blurs on webcams, especially in dim light, so good lighting improves tracking a lot.
