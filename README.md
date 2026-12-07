# Multi-Object Color Tracker with Per-Track Kalman Filters

Computer Vision course project (COSC 4373), Prince Mohammad University, Fall 2026.
Authors: [your name(s)]

## What this project does

This program tracks several colored balls (green, blue, magenta) in a video. Each ball gets its own Kalman filter with a constant-velocity model. The program draws a trail, a velocity arrow and a persistent ID for every ball. Detections are matched to the filters' predicted positions, so identities stay correct when two same-colored balls cross paths, and a ball keeps being predicted while it is hidden behind an obstacle.

The repository also contains:

- synthetic test videos with ground truth, made by the scripts `make_video.py` and `make_video2.py`;
- an evaluation script that measures position error and ID switches;
- a second tracker that combines OpenCV's CSRT tracker with a Kalman filter, used for comparison.

## Requirements

- Python 3.9 or newer
- OpenCV with the contrib modules (the CSRT and KCF trackers are in the contrib package)
- NumPy

Install:

```
pip3 install opencv-contrib-python numpy
```

## Files

| File | Purpose |
|---|---|
| `multi_object_tracking.py` | Main tracker: HSV color detection, one Kalman filter per ball, trails, velocity arrows, IDs. Saves `tracker_output.csv`. |
| `compare_accuracy.py` | Compares tracker CSVs with the ground truth. Prints mean and maximum position error and the number of ID switches. |
| `csrt_kalman.py` | CSRT (or KCF) tracker whose box center feeds a Kalman filter. Has an optional gate that rejects boxes far from the prediction. |
| `compare_csrt.py` | Compares a `csrt_kalman.py` output CSV with the ground truth for one ball. |
| `kalman_test.py` | Small single-ball Kalman filter test used while developing. |
| `make_video.py`, `make_video2.py` | Scripts that generate the synthetic videos. |
| `synthetic1.mp4` | Three balls (green, blue, magenta) and a rectangular occluder. |
| `synthetic2.mp4` | Two same-colored green balls that cross paths twice, plus a magenta ball (identity-swap test). |
| `ground_truth.csv`, `ground_truth2.csv` | True ball positions for each video. |

## How to run

Run all commands from the repository folder.

### 1. Main tracker

1. Open `multi_object_tracking.py` and set `VIDEO` near the top to `'synthetic1.mp4'` or `'synthetic2.mp4'`.
2. Run:
   ```
   python3 multi_object_tracking.py
   ```
3. Let the video play to the end (pressing `q` stops it early and cuts the log short). Keys: `q` quit, space pause, `c` clear the clicked point. Clicking on the video prints the HSV value of that pixel, which is useful for choosing color ranges.
4. The run saves `tracker_output.csv`. Rename it after each run so the next run does not overwrite it.

### 2. Accuracy numbers

1. Make sure the file names in the `PAIRS` list at the top of `compare_accuracy.py` match your saved tracker CSVs.
2. Run:
   ```
   python3 compare_accuracy.py
   ```
3. It prints the mean and maximum position error (in pixels) for each ball and the ID switches for each video.

### 3. CSRT + Kalman comparison

1. In `csrt_kalman.py`, set `VIDEO`, `TRACKER_NAME` (`'CSRT'` or `'KCF'`), `USE_GATE` (`True` or `False`) and `GATE_PX`.
2. Run:
   ```
   python3 csrt_kalman.py
   ```
3. A window shows the first frame. Drag a box around one ball and press Enter. A green box means the tracker found the ball. A red "TRACKER LOST" message means the tracker was lost or its box was rejected, and the Kalman filter is predicting alone.
4. The run saves `csrt_<TRACKER>_gate<True|False>.csv`. Then run:
   ```
   python3 compare_csrt.py csrt_CSRT_gateTrue.csv magenta
   ```

## Results

Position error is the distance in pixels between the tracker and the ground truth.

| Video | Ball | Mean error (px) | Max error (px) |
|---|---|---|---|
| synthetic1 | blue | 1.57 | 5.39 |
| synthetic1 | green | 1.40 | 6.00 |
| synthetic1 | magenta | 2.92 | 35.06 |
| synthetic2 | green1 | 2.22 | 22.02 |
| synthetic2 | green2 | 2.22 | 22.00 |
| synthetic2 | magenta | 1.58 | 9.00 |

- No ID is swapped permanently on either video. `compare_accuracy.py` counts short flips while the two green balls overlap, because each true ball independently picks its nearest tracker, but the IDs return to the same balls after each crossing.

CSRT + Kalman on the magenta ball of `synthetic1` (the ball goes behind the rectangle):

| Method | Mean error (px) | Max error (px) |
|---|---|---|
| Color detection + Kalman (main tracker) | 2.92 | 35.06 |
| CSRT + Kalman, gate off | 168.69 | 500.27 |
| CSRT + Kalman, gate on (run 1) | 116.56 | 636.40 |
| CSRT + Kalman, gate on (run 2) | 56.78 | 517.00 |

The CSRT results depend on the box drawn by hand, so they vary between runs.

## Limitations

- The filter uses a constant-velocity model, so a long prediction gap, for example over a wall bounce, drifts away from the real path.
- Detection depends on fixed HSV color ranges. Other colors need new ranges (click on the object to read its HSV values) and a new entry in both the `colors` list and the `tracks` dictionary.
- A detection more than 50 px from every prediction starts a new track.
- Two same-colored balls that overlap give one merged detection for a few frames, which pulls the corrected positions sideways.
