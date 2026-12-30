# Multi-Object Color Tracker

Tracks several colored balls in a video, gives each one a stable ID, draws trails and velocity arrows, and keeps predicting a ball's position while it is hidden, using one Kalman filter per track.

## Features

- HSV color detection of multiple colored objects
- Stable IDs, including for same-color objects that cross paths
- Trails (last 30 positions) and velocity arrows
- One Kalman filter per track, which keeps predicting when the detector loses the object
- Synthetic test videos with exact ground truth, and an accuracy script
- Comparison of a CSRT tracker combined with the Kalman filter
- Live webcam blue-cap tracker (`live_tracker.py`) with elapsed-time `dt`, velocity readout, and optional CSV logging

## Requirements

- Python 3.9 or newer
- `opencv-contrib-python`, `numpy`, `matplotlib`

```
pip install opencv-contrib-python numpy matplotlib
```

## Project structure

| File | Purpose |
| --- | --- |
| `multi_object_tracking.py` | Main tracker: detection, per-track Kalman filters, association, drawing |
| `kalman_test.py` | Single-ball Kalman test with a simulated detection gap |
| `make_video.py` | Generates `synthetic1.mp4` and `ground_truth.csv` |
| `make_video2.py` | Generates `synthetic2.mp4` and `ground_truth2.csv` |
| `compare_accuracy.py` | Computes position error against the ground truth |
| `[csrt_script_name].py` | CSRT + Kalman comparison with a gate |
| `synthetic1.mp4`, `synthetic2.mp4` | Test videos |
| `ground_truth.csv`, `ground_truth2.csv` | True positions (frame, name, x, y) |
| `report_images/` | Screenshots used in the report and slides |

## Usage

1. (Optional) regenerate the test videos:
   ```
   python3 make_video.py
   python3 make_video2.py
   ```
2. Run the tracker. The video file is set on the `cv2.VideoCapture(...)` line near the top of `multi_object_tracking.py`:
   ```
   python3 multi_object_tracking.py
   ```
3. Compute accuracy against the ground truth:
   ```
   python3 compare_accuracy.py
   ```
4. Run the CSRT + Kalman comparison:
   ```
   python3 <csrt_script_name>.py
   ```
5. Run the live webcam tracker (edit CAMERA_INDEX, SHOW_MASK, and SAVE_CSV at the top if needed):
   ```
   python3 live_tracker.py
   ```

**Controls:** 
- Video tracker (multi_object_tracking.py): q quits, space pauses (press any key to resume), c clears the click marker. Clicking a pixel prints its HSV value in the terminal, which is how the color bounds were measured.
- Live webcam (live_tracker.py): q quits, r resets the Kalman filter and trail, m toggles the Blue Mask window.

## How it works

1. **Color segmentation.** Each frame is converted from BGR to HSV and thresholded per color with `cv2.inRange`. OpenCV hue runs from 0 to 179: green is about 60, blue about 120, magenta about 150.
2. **Mask cleanup.** A 5x5 morphological opening removes specks, and a closing fills holes.
3. **Locating balls.** Contours with area above 200 px are kept, and `cv2.minEnclosingCircle` gives each ball's center.
4. **Kalman filter per track.** State is `[x, y, vx, vy]` (constant-velocity model) and the measurement is `[x, y]`. Process noise is 0.03 and measurement noise is 1. Each frame, `predict()` runs for every track, and `correct()` runs only when the track got a detection. Velocity is estimated by the filter, not measured.
5. **Association.** Each detection is matched to the closest unused track within 50 px, measured to the track's *predicted* position. An unmatched detection starts a new track. A track with no detection keeps moving along its prediction and is deleted after 30 missed frames.
6. **Drawing.** ID, trail, and velocity arrow are drawn from the filter state.

## Test videos

Both videos are 640x480 at 30 fps, 300 frames, on a gray background. Ground truth is written during generation, including for frames where a ball is hidden.

- **synthetic1:** green, blue, and magenta balls bouncing off the walls, plus a black rectangle that occludes them. Tests multi-color detection, trails, and occlusion.
- **synthetic2:** two green balls that cross paths at frame 60, plus a magenta ball. Tests identity maintenance when same-color balls overlap.

## Results

Error is the pixel distance between the tracker position and the true position, over all frames.

| Video | Object | Mean error (px) | Max error (px) |
| --- | --- | --- | --- |
| synthetic1 | Blue | 1.57 | 5.39 |
| synthetic1 | Green | 1.40 | 6.00 |
| synthetic1 | Magenta | 2.92 | 35.06 |
| synthetic2 | Green 1 | 2.22 | 22.02 |
| synthetic2 | Green 2 | 2.22 | 22.00 |
| synthetic2 | Magenta | 1.58 | 9.00 |

- The baseline error of about 1.5 px comes from rounding detected centers to whole pixels and from the circle fit.
- The larger maxima occur when a ball is partly hidden (magenta behind the rectangle) or when the two green blobs merge.
- Results are on clean synthetic video, so real footage would likely score worse.

## The ID-swap problem

When the two green balls overlap, they form one blob and the detector returns a single detection. Matching to each track's last position froze one track, and after the balls separated each detection joined the nearest frozen position, which swapped the IDs. Giving each track its own Kalman filter and matching to predicted positions fixes this, because both tracks keep moving along their own velocity during the overlap.

## Limitations

- The constant-velocity model fails at wall bounces, and longer gaps without detections make predictions drift.
- Partial occlusion shifts the fitted circle's center toward the visible side.
- Color-based detection depends on the object colors and the lighting.
- Matching is greedy, not globally optimal.
- The CSRT comparison produced larger errors on the tested sequence.

## Future work

- Test on real-world video datasets and different lighting
- Hungarian-algorithm matching
- Test complete occlusion and bounce-aware motion models
- Evaluate CSRT and KCF inside the main pipeline
