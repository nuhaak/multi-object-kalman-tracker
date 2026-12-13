import cv2
import numpy as np
import csv

VIDEO = 'synthetic1.mp4'    # video to run on
TRACKER_NAME = 'CSRT'       # 'CSRT' or 'KCF'
USE_GATE = True             # True: ignore tracker boxes that jump far from the Kalman prediction
GATE_PX = 15                # how far (in pixels) a box may be from the prediction


def make_kalman(x, y):
    kf = cv2.KalmanFilter(4, 2)   # state (x, y, vx, vy), measurement (x, y)
    kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
    kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
    kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1
    kf.errorCovPost = np.eye(4, dtype=np.float32)
    kf.statePost = np.array([[x], [y], [0], [0]], np.float32)
    return kf


def make_tracker(name):
    # newer OpenCV builds keep these in cv2, some contrib builds keep them in cv2.legacy
    factory = "Tracker" + name + "_create"
    if hasattr(cv2, factory):
        return getattr(cv2, factory)()
    if hasattr(cv2, "legacy") and hasattr(cv2.legacy, factory):
        return getattr(cv2.legacy, factory)()
    raise RuntimeError("Tracker not found. Run: pip install opencv-contrib-python")


cap = cv2.VideoCapture(VIDEO)
ret, frame = cap.read()
if not ret:
    raise RuntimeError("Could not read the video: " + VIDEO)
frame = cv2.resize(frame, (640, 480))

# 1. pick the ball: drag a box around it, then press Enter
box = cv2.selectROI("pick the ball, then press Enter", frame)
cv2.destroyWindow("pick the ball, then press Enter")

# 2. start the tracker and the Kalman filter from the box center
tracker = make_tracker(TRACKER_NAME)
tracker.init(frame, box)
cx = box[0] + box[2] / 2
cy = box[1] + box[3] / 2
kf = make_kalman(cx, cy)

trail = [(int(cx), int(cy))]
log = [(0, int(cx), int(cy), True)]
frame_idx = 1
last_box = box

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.resize(frame, (640, 480))

    # 3. Kalman predicts where the ball should be
    kf.predict()

    # 4. the tracker looks for the ball
    ok, box = tracker.update(frame)

    # gate: if the box center is far from where the filter predicted the ball,
    # treat it as a wrong object (for example CSRT jumping to another ball) and ignore it
    if ok and USE_GATE:
        px = float(kf.statePre[0][0])
        py = float(kf.statePre[1][0])
        bx_c = box[0] + box[2] / 2
        by_c = box[1] + box[3] / 2
        if np.hypot(bx_c - px, by_c - py) > GATE_PX:
            ok = False

    if ok:
        # tracker found it -> correct the filter with the box center
        last_box = box
        mx = box[0] + box[2] / 2
        my = box[1] + box[3] / 2
        kf.correct(np.array([[mx], [my]], np.float32))
        color = (0, 255, 0)
    else:
        # tracker lost it (for example behind the occluder) -> no correction,
        # the filter keeps moving along its predicted velocity
        color = (0, 0, 255)

    x = int(kf.statePost[0][0])
    y = int(kf.statePost[1][0])
    vx = float(kf.statePost[2][0])
    vy = float(kf.statePost[3][0])
    trail.append((x, y))
    log.append((frame_idx, x, y, ok))

    # 5. draw box (green = tracker ok, red = lost), trail, velocity arrow
    bx, by, bw, bh = [int(v) for v in last_box]
    if ok:
        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), color, 2)
    else:
        cv2.putText(frame, "TRACKER LOST - Kalman prediction", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    for i in range(1, len(trail[-30:])):
        cv2.line(frame, trail[-30:][i - 1], trail[-30:][i], (255, 0, 0), 2)
    cv2.arrowedLine(frame, (x, y), (int(x + vx * 5), int(y + vy * 5)), (0, 0, 0), 2)
    cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)

    cv2.imshow(TRACKER_NAME + " + Kalman", frame)
    frame_idx += 1

    key = cv2.waitKey(30) & 0xFF
    if key == ord('q'):
        break
    elif key == ord(' '):
        cv2.waitKey(0)

cap.release()
cv2.destroyAllWindows()

# save the filter position per frame so you can compare it with the ground truth
out_name = "csrt_" + TRACKER_NAME + "_gate" + str(USE_GATE) + ".csv"
print("saved", out_name)
with open(out_name, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["frame", "x", "y", "tracker_ok"])
    w.writerows(log)