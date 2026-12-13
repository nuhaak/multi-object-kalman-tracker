import cv2
import numpy as np
import csv
import math

VIDEO = "trial3.mov"

# Yellow HSV range from your original lemon tracker.
LOWER_COLOR = np.array([11, 170, 80])
UPPER_COLOR = np.array([19, 255, 255])
MIN_AREA = 1000

def make_kalman(x, y, dt):
    # State: x, y, vx, vy. Velocity is in pixels per second.
    kf = cv2.KalmanFilter(4, 2)
    kf.measurementMatrix = np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0]], np.float32
    )
    kf.transitionMatrix = np.array(
        [[1, 0, dt, 0], [0, 1, 0, dt],
        [0, 0, 1, 0], [0, 0, 0, 1]], np.float32
    )
    kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 8
    kf.errorCovPost = np.eye(4, dtype=np.float32)
    kf.statePost = np.array([[x], [y], [0], [0]], np.float32)
    return kf

video = cv2.VideoCapture(VIDEO)
if not video.isOpened():
    raise SystemExit(f"Could not open {VIDEO}. Check the filename/path.")

fps = video.get(cv2.CAP_PROP_FPS)
if not fps or fps <= 0:
    fps = 30.0
dt = 1.0 / fps

kalman = None
trail = []
rows = []
frame_number = 0

while True:
    ret, frame = video.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, LOWER_COLOR, UPPER_COLOR)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    valid = [c for c in contours if cv2.contourArea(c) > MIN_AREA]

    measured = None
    if valid:
        largest = max(valid, key=cv2.contourArea)
        (cx, cy), radius = cv2.minEnclosingCircle(largest)
        measured = (int(cx), int(cy))
        cv2.drawContours(frame, [largest], -1, (255, 0, 255), 2)
        cv2.circle(frame, measured, int(radius), (0, 255, 0), 2)

    if kalman is None and measured is not None:
        kalman = make_kalman(measured[0], measured[1], dt)

    if kalman is not None:
        kalman.transitionMatrix[0, 2] = dt
        kalman.transitionMatrix[1, 3] = dt
        kalman.predict()

        if measured is not None:
            kalman.correct(
                np.array([[measured[0]], [measured[1]]], dtype=np.float32)
            )

        x = int(kalman.statePost[0, 0])
        y = int(kalman.statePost[1, 0])
        vx = float(kalman.statePost[2, 0])
        vy = float(kalman.statePost[3, 0])
        speed = math.hypot(vx, vy)

        trail.append((x, y))
        trail = trail[-60:]
        for i in range(1, len(trail)):
            cv2.line(frame, trail[i-1], trail[i], (255, 0, 255), 2)

        arrow_end = (int(x + vx * 0.25), int(y + vy * 0.25))
        cv2.arrowedLine(frame, (x, y), arrow_end, (0, 255, 255), 2)

        cv2.putText(frame, "Lemon | ID: 1", (x + 12, y - 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"Vx: {vx:.1f} px/s", (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(frame, f"Vy: {vy:.1f} px/s", (15, 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(frame, f"Speed: {speed:.1f} px/s", (15, 86),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        rows.append([frame_number, frame_number / fps, x, y,
                     vx, vy, speed, int(measured is not None)])

    cv2.imshow("Lemon Tracker", frame)
    cv2.imshow("Yellow Mask", mask)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    frame_number += 1

video.release()
cv2.destroyAllWindows()

with open("lemon_velocity.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["frame", "time_seconds", "x", "y",
                     "vx_pixels_per_second", "vy_pixels_per_second",
                     "speed_pixels_per_second", "detected"])
    writer.writerows(rows)

print("Saved blue_cap_velocity.csv")
