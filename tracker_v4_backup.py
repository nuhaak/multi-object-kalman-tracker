import cv2
import numpy as np
import math
import csv

VIDEO = 'synthetic2.mp4'   # change to 'synthetic1.mp4' to test the other video

click_point = (0, 0)
circle_color = (0, 0, 255)
circle_radius = 15
line_thickness = 3


def check_mouse_handler(event, x, y, flags, param):
    # prints the HSV value of the pixel you click (useful for tuning color ranges)
    global click_point
    if event == cv2.EVENT_LBUTTONDOWN:
        print(f"Left button pressed at ({x}, {y})")
        click_point = (x, y)
        pixel_bgr = frame[y, x]
        pixel_hsv = cv2.cvtColor(np.uint8([[pixel_bgr]]), cv2.COLOR_BGR2HSV)[0][0]
        print(pixel_hsv)


def getContours(closing, imgContour):
    contours, hierarchy = cv2.findContours(closing, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    found = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 200:
            cv2.drawContours(imgContour, cnt, -1, (255, 0, 255), 2)
            (center_x, center_y), radius = cv2.minEnclosingCircle(cnt)
            cx = int(center_x)
            cy = int(center_y)
            cv2.circle(imgContour, (cx, cy), int(radius), (0, 255, 0), 2)
            cv2.circle(imgContour, (cx, cy), radius=3, color=(0, 0, 255), thickness=-1)
            found.append((cx, cy))

    return found


def make_kalman(x, y):
    kf = cv2.KalmanFilter(4, 2)   # 4 state values (x, y, vx, vy), 2 measured (x, y)
    kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
    kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
    kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1
    kf.errorCovPost = np.eye(4, dtype=np.float32)
    kf.statePost = np.array([[x], [y], [0], [0]], np.float32)
    return kf


cap = cv2.VideoCapture(VIDEO)
cv2.namedWindow("Largest Contour")
cv2.setMouseCallback("Largest Contour", check_mouse_handler)
print(cap.isOpened())

colors = [
    {"name": "green", "lower": np.array([50, 100, 100]), "upper": np.array([70, 255, 255]), "draw_color": (0, 255, 0)},
    {"name": "blue", "lower": np.array([110, 100, 100]), "upper": np.array([130, 255, 255]), "draw_color": (255, 0, 0)},
    {"name": "magenta", "lower": np.array([140, 100, 100]), "upper": np.array([160, 255, 255]), "draw_color": (255, 0, 255)}
]

tracks = {"green": [], "blue": [], "magenta": []}   # one record per ball
next_id = 1

tracker_log = []
frame_idx = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))
    imgContour = frame.copy()
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    if click_point != (0, 0):
        cv2.circle(frame, click_point, circle_radius, circle_color, line_thickness)

    for color in colors:
        mask = cv2.inRange(hsv, color["lower"], color["upper"])
        kernel = np.ones((5, 5), np.uint8)
        opening = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        closing = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, kernel)
        center = getContours(closing, imgContour)
        used_ids = []

        # 1. predict where every existing track should be now
        for track in tracks[color["name"]]:
            p = track["kf"].predict()
            track["pred"] = (float(p[0][0]), float(p[1][0]))

        # 2. match each detection to the nearest predicted position (within 50 px)
        for det in center:
            best = None
            best_distance = 50

            for track in tracks[color["name"]]:
                if track["id"] in used_ids:
                    continue
                d = math.dist(det, track["pred"])
                if d < best_distance:
                    best_distance = d
                    best = track

            if best is None:   # no track close enough -> new ball
                new_track = {"id": next_id, "pos": det, "trail": [det],
                             "kf": make_kalman(det[0], det[1]), "missed": 0, "pred": det}
                tracks[color["name"]].append(new_track)
                used_ids.append(next_id)
                next_id = next_id + 1
            else:              # matched -> correct the filter with the measurement
                best["pos"] = det
                best["trail"].append(det)
                best["kf"].correct(np.array([[det[0]], [det[1]]], np.float32))
                best["missed"] = 0
                used_ids.append(best["id"])

        # 3. tracks with no detection keep moving along their prediction
        for track in tracks[color["name"]]:
            if track["id"] not in used_ids:
                track["missed"] += 1
                track["pos"] = (int(track["pred"][0]), int(track["pred"][1]))
                track["trail"].append(track["pos"])
        tracks[color["name"]] = [t for t in tracks[color["name"]] if t["missed"] < 30]

        # 4. draw trail, velocity arrow and ID from the filter state
        for track in tracks[color["name"]]:
            recent = track["trail"][-30:]
            for i in range(1, len(recent)):
                cv2.line(imgContour, recent[i - 1], recent[i], color["draw_color"], 2)
            x = int(track["kf"].statePost[0][0])
            y = int(track["kf"].statePost[1][0])
            vx = float(track["kf"].statePost[2][0])
            vy = float(track["kf"].statePost[3][0])
            tracker_log.append((frame_idx, track["id"], color["name"], x, y))
            cv2.arrowedLine(imgContour, (x, y), (int(x + vx * 5), int(y + vy * 5)), (0, 0, 0), 2)
            cv2.putText(imgContour, str(track["id"]), (x + 12, y - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

        print(color["name"], len(tracks[color["name"]]))

    cv2.imshow("Largest Contour", imgContour)
    frame_idx += 1

    key = cv2.waitKey(100) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        click_point = (0, 0)
    elif key == ord(' '):
        cv2.waitKey(0)

cap.release()
cv2.destroyAllWindows()

# save the tracker output so it can be compared with the ground truth CSV
with open("tracker_output.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["frame", "id", "color", "x", "y"])
    w.writerows(tracker_log)
