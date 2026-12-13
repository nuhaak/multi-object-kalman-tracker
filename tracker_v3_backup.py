import cv2
import numpy as np
import math

click_point= (0,0)
circle_color= (0,0,255)
circle_radius= 15
line_thickness= 3

def check_mouse_handler(event, x, y, flags, param):
    #check if left mouse button was clicked
    global click_point
    if event == cv2.EVENT_LBUTTONDOWN:
        print(f"Left button pressed at ({x}, {y})")
        click_point= (x,y)
        pixel_bgr= frame[y, x]

        pixel_hsv= cv2.cvtColor(np.uint8([[pixel_bgr]]), cv2.COLOR_BGR2HSV)[0][0]

        print(pixel_hsv)



#defining contours
def getContours(closing, imgContour):
    contours, hierarchy= cv2.findContours(closing, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    found = []

    for cnt in contours: 
        area = cv2.contourArea(cnt)
        if area> 200:
            cv2.drawContours(imgContour, cnt, -1, (255, 0, 255), 2)
            (center_x, center_y), radius= cv2.minEnclosingCircle(cnt)
            cx= int(center_x)
            cy= int(center_y)
            cv2.circle(imgContour, (cx, cy), int(radius), (0, 255, 0), 2)
            cv2.circle(imgContour, (cx, cy), radius=3, color=(0, 0, 255), thickness= -1) #creating a red dot in the center of the circle to track the object
            found.append((cx,cy))
    #Finding the largest contour
    # if contours:
        

    return found

#reading the video
cap= cv2.VideoCapture('synthetic2.mp4')
cv2.namedWindow("Largest Contour")
cv2.setMouseCallback("Largest Contour", check_mouse_handler)
print(cap.isOpened()) 

colors =[
    {"name": "green", "lower": np.array([50, 100, 100]), "upper": np.array([70, 255, 255]), "draw_color": (0, 255, 0)},
    {"name": "blue", "lower": np.array([110, 100, 100]), "upper": np.array([130, 255, 255]), "draw_color": (255, 0, 0)},
    {"name": "magenta", "lower": np.array([140, 100, 100]), "upper": np.array([160, 255, 255]), "draw_color": (255, 0, 255)}
]

centers = {}

for color in colors: 
    centers = {"green": [], "blue": [], "magenta": []}
    
#putText takes the image, the text, the position, a font, a size, a color, and a thickness. Black text (0,0,0) is visible on the gray background.
    
tracks = {"green": [], "blue": [], "magenta": []} #hold one record per ball. 
next_id = 1

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480)) # Resizing frame for a better display
    imgContour= frame.copy() #make the copy of the clean frame
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV) # Converting BGR to HSV

    # Draw circle at clicked point
    if click_point != (0, 0):
        cv2.circle(frame, click_point, circle_radius, circle_color, line_thickness)
        #cv2.imshow("Largest Contour", frame)

    for color in colors:
        #Thresholding the HSV image to get only the yellow colour, takes three inputs
        mask = cv2.inRange(hsv, color["lower"], color["upper"])
        kernel= np.ones((5,5), np.uint8)
        opening= cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        closing= cv2.morphologyEx(opening, cv2.MORPH_CLOSE, kernel)
        center= getContours(closing, imgContour)
        used_ids =[]

        for det in center: #center- list of balls that getContours found in this color. Each item is a point, and here I am calling it det("detection")
            best = None
            best_distance = 50 #for each detection, it looks through the existing tracks and finds the closest one, within 50 pixels.

            for track in tracks[color["name"]]:
                if track["id"] in used_ids:  #user_ids- stops two detections from claiming the same track in the same frame. 
                    continue
                d = math.dist(det, track["pos"])
                if d< best_distance:
                    best_distance = d
                    best = track

            if best is None: #if it finds none, its a new ball, so it starts a new track.
                new_track= {"id": next_id, "pos": det, "trail": [det]}
                tracks[color["name"]].append(new_track)
                used_ids.append(next_id)
                next_id = next_id +1
            else:
                best["pos"]= det
                best["trail"].append(det)
                used_ids.append(best["id"])

        for track in tracks[color["name"]]:
            recent = track["trail"][-30:]
            for i in range(1, len(recent)):
                cv2.line(imgContour, recent[i-1], recent[i], color["draw_color"], 2)
                cv2.putText(imgContour, str(track["id"]), (track["pos"][0] + 12, track["pos"][1]-12), 
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
            
        print(color["name"], len(tracks[color["name"]]))

    #print(center) 
        # if center is not None:
        #         centers[color["name"]].append(center)

        # points = centers[color["name"]]
        # recent = points[-30:]
            
        # for i in range (1, len(recent)):
        #     cv2.line(imgContour, recent[i-1], recent[i], color["draw_color"], 5)

        # if len(points) >= 2:
        #     prev= points[-2]
        #     curr= points[-1]

        #     vx= curr[0] - prev[0]
        #     vy= curr[1]- prev[1]

        #     cv2.arrowedLine(imgContour, curr, (curr[0]+ vx * 5, curr[1]+ vy * 5), (0, 255, 255), 3) #multiplying vx and vy by 5 in the end point, so the arrow is visible

    # Bitwise AND mask and original image
    # res = cv2.bitwise_and(frame, frame, mask=closing)

    # cv2.imshow('frame', frame)
    # cv2.imshow('mask', mask)
    # cv2.imshow('res', res)
    # cv2.imshow('opening', opening)
    # cv2.imshow('closing', closing)
    # cv2.imshow('imgContour', imgContour)
    cv2.imshow("Largest Contour", imgContour)
    
    
    key = cv2.waitKey(100) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        click_point = (0, 0)
    elif key == ord (' '):
        cv2.waitKey(0)


cap.release()
cv2.destroyAllWindows()