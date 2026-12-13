import cv2
import numpy as np

width= 640
height= 480
frame_rate= 30
num_of_frames= 300

#creating a gray background
gray_bg= np.full((height, width, 3), 128, dtype= np.uint8)

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
frame_size = (width, height)

out= cv2.VideoWriter('synthetic2.mp4', fourcc, frame_rate, frame_size)

x = 100
y = 250
vx = 3
vy = 2
radius = 20

#making a list of three balls 
balls = [
    {"name": "green1", "x": 140, "y": 120, "vx": 3, "vy": 2, "radius": 20, "color": (0, 255, 0)},
    {"name": "green2", "x": 500, "y": 120, "vx": -3, "vy": 2, "radius": 20, "color": (0, 255, 0)},
    {"name": "magenta", "x": 40, "y": 90, "vx": 5, "vy": 2, "radius": 20, "color": (255, 0, 255)}
] #both green balls will reach (320, 240) at frame 60.

log= open("ground_truth2.csv", "w")
log.write("frame,name,x,y\n")

for frame_index in range(num_of_frames):
    picture= gray_bg.copy()
    for ball in balls:
        cv2.circle(picture, (int(ball["x"]), int(ball["y"])), int(ball["radius"]), ball["color"], -1)
        log.write(f"{frame_index},{ball['name']},{ball['x']},{ball['y']}\n")

        #adding vertical movement, making the ball bounce around the screen.
        ball["x"] += ball["vx"]
        ball["y"] += ball["vy"]
    
        if ball["x"] < ball["radius"] or ball["x"] > width - ball["radius"]:
            ball["vx"] = ball["vx"] * -1
        if ball["y"] < ball["radius"] or ball["y"] > height - ball["radius"]:
            ball["vy"] = ball["vy"] * -1


#the rectangle is my OCCLUDER. whatever is drawn last ends up on top, so the balls look hidden behind it.
    # rect_x = 250 #use a different x and y values for the rectangle, since it was using the default x and y values which positioned it to the left
    # rect_y = 200
    # rect_width = 120 #increase the values of height and width of the rectangle to make sure the circle is fully occluded.
    # rect_height = 80
    # x1, y1 = rect_x, rect_y
    # x2, y2 = rect_x + rect_width, rect_y + rect_height
    # cv2.rectangle(picture, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 0), -1)

    out.write(picture)
out.release()
log.close()



