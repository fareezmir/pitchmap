from pathlib import Path
from ultralytics import YOLO
import numpy as np
import cv2
import sys
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "homography"))

from pitch import load_H, apply_H, on_pitch, minimap, draw_pitch_on_image

STEM = ROOT / "data" / "raw" / "test" / "10"

model = YOLO("yolo11n.pt") # used to detect people
img = cv2.imread(str(STEM) + ".jpg")

# detect people (for team colours players etc)
results = model(img, classes=[0]) # 0 = people filter
annotated = results[0].plot() # determine the boxes around the player + confidence score
cv2.imwrite(str(ROOT / "players" / "out_boxes.jpg"), annotated) # draw it
print(len(results[0].boxes), "people detected")

# feet positions
boxes = results[0].boxes.xyxy.cpu().numpy()
feet = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
print(feet)

# Apply homography (converts each feet point from pixels to metres)
H = load_H(str(STEM))
pos = apply_H(H, feet)
print(pos)
print(on_pitch(pos))

# get each player's jersey colour [BLUE, GREEN, RED] format
colours = []
for x1, y1, x2, y2 in boxes.astype(int):
    h = y2 - y1
    shirt = img[y1 + int(0.2 * h) : y1 + int(0.5 * h), x1:x2]
    colours.append(shirt.reshape(-1, 3).mean(axis=0))
colours = np.array(colours)
print(colours)

# split colours into 2 groups, and return which group each player is in; try 10 times
labels = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(colours)
print(labels)

# minimap of player's positions
mm, to_px = minimap()
team_colour = [(0, 255, 255), (0, 0, 255)]
ok = on_pitch(pos)
for p, lab in zip(pos[ok], labels[ok]):
    x, y = to_px(p)
    cv2.circle(mm, (int(x), int(y)), 8, team_colour[lab], -1)
    cv2.circle(mm, (int(x), int(y)), 8, (0, 0, 0), 2)
cv2.imwrite(str(ROOT / "players" / "out_minimap.jpg"), mm)
