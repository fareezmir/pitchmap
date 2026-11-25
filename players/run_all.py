from pathlib import Path
from ultralytics import YOLO
import numpy as np
import cv2
import sys
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "homography"))
from pitch import load_H, apply_H, on_pitch, minimap

# Load YOLO once, since the same model is used for every frame
model = YOLO("yolo11n.pt")

# Folder of test frames, and a new folder to save each frame's minimap into
TEST = ROOT / "data" / "raw" / "test"
OUT = ROOT / "players" / "out_all"
OUT.mkdir(exist_ok=True)

def process(stem):
    # Read the picture, then have YOLO find every person in it
    img = cv2.imread(str(stem) + ".jpg")
    results = model(img, classes=[0], imgsz=1280, verbose=False)
    boxes = results[0].boxes.xyxy.cpu().numpy()

    # Take the middle of the bottom edge of each box as the feet point, then use H to turn it into pitch metres
    feet = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
    H = load_H(str(stem))
    pos = apply_H(H, feet)

    # Keep only the people whose feet land on the pitch, so crowd and bench people are not grouped into teams
    players_inside = on_pitch(pos)
    boxes = boxes[players_inside]
    pos = pos[players_inside]
    
    # Take each player's average shirt colour from 20% to 50% of the way down their box
    colours = []
    for x1, y1, x2, y2 in boxes.astype(int):
        h = y2 - y1
        shirt = img[y1 + int(0.2 * h) : y1 + int(0.5 * h), x1:x2]

        # Turn the shirt area into HSV, mark the grass pixels (hue 35 to 70), and average only the pixels that are not grass
        hsv = cv2.cvtColor(shirt, cv2.COLOR_BGR2HSV)
        grass = cv2.inRange(hsv, (35, 0, 0), (70, 255, 255))
        colours.append(cv2.mean(shirt, mask=255 - grass)[:3])
    colours = np.array(colours)

    # Split the shirt colours into up to 3 groups with k-means (team 1, team 2, and up to 1 group for referees and keepers), using fewer groups if there are fewer than 4 people
    n = min(3, len(colours))
    km = KMeans(n_clusters=n, n_init=10, random_state=0).fit(colours)
    labels = km.labels_
    centres = km.cluster_centers_

    # Count how many people are in each group, and treat the 2 biggest groups as the teams
    teams = np.bincount(labels, minlength=n).argsort()[-2:]

    return img, boxes, pos, labels, centres, teams


def draw(pos, labels, centres, teams):
    # Start from a blank top-down pitch, and use each team's average shirt colour, with grey for every group that is not one of the 2 teams
    mm, to_px = minimap()
    team_colour = [tuple(int(c) for c in centre) for centre in centres]

    # Draw a dot for each player whose feet land on the pitch, with a black outline
    players_inside = on_pitch(pos)
    for p, lab in zip(pos[players_inside], labels[players_inside]):
        x, y = to_px(p)
        cv2.circle(mm, (int(x), int(y)), 8, team_colour[lab], -1)
        cv2.circle(mm, (int(x), int(y)), 8, (0, 0, 0), 2)

    return mm

if __name__ == "__main__":
    # Run every test picture (named 1 to 186) and save the picture with its minimap side by side
    for i in range(1, 187):
        img, boxes, pos, labels, centres, teams = process(TEST / str(i))

        # Draw YOLO's boxes on the picture, then put the picture and the minimap side by side in one image
        for x1, y1, x2, y2 in boxes.astype(int):
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        mm = draw(pos, labels, centres, teams)
        mm = cv2.resize(mm, (int(mm.shape[1] * img.shape[0] / mm.shape[0]), img.shape[0]))
        cv2.imwrite(str(OUT / f"{i}.jpg"), np.hstack([img, mm]))

    print("done")