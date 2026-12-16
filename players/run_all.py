from pathlib import Path
from ultralytics import YOLO
import numpy as np
import cv2
import sys
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from homography.pitch import load_H, apply_H, on_pitch, minimap

# load yolo once and reuse it for every frame
model = YOLO("yolo11n.pt")

TEST = ROOT / "data" / "raw" / "test"
OUT = ROOT / "players" / "out_all"
OUT.mkdir(exist_ok=True)


# finds the players in a frame, places them on the pitch and groups them by shirt colour
def process(stem):
    img = cv2.imread(str(stem) + ".jpg")
    results = model(img, classes=[0], imgsz=1280, verbose=False)
    boxes = results[0].boxes.xyxy.cpu().numpy()

    # feet point is the middle of the bottom edge of each box
    feet = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
    H = load_H(str(stem))
    pos = apply_H(H, feet)

    # drop people off the pitch so the crowd and bench are not grouped into teams
    players_inside = on_pitch(pos)
    boxes = boxes[players_inside]
    pos = pos[players_inside]

    colours = []
    for x1, y1, x2, y2 in boxes.astype(int):
        # shirt is 20% to 50% of the way down the box
        h = y2 - y1
        shirt = img[y1 + int(0.2 * h) : y1 + int(0.5 * h), x1:x2]

        # average only the pixels that are not grass (hue 35 to 70)
        hsv = cv2.cvtColor(shirt, cv2.COLOR_BGR2HSV)
        grass = cv2.inRange(hsv, (35, 0, 0), (70, 255, 255))
        colours.append(cv2.mean(shirt, mask=255 - grass)[:3])
    colours = np.array(colours)

    # 3 groups for the 2 teams plus referees and keepers, fewer if there are fewer than 3 people
    n = min(3, len(colours))
    km = KMeans(n_clusters=n, n_init=10, random_state=0).fit(colours)
    labels = km.labels_
    centres = km.cluster_centers_

    # the 2 biggest groups are the teams
    teams = np.bincount(labels, minlength=n).argsort()[-2:]

    return img, boxes, pos, labels, centres, teams


# draws each player on the minimap in their group's shirt colour
def draw(pos, labels, centres, teams):
    mm, to_px = minimap()
    group_colour = [tuple(int(c) for c in centre) for centre in centres]

    for i in range(len(pos)):
        x, y = to_px(pos[i])
        cv2.circle(mm, (int(x), int(y)), 8, group_colour[labels[i]], -1)
        cv2.circle(mm, (int(x), int(y)), 8, (0, 0, 0), 2)

    return mm


if __name__ == "__main__":
    # run every test frame and save it next to its minimap
    for i in range(1, 187):
        img, boxes, pos, labels, centres, teams = process(TEST / str(i))

        for x1, y1, x2, y2 in boxes.astype(int):
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        mm = draw(pos, labels, centres, teams)

        # resize the minimap to the frame's height so they can sit side by side
        mm = cv2.resize(mm, (int(mm.shape[1] * img.shape[0] / mm.shape[0]), img.shape[0]))
        cv2.imwrite(str(OUT / f"{i}.jpg"), np.hstack([img, mm]))

    print("done")