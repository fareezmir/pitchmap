# save our H for every test frame, so the players part can use it
import os
import cv2
import numpy as np
from homography.evaluate import frames
from homography.estimate_H import estimate_H

OUT = "homography/estimated_H"
os.makedirs(OUT, exist_ok=True)
failed = []

for stem in frames("test"):
    i = os.path.basename(stem)
    H = estimate_H(cv2.imread(stem + ".jpg"))      # image pixels to pitch metres, H[2,2] = 1
    if H is None:
        failed.append(i)                           # gave up, no H to save
    else:
        np.save(f"{OUT}/{i}.npy", H)

# frames with no H, one per line
with open(f"{OUT}/failed.txt", "w") as f:
    f.write("\n".join(failed))
print(len(failed), "of", len(frames("test")), "frames had no H")