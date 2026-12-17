# pitchmap

CPS 843 final project, Group 38. Takes a frame from a soccer broadcast, estimates the homography to the pitch from the white pitch lines, finds the players with YOLO11n, splits them into teams by shirt colour, and places them on a top-down map of the pitch in metres.

## Setup
```
pip install ultralytics opencv-python numpy scikit-learn
```
Download the WorldCup 2014 dataset from https://nhoma.github.io/data/soccer_data.tar.gz and extract it into `data/raw/` so the frames are in `data/raw/train_val` and `data/raw/test`.

## Pitch mapping (run from the project root)
```
python3 -m homography.save_H      # estimates H for every test frame and saves it in homography/estimated_H
python3 -m homography.estimate_H  # IoU part and IoU whole of estimate_H on the training frames
python3 -m homography.evaluate    # checks the IoU code: the correct H scores 1.0, an H 1 m off scores less
```
Test-set IoU from the saved H:
```
python3 -c "import os, numpy as np; from homography.evaluate import evaluate; evaluate(lambda img, stem: np.load(f'homography/estimated_H/{os.path.basename(stem)}.npy') if os.path.exists(f'homography/estimated_H/{os.path.basename(stem)}.npy') else None, 'test')"
```

## Players (run from the project root)
```
python3 players/run_all.py         # minimap for every test frame
python3 players/eval_detect.py     # precision, recall and team accuracy on the hand-labelled frames
python3 players/pos_error.py       # position error between the correct and estimated H
python3 players/analysis.py        # offside line with the correct and estimated H
python3 players/offside_figure.py  # offside figure
```
