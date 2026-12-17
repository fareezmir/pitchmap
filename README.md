# pitchmap

CPS 843 final project, Group 38. Takes a frame from a soccer broadcast, estimates the homography to the pitch from the white pitch lines, finds the players with YOLO11n, splits them into teams by shirt colour, and places them on a top-down map of the pitch in metres.

## Setup
pip install ultralytics opencv-python numpy scikit-learn

Download the WorldCup 2014 dataset from https://nhoma.github.io/data/soccer_data.tar.gz and extract it into data/raw/ so the test frames are in data/raw/test.

## Pitch mapping
python3 -m homography.save_H      # saves the estimated H for each test frame
python3 -m homography.evaluate    # IoU part and IoU whole

## Players (run from the project root)
python players/run_all.py         # minimap for every test frame
python players/eval_detect.py     # precision, recall and team accuracy on the hand-labelled frames
python players/pos_error.py       # position error between the correct and estimated H
python players/analysis.py        # offside line with the correct and estimated H
python players/offside_figure.py  # offside figure
