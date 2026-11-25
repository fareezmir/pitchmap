import numpy as np
from run_all import process, TEST, ROOT

LABELS = ROOT / "data" / "labels"
FRAMES = [1, 16, 31, 46, 61, 76, 91, 106, 121, 136, 151, 166, 181]
NAMES = ["team_a", "team_b", "other"]

def read_labels(i):
    # Each line is: label, box centre x, box centre y, box width, box height, all as fractions of the 1280 x 720 picture
    rows = np.loadtxt(LABELS / f"{i}.txt", ndmin=2)
    cls, cx, cy, w, h = rows.T
    cx, w = cx * 1280, w * 1280
    cy, h = cy * 720, h * 720

    # Turn the centre and size into top-left and bottom-right corners, the same layout as YOLO's boxes
    boxes = np.c_[cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
    return boxes, cls.astype(int)

def iou(a, b):
    # Find the rectangle where the two boxes overlap, which has zero width or height if they do not overlap
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    overlap = w * h

    # IoU is the overlap area divided by the area the two boxes cover together
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return overlap / (area_a + area_b - overlap)

def match(yolo_boxes, label_boxes):
    # For each labelled player, find the YOLO box that overlaps them the most and has not been used yet
    pairs = []
    used = set()
    for li, lb in enumerate(label_boxes):
        best, best_iou = None, 0.5
        for yi, yb in enumerate(yolo_boxes):
            if yi not in used and iou(yb, lb) > best_iou:
                best, best_iou = yi, iou(yb, lb)

        # Only count it as a match if the overlap is more than 0.5, and mark that YOLO box as used so it cannot match twice
        if best is not None:
            pairs.append((li, best))
            used.add(best)
    return pairs

def team_correct(pairs, label_cls, code_groups, teams):
    # Try both ways round for which code team is team_a, and keep whichever gets more players right
    best = 0
    for a, b in [(teams[0], teams[1]), (teams[1], teams[0])]:
        correct = 0

        # For each matched player, turn the code's group into 0 (team_a), 1 (team_b) or 2 (other), then check it against the label
        for li, yi in pairs:
            g = code_groups[yi]
            guess = 0 if g == a else 1 if g == b else 2
            if guess == label_cls[li]:
                correct += 1
        best = max(best, correct)
    return best

# Run the code on each labelled picture, match its boxes to the labels, and add up the counts over all 13 pictures
TP = FP = FN = correct = 0
for i in FRAMES:
    img, boxes, pos, groups, centres, teams = process(TEST / str(i))
    label_boxes, label_cls = read_labels(i)
    pairs = match(boxes, label_boxes)

    # Matched boxes are true positives, leftover YOLO boxes are false positives, and leftover labelled players are false negatives
    tp = len(pairs)
    fp = len(boxes) - tp
    fn = len(label_boxes) - tp
    right = team_correct(pairs, label_cls, groups, teams)
    print(f"picture {i}: TP {tp}, FP {fp}, FN {fn}, team correct {right}/{tp}")

    TP, FP, FN, correct = TP + tp, FP + fp, FN + fn, correct + right

# Work out precision, recall and team accuracy from the totals
print(f"TOTAL: TP {TP}, FP {FP}, FN {FN}")
print(f"precision {TP / (TP + FP):.3f}, recall {TP / (TP + FN):.3f}, team accuracy {correct / TP:.3f}")