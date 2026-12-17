import numpy as np
from run_all import process, TEST, ROOT

LABELS = ROOT / "data" / "labels"
FRAMES = [1, 16, 31, 46, 61, 76, 91, 106, 121, 136, 151, 166, 181]

# reads the hand labels for a frame as boxes and team labels (0 team a, 1 team b, 2 other)
def read_labels(i):
    # each row is label, box centre x, centre y, width, height, as fractions of the 1280 x 720 frame
    rows = np.loadtxt(LABELS / f"{i}.txt", ndmin=2)
    cls, cx, cy, w, h = rows.T
    cx, w = cx * 1280, w * 1280
    cy, h = cy * 720, h * 720

    # centre and size to top-left and bottom-right corners, same as yolo's boxes
    boxes = np.c_[cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
    return boxes, cls.astype(int)

# overlap area of two boxes divided by the area they cover together
def iou(a, b):
    # width or height is 0 when the boxes do not overlap
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    overlap = w * h

    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return overlap / (area_a + area_b - overlap)

# matches each labelled player to the unused yolo box with the most overlap, if it is more than 0.5
def match(yolo_boxes, label_boxes):
    pairs = []
    used = set()
    for label_index in range(len(label_boxes)):
        best, best_iou = None, 0.5
        for yolo_index in range(len(yolo_boxes)):
            overlap = iou(yolo_boxes[yolo_index], label_boxes[label_index])
            if yolo_index not in used and overlap > best_iou:
                best, best_iou = yolo_index, overlap

        if best is not None:
            pairs.append((label_index, best))
            used.add(best)
    return pairs

# counts matched players put on the right team, trying both ways round for which group is team a
def team_correct(pairs, label_cls, groups, teams):
    best = 0
    for a, b in [(teams[0], teams[1]), (teams[1], teams[0])]:
        correct = 0
        for label_index, yolo_index in pairs:
            group = groups[yolo_index]
            if group == a:
                guess = 0
            elif group == b:
                guess = 1
            else:
                guess = 2
            if guess == label_cls[label_index]:
                correct += 1
        best = max(best, correct)
    return best

# runs every labelled frame and adds up the counts
TP = FP = FN = correct = 0
for i in FRAMES:
    img, boxes, pos, groups, centres, teams = process(TEST / str(i))
    label_boxes, label_cls = read_labels(i)
    pairs = match(boxes, label_boxes)

    # leftover yolo boxes are false positives, leftover labelled players are false negatives
    tp = len(pairs)
    fp = len(boxes) - tp
    fn = len(label_boxes) - tp
    right = team_correct(pairs, label_cls, groups, teams)
    print(f"frame {i}: TP {tp}, FP {fp}, FN {fn}, team correct {right}/{tp}")

    TP += tp
    FP += fp
    FN += fn
    correct += right

print(f"total: TP {TP}, FP {FP}, FN {FN}")
print(f"precision {TP / (TP + FP):.3f}, recall {TP / (TP + FN):.3f}, team accuracy {correct / TP:.3f}")