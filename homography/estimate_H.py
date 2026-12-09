# Estimate H using 

from itertools import combinations

import cv2
import numpy as np

from homography.pitch import L, W, apply_H, pitch_polylines


# Pitch lines in metres. "Along" lines run the length of the pitch (y is fixed),
# "across" lines run the width (x is fixed). Listed in order: far -> near, left -> right.
ALONG = [0.0, 13.84, 24.84, 43.16, 54.16, W]        # touchline, box edges, goal-box edges, touchline
ACROSS = [0.0, 5.5, 16.5, L / 2, L - 16.5, L - 5.5, L]  # goal line, box fronts, halfway, ...

# Points every 0.5 m along every pitch marking, used for scoring a guess.
SAMPLES = np.vstack([np.linspace(p[0], p[-1], max(2, int(np.linalg.norm(p[-1] - p[0]) / 0.5)))
                     if len(p) == 40 else p for p in pitch_polylines()])


# ---------- 1. lines ----------
def find_lines(img):
    """White line pixels on the grass, and the straight segments in them."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    grass = cv2.inRange(hsv, (35, 60, 40), (85, 255, 255))                     # green pixels
    grass = cv2.morphologyEx(grass, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))     # drop green specks in the crowd
    grass = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))  # fill the thin lines in
    v = hsv[:, :, 2]                                                            # brightness
    detail = cv2.subtract(v, cv2.medianBlur(v, 15))     # brighter than the median of its 15x15 neighbourhood
    white = ((detail > 10) & (hsv[:, :, 1] < 130) & (grass > 0)).astype(np.uint8) * 255
    edges = cv2.Canny(white, 50, 150)
    segs = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=40, minLineLength=50, maxLineGap=10)
    return white, (segs.reshape(-1, 4).astype(float) if segs is not None else np.zeros((0, 4)))


def line_through(p, q):
    """Homogeneous line through two points (wk6: l = p x q), scaled so (a, b) has length 1."""
    l = np.cross([*p, 1.0], [*q, 1.0])
    return l / np.hypot(l[0], l[1])


# ---------- 2. merge ----------
def merge_lines(segs, max_angle=2.0, max_dist=6.0):
    """Join segments that lie on the same line, then fit one line through each group (least squares)."""
    order = np.argsort(-np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]))
    groups = []                                                   # each group: list of endpoints
    for x1, y1, x2, y2 in segs[order]:
        for g in groups:
            l = line_through(*g["ends"])
            d = np.abs(l @ [[x1, x2], [y1, y2], [1, 1]])            # distance of both ends to the line
            angle = np.degrees(np.arccos(min(1, abs(np.dot(l[:2], line_through((x1, y1), (x2, y2))[:2])))))
            if d.max() < max_dist and angle < max_angle:
                g["pts"] += [(x1, y1), (x2, y2)]
                break
        else:
            groups.append({"ends": ((x1, y1), (x2, y2)), "pts": [(x1, y1), (x2, y2)]})
    lines = []
    for g in groups:
        pts = np.float32(g["pts"])
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()  # least-squares line
        t = (pts - [x0, y0]) @ [vx, vy]                                       # spread along the line
        a, b = (x0 + vx * t.min(), y0 + vy * t.min()), (x0 + vx * t.max(), y0 + vy * t.max())
        lines.append({"l": line_through(a, b), "a": np.array(a), "b": np.array(b),
                      "len": t.max() - t.min()})
    return lines


# ---------- 3. group ----------
def supports(v, lines, max_angle=1.5):
    """Which lines point at the vanishing point v (v can be at infinity)."""
    out = []
    for ln in lines:
        mid, d = (ln["a"] + ln["b"]) / 2, ln["b"] - ln["a"]
        to_v = v[:2] - mid * v[2]                                   # direction from the line to v
        sin = abs(d[0] * to_v[1] - d[1] * to_v[0]) / (np.linalg.norm(d) * np.linalg.norm(to_v) + 1e-12)
        out.append(sin < np.sin(np.radians(max_angle)))
    return np.array(out, bool)


def best_vanishing_point(lines, w, h):
    """The point most of the (long) lines meet at. Vanishing points of pitch lines are never inside the frame."""
    best, best_len = None, 0
    for i, j in combinations(range(len(lines)), 2):
        v = np.cross(lines[i]["l"], lines[j]["l"])
        if abs(v[2]) > 1e-12 and 0 <= v[0] / v[2] <= w and 0 <= v[1] / v[2] <= h:
            continue                                                # inside the frame: not a vanishing point
        s = supports(v, lines)
        total = sum(ln["len"] for ln, ok in zip(lines, s) if ok)
        if total > best_len:
            best, best_len = s, total
    return best


def group_lines(lines, w, h):
    """Split lines into along / across the pitch. Along lines look flatter in the image."""
    if len(lines) < 4:
        return None
    first = best_vanishing_point(lines, w, h)
    if first is None:
        return None
    rest = [ln for ln, ok in zip(lines, first) if not ok]
    second = best_vanishing_point(rest, w, h) if len(rest) >= 2 else None
    if second is None:
        return None
    A = [ln for ln, ok in zip(lines, first) if ok]
    B = [ln for ln, ok in zip(rest, second) if ok]
    flatness = lambda fam: np.mean([abs(ln["l"][1]) for ln in fam])  # |b| near 1 means near horizontal
    along, across = (A, B) if flatness(A) > flatness(B) else (B, A)
    if len(along) < 2 or len(across) < 2:
        return None
    safe = lambda v: v if abs(v) > 1e-9 else 1e-9
    along.sort(key=lambda ln: -(ln["l"][0] * w / 2 + ln["l"][2]) / safe(ln["l"][1]))   # top -> bottom (far -> near)
    across.sort(key=lambda ln: -(ln["l"][1] * h / 2 + ln["l"][2]) / safe(ln["l"][0]))  # left -> right
    return along, across


# ---------- 4. guesses ----------
def corner(l1, l2):
    """Where two lines cross (wk6: x = l x l')."""
    x = np.cross(l1, l2)
    return x[:2] / x[2] if abs(x[2]) > 1e-12 else np.array([np.inf, np.inf])


def plausible(H, w, h):
    """Reject guesses a main broadcast camera can't produce, including mirrored pitches (wk6 orientation)."""
    p = np.array([[w / 2, h - 1, 1], [w / 2, h / 2, 1], [w / 2 + 1, h - 1, 1], [w / 2, h - 2, 1],
                  [0, h - 1, 1], [w - 1, h - 1, 1]]) @ H.T
    if not (np.all(p[:, 2] > 0) or np.all(p[:, 2] < 0)):
        return False                                     # bottom half of the image crosses the horizon
    q = p[:, :2] / p[:, 2:3]
    bottom, middle, right, up = q[0], q[1], q[2], q[3]
    if not (-15 < bottom[0] < L + 15 and -15 < bottom[1] < W + 15):
        return False                                     # bottom of the frame must be on or near the pitch
    if middle[1] >= bottom[1]:
        return False                                     # moving up the image must go away from the camera
    dx, dy = right - bottom, bottom - up
    if dx[0] * dy[1] - dx[1] * dy[0] <= 0:
        return False                                     # mirrored: left/right swapped (orientation flips)
    return 2 < np.linalg.norm(q[5] - q[4]) < 150         # width seen at the bottom of the frame, in metres


def guesses(along, across, n=5):
    """Every way to label 2 along + 2 across lines with real pitch lines, keeping their order."""
    longest = lambda fam: [fam[i] for i in sorted(np.argsort([-ln["len"] for ln in fam])[:n])]
    along, across = longest(along), longest(across)                 # the n longest, still in order
    for a1, a2 in combinations(along, 2):
        for c1, c2 in combinations(across, 2):
            img = np.float32([corner(a["l"], c["l"]) for a in (a1, a2) for c in (c1, c2)])
            if not np.all(np.isfinite(img)):
                continue                                            # two lines never cross in the image
            for y1, y2 in combinations(ALONG, 2):
                for x1, x2 in combinations(ACROSS, 2):
                    yield img, np.float32([[x1, y1], [x2, y1], [x1, y2], [x2, y2]])


# ---------- 5. score ----------
def score(H, near_white, w, h):
    """Project every pitch marking into the image; count points on white minus points off white."""
    p = np.c_[SAMPLES, np.ones(len(SAMPLES))] @ np.linalg.inv(H).T
    ref = np.sign((H @ [w / 2, h - 1, 1])[2])
    p = p[p[:, 2] * ref > 0]                             # keep points in front of the camera
    xy = p[:, :2] / p[:, 2:3]
    xy = xy[(xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)].astype(int)
    hit = near_white[xy[:, 1], xy[:, 0]] > 0             # lands on (or within 4 px of) a white pixel
    return hit.sum() - (~hit).sum()


# ---------- 6. refine ----------
def refine(H, along, across):
    """Label every detected line with the nearest pitch line using H, then fit H to all corners with RANSAC."""
    def label(lines, axis, values):
        out = []
        for ln in lines:
            m = apply_H(H, np.linspace(ln["a"], ln["b"], 5))[:, axis]     # the line's points, in metres
            k = int(np.argmin([abs(np.median(m) - v) for v in values]))
            if abs(np.median(m) - values[k]) < 2 and np.ptp(m) < 3:
                out.append((ln["l"], values[k]))
        return out
    A, C = label(along, 1, ALONG), label(across, 0, ACROSS)
    img = np.float32([corner(a, c) for a, _ in A for c, _ in C])
    pitch = np.float32([[x, y] for _, y in A for _, x in C])
    keep = np.all(np.isfinite(img), axis=1)
    img, pitch = img[keep], pitch[keep]
    if len(img) < 4:
        return None
    H2, _ = cv2.findHomography(img, pitch, cv2.RANSAC, 1.0)          # threshold: 1 metre
    return H2


# ---------- all together ----------
def estimate_H(img):
    """Return H (image pixels -> pitch metres, H[2,2] = 1), or None if the frame can't be registered."""
    h, w = img.shape[:2]
    white, segs = find_lines(img)
    groups = group_lines(merge_lines(segs), w, h)
    if groups is None:
        return None
    along, across = groups
    near_white = cv2.dilate(white, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))  # widen lines by 4 px
    best, best_score = None, 0
    for img_pts, pitch_pts in guesses(along, across):
        H = cv2.getPerspectiveTransform(img_pts, pitch_pts)          # DLT from exactly 4 pairs
        if plausible(H, w, h):
            s = score(H, near_white, w, h)
            if s > best_score:
                best, best_score = H, s
    if best is None:
        return None
    for _ in range(2):                                               # polish with every corner
        H2 = refine(best, along, across)
        if H2 is not None and plausible(H2, w, h) and score(H2, near_white, w, h) >= best_score:
            best, best_score = H2, score(H2, near_white, w, h)
    return best / best[2, 2]

if __name__ == "__main__":
    # Score estimate_H on every training frame and save each frame's scores.
    from homography.evaluate import evaluate
    evaluate(lambda img, stem: estimate_H(img), "train_val", save_as="results/train_val_scores.csv")