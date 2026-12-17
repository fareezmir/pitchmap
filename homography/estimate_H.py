#Find H (x' = H x, pixel in the broadcast image -> point on the top-down pitch in metres) using only the white pitch lines
#Steps, matching Figure 2 (report)
#1. Find the lines (b, c)
#2. Merge pieces of the same line (c)
#3. Group the lines by vanishing point (c)
#4. Corners and guesses (d)
#5. DLT and score each guess (e)
#6. Refine with RANSAC (e)

from itertools import combinations
import cv2
import numpy as np
from homography.pitch import L, W, apply_H, pitch_polylines

#Real pitch lines in metres from Law 1 of the Laws of the Game, in order far -> near and left -> right
#Along lines run the length of the pitch (fixed y), across lines run the width (fixed x)
ALONG = [0.0, 13.84, 24.84, 43.16, 54.16, W]      #far touchline, penalty box side, goal area side, goal area side, penalty box side, near touchline
ACROSS = [0.0, 5.5, 16.5, L / 2, L - 16.5, L - 5.5, L]  #left goal line, goal area front, penalty box front, halfway, penalty box front, goal area front, right goal line


#Points every 0.5 m along every pitch line, so score() can count how many land on the white lines
def pitch_points():
    pts = []
    for line in pitch_polylines():
        if len(line) == 40:
            n = max(2, int(np.linalg.norm(line[-1] - line[0]) / 0.5))
            line = np.linspace(line[0], line[-1], n)
        pts.append(line)
    return np.vstack(pts)

SAMPLES = pitch_points()


#1. Find the lines (b, c)

#Line pixels = bright, low saturation pixels on the grass, then Canny -> Hough gives straight segments
def find_lines(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    grass = cv2.inRange(hsv, (35, 60, 40), (85, 255, 255))   #green pixels
    grass = cv2.morphologyEx(grass, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))    #opening: drop green specks in the crowd
    grass = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))  #closing: fill the thin lines back into the grass

    brightness = hsv[:, :, 2]
    detail = cv2.subtract(brightness, cv2.medianBlur(brightness, 15))  #how much brighter than the median of its 15x15 neighbours
    white = ((detail > 10) & (hsv[:, :, 1] < 130) & (grass > 0)).astype(np.uint8) * 255

    edges = cv2.Canny(white, 50, 150) #Canny with threshold
    segs = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=40, minLineLength=50, maxLineGap=10)
    if segs is None:
        return white, np.zeros((0, 4))
    return white, segs.reshape(-1, 4).astype(float)  #each row: x1, y1, x2, y2 endpoints of segments

#Line through p and q (l = p x q), scaled so l . (x, y, 1) is the pixel distance to the line
def line_through(p, q):
    l = np.cross([*p, 1.0], [*q, 1.0])
    return l / np.hypot(l[0], l[1])


#2. Merge pieces of the same line (c)

#Angle in degrees between two lines (from their (a, b) directions)
def angle_between(l1, l2):
    return np.degrees(np.arccos(min(1, abs(np.dot(l1[:2], l2[:2])))))

#Hough often finds one pitch line as several short pieces, so join pieces within 2 degrees and 6 px of each other -> fit one line through each group's end points with least squares
def merge_lines(segs, max_angle=2.0, max_dist=6.0):
    lengths = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    groups = []
    for x1, y1, x2, y2 in segs[np.argsort(-lengths)]:   #longest pieces first
        piece = line_through((x1, y1), (x2, y2))
        joined = False
        for g in groups:
            l = line_through(*g["ends"])
            dist = np.abs(l @ [[x1, x2], [y1, y2], [1, 1]])   #distance of both ends to the group's line
            if dist.max() < max_dist and angle_between(l, piece) < max_angle:
                g["pts"] += [(x1, y1), (x2, y2)]
                joined = True
                break
        if not joined:
            groups.append({"ends": ((x1, y1), (x2, y2)), "pts": [(x1, y1), (x2, y2)]})

    lines = []
    for g in groups:
        pts = np.float32(g["pts"])
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()  #least squares line: point (x0, y0), direction (vx, vy)
        t = (pts - [x0, y0]) @ [vx, vy]                         #how far along the line each point is
        a = (x0 + vx * t.min(), y0 + vy * t.min())              #the two new ends of the merged line
        b = (x0 + vx * t.max(), y0 + vy * t.max())
        lines.append({"l": line_through(a, b), "a": np.array(a), "b": np.array(b), "len": t.max() - t.min()})
    return lines


#3. Group the lines by vanishing point (c)

#Which lines point at the vanishing point v (within 1.5 degrees), v can be at infinity (v[2] = 0)
def supports(v, lines, max_angle=1.5):
    out = []
    for ln in lines:
        mid = (ln["a"] + ln["b"]) / 2
        d = ln["b"] - ln["a"]    #direction of the line
        to_v = v[:2] - mid * v[2]    #direction from the middle of the line to v
        sin = abs(d[0] * to_v[1] - d[1] * to_v[0]) / (np.linalg.norm(d) * np.linalg.norm(to_v) + 1e-12)
        out.append(sin < np.sin(np.radians(max_angle)))
    return np.array(out, bool)

#Parallel pitch lines meet at one vanishing point: cross every pair of lines (x = l x l') -> keep point that the most line length points at
def best_vanishing_point(lines, w, h):
    best, best_len = None, 0
    for i, j in combinations(range(len(lines)), 2):
        v = np.cross(lines[i]["l"], lines[j]["l"])
        if abs(v[2]) > 1e-12 and 0 <= v[0] / v[2] <= w and 0 <= v[1] / v[2] <= h:
            continue
        s = supports(v, lines)
        total = sum(ln["len"] for ln, ok in zip(lines, s) if ok)
        if total > best_len:
            best, best_len = s, total
    return best

#How flat a group of lines looks: |b| close to 1 means close to horizontal
def flatness(group):
    return np.mean([abs(ln["l"][1]) for ln in group])

#Avoid dividing by 0
def safe(x):
    return x if abs(x) > 1e-9 else 1e-9

#Where a line is in the image: y at the middle column (for along lines), x at the middle row (for across lines)
def y_at_middle(ln, w):
    return -(ln["l"][0] * w / 2 + ln["l"][2]) / safe(ln["l"][1])

def x_at_middle(ln, h):
    return -(ln["l"][1] * h / 2 + ln["l"][2]) / safe(ln["l"][0])

#Split the lines into along and across the pitch using 2 vanishing points
def group_lines(lines, w, h):
    if len(lines) < 4:
        return None
    first = best_vanishing_point(lines, w, h)
    if first is None:
        return None
    rest = [lines[i] for i in range(len(lines)) if not first[i]]
    second = best_vanishing_point(rest, w, h) if len(rest) >= 2 else None
    if second is None:
        return None

    A = [lines[i] for i in range(len(lines)) if first[i]]
    B = [rest[i] for i in range(len(rest)) if second[i]]
    along, across = (A, B) if flatness(A) > flatness(B) else (B, A)
    if len(along) < 2 or len(across) < 2:
        return None

    #Sort: along top -> bottom (far -> near), across left -> right
    along = [along[i] for i in np.argsort([y_at_middle(ln, w) for ln in along], kind="stable")]
    across = [across[i] for i in np.argsort([x_at_middle(ln, h) for ln in across], kind="stable")]
    return along, across


#4. Corners and guesses (d)
#Where two lines cross: x = l x l', then divide by the 3rd number to get (x, y) in pixels
def corner(l1, l2):
    x = np.cross(l1, l2)
    if abs(x[2]) <= 1e-12:
        return np.array([np.inf, np.inf])   #parallel in the image, never cross
    return x[:2] / x[2]

#Reject an H the main broadcast camera could never give, including mirrored pitch
def plausible(H, w, h):
    pts = np.array([[w / 2, h - 1, 1],      #bottom middle
                    [w / 2, h / 2, 1],      #centre
                    [w / 2 + 1, h - 1, 1],  #1 px right of bottom middle
                    [w / 2, h - 2, 1],      #1 px up from bottom middle
                    [0, h - 1, 1],          #bottom left
                    [w - 1, h - 1, 1]])     #bottom right
    p = pts @ H.T                           #x'=Hx for each point
    if not (np.all(p[:, 2] > 0) or np.all(p[:, 2] < 0)):
        return False                        #mixed signs: the bottom half of the image crosses

    q = p[:, :2] / p[:, 2:3]
    bottom, middle, right, up = q[0], q[1], q[2], q[3]
    if not (-15 < bottom[0] < L + 15 and -15 < bottom[1] < W + 15):
        return False                        #bottom of the frame must be on or near the pitch
    if middle[1] >= bottom[1]:
        return False                        #going up the image must go away from the camera
    dx, dy = right - bottom, bottom - up
    if dx[0] * dy[1] - dx[1] * dy[0] <= 0:
        return False                        #left and right swapped, so the pitch is mirrored
    return 2 < np.linalg.norm(q[5] - q[4]) < 150   #width seen along the bottom of the frame, in metres

#The n longest lines of a group, kept in their pitch order
def longest(group, n):
    keep = sorted(np.argsort([-ln["len"] for ln in group])[:n])
    return [group[i] for i in keep]


#Every way to label 2 along + 2 across lines with real pitch lines (keeping their order)
#Each guess gives 4 image corners and the 4 pitch corners they should be
def guesses(along, across, n=5):
    along, across = longest(along, n), longest(across, n)
    for a1, a2 in combinations(along, 2):
        for c1, c2 in combinations(across, 2):
            img = np.float32([corner(a["l"], c["l"]) for a in (a1, a2) for c in (c1, c2)])
            if not np.all(np.isfinite(img)):
                continue                    #two of the lines never cross
            for y1, y2 in combinations(ALONG, 2):
                for x1, x2 in combinations(ACROSS, 2):
                    yield img, np.float32([[x1, y1], [x2, y1], [x1, y2], [x2, y2]])


#5. Score a guess (e)
#Draw every pitch marking into the image with H^-1, score = points landing on line pixels - points that miss
def score(H, near_white, w, h):
    p = np.c_[SAMPLES, np.ones(len(SAMPLES))] @ np.linalg.inv(H).T   #x = H^-1 x' for each pitch point
    ref = np.sign((H @ [w / 2, h - 1, 1])[2])
    p = p[p[:, 2] * ref > 0]                                         #keep points in front of the camera
    xy = p[:, :2] / p[:, 2:3]
    inside = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    xy = xy[inside].astype(int)
    hit = near_white[xy[:, 1], xy[:, 0]] > 0                      #on a line pixel, or within 4 px of one
    return hit.sum() - (~hit).sum()


#6. Refine with RANSAC (e)
#Use H to name each detected line with its nearest pitch line (within 2 m), axis 1 = y for along, 0 = x for across
def label_lines(H, lines, axis, values):
    out = []
    for ln in lines:
        m = apply_H(H, np.linspace(ln["a"], ln["b"], 5))[:, axis]   #5 points on the line, in metres
        k = int(np.argmin([abs(np.median(m) - v) for v in values]))
        if abs(np.median(m) - values[k]) < 2 and np.ptp(m) < 3:
            out.append((ln["l"], values[k]))
    return out


#Name every detected line, cross them all to get more than 4 corners, then fit H with RANSAC (1 m threshold)
def refine(H, along, across):
    A = label_lines(H, along, 1, ALONG)
    C = label_lines(H, across, 0, ACROSS)
    img = np.float32([corner(a, c) for a, _ in A for c, _ in C])
    pitch = np.float32([[x, y] for _, y in A for _, x in C])
    keep = np.all(np.isfinite(img), axis=1)
    img, pitch = img[keep], pitch[keep]
    if len(img) < 4:
        return None
    H2, _ = cv2.findHomography(img, pitch, cv2.RANSAC, 1.0)
    return H2


# Full Process H estimating 

#Returns H (image pixels -> pitch metres, H[2,2] = 1), or None if no guess fits the frame
def estimate_H(img):
    h, w = img.shape[:2]
    white, segs = find_lines(img)
    groups = group_lines(merge_lines(segs), w, h)
    if groups is None:
        return None
    along, across = groups

    near_white = cv2.dilate(white, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))  #dilation: widen lines by 4 px
    best, best_score = None, 0
    for img_pts, pitch_pts in guesses(along, across):
        H = cv2.getPerspectiveTransform(img_pts, pitch_pts)   #DLT from exactly 4 corner pairs
        if plausible(H, w, h):
            s = score(H, near_white, w, h)
            if s > best_score:
                best, best_score = H, s
    if best is None:
        return None

    for _ in range(2):   #refine twice, keep the new H only if it scores at least as well
        H2 = refine(best, along, across)
        if H2 is not None and plausible(H2, w, h) and score(H2, near_white, w, h) >= best_score:
            best, best_score = H2, score(H2, near_white, w, h)
    return best / best[2, 2]


if __name__ == "__main__":
    #Score estimate_H on every training frame and save each frame's scores
    from homography.evaluate import evaluate
    evaluate(lambda img, stem: estimate_H(img), "train_val", save_as="results/train_val_scores.csv")