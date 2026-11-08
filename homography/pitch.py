"""Shared helpers: pitch model in metres, dataset-H conversion, drawing utilities.

OUR CONVENTION: H maps IMAGE PIXELS -> PITCH METRES.
Pitch is 105 x 68 m, origin (0,0) at a corner, x along the length (0..105),
y along the width (0..68), H[2,2] = 1.

DATASET CONVENTION (found empirically in step 2): H maps IMAGE PIXELS -> TEMPLATE
YARDS. Template is the same 105 x 68 m pitch expressed in yards (114.83 x 74.37),
same origin (far-left corner as seen by the main camera) and same axis directions.
"""
import cv2
import numpy as np

L, W = 105.0, 68.0
YARD = 0.9144  # metres per yard


def dataset_H_to_metres(H_dataset):
    """Convert dataset H (image -> yards) into our H (image -> metres, H[2,2]=1)."""
    S = np.diag([YARD, YARD, 1.0])   # yards -> metres, applied after H
    H = S @ H_dataset
    return H / H[2, 2]


def load_H(stem):
    return dataset_H_to_metres(np.loadtxt(stem + ".homographyMatrix"))


def apply_H(H, pts):
    """pts: (N,2) array -> (N,2) array of mapped points."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


def on_pitch(pos):
    """Which pitch positions (N,2, metres) lie inside the 105 x 68 m pitch."""
    pos = np.asarray(pos).reshape(-1, 2)
    return (pos[:, 0] >= 0) & (pos[:, 0] <= L) & (pos[:, 1] >= 0) & (pos[:, 1] <= W)


def _arc(cx, cy, r, a0, a1, n=60):
    t = np.radians(np.linspace(a0, a1, n))
    return np.c_[cx + r * np.cos(t), cy + r * np.sin(t)]


def _seg(a, b, n=40):
    # densely sampled so projected lines can be clipped point by point
    return np.linspace(a, b, n)


def pitch_polylines():
    """Every pitch marking as a list of (N,2) arrays in metres (standard FIFA sizes)."""
    lines = []
    rect = lambda x0, y0, x1, y1: [_seg((x0, y0), (x1, y0)), _seg((x1, y0), (x1, y1)),
                                   _seg((x1, y1), (x0, y1)), _seg((x0, y1), (x0, y0))]
    lines += rect(0, 0, L, W)                                  # touchlines + goal lines
    lines.append(_seg((L / 2, 0), (L / 2, W)))                 # halfway line
    lines.append(_arc(L / 2, W / 2, 9.15, 0, 360, 120))        # centre circle
    for side in (0, 1):
        f = (lambda x: x) if side == 0 else (lambda x: L - x)
        bw, gw = 40.32, 18.32                                  # box widths (44 yd, 20 yd)
        for depth, width in ((16.5, bw), (5.5, gw)):           # penalty box, goal area
            y0, y1 = W / 2 - width / 2, W / 2 + width / 2
            lines += [_seg((f(0), y0), (f(depth), y0)), _seg((f(depth), y0), (f(depth), y1)),
                      _seg((f(depth), y1), (f(0), y1))]
        # penalty arc: part of r=9.15 circle around the spot that lies outside the box
        spot = f(11.0)
        a = np.degrees(np.arccos((16.5 - 11.0) / 9.15))
        lines.append(_arc(spot, W / 2, 9.15, -a, a) if side == 0
                     else _arc(spot, W / 2, 9.15, 180 - a, 180 + a))
    return lines


def draw_pitch_on_image(img, H_img_to_m, color=(0, 0, 255), thickness=2):
    """Project the metre pitch model into the image using inverse(H)."""
    Hinv = np.linalg.inv(H_img_to_m)
    # A homography is only defined up to scale, and that scale can be negative.
    # "In front of the camera" = same w sign as a pixel we know is on the grass
    # (bottom-centre of the frame), not simply w > 0.
    h, w_img = img.shape[:2]
    ref = np.sign(H_img_to_m @ [w_img / 2, h - 1, 1])[2]
    out = img.copy()
    for pl in pitch_polylines():
        px = apply_H(Hinv, pl)
        w = (np.c_[pl, np.ones(len(pl))] @ Hinv.T)[:, 2]
        ok = w * ref > 0
        for i in range(len(px) - 1):
            if ok[i] and ok[i + 1]:
                a, b = px[i], px[i + 1]
                if np.all(np.abs(np.r_[a, b]) < 1e5):
                    cv2.line(out, tuple(np.int32(a)), tuple(np.int32(b)), color, thickness, cv2.LINE_AA)
    return out


def minimap(scale=8, margin=4):
    """Blank top-down pitch image. Returns (image, metres->pixel function)."""
    w, h = int((L + 2 * margin) * scale), int((W + 2 * margin) * scale)
    img = np.full((h, w, 3), (60, 140, 60), np.uint8)
    to_px = lambda p: np.int32((np.asarray(p) + margin) * scale)
    for pl in pitch_polylines():
        cv2.polylines(img, [to_px(pl)], False, (255, 255, 255), 2, cv2.LINE_AA)
    return img, to_px
