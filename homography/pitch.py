# H maps image pixels to pitch metres, with (0, 0) at the far-left corner as seen from the main camera
import cv2
import numpy as np

# pitch length and width in metres
L, W = 105.0, 68.0
YARD = 0.9144


# converts the dataset H from yards to metres
def dataset_H_to_metres(H_dataset):
    S = np.diag([YARD, YARD, 1.0])
    H = S @ H_dataset
    return H / H[2, 2]


# loads the correct H for a frame, in metres
def load_H(stem):
    return dataset_H_to_metres(np.loadtxt(stem + ".homographyMatrix"))


# maps image pixels to pitch metres with H
def apply_H(H, points):
    points = np.asarray(points, float).reshape(-1, 2)
    # add a 1 to each point, multiply by H, then divide by the third value
    mapped = np.c_[points, np.ones(len(points))] @ H.T
    return mapped[:, :2] / mapped[:, 2:3]


# true for each position inside the 105 x 68 m pitch
def on_pitch(pos):
    pos = np.asarray(pos).reshape(-1, 2)
    return (pos[:, 0] >= 0) & (pos[:, 0] <= L) & (pos[:, 1] >= 0) & (pos[:, 1] <= W)


# points along part of a circle, between two angles in degrees
def _arc(cx, cy, r, a0, a1, n=60):
    t = np.radians(np.linspace(a0, a1, n))
    return np.c_[cx + r * np.cos(t), cy + r * np.sin(t)]


# points along a straight line, many of them so the line can be cut off where it leaves the frame
def _seg(a, b, n=40):
    return np.linspace(a, b, n)


# the four sides of a rectangle
def _rect(x0, y0, x1, y1):
    return [_seg((x0, y0), (x1, y0)), _seg((x1, y0), (x1, y1)),
            _seg((x1, y1), (x0, y1)), _seg((x0, y1), (x0, y0))]


# every line on the pitch in metres
def pitch_polylines():
    lines = _rect(0, 0, L, W)
    lines.append(_seg((L / 2, 0), (L / 2, W)))
    lines.append(_arc(L / 2, W / 2, 9.15, 0, 360, 120))

    # the penalty box and goal area are the 7.32 m goal plus their depth on each side
    box_width = 7.32 + 2 * 16.5
    goal_area_width = 7.32 + 2 * 5.5
    for goal_x, direction in ((0, 1), (L, -1)):
        for depth, width in ((16.5, box_width), (5.5, goal_area_width)):
            y0, y1 = W / 2 - width / 2, W / 2 + width / 2
            x1 = goal_x + direction * depth
            lines += [_seg((goal_x, y0), (x1, y0)), _seg((x1, y0), (x1, y1)), _seg((x1, y1), (goal_x, y1))]

        # penalty arc is the part of the 9.15 m circle around the spot that is outside the box
        spot = goal_x + direction * 11.0
        a = np.degrees(np.arccos((16.5 - 11.0) / 9.15))
        if direction == 1:
            lines.append(_arc(spot, W / 2, 9.15, -a, a))
        else:
            lines.append(_arc(spot, W / 2, 9.15, 180 - a, 180 + a))
    return lines


# draws the pitch lines onto the frame by mapping them back with the inverse of H
def draw_pitch_on_image(img, H_img_to_m, color=(0, 0, 255), thickness=2):
    H_inv = np.linalg.inv(H_img_to_m)

    # H can come out with a flipped sign, so a point is in front of the camera
    # when its third value has the same sign as the bottom middle of the frame, which is on the grass
    h, w = img.shape[:2]
    ref = np.sign(H_img_to_m @ [w / 2, h - 1, 1])[2]

    out = img.copy()
    for line in pitch_polylines():
        pixels = apply_H(H_inv, line)
        third = (np.c_[line, np.ones(len(line))] @ H_inv.T)[:, 2]
        in_front = third * ref > 0
        for i in range(len(pixels) - 1):
            # skip pieces behind the camera or mapped so far away that cv2.line breaks
            if in_front[i] and in_front[i + 1]:
                a, b = pixels[i], pixels[i + 1]
                if np.all(np.abs(np.r_[a, b]) < 1e5):
                    cv2.line(out, tuple(np.int32(a)), tuple(np.int32(b)), color, thickness, cv2.LINE_AA)
    return out


# blank top-down pitch, plus a function that turns metres into minimap pixels
def minimap(scale=8, margin=4):
    w, h = int((L + 2 * margin) * scale), int((W + 2 * margin) * scale)
    img = np.full((h, w, 3), (60, 140, 60), np.uint8)

    # metres to minimap pixels
    def to_px(p):
        return np.int32((np.asarray(p) + margin) * scale)

    for line in pitch_polylines():
        cv2.polylines(img, [to_px(line)], False, (255, 255, 255), 2, cv2.LINE_AA)
    return img, to_px