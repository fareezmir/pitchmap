# Figures for the report
#1. pipeline_figure: one frame through every step of estimate_H (Figure 2)
#2. examples_figure: one row per example frame -> lines found, both pitches on the frame, IoU part, IoU whole (Figure 3)
#3. summary_figure: IoU part and IoU whole of every test frame as two bar charts (Figure 4)

import os
import cv2
import matplotlib.pyplot as plt
import numpy as np
from homography.pitch import L, W, load_H, draw_pitch_on_image, pitch_polylines
from homography.evaluate import PITCH, iou_part, iou_whole

#Colours are BGR for OpenCV
GREEN = (60, 175, 80)     #correct H
ORANGE = (40, 140, 255)   #estimated H
RED = (60, 60, 235)       #along lines
BLUE = (235, 140, 40)     #across lines
YELLOW = (0, 230, 255)    #pipeline figure

#Top-down pitch picture: 6 px per metre with a 25 m margin around the pitch
PX, M = 6, 25
SIZE = (int((L + 2 * M) * PX), int((W + 2 * M) * PX))   #(width, height) in px

#Pitch metres -> picture pixels (x_pic = PX * x + M * PX, same for y), as a matrix so it can be multiplied with H
S = np.array([[PX, 0, M * PX], [0, PX, M * PX],[0, 0, 1.0]])

#Helpers 
#Points in metres -> points in the pitch picture (x' = S x)
def to_picture(points):
    return (np.c_[points, np.ones(len(points))] @ S.T)[:, :2]

#Light grey top-down pitch with all markings
def pitch_picture():
    pic = np.full((SIZE[1], SIZE[0], 3), 245, np.uint8)
    for line in pitch_polylines():
        pts = np.int32(to_picture(line)).reshape(-1, 1, 2)
        cv2.polylines(pic, [pts], False, (150, 150, 150), 1, cv2.LINE_AA)
    return pic

#True only inside the 105 x 68 m pitch, not the margin
def pitch_mask():
    mask = np.zeros((SIZE[1], SIZE[0]), bool)
    mask[M * PX:(M + int(W)) * PX, M * PX:(M + int(L)) * PX] = True
    return mask

#Tint an area and outline it, so two overlapping areas both stay visible
def shade(pic, mask, colour):
    pic[mask] = (0.55 * pic[mask] + 0.45 * np.array(colour)).astype(np.uint8)
    edges, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(pic, edges, -1, colour, 3, cv2.LINE_AA)

#Darken the frame, then draw along lines in red and across lines in blue
def lines_picture(img, along, across):
    pic = (img * 0.45).astype(np.uint8)
    for ln in along:
        cv2.line(pic, tuple(np.int32(ln["a"])), tuple(np.int32(ln["b"])), RED, 7, cv2.LINE_AA)
    for ln in across:
        cv2.line(pic, tuple(np.int32(ln["a"])), tuple(np.int32(ln["b"])), BLUE, 7, cv2.LINE_AA)
    return pic

#Show each picture in its own panel with its title
def show(axes, pics, titles, fontsize):
    for ax, pic, title in zip(axes, pics, titles):
        ax.imshow(cv2.cvtColor(pic, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=fontsize)
        ax.axis("off")

#For reference saving 
def save(fig, out):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


#1. Pipeline figure (Figure 2)

#One frame through every step of estimate_H, one panel per step (a) -> (f)
def pipeline_figure(stem, out):
    from homography.estimate_H import find_lines, merge_lines, group_lines, corner, estimate_H, longest
    img = cv2.imread(stem + ".jpg")
    h, w = img.shape[:2]
    white, segs = find_lines(img)
    along, across = group_lines(merge_lines(segs), w, h)
    H = estimate_H(img)

    #(b) line pixels in white on the darkened frame
    b = (img * 0.4).astype(np.uint8)
    b[white > 0] = (255, 255, 255)

    #(c) lines, along in red and across in blue
    c = lines_picture(img, along, across)

    #(d) corners x = l x l' of the 5 longest along and across lines, only the ones inside the frame
    d = (img * 0.4).astype(np.uint8)
    for a_line in longest(along, 5):
        for c_line in longest(across, 5):
            x = corner(a_line["l"], c_line["l"])
            if np.all(np.isfinite(x)) and 0 <= x[0] < w and 0 <= x[1] < h:
                cv2.circle(d, tuple(np.int32(x)), 14, YELLOW, -1, cv2.LINE_AA)

    #(e) the pitch drawn into the frame with the final H
    e = draw_pitch_on_image((img * 0.8).astype(np.uint8), H, YELLOW, 4)

    #(f) the frame sent onto the top-down pitch with x' = S H x, then the markings on top
    f = pitch_picture()
    top = cv2.warpPerspective(img, S @ H, SIZE) #showing mapping in warped way
    covered = top.sum(2) > 0                  #pixels the frame landed on
    f[covered] = top[covered]
    for line in pitch_polylines():
        pts = np.int32(to_picture(line)).reshape(-1, 1, 2)
        cv2.polylines(f, [pts], False, YELLOW, 2, cv2.LINE_AA)

    titles = [
        "(a) $\\bf{Input}$\nBroadcast frame",
        "(b) $\\bf{Line\\ pixels}$ (find_lines)\nColour threshold for grass, median filter for bright lines",
        "(c) $\\bf{Lines}$ (find_lines, merge_lines, group_lines)\nCanny + Hough, merged, along (red) / across (blue)",
        "(d) $\\bf{Corners}$\nx = l × l' for the 5 longest along and across lines",
        "(e) $\\bf{Homography}$\nDLT (Ah = 0) per labelled 4-corner guess, then RANSAC",
        "(f) $\\bf{Mapping}$\nFrame sent onto the pitch with x' = Hx",
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.2))
    show(axes.ravel(), (img, b, c, d, e, f), titles, 8)
    save(fig, out)


#2. Examples figure (Figure 3)

#IoU part panel: the whole frame sent onto the pitch with each H (x' = S H x), kept inside the pitch
def part_panel(img, H_true, H_pred):
    h, w = img.shape[:2]
    seen = np.ones((h, w), np.uint8)   #every pixel of the frame
    on_pitch = pitch_mask()
    pic = pitch_picture()
    shade(pic, (cv2.warpPerspective(seen, S @ H_true, SIZE, flags=cv2.INTER_NEAREST) > 0) & on_pitch, GREEN)
    if H_pred is not None:
        shade(pic, (cv2.warpPerspective(seen, S @ H_pred, SIZE, flags=cv2.INTER_NEAREST) > 0) & on_pitch, ORANGE)
    return pic

#Fill a 4-corner shape (in metres) and shade it on the picture
def shade_corners(pic, corners, colour):
    mask = np.zeros((SIZE[1], SIZE[0]), np.uint8)
    pts = np.int32(np.clip(to_picture(corners), -1e5, 1e5))   #clip so huge points don't overflow
    cv2.fillConvexPoly(mask, pts, 1)
    shade(pic, mask > 0, colour)

#IoU whole panel: the real pitch (green) vs the pitch corners sent through M = H_true H_pred^-1 (orange)
#Mixed signs in the 3rd number = a corner went behind the camera, so H is broken and nothing orange is drawn
def whole_panel(H_true, H_pred):
    pic = pitch_picture()
    shade_corners(pic, PITCH, GREEN)
    broken = False
    if H_pred is not None:
        p = np.c_[PITCH, np.ones(4)] @ (H_true @ np.linalg.inv(H_pred)).T   #x' = M x for each corner
        broken = not (np.all(p[:, 2] > 0) or np.all(p[:, 2] < 0))
        if not broken:
            shade_corners(pic, p[:, :2] / p[:, 2:3], ORANGE)
    return pic, broken

#One row per example frame: lines found, both pitches on the frame, IoU part, IoU whole
#Uses the saved H for each frame, the same one that was scored
def examples_figure(stems, labels, out):
    from homography.estimate_H import find_lines, merge_lines, group_lines
    fig, axes = plt.subplots(len(stems), 4, figsize=(16, 2.9 * len(stems)), gridspec_kw={"width_ratios": [1.25, 1.25, 1, 1]})
    for row, stem, label in zip(np.atleast_2d(axes), stems, labels):
        img = cv2.imread(stem + ".jpg")
        h, w = img.shape[:2]
        name = os.path.basename(stem)
        H_true = load_H(stem)
        path = f"homography/estimated_H/{name}.npy"
        H_pred = None
        if os.path.exists(path):
            H_pred = np.load(path)

        #Col 1: lines found
        white, segs = find_lines(img)
        groups = group_lines(merge_lines(segs), w, h)
        if groups is None:
            a = (img * 0.45).astype(np.uint8)
            found = "Lines not grouped"
        else:
            a = lines_picture(img, groups[0], groups[1])
            found = f"{len(groups[0])} along, {len(groups[1])} across"

        #Col 2: correct pitch (green) and estimated pitch (orange) on the frame
        b = draw_pitch_on_image((img * 0.7).astype(np.uint8), H_true, GREEN, 4)
        if H_pred is not None:
            b = draw_pitch_on_image(b, H_pred, ORANGE, 4)

        #Col 3 and 4: IoU part and IoU whole
        c = part_panel(img, H_true, H_pred)
        d, broken = whole_panel(H_true, H_pred)

        if H_pred is None:
            part, whole = "IoU Part = 0 (no H)", "IoU Whole = 0 (no H)"
        else:
            part = f"IoU Part = {iou_part(H_pred, H_true, w, h):.2f}"
            whole = f"IoU Whole = {iou_whole(H_pred, H_true):.2f}"
            if broken:
                whole += " (Broken H)"

        bold = "$\\bf{" + label.replace(" ", "\\ ") + "}$"   
        titles = [f"{bold}: frame {name}\nLines found: {found}", "Correct H (green), Estimated H (orange)", part, whole]
        show(row, (a, b, c, d), titles, 10)
    save(fig, out)


#3. Summary figure (Figure 4)

#Bars for each
def score_bins():
    bins = [(0, 1e-9, "0")]
    for i in range(10):
        low = max(i / 10, 1e-9)
        high = (i + 1) / 10
        if i == 9:
            high = 1.01
        bins.append((low, high, f"{i / 10:.1f}-{(i + 1) / 10:.1f}"))
    return bins

#Two bar charts of every frame's IoU part and IoU whole, read from the CSV that evaluate() saved
def summary_figure(csv, out):
    data = np.loadtxt(csv, delimiter=",", skiprows=1)  #columns: frame, iou_part, iou_whole
    bins = score_bins()
    colours = ["#e0533f"] + ["#f2c12e"] * (len(bins) - 1)   #red for 0, yellow for the rest
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, col, name in ((axes[0], 1, "IoU Part"), (axes[1], 2, "IoU Whole")):
        scores = data[:, col]
        counts = []
        for low, high, _ in bins:
            counts.append(np.sum((scores >= low) & (scores < high)))
        bars = ax.bar([label for _, _, label in bins], counts, color=colours)
        ax.bar_label(bars)
        ax.set_title(f"{name}: Mean {scores.mean():.3f}, Median {np.median(scores):.3f}", fontsize=10)
        ax.set_xlabel(name)
        ax.tick_params(axis="x", labelrotation=45)
        ax.set_ylabel("Frames")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("IoU Part and IoU Whole from H Mapping on 186 Test Frames", fontsize=10)
    save(fig, out)