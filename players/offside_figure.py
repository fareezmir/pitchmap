import numpy as np
import cv2
from run_all import process, minimap, TEST, OUT, apply_H
from analysis import find_goal_side, find_offside_line, labelled_defending_team, load_estimated_H

FRAME = 171
# pixels per metre, bigger than the normal minimap to zoom in on the attacker
SCALE = 30

# minimap with the offside line and the players, zoomed in on the circled attacker
def offside_map(pos, groups, centres, line_x, attacker):
    img, to_px = minimap(scale=SCALE)
    cv2.line(img, tuple(to_px((line_x, 0))), tuple(to_px((line_x, 68))), (0, 0, 255), 3)
    for j in range(len(pos)):
        colour = tuple(int(c) for c in centres[groups[j]])
        cv2.circle(img, tuple(to_px(pos[j])), 11, colour, -1)
        cv2.circle(img, tuple(to_px(pos[j])), 11, (0, 0, 0), 2)
    x, y = to_px(pos[attacker])
    cv2.circle(img, (x, y), 20, (255, 255, 0), 3)

    # 10 m left and right of the attacker, 6 m up and down
    return img[y - 6 * SCALE : y + 6 * SCALE, x - 10 * SCALE : x + 10 * SCALE]

# pos is where players land with the correct H
img, boxes, pos, groups, centres, teams = process(TEST / str(FRAME))
goal_on_left = find_goal_side(pos, groups, teams)
defending_team = labelled_defending_team(FRAME, centres, teams)

# same players placed with the estimated H, and the offside line with each H
feet = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
pos_est = apply_H(load_estimated_H(FRAME), feet)
line_gt = find_offside_line(pos, groups, teams, goal_on_left, defending_team)
line_est = find_offside_line(pos_est, groups, teams, goal_on_left, defending_team)

# attacker closest to the line with the correct H
attacking_team = teams[1] if defending_team == teams[0] else teams[0]
attackers = np.where(groups == attacking_team)[0]
attacker = attackers[np.argmin(np.abs(pos[attackers, 0] - line_gt))]

# correct H map on the left, estimated H map on the right, with a white gap between
left = offside_map(pos, groups, centres, line_gt, attacker)
right = offside_map(pos_est, groups, centres, line_est, attacker)
bottom = np.hstack([left, np.full((left.shape[0], 8, 3), 255, np.uint8), right])

x1, y1, x2, y2 = boxes[attacker].astype(int)
cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 0), 3)

# frame on top, made as wide as the two maps
top = cv2.resize(img, (bottom.shape[1], int(img.shape[0] * bottom.shape[1] / img.shape[1])))
figure = np.vstack([top, np.full((8, bottom.shape[1], 3), 255, np.uint8), bottom])
cv2.imwrite(str(OUT / f"offside_{FRAME}.jpg"), figure)
print("saved", OUT / f"offside_{FRAME}.jpg")