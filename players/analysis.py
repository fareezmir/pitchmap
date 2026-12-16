import numpy as np
from run_all import process, TEST, ROOT, apply_H

# pitch length and width in metres, same as pitch.py
L, W = 105.0, 68.0


def find_defending_team(pos, groups, teams):
    # x position of every player on each team
    team_a_x = pos[groups == teams[0], 0]
    team_b_x = pos[groups == teams[1], 0]

    # players are near the left goal if their average x is under halfway, otherwise the right goal
    goal_on_left = np.concatenate([team_a_x, team_b_x]).mean() < L / 2

    # the defending team is the one with a player closest to that goal
    if goal_on_left:
        defending_team = teams[0] if team_a_x.min() < team_b_x.min() else teams[1]
    else:
        defending_team = teams[0] if team_a_x.max() > team_b_x.max() else teams[1]
    return goal_on_left, defending_team


def find_offside_line(pos, groups, teams, goal_on_left, defending_team):
    # refs and keepers standing inside the defending penalty box (16.5 m deep, 40.32 m wide)
    others = (groups != teams[0]) & (groups != teams[1])
    in_box_width = (pos[:, 1] > 13.84) & (pos[:, 1] < 54.16)
    in_box_depth = pos[:, 0] < 16.5 if goal_on_left else pos[:, 0] > L - 16.5
    candidates = others & in_box_width & in_box_depth

    # only the one closest to the goal line counts as the keeper, so a ref in the box doesnt get added as a defender
    keeper_in_others = np.zeros(len(pos), dtype=bool)
    if candidates.any():
        dist_to_goal = pos[:, 0] if goal_on_left else L - pos[:, 0]
        closest = np.where(candidates)[0][np.argmin(dist_to_goal[candidates])]
        keeper_in_others[closest] = True
    defenders = (groups == defending_team) | keeper_in_others

    # how far each defender is from their own goal line, closest first
    dist = np.sort(pos[defenders, 0] if goal_on_left else L - pos[defenders, 0])

    # keeper is found if one was in the other group, or if the closest defender is inside the goal area (5.5 m) where only a keeper stands
    keeper_found = keeper_in_others.any() or dist[0] < 5.5

    # line goes at the second last defender if we found the keeper, otherwise the keeper is off screen behind so it goes at the last defender
    if keeper_found and len(dist) > 1:
        line_dist = dist[1]
    else:
        line_dist = dist[0]

    # turn it back into an x position, and the line can never go past halfway since nobody is offside in their own half
    line_x = line_dist if goal_on_left else L - line_dist
    return min(line_x, L / 2) if goal_on_left else max(line_x, L / 2)


def find_offside_players(pos, groups, teams, goal_on_left, defending_team, line_x):
    # attackers are the team that isnt defending
    attacking_team = teams[1] if defending_team == teams[0] else teams[0]
    is_attacker = groups == attacking_team

    # an attacker is offside if theyre past the line towards the goal, being level with it is onside
    if goal_on_left:
        past_line = pos[:, 0] < line_x
    else:
        past_line = pos[:, 0] > line_x
    return is_attacker & past_line


# defending team in each frame, labelled by hand from the match footage since one frame cant show which goal each team defends
# 58 has no estimated H so its not here
DEFENDING = {
    6: "yellow", 15: "yellow", 59: "dark blue", 65: "yellow", 108: "red",
    112: "red", 116: "white", 117: "white", 121: "red", 127: "black",
    130: "checks", 157: "red", 165: "white", 171: "white",
}

# rough shirt colours in blue, green, red order like opencv
# mexico's green shirts get wiped out by the grass filter so they come out black
COLOURS = {
    "yellow": (0, 200, 220), "dark blue": (80, 40, 30), "red": (40, 40, 180),
    "white": (220, 220, 220), "checks": (140, 140, 190), "black": (0, 0, 0),
}

# folder with the estimated H for each test frame
EST = ROOT / "homography" / "estimated_H"


def load_estimated_H(i):
    # no file means no H was found for this frame
    path = EST / f"{i}.npy"
    return np.load(path) if path.exists() else None


def labelled_defending_team(i, centres, teams):
    # pick whichever of the two team groups has the shirt colour closest to the hand labelled one
    target = np.array(COLOURS[DEFENDING[i]])
    dists = [np.linalg.norm(centres[t] - target) for t in teams]
    return teams[int(np.argmin(dists))]


if __name__ == "__main__":
    for i in DEFENDING:
        H_est = load_estimated_H(i)
        if H_est is None:
            print(f"frame {i}: no H")
            continue

        # pos is where players land with the correct H
        img, boxes, pos, groups, centres, teams = process(TEST / str(i))

        # which goal from where the players are, and who defends it from the hand label
        goal_on_left, _ = find_defending_team(pos, groups, teams)
        defending_team = labelled_defending_team(i, centres, teams)

        # offside line and offside players with the correct H
        line_gt = find_offside_line(pos, groups, teams, goal_on_left, defending_team)
        off_gt = find_offside_players(pos, groups, teams, goal_on_left, defending_team, line_gt)

        # same players and teams placed with the estimated H
        feet = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
        pos_est = apply_H(H_est, feet)
        line_est = find_offside_line(pos_est, groups, teams, goal_on_left, defending_team)
        off_est = find_offside_players(pos_est, groups, teams, goal_on_left, defending_team, line_est)

        # same attacker both times, the one closest to the line with the correct H
        attacking_team = teams[1] if defending_team == teams[0] else teams[0]
        attackers = np.where(groups == attacking_team)[0]

        # distance from each attacker to the line found with the same H, positive means onside
        # positive means onside and negative means offside
        if goal_on_left:
            gap_gt = pos[attackers, 0] - line_gt
            gap_est = pos_est[attackers, 0] - line_est
        else:
            gap_gt = line_gt - pos[attackers, 0]
            gap_est = line_est - pos_est[attackers, 0]
        c = np.argmin(np.abs(gap_gt))

        side_gt = "onside" if gap_gt[c] >= 0 else "offside"
        side_est = "onside" if gap_est[c] >= 0 else "offside"
        print(f"frame {i}: line moved {abs(line_est - line_gt):.2f} m | closest attacker with correct H: {abs(gap_gt[c]):.2f} m {side_gt} | "
            f"same attacker with estimated H: {abs(gap_est[c]):.2f} m {side_est} | flipped {(off_gt != off_est).sum()} | offside {off_gt.sum()}")