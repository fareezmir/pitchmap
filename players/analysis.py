import numpy as np
from run_all import process, TEST, ROOT
from pitch import load_H, apply_H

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
    # people in the other group who are inside the defending penalty box (16.5 m deep, 40.32 m wide)
    others = (groups != teams[0]) & (groups != teams[1])
    in_box_width = (pos[:, 1] > 13.84) & (pos[:, 1] < 54.16)
    in_box_depth = pos[:, 0] < 16.5 if goal_on_left else pos[:, 0] > L - 16.5
    candidates = others & in_box_width & in_box_depth

    # only the one closest to the goal line counts as the keeper, so a ref in the box is not added
    keeper_in_others = np.zeros(len(pos), dtype=bool)
    if candidates.any():
        dist_to_goal = pos[:, 0] if goal_on_left else L - pos[:, 0]
        closest = np.where(candidates)[0][np.argmin(dist_to_goal[candidates])]
        keeper_in_others[closest] = True
    defenders = (groups == defending_team) | keeper_in_others

    # how far each defender is from their goal line, closest first
    dist = np.sort(pos[defenders, 0] if goal_on_left else L - pos[defenders, 0])

    # keeper found if one was in others, or if the closest defender is inside the goal area (5.5 m)
    keeper_found = keeper_in_others.any() or dist[0] < 5.5

    # second-last defender if the keeper was found, otherwise the last defender
    if keeper_found and len(dist) > 1:
        line_dist = dist[1]
    else:
        line_dist = dist[0]

    # back to an x position, and the line can never go past halfway
    line_x = line_dist if goal_on_left else L - line_dist
    return min(line_x, L / 2) if goal_on_left else max(line_x, L / 2)


def find_offside_players(pos, groups, teams, goal_on_left, defending_team, line_x):
    # attackers are the other team
    attacking_team = teams[1] if defending_team == teams[0] else teams[0]
    is_attacker = groups == attacking_team

    # offside if past the line towards the defending goal, level is onside
    if goal_on_left:
        past_line = pos[:, 0] < line_x
    else:
        past_line = pos[:, 0] > line_x
    return is_attacker & past_line


# the 15 test frames where the defending goal area is in view
FRAMES = [6, 15, 58, 59, 65, 108, 112, 116, 117, 121, 127, 130, 157, 165, 171]

# for now this is the correct H again, on the 16th change it to sanjana's files
def load_estimated_H(i):
    return load_H(str(TEST / str(i)))


if __name__ == "__main__":
    for i in FRAMES:
        img, boxes, pos, groups, centres, teams = process(TEST / str(i))

        # offside line with the correct H
        goal_on_left, defending_team = find_defending_team(pos, groups, teams)
        line_gt = find_offside_line(pos, groups, teams, goal_on_left, defending_team)
        off_gt = find_offside_players(pos, groups, teams, goal_on_left, defending_team, line_gt)

        # same players and teams, placed with the estimated H
        feet = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
        pos_est = apply_H(load_estimated_H(i), feet)
        line_est = find_offside_line(pos_est, groups, teams, goal_on_left, defending_team)
        off_est = find_offside_players(pos_est, groups, teams, goal_on_left, defending_team, line_est)

        # how far the line moved, and how many attackers switched between onside and offside
        print(f"frame {i}: line moved {abs(line_est - line_gt):.2f} m, calls flipped {(off_gt != off_est).sum()}")