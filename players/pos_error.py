import numpy as np
from run_all import process, TEST, ROOT, apply_H

# folder with the estimated H for each test frame
EST = ROOT / "homography" / "estimated_H"

def load_estimated_H(i):
    # loads the estimated H for frame i, or None if no H was found for it
    path = EST / f"{i}.npy"
    return np.load(path) if path.exists() else None

errors = []
frame_errors = []
failed_frames = 0
players_in_failed_frames = 0
for i in range(1, 187):
    # pos is where players land with the correct H
    img, boxes, pos, groups, centres, teams = process(TEST / str(i))

    # no estimated H for this frame, so every player here counts as a miss
    H_est = load_estimated_H(i)
    if H_est is None:
        failed_frames += 1
        players_in_failed_frames += len(pos)
        continue

    # map the feet with the estimated H
    feet = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
    pos_est = apply_H(H_est, feet)

    # distance in metres between each player's two positions
    err = np.linalg.norm(pos_est - pos, axis=1)
    errors.extend(err)

    # median error of each frame, to count the frames where the estimated H was badly wrong
    frame_errors.append(np.median(err))

errors = np.array(errors)
all_players = len(errors) + players_in_failed_frames

print("failed frames:", failed_frames, "of 186, players in them:", players_in_failed_frames)
print("frames with an H:", len(frame_errors), "players:", len(errors), "median error:", np.median(errors), "mean error:", errors.mean())

# share of all players within each distance, players in failed frames count as not within
for t in [1, 2, 5]:
    print(f"players within {t} m (all frames):", (errors < t).sum() / all_players)

# frames where most players are more than 5 m off
print("bad frames:", (np.array(frame_errors) > 5).sum(), "of", len(frame_errors))

# breakdown of every player, adds up to all players
print("within 1 m:", (errors < 1).sum())
print("1 to 2 m:", ((errors >= 1) & (errors < 2)).sum())
print("2 to 5 m:", ((errors >= 2) & (errors < 5)).sum())
print("more than 5 m:", (errors >= 5).sum())
print("failed frames:", players_in_failed_frames)