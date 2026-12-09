import numpy as np
from run_all import process, TEST
from pitch import load_H, apply_H

# folder with sanjana's H for each test frame, for now we use the correct H here to test it
EST = TEST

def load_estimated_H(i):
    # for now load the correct H, later change this to load sanjana's file
    return load_H(str(EST / str(i)))

errors = []
for i in range(1, 187):
    img, boxes, pos, groups, centres, teams = process(TEST / str(i))

    # get the feet points again and map them with the estimated H
    feet = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
    pos_est = apply_H(load_estimated_H(i), feet)

    # distance in metres between where each player lands with the two H's
    errors.extend(np.linalg.norm(pos_est - pos, axis=1))

errors = np.array(errors)
print("players:", len(errors), "mean error:", errors.mean(), "median:", np.median(errors))