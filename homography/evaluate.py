# Score estimated H against the correct H from dataset

# IoU part uses the published code of Chen & Little -> the licence has been included below
# IoU whole follows the definition of Homayounfar et al. -> written in Python so that every H maps IMAGE PIXELS -> PITCH METRES (see pitch.py)

import glob
import os

import cv2
import cv2 as cv #For Chen & Little code block
import numpy as np

from homography.pitch import L, W, YARD, load_H

PX = 10 #10 pixels/m
PITCH = np.array([[0, 0], [L, 0], [L, W], [0, W]], np.float32) #the 4 pitch corners in metres


# ---------------------------------------------------------------------
# IoU part: used from Chen & Little (https://github.com/lood339/SCCvSD) to ensure direct comparison with our results 
# CODE USED: file python/util/iou_util.py, IouUtil.homography_warp and IouUtil.iou_on_template_uot

#BSD 2-Clause License

#Copyright (c) 2019, Jimmy Chen

#All rights reserved.

#Redistribution and use in source and binary forms, with or without
#modification, are permitted provided that the following conditions are met:

#1. Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.

#2. Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.

#THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
#AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
#IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
#DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
#FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
#DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
#SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
#CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
#OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
#OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE. 
class IouUtil:
    @staticmethod
    def homography_warp(h, image, dst_size, background_color):
        """
        :param h:
        :param image:
        :param dst_size:
        :param background_color:
        :return:
        """
        assert h.shape == (3, 3)
        im_dst = cv.warpPerspective(image, h, dst_size, borderMode=cv.BORDER_CONSTANT, borderValue=background_color)
        return im_dst

    @staticmethod
    def iou_on_template_uot(gt_h, pred_h, im_h=720, im_w=1280, template_h=74, template_w=115):
        im = np.ones((im_h, im_w, 3), dtype=np.uint8) * 255
        gt_mask = IouUtil.homography_warp(np.linalg.inv(gt_h), im, (template_w, template_h), (0))
        pred_mask = IouUtil.homography_warp(np.linalg.inv(pred_h), im, (template_w, template_h), (0))

        val_intersection = (gt_mask != 0) * (pred_mask != 0)
        val_union = (gt_mask != 0) + (pred_mask != 0)
        u = float(np.sum(val_union))
        if u <= 0:
            iou = 0
        else:
            iou = 1.0 * np.sum(val_intersection) / u
        return iou

# ---------------------------end of copied from Chen & Little --------------------------------------

#Our H -> x' = H x  (x is pixel in broadcast image -> x' is point on pitch in metres)
#Convert to yards, flip direction: (S H)^-1, with S = metres to yards
def to_template(H):
    return np.linalg.inv(np.diag([1 / YARD, 1 / YARD, 1.0]) @ H)

#IoU part: how well pitch area seen with our H matches the one seen with the correct H (Chen & Little's code)
def iou_part(H_pred, H_true, img_w, img_h):
    return IouUtil.iou_on_template_uot(to_template(H_true), to_template(H_pred), img_h, img_w)

#Pitch corners -> image with H_pred^-1 -> back to the pitch with H_true: M = H_true H_pred^-1, if both equal M = I and all corners land correct
def iou_whole(H_pred, H_true):
    M = H_true @ np.linalg.inv(H_pred)
    p = np.c_[PITCH, np.ones(4)] @ M.T          #x' = M x for each corner (x, y, 1)

    #Mixed signs in the 3rd number (ie. 3, 4, -4 and 5,4, 2) = a corner went behind the camera, so H is broken
    if not (np.all(p[:, 2] > 0) or np.all(p[:, 2] < 0)):
        return 0.0

    quad = np.float32(p[:, :2] / p[:, 2:3])     #divide by the 3rd number to get pitch point -> (x, y) in metres
    if not cv2.isContourConvex(quad):
        return 0.0                              #twisted shape, broken H

    canvas = np.zeros((int(W * PX), int(L * PX)), np.uint8)       #the real full pitch, 10 px per metre
    cv2.fillConvexPoly(canvas, np.int32(np.clip(quad * PX, -1e5, 1e5)), 1)
    inter = canvas.sum() / PX ** 2                                #|overlap|, in square metres
    union = cv2.contourArea(quad) + L * W - inter                 #|union| = shape + pitch - overlap
    return inter / union if union > 0 else 0.0                    # IoU = |overlap| / |union|

#Every frame of a split in path data/raw/test/1 with file .homographyMatrix has the H's needed to compare to
def frames(split):
    paths = glob.glob(f"data/raw/{split}/*.homographyMatrix")
    stems = [p[: -len(".homographyMatrix")] for p in paths]
    return sorted(stems, key=lambda s: int(os.path.basename(s)))

#Run for all H on every frame of and print results 
def evaluate(method, split="train_val", save_as=None):
    parts, wholes, names = [], [], []
    for stem in frames(split):
        names.append(int(os.path.basename(stem)))  #frame number ie. 35
        img = cv2.imread(stem + ".jpg")
        H_true = load_H(stem)
        H_pred = method(img, stem)
        if H_pred is None:  #failed on this frame 
            parts.append(0.0)
            wholes.append(0.0)
            continue
        h, w = img.shape[:2]
        parts.append(iou_part(H_pred, H_true, w, h))
        wholes.append(iou_whole(H_pred, H_true))
    parts, wholes = np.array(parts), np.array(wholes)
    print(f"{split}: {len(parts)} frames")
    print(f"  IoU part : mean {parts.mean():.3f}  median {np.median(parts):.3f}")
    print(f"  IoU whole: mean {wholes.mean():.3f}  median {np.median(wholes):.3f}")
    if save_as:     #Save every frame's scores so figures.py can plot them without scoring again
        os.makedirs(os.path.dirname(save_as), exist_ok=True)
        table = np.c_[names, parts, wholes]
        np.savetxt(save_as, table, fmt=["%d", "%.4f", "%.4f"], delimiter=",", header="frame,iou_part,iou_whole", comments="")
        print(f"  saved {save_as}")
    return parts, wholes

if __name__ == "__main__":
    #Check 1: the correct H against itself -> give exactly 1.0 IOU
    evaluate(lambda img, stem: load_H(stem))

    # Check 2: an H that is 1 metre off along the length must give less than 1.0
    shift = np.array([[1, 0, 1], [0, 1, 0], [0, 0, 1]], float)
    evaluate(lambda img, stem: shift @ load_H(stem))

    # Score estimate_H on every training frame and save each frame's scores.
    #evaluate(lambda img, stem: estimate_H(img), "train_val", save_as="results/train_val_scores.csv")
