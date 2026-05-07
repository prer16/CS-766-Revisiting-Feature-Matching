from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class HomographyMetrics:
    total_matches: int
    inliers: int
    inlier_ratio: float
    mean_reprojection_error: float


def estimate_homography(kpts0: np.ndarray, kpts1: np.ndarray, ransac_thresh: float = 3.0):
    if len(kpts0) < 4 or len(kpts1) < 4:
        return None, None

    H, mask = cv2.findHomography(kpts0, kpts1, cv2.RANSAC, ransac_thresh)
    return H, mask


def reprojection_error(H: np.ndarray, src_pts: np.ndarray, dst_pts: np.ndarray) -> float:
    src_h = cv2.convertPointsToHomogeneous(src_pts).reshape(-1, 3)
    pred = (H @ src_h.T).T
    pred = pred[:, :2] / pred[:, 2:3]
    err = np.linalg.norm(pred - dst_pts, axis=1)
    return float(np.mean(err))


def evaluate(kpts0: np.ndarray, kpts1: np.ndarray, ransac_thresh: float = 3.0) -> HomographyMetrics:
    H, mask = estimate_homography(kpts0, kpts1, ransac_thresh)
    total = int(len(kpts0))

    if H is None or mask is None:
        return HomographyMetrics(total, 0, 0.0, float("inf"))

    inlier_mask = mask.ravel().astype(bool)
    inliers = int(inlier_mask.sum())
    ratio = float(inliers / max(total, 1))

    err = reprojection_error(H, kpts0[inlier_mask], kpts1[inlier_mask]) if inliers else float("inf")

    return HomographyMetrics(total, inliers, ratio, err)
