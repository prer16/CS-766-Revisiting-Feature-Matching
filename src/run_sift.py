from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def run_sift_match(
    image0_path: Path,
    image1_path: Path,
    out_path: Path,
    ratio_thresh: float,
    ransac_thresh: float,
) -> None:
    img0 = cv2.imread(str(image0_path), cv2.IMREAD_GRAYSCALE)
    img1 = cv2.imread(str(image1_path), cv2.IMREAD_GRAYSCALE)
    if img0 is None or img1 is None:
        raise FileNotFoundError("Could not load one or both input images")

    sift = cv2.SIFT_create()
    kpts0, desc0 = sift.detectAndCompute(img0, None)
    kpts1, desc1 = sift.detectAndCompute(img1, None)
    if desc0 is None or desc1 is None:
        raise RuntimeError("Could not compute SIFT descriptors for one or both images")

    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    knn = bf.knnMatch(desc0, desc1, k=2)

    ratio_matches = []
    for pair in knn:
        if len(pair) != 2:
            continue
        m, n = pair
        if m.distance < ratio_thresh * n.distance:
            ratio_matches.append(m)

    inlier_matches = []
    homography = None
    if len(ratio_matches) >= 4:
        pts0 = np.float32([kpts0[m.queryIdx].pt for m in ratio_matches]).reshape(-1, 1, 2)
        pts1 = np.float32([kpts1[m.trainIdx].pt for m in ratio_matches]).reshape(-1, 1, 2)
        homography, inlier_mask = cv2.findHomography(pts0, pts1, cv2.RANSAC, ransac_thresh)
        if inlier_mask is not None:
            inlier_flags = inlier_mask.ravel().astype(bool)
            inlier_matches = [m for m, keep in zip(ratio_matches, inlier_flags) if keep]

    vis_ratio = cv2.drawMatches(
        img0,
        kpts0,
        img1,
        kpts1,
        ratio_matches,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    vis_inliers = cv2.drawMatches(
        img0,
        kpts0,
        img1,
        kpts1,
        inlier_matches,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis_inliers)
    cv2.imwrite(str(out_path.with_name(out_path.stem + "_ratio" + out_path.suffix)), vis_ratio)

    total_matches = int(len(ratio_matches))
    inliers = int(len(inlier_matches))
    inlier_ratio = float(inliers / max(total_matches, 1))
    homography_success = homography is not None

    pair_name = f"{image0_path.name} -> {image1_path.name}"
    print(f"Image pair name: {pair_name}")
    print(f"Total matches: {total_matches}")
    print(f"Inliers after RANSAC: {inliers}")
    print(f"Inlier ratio: {inlier_ratio:.4f}")
    print(f"Homography success/failure: {'success' if homography_success else 'failure'}")
    if homography_success:
        print("Homography matrix:")
        print(homography)

    plt.figure(figsize=(12, 6))
    plt.imshow(cv2.cvtColor(vis_inliers, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.title("SIFT + NN + Ratio Test + RANSAC Inliers")
    plt.tight_layout()
    plt.savefig(out_path.with_suffix(".pdf"), dpi=150)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image0", type=Path, required=True)
    parser.add_argument("--image1", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/outputs/sift_matches.png"),
    )
    parser.add_argument("--ratio_thresh", type=float, default=0.75)
    parser.add_argument("--ransac_thresh", type=float, default=3.0)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_sift_match(
        args.image0,
        args.image1,
        args.output,
        ratio_thresh=args.ratio_thresh,
        ransac_thresh=args.ransac_thresh,
    )
