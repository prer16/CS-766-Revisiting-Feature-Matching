from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


def import_superpoint(project_root: Path):
    repo_root = project_root / "SuperGluePretrainedNetwork"
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from models.superpoint import SuperPoint  # pylint: disable=import-error
    from models.utils import read_image  # pylint: disable=import-error

    return SuperPoint, read_image


def compute_mean_reprojection_error(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    homography: np.ndarray,
    inlier_mask: np.ndarray | None = None,
) -> float:
    if src_pts.size == 0 or dst_pts.size == 0:
        return float("nan")

    if inlier_mask is not None and len(inlier_mask) == len(src_pts):
        keep = inlier_mask.astype(bool)
        src_pts = src_pts[keep]
        dst_pts = dst_pts[keep]

    if src_pts.size == 0 or dst_pts.size == 0:
        return float("nan")

    src_h = cv2.convertPointsToHomogeneous(src_pts.reshape(-1, 1, 2)).reshape(-1, 3)
    proj = (homography @ src_h.T).T
    valid = np.abs(proj[:, 2]) > 1e-12
    if not np.any(valid):
        return float("nan")

    proj = proj[valid]
    dst_pts = dst_pts[valid]
    proj_xy = proj[:, :2] / proj[:, 2:3]
    return float(np.mean(np.linalg.norm(proj_xy - dst_pts, axis=1)))


def run_superpoint_nn_pair(
    image0_path: Path,
    image1_path: Path,
    output_path: Path,
    max_keypoints: int,
    keypoint_threshold: float,
    nms_radius: int,
    ratio_thresh: float,
    resize: tuple[int, int],
    ransac_thresh: float,
) -> None:
    project_root = Path(__file__).resolve().parents[1]
    SuperPoint, read_image = import_superpoint(project_root)

    torch.set_grad_enabled(False)
    extractor = SuperPoint(
        {
            "nms_radius": nms_radius,
            "keypoint_threshold": keypoint_threshold,
            "max_keypoints": max_keypoints,
        }
    ).eval().to("cpu")

    image0, inp0, _ = read_image(image0_path, "cpu", list(resize), 0, False)
    image1, inp1, _ = read_image(image1_path, "cpu", list(resize), 0, False)
    if image0 is None or image1 is None or inp0 is None or inp1 is None:
        raise FileNotFoundError("Could not load one or both input images")

    pred0 = extractor({"image": inp0})
    pred1 = extractor({"image": inp1})

    kpts0 = pred0["keypoints"][0].detach().cpu().numpy()
    kpts1 = pred1["keypoints"][0].detach().cpu().numpy()
    desc0 = pred0["descriptors"][0].detach().cpu().numpy().T.astype(np.float32)
    desc1 = pred1["descriptors"][0].detach().cpu().numpy().T.astype(np.float32)
    keypoints0 = [cv2.KeyPoint(float(x), float(y), 1) for x, y in kpts0]
    keypoints1 = [cv2.KeyPoint(float(x), float(y), 1) for x, y in kpts1]

    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    knn = bf.knnMatch(desc0, desc1, k=2)

    ratio_matches = []
    for pair in knn:
        if len(pair) != 2:
            continue
        m, n = pair
        if m.distance < ratio_thresh * n.distance:
            ratio_matches.append(m)

    homography = None
    inlier_mask = np.zeros((len(ratio_matches),), dtype=bool)
    if len(ratio_matches) >= 4:
        pts0 = np.float32([kpts0[m.queryIdx] for m in ratio_matches]).reshape(-1, 1, 2)
        pts1 = np.float32([kpts1[m.trainIdx] for m in ratio_matches]).reshape(-1, 1, 2)
        homography, mask = cv2.findHomography(pts0, pts1, cv2.RANSAC, ransac_thresh)
        if mask is not None:
            inlier_mask = mask.ravel().astype(bool)

    inlier_matches = [m for m, keep in zip(ratio_matches, inlier_mask) if keep]
    total_matches = int(len(ratio_matches))
    inliers = int(inlier_mask.sum())
    inlier_ratio = float(inliers / max(total_matches, 1))

    vis = cv2.drawMatches(
        cv2.cvtColor(image0.astype(np.uint8), cv2.COLOR_GRAY2BGR),
        keypoints0,
        cv2.cvtColor(image1.astype(np.uint8), cv2.COLOR_GRAY2BGR),
        keypoints1,
        inlier_matches,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), vis)

    print(f"Image pair name: {image0_path.name} -> {image1_path.name}")
    print(f"Total matches: {total_matches}")
    print(f"Inliers after RANSAC: {inliers}")
    print(f"Inlier ratio: {inlier_ratio:.4f}")
    print(f"Homography success/failure: {'success' if homography is not None else 'failure'}")
    if homography is not None:
        print("Homography matrix:")
        print(homography)
    if homography is not None:
        print(f"Mean reprojection error: {compute_mean_reprojection_error(pts0[:, 0, :], pts1[:, 0, :], homography, inlier_mask):.6f}")
    print(f"Saved visualization: {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run pretrained SuperPoint + NN matching on one image pair.")
    parser.add_argument("--image0", type=Path, required=True)
    parser.add_argument("--image1", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/outputs/superpoint_nn_matches.png"))
    parser.add_argument("--max_keypoints", type=int, default=1024)
    parser.add_argument("--keypoint_threshold", type=float, default=0.005)
    parser.add_argument("--nms_radius", type=int, default=4)
    parser.add_argument("--ratio_thresh", type=float, default=0.75)
    parser.add_argument("--resize", type=int, nargs=2, default=[640, 480], metavar=("W", "H"))
    parser.add_argument("--ransac_thresh", type=float, default=3.0)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_superpoint_nn_pair(
        image0_path=args.image0,
        image1_path=args.image1,
        output_path=args.output,
        max_keypoints=args.max_keypoints,
        keypoint_threshold=args.keypoint_threshold,
        nms_radius=args.nms_radius,
        ratio_thresh=args.ratio_thresh,
        resize=(args.resize[0], args.resize[1]),
        ransac_thresh=args.ransac_thresh,
    )
