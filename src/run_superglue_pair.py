from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


def _import_superglue_modules(project_root: Path):
    repo_root = project_root / "SuperGluePretrainedNetwork"
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from models.matching import Matching  # pylint: disable=import-error
    from models.utils import read_image  # pylint: disable=import-error

    return Matching, read_image


def _draw_matches(
    image0: np.ndarray,
    image1: np.ndarray,
    mkpts0: np.ndarray,
    mkpts1: np.ndarray,
    inlier_mask: np.ndarray,
    inlier_only: bool,
) -> np.ndarray:
    img0 = cv2.cvtColor(image0.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    img1 = cv2.cvtColor(image1.astype(np.uint8), cv2.COLOR_GRAY2BGR)

    h0, w0 = img0.shape[:2]
    h1, w1 = img1.shape[:2]
    out_h = max(h0, h1)
    out_w = w0 + w1
    canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    canvas[:h0, :w0] = img0
    canvas[:h1, w0:w0 + w1] = img1

    for i, (p0, p1) in enumerate(zip(mkpts0, mkpts1)):
        x0, y0 = int(round(p0[0])), int(round(p0[1]))
        x1, y1 = int(round(p1[0] + w0)), int(round(p1[1]))

        is_inlier = bool(inlier_mask[i]) if len(inlier_mask) > i else False
        if inlier_only and not is_inlier:
            continue
        color = (0, 220, 0) if is_inlier else (0, 0, 255)

        cv2.circle(canvas, (x0, y0), 2, color, -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, (x1, y1), 2, color, -1, lineType=cv2.LINE_AA)
        cv2.line(canvas, (x0, y0), (x1, y1), color, 1, lineType=cv2.LINE_AA)

    return canvas


def run_superglue_pair(
    image0_path: Path,
    image1_path: Path,
    output_path: Path,
    superglue_weights: str,
    max_keypoints: int,
    keypoint_threshold: float,
    nms_radius: int,
    sinkhorn_iterations: int,
    match_threshold: float,
    resize: tuple[int, int],
    ransac_thresh: float,
) -> None:
    project_root = Path(__file__).resolve().parents[1]
    Matching, read_image = _import_superglue_modules(project_root)

    device = "cpu"
    torch.set_grad_enabled(False)

    config = {
        "superpoint": {
            "nms_radius": nms_radius,
            "keypoint_threshold": keypoint_threshold,
            "max_keypoints": max_keypoints,
        },
        "superglue": {
            "weights": superglue_weights,
            "sinkhorn_iterations": sinkhorn_iterations,
            "match_threshold": match_threshold,
        },
    }

    matching = Matching(config).eval().to(device)

    image0, inp0, _ = read_image(image0_path, device, list(resize), 0, False)
    image1, inp1, _ = read_image(image1_path, device, list(resize), 0, False)
    if image0 is None or image1 is None or inp0 is None or inp1 is None:
        raise FileNotFoundError("Could not load one or both input images")

    pred = matching({"image0": inp0, "image1": inp1})
    pred = {k: v[0].cpu().numpy() for k, v in pred.items()}

    kpts0 = pred["keypoints0"]
    kpts1 = pred["keypoints1"]
    matches = pred["matches0"]

    valid = matches > -1
    mkpts0 = kpts0[valid]
    mkpts1 = kpts1[matches[valid]]

    inlier_mask = np.zeros((len(mkpts0),), dtype=bool)
    homography = None
    if len(mkpts0) >= 4:
        homography, mask = cv2.findHomography(mkpts0, mkpts1, cv2.RANSAC, ransac_thresh)
        if mask is not None:
            inlier_mask = mask.ravel().astype(bool)

    total_matches = int(len(mkpts0))
    inliers = int(inlier_mask.sum())
    inlier_ratio = float(inliers / max(total_matches, 1))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    vis_all = _draw_matches(
        image0,
        image1,
        mkpts0,
        mkpts1,
        inlier_mask,
        inlier_only=False,
    )
    vis_inliers = _draw_matches(
        image0,
        image1,
        mkpts0,
        mkpts1,
        inlier_mask,
        inlier_only=True,
    )
    cv2.imwrite(str(output_path), vis_all)

    inlier_output_path = output_path.with_name(output_path.stem + "_inliers" + output_path.suffix)
    cv2.imwrite(str(inlier_output_path), vis_inliers)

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
    print(f"Saved all-match visualization: {output_path}")
    print(f"Saved inlier-only visualization: {inlier_output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run pretrained SuperGlue on a single image pair and evaluate homography with RANSAC."
    )
    parser.add_argument("--image0", type=Path, required=True)
    parser.add_argument("--image1", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/outputs/superglue_pair_matches.png"),
    )
    parser.add_argument("--superglue", choices=["indoor", "outdoor"], default="indoor")
    parser.add_argument("--max_keypoints", type=int, default=1024)
    parser.add_argument("--keypoint_threshold", type=float, default=0.005)
    parser.add_argument("--nms_radius", type=int, default=4)
    parser.add_argument("--sinkhorn_iterations", type=int, default=20)
    parser.add_argument("--match_threshold", type=float, default=0.2)
    parser.add_argument("--resize", type=int, nargs=2, default=[640, 480], metavar=("W", "H"))
    parser.add_argument("--ransac_thresh", type=float, default=3.0)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_superglue_pair(
        image0_path=args.image0,
        image1_path=args.image1,
        output_path=args.output,
        superglue_weights=args.superglue,
        max_keypoints=args.max_keypoints,
        keypoint_threshold=args.keypoint_threshold,
        nms_radius=args.nms_radius,
        sinkhorn_iterations=args.sinkhorn_iterations,
        match_threshold=args.match_threshold,
        resize=(args.resize[0], args.resize[1]),
        ransac_thresh=args.ransac_thresh,
    )
