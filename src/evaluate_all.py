from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


def compute_mean_reprojection_error(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    homography: np.ndarray,
    inlier_mask: np.ndarray | None = None,
) -> float:
    if src_pts.size == 0 or dst_pts.size == 0:
        return float("nan")

    src = src_pts
    dst = dst_pts
    if inlier_mask is not None and len(inlier_mask) == len(src_pts):
        keep = inlier_mask.astype(bool)
        src = src_pts[keep]
        dst = dst_pts[keep]

    if src.size == 0 or dst.size == 0:
        return float("nan")

    src_h = cv2.convertPointsToHomogeneous(src.reshape(-1, 1, 2)).reshape(-1, 3)
    proj = (homography @ src_h.T).T
    valid = np.abs(proj[:, 2]) > 1e-12
    if not np.any(valid):
        return float("nan")

    proj = proj[valid]
    dst_valid = dst[valid]
    proj_xy = proj[:, :2] / proj[:, 2:3]
    err = np.linalg.norm(proj_xy - dst_valid, axis=1)
    return float(np.mean(err)) if err.size > 0 else float("nan")


def draw_superglue_matches(
    image0: np.ndarray,
    image1: np.ndarray,
    mkpts0: np.ndarray,
    mkpts1: np.ndarray,
    inlier_mask: np.ndarray,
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
        color = (0, 220, 0) if is_inlier else (0, 0, 255)

        cv2.circle(canvas, (x0, y0), 2, color, -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, (x1, y1), 2, color, -1, lineType=cv2.LINE_AA)
        cv2.line(canvas, (x0, y0), (x1, y1), color, 1, lineType=cv2.LINE_AA)

    return canvas


def save_warp_alignment(
    image0_gray: np.ndarray,
    image1_gray: np.ndarray,
    homography: np.ndarray,
    out_path: Path,
) -> None:
    h1, w1 = image1_gray.shape[:2]
    warped0 = cv2.warpPerspective(image0_gray, homography, (w1, h1))
    warped_bgr = cv2.cvtColor(warped0.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    target_bgr = cv2.cvtColor(image1_gray.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    blend = cv2.addWeighted(target_bgr, 0.5, warped_bgr, 0.5, 0.0)
    cv2.imwrite(str(out_path), blend)


def load_pairs(pairs_file: Path, max_pairs: int) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    with pairs_file.open("r", encoding="utf-8") as f:
        for line in f:
            tokens = line.strip().split()
            if len(tokens) < 2:
                continue
            pairs.append((tokens[0], tokens[1]))

    if max_pairs > -1:
        return pairs[:max_pairs]
    return pairs


def cap_sift_features(
    keypoints: list[cv2.KeyPoint],
    descriptors: np.ndarray,
    max_features: int,
) -> tuple[list[cv2.KeyPoint], np.ndarray]:
    if descriptors is None or len(keypoints) == 0:
        return keypoints, descriptors
    if len(keypoints) <= max_features:
        return keypoints, descriptors

    responses = np.array([kp.response for kp in keypoints], dtype=np.float32)
    keep_idx = np.argsort(-responses)[:max_features]
    keypoints_out = [keypoints[int(i)] for i in keep_idx]
    descriptors_out = descriptors[keep_idx]
    return keypoints_out, descriptors_out


def sift_metrics(
    image0_path: Path,
    image1_path: Path,
    ratio_thresh: float,
    ransac_thresh: float,
    visuals_dir: Path | None = None,
    save_warped: bool = False,
) -> dict[str, object]:
    img0 = cv2.imread(str(image0_path), cv2.IMREAD_GRAYSCALE)
    img1 = cv2.imread(str(image1_path), cv2.IMREAD_GRAYSCALE)
    if img0 is None or img1 is None:
        return {
            "raw_match_count": 0,
            "total_matches": 0,
            "inliers": 0,
            "inlier_ratio": 0.0,
            "homography_success": False,
            "mean_reprojection_error": float("nan"),
        }

    sift = cv2.SIFT_create()
    kpts0, desc0 = sift.detectAndCompute(img0, None)
    kpts1, desc1 = sift.detectAndCompute(img1, None)
    if desc0 is None or desc1 is None:
        return {
            "raw_match_count": 0,
            "total_matches": 0,
            "inliers": 0,
            "inlier_ratio": 0.0,
            "homography_success": False,
            "mean_reprojection_error": float("nan"),
        }

    # BFMatcher KNN can fail for extremely large descriptor sets; keep strongest features.
    max_sift_features = 50000
    kpts0, desc0 = cap_sift_features(kpts0, desc0, max_sift_features)
    kpts1, desc1 = cap_sift_features(kpts1, desc1, max_sift_features)

    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    try:
        knn = bf.knnMatch(desc0, desc1, k=2)
    except cv2.error as exc:
        print(f"Warning: SIFT knnMatch failed for {image0_path.name} vs {image1_path.name}: {exc}")
        return {
            "raw_match_count": 0,
            "total_matches": 0,
            "inliers": 0,
            "inlier_ratio": 0.0,
            "homography_success": False,
            "mean_reprojection_error": float("nan"),
        }

    ratio_matches = []
    for pair in knn:
        if len(pair) != 2:
            continue
        m, n = pair
        if m.distance < ratio_thresh * n.distance:
            ratio_matches.append(m)

    inliers = 0
    mean_reprojection_error = float("nan")
    homography = None
    inlier_flags = np.zeros((len(ratio_matches),), dtype=bool)
    homography_success = False
    if len(ratio_matches) >= 4:
        pts0 = np.float32([kpts0[m.queryIdx].pt for m in ratio_matches]).reshape(-1, 1, 2)
        pts1 = np.float32([kpts1[m.trainIdx].pt for m in ratio_matches]).reshape(-1, 1, 2)
        homography, inlier_mask = cv2.findHomography(pts0, pts1, cv2.RANSAC, ransac_thresh)
        homography_success = homography is not None
        if inlier_mask is not None:
            inlier_flags = inlier_mask.ravel().astype(bool)
            inliers = int(inlier_flags.sum())
    if homography_success:
        pts0 = np.float32([kpts0[m.queryIdx].pt for m in ratio_matches])
        pts1 = np.float32([kpts1[m.trainIdx].pt for m in ratio_matches])
        mean_reprojection_error = compute_mean_reprojection_error(pts0, pts1, homography, inlier_flags)

    if visuals_dir is not None:
        visuals_dir.mkdir(parents=True, exist_ok=True)
        inlier_matches = [m for m, keep in zip(ratio_matches, inlier_flags) if keep]
        vis = cv2.drawMatches(
            img0,
            kpts0,
            img1,
            kpts1,
            inlier_matches,
            None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )
        cv2.imwrite(str(visuals_dir / "sift_matches.png"), vis)

        if save_warped and homography_success:
            save_warp_alignment(img0, img1, homography, visuals_dir / "sift_aligned.png")

    # `total_matches` and `raw_match_count` are intentionally identical here:
    # both represent pre-RANSAC accepted matches (after ratio test).
    total_matches = int(len(ratio_matches))
    raw_match_count = total_matches
    inlier_ratio = float(inliers / max(total_matches, 1))

    return {
        "raw_match_count": raw_match_count,
        "total_matches": total_matches,
        "inliers": inliers,
        "inlier_ratio": inlier_ratio,
        "homography_success": homography_success,
        "mean_reprojection_error": mean_reprojection_error,
    }


def import_superglue_modules(project_root: Path):
    repo_root = project_root / "SuperGluePretrainedNetwork"
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from models.matching import Matching  # pylint: disable=import-error
    from models.superpoint import SuperPoint  # pylint: disable=import-error
    from models.utils import read_image  # pylint: disable=import-error

    return Matching, SuperPoint, read_image


def build_superglue_matcher(
    project_root: Path,
    superglue_weights: str,
    max_keypoints: int,
    keypoint_threshold: float,
    nms_radius: int,
    sinkhorn_iterations: int,
    match_threshold: float,
):
    Matching, _, read_image = import_superglue_modules(project_root)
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
    matching = Matching(config).eval().to("cpu")
    return matching, read_image


def build_superpoint_extractor(
    project_root: Path,
    max_keypoints: int,
    keypoint_threshold: float,
    nms_radius: int,
):
    _, SuperPoint, read_image = import_superglue_modules(project_root)
    config = {
        "nms_radius": nms_radius,
        "keypoint_threshold": keypoint_threshold,
        "max_keypoints": max_keypoints,
    }
    extractor = SuperPoint(config).eval().to("cpu")
    return extractor, read_image


def superpoint_nn_metrics(
    extractor,
    read_image,
    image0_path: Path,
    image1_path: Path,
    ratio_thresh: float,
    ransac_thresh: float,
    resize: tuple[int, int],
    visuals_dir: Path | None = None,
    save_warped: bool = False,
) -> dict[str, object]:
    image0, inp0, _ = read_image(image0_path, "cpu", list(resize), 0, False)
    image1, inp1, _ = read_image(image1_path, "cpu", list(resize), 0, False)
    if image0 is None or image1 is None or inp0 is None or inp1 is None:
        return {
            "raw_match_count": 0,
            "total_matches": 0,
            "inliers": 0,
            "inlier_ratio": 0.0,
            "homography_success": False,
            "mean_reprojection_error": float("nan"),
        }

    pred0 = extractor({"image": inp0})
    pred1 = extractor({"image": inp1})

    kpts0 = pred0["keypoints"][0].detach().cpu().numpy()
    kpts1 = pred1["keypoints"][0].detach().cpu().numpy()
    desc0 = pred0["descriptors"][0].detach().cpu().numpy().T
    desc1 = pred1["descriptors"][0].detach().cpu().numpy().T
    keypoints0 = [cv2.KeyPoint(float(x), float(y), 1) for x, y in kpts0]
    keypoints1 = [cv2.KeyPoint(float(x), float(y), 1) for x, y in kpts1]

    if len(kpts0) == 0 or len(kpts1) == 0:
        return {
            "raw_match_count": 0,
            "total_matches": 0,
            "inliers": 0,
            "inlier_ratio": 0.0,
            "homography_success": False,
            "mean_reprojection_error": float("nan"),
        }

    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    try:
        knn = bf.knnMatch(desc0.astype(np.float32), desc1.astype(np.float32), k=2)
    except cv2.error as exc:
        print(f"Warning: SuperPoint knnMatch failed for {image0_path.name} vs {image1_path.name}: {exc}")
        return {
            "raw_match_count": 0,
            "total_matches": 0,
            "inliers": 0,
            "inlier_ratio": 0.0,
            "homography_success": False,
            "mean_reprojection_error": float("nan"),
        }

    ratio_matches = []
    for pair in knn:
        if len(pair) != 2:
            continue
        m, n = pair
        if m.distance < ratio_thresh * n.distance:
            ratio_matches.append(m)

    inliers = 0
    mean_reprojection_error = float("nan")
    homography = None
    inlier_flags = np.zeros((len(ratio_matches),), dtype=bool)
    homography_success = False
    if len(ratio_matches) >= 4:
        pts0 = np.float32([kpts0[m.queryIdx] for m in ratio_matches]).reshape(-1, 1, 2)
        pts1 = np.float32([kpts1[m.trainIdx] for m in ratio_matches]).reshape(-1, 1, 2)
        homography, inlier_mask = cv2.findHomography(pts0, pts1, cv2.RANSAC, ransac_thresh)
        homography_success = homography is not None
        if inlier_mask is not None:
            inlier_flags = inlier_mask.ravel().astype(bool)
            inliers = int(inlier_flags.sum())
    if homography_success:
        pts0 = np.float32([kpts0[m.queryIdx] for m in ratio_matches])
        pts1 = np.float32([kpts1[m.trainIdx] for m in ratio_matches])
        mean_reprojection_error = compute_mean_reprojection_error(pts0, pts1, homography, inlier_flags)

    if visuals_dir is not None:
        visuals_dir.mkdir(parents=True, exist_ok=True)
        inlier_matches = [m for m, keep in zip(ratio_matches, inlier_flags) if keep]
        vis = cv2.drawMatches(
            cv2.cvtColor(image0.astype(np.uint8), cv2.COLOR_GRAY2BGR),
            keypoints0,
            cv2.cvtColor(image1.astype(np.uint8), cv2.COLOR_GRAY2BGR),
            keypoints1,
            inlier_matches,
            None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )
        cv2.imwrite(str(visuals_dir / "superpoint_nn_matches.png"), vis)

        if save_warped and homography_success:
            save_warp_alignment(image0, image1, homography, visuals_dir / "superpoint_nn_aligned.png")

    total_matches = int(len(ratio_matches))
    raw_match_count = total_matches
    inlier_ratio = float(inliers / max(total_matches, 1))

    return {
        "raw_match_count": raw_match_count,
        "total_matches": total_matches,
        "inliers": inliers,
        "inlier_ratio": inlier_ratio,
        "homography_success": homography_success,
        "mean_reprojection_error": mean_reprojection_error,
    }


def superglue_metrics(
    matching,
    read_image,
    image0_path: Path,
    image1_path: Path,
    resize: tuple[int, int],
    ransac_thresh: float,
    visuals_dir: Path | None = None,
    save_warped: bool = False,
) -> dict[str, object]:
    image0, inp0, _ = read_image(image0_path, "cpu", list(resize), 0, False)
    image1, inp1, _ = read_image(image1_path, "cpu", list(resize), 0, False)
    if image0 is None or image1 is None or inp0 is None or inp1 is None:
        return {
            "raw_match_count": 0,
            "total_matches": 0,
            "inliers": 0,
            "inlier_ratio": 0.0,
            "homography_success": False,
            "mean_reprojection_error": float("nan"),
        }

    pred = matching({"image0": inp0, "image1": inp1})
    pred = {k: v[0].cpu().numpy() for k, v in pred.items()}

    kpts0 = pred["keypoints0"]
    kpts1 = pred["keypoints1"]
    matches = pred["matches0"]

    valid = matches > -1
    mkpts0 = kpts0[valid]
    mkpts1 = kpts1[matches[valid]]

    inliers = 0
    mean_reprojection_error = float("nan")
    homography = None
    inlier_mask = np.zeros((len(mkpts0),), dtype=bool)
    homography_success = False
    if len(mkpts0) >= 4:
        homography, inlier_mask = cv2.findHomography(mkpts0, mkpts1, cv2.RANSAC, ransac_thresh)
        homography_success = homography is not None
        if inlier_mask is not None:
            inlier_mask = inlier_mask.ravel().astype(bool)
            inliers = int(inlier_mask.sum())
    if homography_success:
        mean_reprojection_error = compute_mean_reprojection_error(mkpts0, mkpts1, homography, inlier_mask)

    if visuals_dir is not None:
        visuals_dir.mkdir(parents=True, exist_ok=True)
        vis = draw_superglue_matches(image0, image1, mkpts0, mkpts1, inlier_mask)
        cv2.imwrite(str(visuals_dir / "superglue_matches.png"), vis)

        if save_warped and homography_success:
            save_warp_alignment(image0, image1, homography, visuals_dir / "superglue_aligned.png")

    # `total_matches` and `raw_match_count` are intentionally identical here:
    # both represent pre-RANSAC accepted matches from SuperGlue.
    total_matches = int(len(mkpts0))
    raw_match_count = total_matches
    inlier_ratio = float(inliers / max(total_matches, 1))

    return {
        "raw_match_count": raw_match_count,
        "total_matches": total_matches,
        "inliers": inliers,
        "inlier_ratio": inlier_ratio,
        "homography_success": homography_success,
        "mean_reprojection_error": mean_reprojection_error,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate SIFT and SuperGlue on all listed image pairs and save metrics to CSV."
    )
    parser.add_argument(
        "--pairs_file",
        type=Path,
        default=Path("SuperGluePretrainedNetwork/assets/scannet_sample_pairs_with_gt.txt"),
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        default=Path("SuperGluePretrainedNetwork/assets/scannet_sample_images"),
    )
    parser.add_argument("--output_csv", type=Path, default=Path("results/metrics.csv"))
    parser.add_argument("--max_pairs", type=int, default=-1)

    parser.add_argument("--ratio_thresh", type=float, default=0.75)
    parser.add_argument("--ransac_thresh", type=float, default=3.0)

    parser.add_argument("--superglue", choices=["indoor", "outdoor"], default="indoor")
    parser.add_argument("--superpoint_ratio_thresh", type=float, default=0.75)
    parser.add_argument("--max_keypoints", type=int, default=1024)
    parser.add_argument("--keypoint_threshold", type=float, default=0.005)
    parser.add_argument("--nms_radius", type=int, default=4)
    parser.add_argument("--sinkhorn_iterations", type=int, default=20)
    parser.add_argument("--match_threshold", type=float, default=0.2)
    parser.add_argument("--resize", type=int, nargs=2, default=[640, 480], metavar=("W", "H"))
    parser.add_argument("--visuals_dir", type=Path, default=Path("results/visuals"))
    parser.add_argument("--save_warped", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]

    pairs_file = (project_root / args.pairs_file).resolve() if not args.pairs_file.is_absolute() else args.pairs_file
    input_dir = (project_root / args.input_dir).resolve() if not args.input_dir.is_absolute() else args.input_dir
    output_csv = (project_root / args.output_csv).resolve() if not args.output_csv.is_absolute() else args.output_csv
    visuals_dir = (project_root / args.visuals_dir).resolve() if not args.visuals_dir.is_absolute() else args.visuals_dir

    if not pairs_file.exists():
        raise FileNotFoundError(f"Pairs file not found: {pairs_file}")
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    pairs = load_pairs(pairs_file, args.max_pairs)
    if not pairs:
        raise RuntimeError("No valid image pairs found")

    torch.set_grad_enabled(False)
    matching, read_image = build_superglue_matcher(
        project_root=project_root,
        superglue_weights=args.superglue,
        max_keypoints=args.max_keypoints,
        keypoint_threshold=args.keypoint_threshold,
        nms_radius=args.nms_radius,
        sinkhorn_iterations=args.sinkhorn_iterations,
        match_threshold=args.match_threshold,
    )
    superpoint_extractor, superpoint_read_image = build_superpoint_extractor(
        project_root=project_root,
        max_keypoints=args.max_keypoints,
        keypoint_threshold=args.keypoint_threshold,
        nms_radius=args.nms_radius,
    )

    rows: list[dict[str, object]] = []
    pair_index_width = max(2, len(str(len(pairs))))
    for idx, (name0, name1) in enumerate(pairs):
        image0_path = input_dir / name0
        image1_path = input_dir / name1
        token0 = Path(name0).with_suffix("").as_posix().replace("/", "__")
        token1 = Path(name1).with_suffix("").as_posix().replace("/", "__")
        pair_id = f"{idx:04d}_{token0}__{token1}"
        pair_visuals_dir = visuals_dir / f"pair_{idx + 1:0{pair_index_width}d}"

        sift = sift_metrics(
            image0_path=image0_path,
            image1_path=image1_path,
            ratio_thresh=args.ratio_thresh,
            ransac_thresh=args.ransac_thresh,
            visuals_dir=pair_visuals_dir,
            save_warped=args.save_warped,
        )
        rows.append(
            {
                "pair_id": pair_id,
                "method": "sift",
                "raw_match_count": sift["raw_match_count"],
                "total_matches": sift["total_matches"],
                "inliers": sift["inliers"],
                "inlier_ratio": f"{float(sift['inlier_ratio']):.6f}",
                "homography_success": bool(sift["homography_success"]),
                "mean_reprojection_error": (
                    f"{float(sift['mean_reprojection_error']):.6f}"
                    if np.isfinite(float(sift["mean_reprojection_error"]))
                    else "nan"
                ),
            }
        )

        superpoint_nn = superpoint_nn_metrics(
            extractor=superpoint_extractor,
            read_image=superpoint_read_image,
            image0_path=image0_path,
            image1_path=image1_path,
            ratio_thresh=args.superpoint_ratio_thresh,
            ransac_thresh=args.ransac_thresh,
            resize=(args.resize[0], args.resize[1]),
            visuals_dir=pair_visuals_dir,
            save_warped=args.save_warped,
        )
        rows.append(
            {
                "pair_id": pair_id,
                "method": "superpoint_nn",
                "raw_match_count": superpoint_nn["raw_match_count"],
                "total_matches": superpoint_nn["total_matches"],
                "inliers": superpoint_nn["inliers"],
                "inlier_ratio": f"{float(superpoint_nn['inlier_ratio']):.6f}",
                "homography_success": bool(superpoint_nn["homography_success"]),
                "mean_reprojection_error": (
                    f"{float(superpoint_nn['mean_reprojection_error']):.6f}"
                    if np.isfinite(float(superpoint_nn["mean_reprojection_error"]))
                    else "nan"
                ),
            }
        )

        sg = superglue_metrics(
            matching=matching,
            read_image=read_image,
            image0_path=image0_path,
            image1_path=image1_path,
            resize=(args.resize[0], args.resize[1]),
            ransac_thresh=args.ransac_thresh,
            visuals_dir=pair_visuals_dir,
            save_warped=args.save_warped,
        )
        rows.append(
            {
                "pair_id": pair_id,
                "method": "superglue",
                "raw_match_count": sg["raw_match_count"],
                "total_matches": sg["total_matches"],
                "inliers": sg["inliers"],
                "inlier_ratio": f"{float(sg['inlier_ratio']):.6f}",
                "homography_success": bool(sg["homography_success"]),
                "mean_reprojection_error": (
                    f"{float(sg['mean_reprojection_error']):.6f}"
                    if np.isfinite(float(sg["mean_reprojection_error"]))
                    else "nan"
                ),
            }
        )

        if (idx + 1) % 10 == 0 or (idx + 1) == len(pairs):
            print(f"Processed {idx + 1}/{len(pairs)} pairs")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "pair_id",
                "method",
                "raw_match_count",
                "total_matches",
                "inliers",
                "inlier_ratio",
                "homography_success",
                "mean_reprojection_error",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved metrics CSV: {output_csv}")
    print(f"Rows written: {len(rows)}")
    print(f"Saved pair visualizations under: {visuals_dir}")


if __name__ == "__main__":
    main()
