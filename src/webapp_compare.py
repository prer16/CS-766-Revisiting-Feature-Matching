from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch


def setup_superglue_imports(project_root: Path):
    repo_root = project_root / "SuperGluePretrainedNetwork"
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from models.matching import Matching  # pylint: disable=import-error
    from models.superpoint import SuperPoint  # pylint: disable=import-error
    from models.utils import frame2tensor  # pylint: disable=import-error

    return Matching, SuperPoint, frame2tensor


def resize_gray(image_bgr: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA).astype(np.float32)


def compute_reprojection_error(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    H: np.ndarray,
    inlier_mask: np.ndarray | None,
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
    proj = (H @ src_h.T).T
    valid = np.abs(proj[:, 2]) > 1e-12
    if not np.any(valid):
        return float("nan")

    proj = proj[valid]
    dst = dst_pts[valid]
    proj_xy = proj[:, :2] / proj[:, 2:3]
    return float(np.mean(np.linalg.norm(proj_xy - dst, axis=1)))


def draw_custom_matches(
    img0_gray: np.ndarray,
    img1_gray: np.ndarray,
    pts0: np.ndarray,
    pts1: np.ndarray,
    inlier_mask: np.ndarray,
) -> np.ndarray:
    img0 = cv2.cvtColor(img0_gray.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    img1 = cv2.cvtColor(img1_gray.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    h0, w0 = img0.shape[:2]
    h1, w1 = img1.shape[:2]

    canvas = np.zeros((max(h0, h1), w0 + w1, 3), dtype=np.uint8)
    canvas[:h0, :w0] = img0
    canvas[:h1, w0:w0 + w1] = img1

    for i, (p0, p1) in enumerate(zip(pts0, pts1)):
        x0, y0 = int(round(p0[0])), int(round(p0[1]))
        x1, y1 = int(round(p1[0] + w0)), int(round(p1[1]))
        is_inlier = bool(inlier_mask[i]) if len(inlier_mask) > i else False
        color = (0, 220, 0) if is_inlier else (0, 0, 255)
        cv2.circle(canvas, (x0, y0), 2, color, -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, (x1, y1), 2, color, -1, lineType=cv2.LINE_AA)
        cv2.line(canvas, (x0, y0), (x1, y1), color, 1, lineType=cv2.LINE_AA)

    return canvas


def warp_overlay(img0_gray: np.ndarray, img1_gray: np.ndarray, H: np.ndarray) -> np.ndarray:
    h1, w1 = img1_gray.shape[:2]
    warped = cv2.warpPerspective(img0_gray, H, (w1, h1))
    warped_bgr = cv2.cvtColor(warped.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    target_bgr = cv2.cvtColor(img1_gray.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    return cv2.addWeighted(target_bgr, 0.5, warped_bgr, 0.5, 0.0)


@st.cache_resource(show_spinner=False)
def load_models(
    project_root_str: str,
    max_keypoints: int,
    keypoint_threshold: float,
    nms_radius: int,
    superglue_weights: str,
    sinkhorn_iterations: int,
    match_threshold: float,
):
    project_root = Path(project_root_str)
    Matching, SuperPoint, frame2tensor = setup_superglue_imports(project_root)

    torch.set_grad_enabled(False)
    sp_config = {
        "nms_radius": nms_radius,
        "keypoint_threshold": keypoint_threshold,
        "max_keypoints": max_keypoints,
    }
    sg_config = {
        "superpoint": sp_config,
        "superglue": {
            "weights": superglue_weights,
            "sinkhorn_iterations": sinkhorn_iterations,
            "match_threshold": match_threshold,
        },
    }

    superpoint = SuperPoint(sp_config).eval().to("cpu")
    matching = Matching(sg_config).eval().to("cpu")
    return superpoint, matching, frame2tensor


def run_sift(
    img0_gray: np.ndarray,
    img1_gray: np.ndarray,
    ratio_thresh: float,
    ransac_thresh: float,
):
    sift = cv2.SIFT_create()
    kpts0, desc0 = sift.detectAndCompute(img0_gray.astype(np.uint8), None)
    kpts1, desc1 = sift.detectAndCompute(img1_gray.astype(np.uint8), None)

    if desc0 is None or desc1 is None:
        return {
            "method": "sift",
            "raw_match_count": 0,
            "total_matches": 0,
            "inliers": 0,
            "inlier_ratio": 0.0,
            "homography_success": False,
            "mean_reprojection_error": float("nan"),
            "keypoints_img0": cv2.cvtColor(img0_gray.astype(np.uint8), cv2.COLOR_GRAY2BGR),
            "keypoints_img1": cv2.cvtColor(img1_gray.astype(np.uint8), cv2.COLOR_GRAY2BGR),
            "matches": cv2.cvtColor(img0_gray.astype(np.uint8), cv2.COLOR_GRAY2BGR),
            "aligned": None,
        }

    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    knn = bf.knnMatch(desc0, desc1, k=2)
    ratio_matches = []
    for pair in knn:
        if len(pair) != 2:
            continue
        m, n = pair
        if m.distance < ratio_thresh * n.distance:
            ratio_matches.append(m)

    H = None
    inlier_flags = np.zeros((len(ratio_matches),), dtype=bool)
    if len(ratio_matches) >= 4:
        pts0 = np.float32([kpts0[m.queryIdx].pt for m in ratio_matches]).reshape(-1, 1, 2)
        pts1 = np.float32([kpts1[m.trainIdx].pt for m in ratio_matches]).reshape(-1, 1, 2)
        H, mask = cv2.findHomography(pts0, pts1, cv2.RANSAC, ransac_thresh)
        if mask is not None:
            inlier_flags = mask.ravel().astype(bool)

    inlier_matches = [m for m, keep in zip(ratio_matches, inlier_flags) if keep]
    match_vis = cv2.drawMatches(
        img0_gray.astype(np.uint8),
        kpts0,
        img1_gray.astype(np.uint8),
        kpts1,
        inlier_matches,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )

    inliers = int(inlier_flags.sum())
    total_matches = int(len(ratio_matches))
    inlier_ratio = float(inliers / max(total_matches, 1))
    mean_err = float("nan")
    if H is not None:
        pts0 = np.float32([kpts0[m.queryIdx].pt for m in ratio_matches])
        pts1 = np.float32([kpts1[m.trainIdx].pt for m in ratio_matches])
        mean_err = compute_reprojection_error(pts0, pts1, H, inlier_flags)

    return {
        "method": "sift",
        "raw_match_count": total_matches,
        "total_matches": total_matches,
        "inliers": inliers,
        "inlier_ratio": inlier_ratio,
        "homography_success": H is not None,
        "mean_reprojection_error": mean_err,
        "keypoints_img0": cv2.drawKeypoints(
            img0_gray.astype(np.uint8),
            kpts0,
            None,
            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
            color=(0, 255, 0),
        ),
        "keypoints_img1": cv2.drawKeypoints(
            img1_gray.astype(np.uint8),
            kpts1,
            None,
            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
            color=(0, 255, 0),
        ),
        "matches": match_vis,
        "aligned": warp_overlay(img0_gray, img1_gray, H) if H is not None else None,
    }


def run_superpoint_nn(
    img0_gray: np.ndarray,
    img1_gray: np.ndarray,
    superpoint,
    frame2tensor,
    ratio_thresh: float,
    ransac_thresh: float,
):
    inp0 = frame2tensor(img0_gray, "cpu")
    inp1 = frame2tensor(img1_gray, "cpu")
    pred0 = superpoint({"image": inp0})
    pred1 = superpoint({"image": inp1})

    kpts0 = pred0["keypoints"][0].detach().cpu().numpy()
    kpts1 = pred1["keypoints"][0].detach().cpu().numpy()
    desc0 = pred0["descriptors"][0].detach().cpu().numpy().T.astype(np.float32)
    desc1 = pred1["descriptors"][0].detach().cpu().numpy().T.astype(np.float32)

    if len(kpts0) == 0 or len(kpts1) == 0:
        return {
            "method": "superpoint_nn",
            "raw_match_count": 0,
            "total_matches": 0,
            "inliers": 0,
            "inlier_ratio": 0.0,
            "homography_success": False,
            "mean_reprojection_error": float("nan"),
            "keypoints_img0": cv2.cvtColor(img0_gray.astype(np.uint8), cv2.COLOR_GRAY2BGR),
            "keypoints_img1": cv2.cvtColor(img1_gray.astype(np.uint8), cv2.COLOR_GRAY2BGR),
            "matches": cv2.cvtColor(img0_gray.astype(np.uint8), cv2.COLOR_GRAY2BGR),
            "aligned": None,
        }

    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    knn = bf.knnMatch(desc0, desc1, k=2)
    ratio_matches = []
    for pair in knn:
        if len(pair) != 2:
            continue
        m, n = pair
        if m.distance < ratio_thresh * n.distance:
            ratio_matches.append(m)

    H = None
    inlier_flags = np.zeros((len(ratio_matches),), dtype=bool)
    if len(ratio_matches) >= 4:
        pts0 = np.float32([kpts0[m.queryIdx] for m in ratio_matches]).reshape(-1, 1, 2)
        pts1 = np.float32([kpts1[m.trainIdx] for m in ratio_matches]).reshape(-1, 1, 2)
        H, mask = cv2.findHomography(pts0, pts1, cv2.RANSAC, ransac_thresh)
        if mask is not None:
            inlier_flags = mask.ravel().astype(bool)

    mkpts0 = np.float32([kpts0[m.queryIdx] for m in ratio_matches]) if ratio_matches else np.zeros((0, 2), dtype=np.float32)
    mkpts1 = np.float32([kpts1[m.trainIdx] for m in ratio_matches]) if ratio_matches else np.zeros((0, 2), dtype=np.float32)

    keypoints0 = [cv2.KeyPoint(float(x), float(y), 1) for x, y in kpts0]
    keypoints1 = [cv2.KeyPoint(float(x), float(y), 1) for x, y in kpts1]
    match_vis = draw_custom_matches(img0_gray, img1_gray, mkpts0, mkpts1, inlier_flags)

    inliers = int(inlier_flags.sum())
    total_matches = int(len(ratio_matches))
    inlier_ratio = float(inliers / max(total_matches, 1))
    mean_err = compute_reprojection_error(mkpts0, mkpts1, H, inlier_flags) if H is not None else float("nan")

    return {
        "method": "superpoint_nn",
        "raw_match_count": total_matches,
        "total_matches": total_matches,
        "inliers": inliers,
        "inlier_ratio": inlier_ratio,
        "homography_success": H is not None,
        "mean_reprojection_error": mean_err,
        "keypoints_img0": cv2.drawKeypoints(
            img0_gray.astype(np.uint8), keypoints0, None, color=(255, 180, 0)
        ),
        "keypoints_img1": cv2.drawKeypoints(
            img1_gray.astype(np.uint8), keypoints1, None, color=(255, 180, 0)
        ),
        "matches": match_vis,
        "aligned": warp_overlay(img0_gray, img1_gray, H) if H is not None else None,
    }


def run_superglue(
    img0_gray: np.ndarray,
    img1_gray: np.ndarray,
    matching,
    frame2tensor,
    ransac_thresh: float,
):
    inp0 = frame2tensor(img0_gray, "cpu")
    inp1 = frame2tensor(img1_gray, "cpu")
    pred = matching({"image0": inp0, "image1": inp1})
    pred = {k: v[0].detach().cpu().numpy() for k, v in pred.items()}

    kpts0 = pred["keypoints0"]
    kpts1 = pred["keypoints1"]
    matches = pred["matches0"]

    valid = matches > -1
    mkpts0 = kpts0[valid]
    mkpts1 = kpts1[matches[valid]]

    H = None
    inlier_mask = np.zeros((len(mkpts0),), dtype=bool)
    if len(mkpts0) >= 4:
        H, mask = cv2.findHomography(mkpts0, mkpts1, cv2.RANSAC, ransac_thresh)
        if mask is not None:
            inlier_mask = mask.ravel().astype(bool)

    keypoints0 = [cv2.KeyPoint(float(x), float(y), 1) for x, y in kpts0]
    keypoints1 = [cv2.KeyPoint(float(x), float(y), 1) for x, y in kpts1]
    match_vis = draw_custom_matches(img0_gray, img1_gray, mkpts0, mkpts1, inlier_mask)

    inliers = int(inlier_mask.sum())
    total_matches = int(len(mkpts0))
    inlier_ratio = float(inliers / max(total_matches, 1))
    mean_err = compute_reprojection_error(mkpts0, mkpts1, H, inlier_mask) if H is not None else float("nan")

    return {
        "method": "superglue",
        "raw_match_count": total_matches,
        "total_matches": total_matches,
        "inliers": inliers,
        "inlier_ratio": inlier_ratio,
        "homography_success": H is not None,
        "mean_reprojection_error": mean_err,
        "keypoints_img0": cv2.drawKeypoints(
            img0_gray.astype(np.uint8), keypoints0, None, color=(0, 200, 255)
        ),
        "keypoints_img1": cv2.drawKeypoints(
            img1_gray.astype(np.uint8), keypoints1, None, color=(0, 200, 255)
        ),
        "matches": match_vis,
        "aligned": warp_overlay(img0_gray, img1_gray, H) if H is not None else None,
    }


def to_rgb(img_bgr: np.ndarray | None):
    if img_bgr is None:
        return None
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def method_label(method: str) -> str:
    if method == "sift":
        return "SIFT + NN + RANSAC"
    if method == "superpoint_nn":
        return "SuperPoint + NN + RANSAC"
    if method == "superglue":
        return "SuperPoint + SuperGlue + RANSAC"
    return method


def score_method(result: dict[str, object]) -> tuple[float, float, float]:
    # Prioritize geometric quality, then inlier count, then total accepted matches.
    return (
        float(result["inlier_ratio"]),
        float(result["inliers"]),
        float(result["total_matches"]),
    )


def main() -> None:
    st.set_page_config(page_title="Feature Matching Comparator", layout="wide")

    st.title("Feature Matching Comparator")
    st.write(
        "Upload two images to compare three pipelines: "
        "SIFT+NN, SuperPoint+NN, and SuperPoint+SuperGlue with RANSAC homography verification."
    )

    project_root = Path(__file__).resolve().parents[1]

    with st.sidebar:
        st.header("Run Settings")
        resize_w = st.slider("Resize Width", min_value=320, max_value=1280, value=640, step=32)
        resize_h = st.slider("Resize Height", min_value=240, max_value=960, value=480, step=24)
        ratio_thresh = st.slider("NN Ratio Threshold", min_value=0.5, max_value=0.95, value=0.75, step=0.01)
        ransac_thresh = st.slider("RANSAC Reproj Threshold", min_value=1.0, max_value=10.0, value=3.0, step=0.5)
        superglue_weights = st.selectbox("SuperGlue Weights", ["indoor", "outdoor"], index=0)
        max_keypoints = st.slider("Max Keypoints", min_value=128, max_value=2048, value=1024, step=128)
        keypoint_threshold = st.slider("SuperPoint Keypoint Threshold", 0.0005, 0.02, 0.005, 0.0005)
        nms_radius = st.slider("SuperPoint NMS Radius", min_value=1, max_value=8, value=4, step=1)
        sinkhorn_iterations = st.slider("SuperGlue Sinkhorn Iterations", min_value=5, max_value=50, value=20, step=1)
        match_threshold = st.slider("SuperGlue Match Threshold", min_value=0.05, max_value=0.9, value=0.2, step=0.01)

    col_u1, col_u2 = st.columns(2)
    with col_u1:
        up0 = st.file_uploader("Upload Image 1", type=["png", "jpg", "jpeg", "webp"])
    with col_u2:
        up1 = st.file_uploader("Upload Image 2", type=["png", "jpg", "jpeg", "webp"])

    if up0 is None or up1 is None:
        st.info("Upload both images to run the comparison.")
        return

    bytes0 = np.frombuffer(up0.read(), dtype=np.uint8)
    bytes1 = np.frombuffer(up1.read(), dtype=np.uint8)
    img0 = cv2.imdecode(bytes0, cv2.IMREAD_COLOR)
    img1 = cv2.imdecode(bytes1, cv2.IMREAD_COLOR)

    if img0 is None or img1 is None:
        st.error("Could not decode one or both uploaded files.")
        return

    gray0 = resize_gray(img0, (resize_w, resize_h))
    gray1 = resize_gray(img1, (resize_w, resize_h))

    st.subheader("Input Images (resized)")
    c0, c1 = st.columns(2)
    with c0:
        st.image(gray0.astype(np.uint8), caption="Image 1", use_container_width=True, clamp=True)
    with c1:
        st.image(gray1.astype(np.uint8), caption="Image 2", use_container_width=True, clamp=True)

    if not st.button("Run All Methods", type="primary"):
        return

    with st.spinner("Loading models and running all pipelines..."):
        superpoint, matching, frame2tensor = load_models(
            str(project_root),
            max_keypoints,
            keypoint_threshold,
            nms_radius,
            superglue_weights,
            sinkhorn_iterations,
            match_threshold,
        )

        res_sift = run_sift(gray0, gray1, ratio_thresh=ratio_thresh, ransac_thresh=ransac_thresh)
        res_spnn = run_superpoint_nn(
            gray0,
            gray1,
            superpoint=superpoint,
            frame2tensor=frame2tensor,
            ratio_thresh=ratio_thresh,
            ransac_thresh=ransac_thresh,
        )
        res_sg = run_superglue(
            gray0,
            gray1,
            matching=matching,
            frame2tensor=frame2tensor,
            ransac_thresh=ransac_thresh,
        )

    results = [res_sift, res_spnn, res_sg]

    st.subheader("Summary Metrics")
    summary_rows = []
    for r in results:
        summary_rows.append(
            {
                "Method": method_label(str(r["method"])),
                "Raw Matches": int(r["raw_match_count"]),
                "Inliers": int(r["inliers"]),
                "Inlier Ratio": round(float(r["inlier_ratio"]), 4),
                "Homography": "Success" if bool(r["homography_success"]) else "Failure",
                "Mean Reproj Error": (
                    round(float(r["mean_reprojection_error"]), 4)
                    if np.isfinite(float(r["mean_reprojection_error"]))
                    else "nan"
                ),
            }
        )

    st.dataframe(summary_rows, use_container_width=True)

    best = max(results, key=score_method)
    st.success(
        f"Best method on this pair: **{method_label(str(best['method']))}** "
        f"(Inlier Ratio={float(best['inlier_ratio']):.4f}, Inliers={int(best['inliers'])})"
    )

    st.subheader("Intermediate and Final Outputs")
    for r in results:
        with st.expander(method_label(str(r["method"])), expanded=False):
            k0, k1 = st.columns(2)
            with k0:
                st.image(to_rgb(r["keypoints_img0"]), caption="Keypoints on Image 1", use_container_width=True)
            with k1:
                st.image(to_rgb(r["keypoints_img1"]), caption="Keypoints on Image 2", use_container_width=True)

            st.image(to_rgb(r["matches"]), caption="RANSAC-filtered Matches", use_container_width=True)
            if r["aligned"] is not None:
                st.image(to_rgb(r["aligned"]), caption="Warped/Aligned Overlay", use_container_width=True)
            else:
                st.info("No valid homography; alignment preview unavailable.")


if __name__ == "__main__":
    main()
