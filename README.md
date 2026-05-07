# Revisiting Feature Matching: Classical vs Learned Methods with SuperGlue

This project compares three matching pipelines for planar alignment:

1. SIFT + nearest-neighbor matching (classical baseline)
2. SuperPoint + nearest-neighbor matching
3. SuperPoint + SuperGlue (context-aware matching)

## Structure

- `data/raw/`: input image pairs
- `data/transformed/`: degraded/augmented images for robustness tests
- `data/outputs/`: generated match visualizations and outputs
- `src/run_superglue.py`: wrapper to run pretrained SuperGlue demo
- `src/run_superglue_pair.py`: pairwise SuperGlue + RANSAC homography metrics
- `src/run_sift.py`: classical SIFT matching baseline
- `src/evaluate_homography.py`: homography and reprojection evaluation helpers
- `src/robustness.py`: controlled image degradations
- `results/`: metrics tables and plots
- `notebooks/`: analysis notebooks

## Quick Start

1. Install dependencies:

```bash
pip3 install -r requirements.txt
pip3 install -r SuperGluePretrainedNetwork/requirements.txt
```

2. Run one pretrained SuperGlue example:

```bash
/usr/bin/python3 src/run_superglue.py
```

3. Output image will be saved in `data/outputs/`.

## Pairwise Comparison Commands

Run the classical baseline:

```bash
/usr/bin/python3 src/run_sift.py \
	--image0 SuperGluePretrainedNetwork/assets/scannet_sample_images/scene0711_00_frame-001680.jpg \
	--image1 SuperGluePretrainedNetwork/assets/scannet_sample_images/scene0711_00_frame-001995.jpg \
	--output data/outputs/sift_ransac_matches.png
```

Run the paper method (pretrained SuperGlue on CPU):

```bash
/usr/bin/python3 src/run_superglue_pair.py \
	--image0 SuperGluePretrainedNetwork/assets/scannet_sample_images/scene0711_00_frame-001680.jpg \
	--image1 SuperGluePretrainedNetwork/assets/scannet_sample_images/scene0711_00_frame-001995.jpg \
	--output data/outputs/superglue_pair_matches.png
```

## Metrics CSV

The evaluator writes `results/metrics.csv` with these columns:

- `pair_id`: unique pair identifier used for grouping rows.
- `method`: `sift` or `superglue`.
- `raw_match_count`: accepted matches before RANSAC.
- `total_matches`: same value as `raw_match_count` (kept for compatibility).
- `inliers`: matches marked inlier by RANSAC.
- `inlier_ratio`: `inliers / total_matches`.
- `homography_success`: whether homography estimation succeeded.
- `mean_reprojection_error`: mean pixel reprojection error (computed on inlier matches when homography succeeds; `nan` otherwise).

## Interactive Web App

Launch a user-facing webpage to compare all three pipelines on uploaded image pairs:

```bash
streamlit run src/webapp_compare.py
```

The app runs and compares:

- `SIFT + NN + RANSAC`
- `SuperPoint + NN + RANSAC`
- `SuperPoint + SuperGlue + RANSAC`

For each method it shows:

- keypoints on both images
- RANSAC-filtered match visualization
- warped/aligned overlay (if homography succeeds)
- metrics summary and a best-method recommendation for the selected pair
