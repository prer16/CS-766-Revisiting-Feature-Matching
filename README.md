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

## Results & Key Findings

**SuperGlue is 3× more robust to severe image compression than SIFT:**

| Method | Avg Matches | Inliers | Inlier Ratio |
|--------|-------------|---------|--------------|
| SIFT | 1,603 | 689 | 34% |
| SuperPoint + NN | 157 | 96 | 51% |
| SuperGlue | 307 | 133 | 41% |

Performance under severe JPEG compression (QF=10):
- SIFT: 343 inliers (-50% from clean)
- SuperGlue: 130 inliers (-2% from clean)

For detailed results, see `RESULTS_SUMMARY.md` and `PROJECT_FINALIZATION_SUMMARY.md`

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

## Documentation & Guides

This project includes comprehensive documentation for finalization and submission:

### For Project Submission
- **`PROJECT_FINALIZATION_SUMMARY.md`** - 🚀 **START HERE** - Complete roadmap for finishing the project
- **`QUICK_REFERENCE.md`** - One-page quick guide with timeline and key points
- **`WEBSITE_PLAN.md`** - Full structure and content for Google Sites website (all text provided)
- **`VISUAL_ASSETS_GUIDE.md`** - Guide to selecting and optimizing plot/image assets

### For Academic Reference
- **`RESULTS_SUMMARY.md`** - Detailed results, metrics tables, findings, and recommendations
- **`GITHUB_POLISH_GUIDE.md`** - Repository improvements and best practices
- **`CITATION.md`** - Academic citation formats (BibTeX, APA, Chicago)

## Timeline to Submission

- Polish GitHub repository: **15 minutes**
- Create Google Sites website: **15 minutes**  
- Add content and visuals: **30 minutes**
- Test and final review: **10 minutes**
- **Total: ~1 hour for submission-ready project**

See `PROJECT_FINALIZATION_SUMMARY.md` for detailed steps.
