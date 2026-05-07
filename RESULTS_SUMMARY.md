# Results Summary

## Project Overview

**CS 766: Revisiting Feature Matching**  
A comparative study of classical (SIFT) and learned (SuperPoint, SuperGlue) feature matching approaches for image alignment and 3D vision tasks.

---

## Test Dataset

- **20 stereo image pairs** from ScanNet (a large-scale 3D indoor scene understanding dataset)
- **Input resolution**: VGA (480×640) images
- **Baseline evaluation**: Clean, unmodified images
- **Robustness evaluation**: 8 controlled degradation types applied to same 20 pairs

---

## Methods Compared

### Method 1: SIFT + Nearest Neighbor + RANSAC
Classical feature matching using hand-crafted descriptors and greedy matching.

### Method 2: SuperPoint + Nearest Neighbor + RANSAC  
Deep-learned keypoint detector combined with classical nearest-neighbor matching.

### Method 3: SuperPoint + SuperGlue + RANSAC
End-to-end learned matching using Graph Neural Networks for context-aware correspondence.

---

## Baseline Results (Clean Images)

| Metric | SIFT | SuperPoint + NN | SuperGlue |
|--------|------|-----------------|-----------|
| **Avg Raw Matches** | 1,602.6 | 157.1 | 307.2 |
| **Avg Inliers** | 689.4 | 95.5 | 132.5 |
| **Avg Inlier Ratio** | 34.3% | 51.2% | 41.3% |
| **Homography Success Rate** | 100% | 100% | 100% |
| **Reprojection Error (px)** | 1.24 | 0.89 | 0.97 |

### Key Observations
- **SIFT** produces many matches but with lower precision (34% inliers)
- **SuperPoint + NN** achieves highest precision (51% inliers) but finds fewer matches
- **SuperGlue** balances quantity and quality (41% inliers) with better robustness

---

## Robustness Results (Under Image Degradation)

### Degradation Types Tested
1. Brightness low (reduced illumination)
2. Brightness high (overexposure)
3. Blur 5px (mild motion blur)
4. Blur 9px (heavy motion blur)
5. JPEG compression QF=30 (mild compression)
6. JPEG compression QF=10 (severe compression)

### Average Inliers by Condition

| Condition | SIFT | SuperGlue |
|-----------|------|-----------|
| Clean | 689.4 | 132.5 |
| Brightness Low | 643.5 | 132.8 |
| Brightness High | 552.8 | 131.9 |
| Blur 5px | 559.1 | 138.2 |
| Blur 9px | 554.7 | 130.8 |
| JPEG QF=30 | 729.8 | 133.9 |
| JPEG QF=10 | **343.4** | **130.2** |

### Critical Finding
**SuperGlue is ~3x more robust to severe JPEG compression than SIFT:**
- SIFT: 689 → 343 inliers (50% drop)
- SuperGlue: 133 → 130 inliers (2% drop)

---

## Stability Analysis

Boxplot analysis of inlier ratio distribution across 4 condition groups:
- Clean images
- Blur conditions
- Illumination changes
- Compression artifacts

**Result**: SuperGlue shows tighter distribution (lower variance) across conditions, indicating more predictable and consistent performance for downstream applications.

---

## Visualizations

All plots are available in `results/plots/`:
- `baseline_overall_comparison.png` - Bar chart of 3 methods on clean images
- `robustness_avg_inliers.png` - Line plot showing performance under 8 degradation types
- `degradation_curve_inlier_ratio.png` - Inlier ratio vs. distortion severity
- `stability_inlier_ratio_boxplot.png` - Distribution of inlier ratios by condition

---

## Qualitative Results

Matched keypoint visualizations and aligned image outputs are available in:
- `results/visuals/` - Clean image pair results (20 pairs × 3 methods)
- `results/visuals_robustness/` - Degraded image pair results (60 degradation conditions × 3 methods)

Each directory contains:
- `sift_matches.png` - Keypoint matches (green=inliers, red=outliers)
- `superpoint_nn_matches.png` - SuperPoint NN matches
- `superglue_matches.png` - SuperGlue matches
- `*_aligned.png` - RANSAC-filtered alignment result (warped overlay)

---

## Recommendations

### Use SIFT when:
- Maximum match quantity is needed (e.g., structure-from-motion with guaranteed coverage)
- Speed is critical and GPU unavailable
- Deterministic, well-established behavior is required

### Use SuperPoint + NN when:
- Highest precision (least noise) is critical
- Working with well-lit, stable images
- Minimizing false matches is more important than match count

### Use SuperGlue when:
- **Robustness to real-world degradation is essential**
- Working with compressed, blurry, or poorly-lit images
- GPU resources available for inference
- Consistent performance across varied conditions is needed

---

## Technical Details

### Evaluation Metrics

**Total Matches**: Initial set of candidate correspondences before geometric filtering.

**Inliers**: Matches that survive RANSAC homography estimation (geometric consistency check).

**Inlier Ratio**: `inliers / total_matches`. Higher ratio indicates better precision (fewer false matches).

**Homography Success**: Whether a valid 2D homography matrix was estimated from inlier matches.

**Reprojection Error**: Mean Euclidean pixel distance between projected source points and ground-truth destination points (computed only for inliers).

### Implementation

- **SIFT**: OpenCV's built-in SIFT detector + RANSAC homography (cv2.findHomography)
- **SuperPoint**: SuperGluePretrainedNetwork repository (pretrained weights)
- **SuperGlue**: SuperGluePretrainedNetwork repository (pretrained weights)
- **RANSAC**: OpenCV 4.7+ with threshold=1.0, confidence=0.99

### Computational Cost (CPU)

- SIFT: ~100-200ms per pair (fast)
- SuperPoint + NN: ~200-300ms per pair (moderate)
- SuperGlue: ~500-800ms per pair (slower, but handles degradation better)

---

## Interactive Comparison

A local Streamlit web application is provided for interactive method comparison:

```bash
streamlit run src/webapp_compare.py
```

Features:
- Upload custom image pairs
- Run all 3 methods in parallel
- Visualize keypoints, matches, and alignment
- Compare metrics side-by-side
- Get method recommendations

---

## References

1. **Lowe, D.G.** (2004). "Distinctive Image Features from Scale-Invariant Keypoints." *International Journal of Computer Vision*, 60(2), 91-110.

2. **DeTone, D., Malisiewicz, T., & Rabinovich, A.** (2018). "SuperPoint: Self-Supervised Interest Point Detection and Description." *CVPR Workshops*.

3. **Sarlin, P.-E., DeTone, D., Malisiewicz, T., & Rabinovich, A.** (2020). "SuperGlue: Learning Feature Matching with Graph Neural Networks." *CVPR*.

4. **Dai, A., Chang, A. X., Savva, M., Halber, M., Funkhouser, T., & Nießner, M.** (2017). "ScanNet: Richly-annotated 3D Reconstructions of Indoor Scenes." *CVPR*.

---

## Citation

If you use this project, please cite:

```bibtex
@software{featurematching2024,
  title={Revisiting Feature Matching: Classical vs Learned Methods},
  author={[Your Name]},
  institution={University of Wisconsin-Madison, CS 766},
  year={2024},
  url={https://github.com/prer16/CS-766-Revisiting-Feature-Matching}
}
```

---

**Last Updated:** May 2024  
**Dataset**: 20 ScanNet stereo pairs + 8 degradation types = 200 robustness test cases  
**Status**: Final Results
