# Visual Assets Reference Guide

## Asset Directory Map

All visual assets for the Google Sites website are located in the `results/` directory:

```
results/
├── plots/                          # Publication-quality plots
│   ├── baseline_overall_comparison.png
│   ├── robustness_avg_inliers.png
│   ├── degradation_curve_inlier_ratio.png
│   └── stability_inlier_ratio_boxplot.png
├── visuals/                        # Clean image pair results (20 pairs)
│   ├── pair_01/ to pair_20/
│   │   ├── sift_matches.png
│   │   ├── sift_aligned.png
│   │   ├── superpoint_nn_matches.png
│   │   ├── superpoint_nn_aligned.png
│   │   ├── superglue_matches.png
│   │   └── superglue_aligned.png
└── visuals_robustness/             # Degraded image pair results (60 conditions)
    ├── pair_001/ to pair_060/
    │   ├── sift_matches.png
    │   ├── sift_aligned.png
    │   ├── superglue_matches.png
    │   └── superglue_aligned.png
```

---

## Essential Plots (MUST INCLUDE)

These 4 plots are fundamental to your story and must appear on the website.

### Plot 1: Baseline Overall Comparison (PRIORITY: CRITICAL)
**File**: `results/plots/baseline_overall_comparison.png`  
**Purpose**: Show overall performance on clean images  
**Usage**: Results section, Home page  
**Story**: Demonstrates the three key metrics (inlier ratio, count, matches) clearly

### Plot 2: Robustness Performance Under Noise (PRIORITY: CRITICAL)
**File**: `results/plots/robustness_avg_inliers.png`  
**Purpose**: Show how each method degrades under real-world distortions  
**Usage**: Results section  
**Story**: Visually shows SuperGlue's superior stability vs. SIFT's collapse under compression

### Plot 3: Degradation Curve (PRIORITY: CRITICAL)
**File**: `results/plots/degradation_curve_inlier_ratio.png`  
**Purpose**: Compare precision loss across increasing distortion levels  
**Usage**: Results section  
**Story**: Clear "turn-off" point for SIFT (JPEG compression) vs. stable SuperGlue

### Plot 4: Stability Boxplot (PRIORITY: HIGH)
**File**: `results/plots/stability_inlier_ratio_boxplot.png`  
**Purpose**: Show variance in performance across conditions  
**Usage**: Results section  
**Story**: SuperGlue's tighter distributions indicate more predictable, reliable behavior

---

## Qualitative Examples (SELECT 6-8 TOTAL)

Choose from these based on visual clarity and diversity of scenes.

### Best Clean Examples (PRIORITY: HIGH)

**Pair 01** - Well-lit indoor scene with clear geometry
- File: `results/visuals/pair_01/`
- Show: `sift_matches.png`, `superglue_matches.png` (side-by-side)
- Why: Clear difference between noisy SIFT and clean SuperGlue
- Use for: Methods section (visual comparison)

**Pair 05** - Another good clean example with distinct features
- File: `results/visuals/pair_05/`
- Show: `superglue_aligned.png`, `sift_aligned.png` (alignment quality)
- Why: Shows alignment accuracy difference
- Use for: Results section (qualitative)

**Pair 08** - Diverse feature patterns
- File: `results/visuals/pair_08/`
- Show: Just the SuperGlue result to show strong baseline
- Use for: Demo/walkthrough section

### Challenging Examples (PRIORITY: MEDIUM)

**Pair 10 (Robust)** - Shows SuperGlue maintaining good matches despite compression
- File: `results/visuals_robustness/pair_010/`
- Show: Comparison between SIFT degradation and SuperGlue stability
- Use for: Results section (robustness story)

**Pair 015 (Blur)** - Demonstrates performance under heavy blur
- File: `results/visuals_robustness/pair_015/`
- Show: SuperGlue maintaining inliers, SIFT struggling
- Use for: Robustness discussion

---

## Optional Advanced Visuals

### Webapp Screenshots (OPTIONAL but RECOMMENDED)

To enhance the Demo page, generate 3-4 screenshots:

1. **Initial Upload Screen**
   - Shows: File upload interface, sample pair option
   - Captures: User-friendly entry point

2. **Processing Results View**
   - Shows: Side-by-side visualizations of 3 methods
   - Captures: Matched keypoints + aligned outputs

3. **Metrics & Recommendation**
   - Shows: Comparison table and method recommendation
   - Captures: Decision-making interface

**To generate**:
```bash
streamlit run src/webapp_compare.py
# Manually take screenshots of each screen state
# Save as: docs/webapp_screenshot_1.png, etc.
```

### Pipeline Diagram (OPTIONAL)

Create a simple visual showing:
```
Image Pair
    ↓
┌─────────────────────────────────────┐
│   Detect Keypoints (SIFT / SuperPoint)│
└──────┬──────────────────────────────┘
       ↓
┌────────────────────────────────────────────┐
│ SIFT:     NN Matching                       │
│ SP+NN:    NN Matching                       │
│ SuperGlue: Graph Neural Network Matching   │
└──────┬──────────────────────────────────────┘
       ↓
┌─────────────────────────────────────┐
│ RANSAC Homography Estimation        │
└──────┬──────────────────────────────┘
       ↓
┌─────────────────────────────────────┐
│ Output: Matches + Metrics + Alignment│
└─────────────────────────────────────┘
```

Can create using:
- Google Slides (simple rectangles and arrows)
- Lucidchart
- Draw.io
- PowerPoint

---

## Usage by Website Page

### Home Page
- [ ] `baseline_overall_comparison.png` (top right)
- [ ] `results/visuals/pair_01/superglue_matches.png` (top left)
- **Total visuals**: 2

### Background / Motivation
- [ ] Optional: 1 simple example image
- **Total visuals**: 0-1

### Methods
- [ ] `results/visuals/pair_02/sift_matches.png`
- [ ] `results/visuals/pair_02/superpoint_nn_matches.png`
- [ ] `results/visuals/pair_02/superglue_matches.png`
- [ ] (Optional) `results/visuals/pair_02/superglue_aligned.png`
- **Total visuals**: 3-4

### Pipeline / Implementation
- [ ] Pipeline diagram (created by you)
- **Total visuals**: 1

### Results (Main visual section - MOST IMPORTANT)
- [ ] `baseline_overall_comparison.png` (3-panel bar chart)
- [ ] `robustness_avg_inliers.png` (line plot)
- [ ] `degradation_curve_inlier_ratio.png` (dual-line curve)
- [ ] `stability_inlier_ratio_boxplot.png` (boxplot)
- [ ] `results/visuals/pair_05/superglue_aligned.png` (good example)
- [ ] `results/visuals_robustness/pair_010/superglue_aligned.png` (robustness example)
- **Total visuals**: 6

### Demo
- [ ] 3-4 webapp screenshots OR
- [ ] 1 demo video (5-10 min walkthrough)
- **Total visuals**: 3-4 OR 1 video

### Reports & Presentation
- [ ] GitHub repo logo/badge
- **Total visuals**: 1

### Conclusion
- [ ] Optional: 1 forward-looking image
- **Total visuals**: 0-1

---

## IMAGE OPTIMIZATION FOR WEB

### Download All PNGs
Before uploading to Google Sites, download high-quality versions:
```bash
# Create web-assets directory
mkdir -p docs/website-assets

# Copy all essential plots
cp results/plots/*.png docs/website-assets/

# Copy selected visuals (examples given above)
cp results/visuals/pair_01/*.png docs/website-assets/pair_01_/
cp results/visuals/pair_02/*.png docs/website-assets/pair_02_/
# ... repeat for each selected pair
```

### Image Sizes (Recommended for Web)

**Plots** (publications quality):
- Width: 1200px max
- Keep at 72-96 DPI
- Format: PNG (lossless)
- File size: 100-500 KB each

**Match/Aligned Visuals**:
- Width: 800-1000px
- Format: PNG or high-quality JPG
- File size: 50-200 KB each

**Webapp Screenshots**:
- Width: 1200px
- Format: PNG
- File size: 100-300 KB each

### Compression (Optional)
If files are large, compress without losing quality:
```bash
# On macOS
sips -Z 1200 *.png

# Or use online tool: TinyPNG.com
```

---

## Google Sites Upload Instructions

### Step 1: Insert Images
1. Click "Insert" → "Image"
2. Choose "Upload from computer"
3. Select the PNG file
4. Adjust size: Usually 600-800px wide for content area

### Step 2: Add Captions
```
[Image caption here - describe what the plot shows]
```

### Step 3: Add Alt Text
1. Right-click image
2. Select "Alt text"
3. Provide description for accessibility

Example alt text:
- "Bar chart comparing average inliers for SIFT, SuperPoint+NN, and SuperGlue methods"
- "Line plot showing average inlier count across 8 image degradation conditions"

---

## Media Library Organization

Create a folder structure in your computer for easy access:

```
~/Documents/cv_project_website_assets/
├── plots/
│   ├── baseline_comparison.png
│   ├── robustness_performance.png
│   ├── degradation_curve.png
│   └── stability_boxplot.png
├── examples_clean/
│   ├── pair_01_sift.png
│   ├── pair_01_superglue.png
│   ├── pair_02_sift.png
│   ├── pair_02_superglue.png
│   └── ... (more pairs)
├── examples_robustness/
│   ├── pair_010_superglue.png
│   └── ... (more pairs)
└── webapp_screenshots/
    ├── upload_screen.png
    ├── results_screen.png
    └── metrics_screen.png
```

---

## Video Demo (OPTIONAL BUT RECOMMENDED)

If you want to add a demo video to the Demo page:

### Video Recording Setup
1. Open Streamlit app: `streamlit run src/webapp_compare.py`
2. Use screen recording tool (macOS: QuickTime, Windows: OBS)
3. Record: 5-10 minutes showing:
   - Upload an image pair
   - Run all 3 methods
   - Scroll through results
   - Show metrics comparison
   - Explain recommendation

### Video File Format
- Format: MP4 (H.264 codec)
- Resolution: 1080p recommended (or 720p minimum)
- File size: 50-500 MB (upload to YouTube for lower file size)
- Duration: 5-10 minutes optimal

### Upload to Google Sites
**Option 1**: Upload to YouTube (private), then embed
**Option 2**: Upload directly to Google Drive, embed via link

---

## Final Checklist

Before publishing website:
- [ ] All 4 essential plots downloaded and ready
- [ ] 6-8 qualitative examples selected and ready
- [ ] Webapp screenshots or demo video prepared
- [ ] All images resized for web (≤1200px width)
- [ ] All alt text written for accessibility
- [ ] File names are descriptive: `baseline_comparison.png` not `image1.png`
- [ ] Backup copy of all assets saved locally
- [ ] Google Sites layout tested on mobile
- [ ] Link to GitHub repo working
- [ ] Link to website added to GitHub README

---

**Created**: May 2024  
**Status**: Ready for website implementation
