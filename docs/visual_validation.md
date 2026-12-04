# HPatches Visual Validation

This project provides reproducible feature-matching visualizations
using the original SIFT, ORB, and XFeat extraction pipelines.

## 1. How to Run

Run the following command from the repository root:

    python -m scripts.matching.visualize_hpatches_pipeline \
        --methods sift orb \
        --pairs i_fruits:2 v_bip:6 v_charing:5 \
        --matching mnn \
        --out results/visualizations/dev

XFeat can also be selected using `--methods xfeat` in an
environment with PyTorch and the pretrained model available.

## 2. Generated Outputs

Each evaluated image pair generates seven visualizations:

1. Detected keypoints
2. All tentative matches
3. Ground-truth-correct matches
4. Ground-truth-incorrect matches
5. Combined correct/incorrect matches
6. RANSAC inliers
7. Ground-truth versus estimated homography

## 3. Evaluation Protocol

- Dataset: HPatches development split
- Maximum features: 500
- Matching methods: NN and MNN
- GT reprojection threshold: 3 pixels
- RANSAC reprojection threshold: 3 pixels
- RANSAC maximum iterations: 2000
- RANSAC confidence: 0.999

## 4. Implementation

Visualizations use the repository's original feature extractors:

- SIFTExtractor
- ORBExtractor
- XFeatExtractor

They also use the shared matching and evaluation functions:

- match_features()
- evaluate_matches_with_homography()
- estimate_homography_ransac()

The visualization script compares the generated results against
saved CSV records when those records are available.

## 5. Reproducibility Notes

Runtime and library differences may produce small numerical
variations between independent executions.

Generated figures are diagnostic artifacts and do not replace
the original persisted benchmark results.

The original Milestone 2 evaluation results remain unchanged.


## 6. Visual Results

### Illumination — Successful Matching

| SIFT | ORB |
|---|---|
| ![SIFT i_fruits_2](../results/visualizations/dev/i_fruits_2/sift/mnn/05_gt_combined.png) | ![ORB i_fruits_2](../results/visualizations/dev/i_fruits_2/orb/mnn/05_gt_combined.png) |

### Viewpoint — SIFT vs ORB

| SIFT | ORB |
|---|---|
| ![SIFT v_bip_6](../results/visualizations/dev/v_bip_6/sift/mnn/05_gt_combined.png) | ![ORB v_bip_6](../results/visualizations/dev/v_bip_6/orb/mnn/05_gt_combined.png) |

### Viewpoint — Matching Failure

| SIFT | ORB |
|---|---|
| ![SIFT v_charing_5](../results/visualizations/dev/v_charing_5/sift/mnn/05_gt_combined.png) | ![ORB v_charing_5](../results/visualizations/dev/v_charing_5/orb/mnn/05_gt_combined.png) |

**Green:** ground-truth-correct matches.

**Red:** ground-truth-incorrect matches.

All images are generated using the repository's feature extraction and matching pipelines.


## Presentation PDF

[Milestone 2 Report with Visual Evidence](../report/milestone2_report_visual_evidence.pdf)

This eight-page PDF includes the original M2 report and supplementary SIFT/ORB visual validation results.
