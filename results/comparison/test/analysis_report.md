# Unified Experimental Comparison — HPatches Test Split

## 1. Objective

Compare persisted XFeat, SIFT, and ORB test-set evaluation and benchmark results. This analysis consumes saved outputs only; it does not rerun feature extraction, matching, or homography estimation.

## 2. Compared methods

- **XFeat:** pretrained learned local features, 64-dimensional float32 descriptors, L2 distance.
- **SIFT:** OpenCV SIFT, 128-dimensional float32 descriptors, L2 distance.
- **ORB:** OpenCV ORB, 32-byte uint8 binary descriptors, Hamming distance.
- Matching modes are NN (nearest neighbor) and MNN (mutual nearest neighbor); no ratio test is used.

## 3. Dataset and test-set composition

The manifest-defined held-out test split contains 40 sequences (20 illumination and 20 viewpoint), 240 unique images, and 200 reference-to-target pairs (100 per category). Each method is evaluated on the same pair identities.

## 4. Experimental protocol summary

The feature budget is 500 keypoints maximum. A ground-truth correspondence is correct only when its reprojection error is strictly less than 3 px. Homographies use OpenCV RANSAC with a 3 px threshold, 2,000 maximum iterations, confidence 0.999, and RNG seed 42. Matching uses L2 for XFeat/SIFT and Hamming for ORB. These frozen settings were read from the persisted metadata and implementation; test parameters were not tuned.

## 5. Validation results

Input validation: **PASSED** (68/68 input checks passed). Each method has 200 unique pairs, 200 NN and 200 MNN records, 240 unique extraction images, 200 benchmark pairs per mode, and no duplicates or manifest identity mismatches. Per-record descriptor shape, dtype, feature count, and descriptor-array byte calculations were checked. The JSON validation report also records post-generation output checks.

Metadata notes:

- XFeat checkpoint provenance is not pinned in metadata (no model revision or weights checksum).
- Method metadata does not record a project source commit or dataset manifest checksum.

## 6. Overall matching performance

Pooled precision is the sum of correct correspondences divided by the sum of tentative matches. Mean per-pair precision is the unweighted average of pair-level precision, including zero-match pairs as the evaluator records them. The two values are reported separately.

| Method | Matching Method | Num Pairs | Total Matches | Total Correct | Pooled Precision | Mean Pair Precision |
| --- | --- | --- | --- | --- | --- | --- |
| XFeat | NN | 200 | 100,000 | 19,897 | 19.90% | 19.90% |
| XFeat | MNN | 200 | 44,614 | 18,685 | 41.88% | 38.02% |
| SIFT | NN | 200 | 98,820 | 21,893 | 22.15% | 22.26% |
| SIFT | MNN | 200 | 38,651 | 20,245 | 52.38% | 45.09% |
| ORB | NN | 200 | 99,775 | 25,519 | 25.58% | 25.59% |
| ORB | MNN | 200 | 35,889 | 17,593 | 49.02% | 43.14% |

## 7. NN versus MNN

MNN retains reciprocal nearest-neighbor assignments; NN returns the nearest target for each reference descriptor. The table reports both the number of tentative matches per pair and the two precision estimands.

| Method | Matching Method | Mean Matches Per Pair | Pooled Precision | Mean Pair Precision |
| --- | --- | --- | --- | --- |
| XFeat | NN | 500.000 | 19.90% | 19.90% |
| XFeat | MNN | 223.070 | 41.88% | 38.02% |
| SIFT | NN | 494.100 | 22.15% | 22.26% |
| SIFT | MNN | 193.255 | 52.38% | 45.09% |
| ORB | NN | 498.875 | 25.58% | 25.59% |
| ORB | MNN | 179.445 | 49.02% | 43.14% |

## 8. Illumination versus viewpoint

The same pooled and per-pair precision definitions are used for each category. Category denominators contain all 100 test pairs per matching mode.

| Method | Category | Matching Method | Num Pairs | Total Matches | Pooled Precision | Mean Pair Precision |
| --- | --- | --- | --- | --- | --- | --- |
| XFeat | illumination | NN | 100 | 50,000 | 26.20% | 26.20% |
| XFeat | illumination | MNN | 100 | 25,036 | 50.51% | 47.23% |
| XFeat | viewpoint | NN | 100 | 50,000 | 13.60% | 13.60% |
| XFeat | viewpoint | MNN | 100 | 19,578 | 30.85% | 28.82% |
| SIFT | illumination | NN | 100 | 48,820 | 20.79% | 21.04% |
| SIFT | illumination | MNN | 100 | 18,906 | 49.59% | 42.68% |
| SIFT | viewpoint | NN | 100 | 50,000 | 23.49% | 23.49% |
| SIFT | viewpoint | MNN | 100 | 19,745 | 55.05% | 47.50% |
| ORB | illumination | NN | 100 | 49,775 | 22.63% | 22.67% |
| ORB | illumination | MNN | 100 | 17,869 | 45.96% | 40.27% |
| ORB | viewpoint | NN | 100 | 50,000 | 28.51% | 28.51% |
| ORB | viewpoint | MNN | 100 | 18,020 | 52.06% | 46.01% |

## 9. Geometric verification

Homography estimation success is the number estimated divided by all pairs. Evaluation rates are also reported with all pairs as denominator. Geometric error averages below are computed only over pairs with an evaluable estimated homography; the contributing pair count is shown, so failed/unevaluable pairs are not silently treated as accurate.

| Method | Matching Method | Num Pairs | Homography Estimated Count | Homography Estimation Rate | Homography Evaluable Count | Homography Evaluation Rate | Mean Of Pair Mean Corner Error Px | Mean Of Pair Median Grid Error Px | Mean Of Pair P90 Grid Error Px |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| XFeat | NN | 200 | 200 | 100.00% | 200 | 100.00% | 59.771 | 37.248 | 71.487 |
| XFeat | MNN | 200 | 200 | 100.00% | 200 | 100.00% | 264.941 | 22.535 | 86.563 |
| SIFT | NN | 200 | 200 | 100.00% | 200 | 100.00% | 217.321 | 148.117 | 268.077 |
| SIFT | MNN | 200 | 200 | 100.00% | 200 | 100.00% | 139.821 | 91.345 | 338.421 |
| ORB | NN | 200 | 200 | 100.00% | 200 | 100.00% | 290.973 | 156.858 | 327.553 |
| ORB | MNN | 200 | 200 | 100.00% | 200 | 100.00% | 173.855 | 67.197 | 878.733 |

For geometric quality, this is the mean across evaluable pairs of each pair's median 5×5 grid reprojection error (not a pooled pixel-level median):

| Method | Matching Method | Evaluated Pairs | Mean of pair-level median grid errors (px) |
| --- | --- | --- | --- |
| XFeat | NN | 200 | 37.248 |
| XFeat | MNN | 200 | 22.535 |
| SIFT | NN | 200 | 148.117 |
| SIFT | MNN | 200 | 91.345 |
| ORB | NN | 200 | 156.858 |
| ORB | MNN | 200 | 67.197 |

Estimation success is not a measure of homography accuracy by itself. Corner, center, and grid reprojection errors should be considered alongside estimation/evaluation rates.

## 10. Descriptor storage

| Method | Descriptor Dtype | Descriptor Length | Descriptor Length Unit | Bytes Per Descriptor | Theoretical Storage 500 Keypoints Bytes | Relative Storage Savings Vs Xfeat Percent | Keypoints Min | Keypoints Mean | Keypoints Max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| XFeat | float32 | 64 | float values | 256 | 128,000 | 0.0% | 500 | 500.000 | 500 |
| SIFT | float32 | 128 | float values | 512 | 256,000 | -100.0% | 264 | 494.904 | 500 |
| ORB | uint8 | 32 | bytes | 32 | 16,000 | 87.5% | 366 | 499.229 | 500 |

Storage estimates use the verified descriptor dimension and dtype and exclude keypoint coordinates, scores, model weights, serialization overhead, and other metadata. ORB remains uint8; it is not converted to float.

## 11. Runtime and computational efficiency

| Method | Measurement | Sample Count | Mean (ms) | Median (ms) | SD (ms) | Min (ms) | Max (ms) | Execution hardware |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| XFeat | model_inference | 240 | 17.341 | 14.738 | 12.660 | 6.601 | 90.360 | cuda; CPU Intel64 Family 6 Model 141 Stepping 1, GenuineIntel; GPU NVIDIA GeForce RTX 3050 Laptop GPU |
| XFeat | feature_extraction | 240 | 17.579 | 14.967 | 12.670 | 6.771 | 90.768 | cuda; CPU Intel64 Family 6 Model 141 Stepping 1, GenuineIntel; GPU NVIDIA GeForce RTX 3050 Laptop GPU |
| XFeat | NN_matching | 200 | 0.724 | 0.711 | 0.060 | 0.627 | 0.947 | CPU matching; cuda; CPU Intel64 Family 6 Model 141 Stepping 1, GenuineIntel; GPU NVIDIA GeForce RTX 3050 Laptop GPU |
| XFeat | MNN_matching | 200 | 1.210 | 1.194 | 0.081 | 1.056 | 1.606 | CPU matching; cuda; CPU Intel64 Family 6 Model 141 Stepping 1, GenuineIntel; GPU NVIDIA GeForce RTX 3050 Laptop GPU |
| SIFT | model_inference | 0 | N/A | N/A | N/A | N/A | N/A | cpu; CPU Intel64 Family 6 Model 141 Stepping 1, GenuineIntel |
| SIFT | feature_extraction | 240 | 85.751 | 82.951 | 77.130 | 25.173 | 617.246 | cpu; CPU Intel64 Family 6 Model 141 Stepping 1, GenuineIntel |
| SIFT | NN_matching | 200 | 1.095 | 1.081 | 0.245 | 0.507 | 3.866 | CPU matching; cpu; CPU Intel64 Family 6 Model 141 Stepping 1, GenuineIntel |
| SIFT | MNN_matching | 200 | 2.018 | 2.015 | 0.325 | 0.973 | 5.377 | CPU matching; cpu; CPU Intel64 Family 6 Model 141 Stepping 1, GenuineIntel |
| ORB | model_inference | 0 | N/A | N/A | N/A | N/A | N/A | cpu; CPU Intel64 Family 6 Model 141 Stepping 1, GenuineIntel |
| ORB | feature_extraction | 240 | 13.651 | 12.494 | 9.171 | 3.698 | 71.516 | cpu; CPU Intel64 Family 6 Model 141 Stepping 1, GenuineIntel |
| ORB | NN_matching | 200 | 0.644 | 0.633 | 0.082 | 0.467 | 1.297 | CPU matching; cpu; CPU Intel64 Family 6 Model 141 Stepping 1, GenuineIntel |
| ORB | MNN_matching | 200 | 1.037 | 0.998 | 0.266 | 0.813 | 3.608 | CPU matching; cpu; CPU Intel64 Family 6 Model 141 Stepping 1, GenuineIntel |

Disk loading and preprocessing are separate benchmark fields and are excluded from feature-extraction runtime. XFeat reports synchronized model inference separately from complete extraction, which includes GPU-to-CPU transfer and NumPy conversion. SIFT/ORB extraction includes detection and feature-array preparation on preprocessed grayscale images. Matching runtimes are CPU calls; each per-pair row summarizes ten timed repetitions. The runtime summary distribution is computed across pair-level means, not from individual raw repetition samples.

Hardware/software metadata records CPU: Intel64 Family 6 Model 141 Stepping 1, GenuineIntel (AMD64); GPU: NVIDIA GeForce RTX 3050 Laptop GPU; Python 3.15.2; PyTorch 2.15.0+cu132; OpenCV 5.1.0; NumPy 2.5.5; CUDA 13.2. XFeat inference ran on CUDA; SIFT and ORB extraction ran on CPU. This is a comparison of measured implementations on their recorded execution environments, not a hardware-independent algorithm-speed comparison.

## 12. Strengths and limitations visible in the records

- For NN, the largest pooled precision in this test set was ORB (25.58%; 25,519/99,775 correct/tentative correspondences). This is a descriptive result for these test sequences, not a universal ranking.
- For MNN, the largest pooled precision in this test set was SIFT (52.38%; 20,245/38,651 correct/tentative correspondences). This is a descriptive result for these test sequences, not a universal ranking.
- ORB has the smallest descriptor-array footprint (32 bytes/feature); this says nothing about keypoint/score storage or matching accuracy.
- Runtime comparisons describe these implementations on their recorded devices; XFeat inference used CUDA while SIFT/ORB used CPU.

- **XFeat:** float32 descriptors (64 float values, 256 bytes per feature); recorded test keypoint counts ranged from 500 to 500 (mean 500.00). Extraction device: cuda.
- **SIFT:** float32 descriptors (128 float values, 512 bytes per feature); recorded test keypoint counts ranged from 264 to 500 (mean 494.90). Extraction device: cpu.
- **ORB:** uint8 descriptors (32 bytes, 32 bytes per feature); recorded test keypoint counts ranged from 366 to 500 (mean 499.23). Extraction device: cpu.

The descriptor footprint is smallest for the binary ORB representation and largest for SIFT; this is a storage trade-off, not an accuracy claim. Feature counts can vary below the 500 cap, so runtime and matching outputs should be interpreted alongside actual counts. L2 and Hamming distances have different units and must not be directly compared.

## 13. Experimental limitations

- XFeat's metadata identifies the Torch Hub repository and pretrained entry point but does not pin an immutable upstream revision or weights checksum.
- Metadata does not record a project source commit or manifest checksum.
- Runtime hardware is heterogeneous: XFeat inference is GPU-based, while SIFT/ORB extraction and all matching are CPU-based.
- Persisted benchmark CSVs contain descriptor shapes/dtypes/storage records, not the raw descriptor arrays.
- Per-pair matching CSVs retain summaries of ten calls, not every raw timing sample.
- Recorded platform: Windows-11-10.0.26300-SP0.
- Results describe this HPatches split and frozen configuration; they do not establish universal method superiority.

## 14. Overall conclusions

Within this held-out test set, correspondence precision, geometric verification, descriptor storage, and runtime expose different trade-offs; no single metric captures all of them. Use pooled and mean per-pair precision as distinct estimands, report homography success separately from geometric error, and retain descriptor representation and hardware context with all runtime values. No parameters were changed using test results.

## Figures

- `figures/matching_precision.png`
- `figures/nn_vs_mnn.png`
- `figures/illumination_vs_viewpoint.png`
- `figures/homography_comparison.png`
- `figures/extraction_runtime.png`
- `figures/matching_runtime.png`
- `figures/descriptor_storage.png`
