# XFeat Development-Split Analysis

## Scope and evidence

This analysis uses only the existing HPatches development outputs:

- [`xfeat_dev_results.csv`](../xfeat/xfeat_dev_results.csv)
- [`xfeat_dev_summary.csv`](../xfeat/xfeat_dev_summary.csv)
- [`xfeat_extraction_per_image.csv`](../benchmarking/xfeat/xfeat_extraction_per_image.csv)
- [`xfeat_extraction_summary.csv`](../benchmarking/xfeat/xfeat_extraction_summary.csv)
- [`xfeat_matching_per_pair.csv`](../benchmarking/xfeat/xfeat_matching_per_pair.csv)
- [`xfeat_matching_summary.csv`](../benchmarking/xfeat/xfeat_matching_summary.csv)
- [`xfeat_benchmark_metadata.json`](../benchmarking/xfeat/xfeat_benchmark_metadata.json)

The split contains 10 sequences (5 illumination, 5 viewpoint), 60 unique images,
and 50 reference-to-target pairs. Matching and evaluation have 50 NN and 50 MNN
records. The test split was not used in this analysis.

## Matching quality

| Category | Method | Pairs | Matches | GT-correct | Micro precision | Mean pair precision |
|---|---:|---:|---:|---:|---:|---:|
| Illumination | NN | 25 | 12,500 | 4,152 | 33.22% | 33.22% |
| Illumination | MNN | 25 | 6,724 | 4,055 | 60.31% | 59.12% |
| Viewpoint | NN | 25 | 12,500 | 1,714 | 13.71% | 13.71% |
| Viewpoint | MNN | 25 | 4,650 | 1,504 | 32.34% | 30.35% |
| Overall | NN | 50 | 25,000 | 5,866 | 23.46% | 23.46% |
| Overall | MNN | 50 | 11,374 | 5,559 | 48.87% | 44.73% |

Ground-truth correctness is determined by transforming each reference keypoint
with the supplied homography and testing whether its reprojection error is
strictly below 3 pixels. Micro precision pools all matches; mean pair precision
weights each image pair equally. These are different aggregations, as shown by
the MNN values.

The paired comparison gives a clear quantity-versus-precision trade-off:

| Paired outcome | Result |
|---|---:|
| Pairs with higher MNN precision | 49 / 50 |
| Pairs with higher NN precision | 1 / 50 |
| Pair with lower MNN precision | `v_bip/6.png` |
| Pairs with more NN-correct matches | 43 / 50 |
| Pairs with more MNN-correct matches | 0 / 50 |
| Pairs with equal correct-match counts | 7 / 50 |
| Pairs with lower MNN median grid error | 29 / 50 |
| Pairs with lower NN median grid error | 21 / 50 |

MNN returns 54.50% fewer matches than NN overall while retaining 94.77% of
NN's total GT-correct correspondences. Its overall micro precision is higher by
25.41 percentage points. Thus MNN is more selective, but it does not maximize
the number of correct correspondences or improve every pair.

## RANSAC and homography geometry

RANSAC inliers are evaluated separately from GT correspondence correctness.
The pooled RANSAC GT precision is the fraction of RANSAC inliers that are
GT-correct; correct-match retention is the fraction of all GT-correct matches
retained as RANSAC inliers. Inlier counts are pooled across the category.

| Category | Method | Inliers | Outliers | Mean pair inlier ratio | Pooled RANSAC GT precision | Correct-match retention |
|---|---:|---:|---:|---:|---:|---:|
| Illumination | NN | 4,240 | 8,260 | 33.92% | 95.47% | 97.50% |
| Illumination | MNN | 4,151 | 2,573 | 60.64% | 96.41% | 98.69% |
| Viewpoint | NN | 1,481 | 11,019 | 11.85% | 88.52% | 76.49% |
| Viewpoint | MNN | 1,503 | 3,147 | 30.45% | 92.75% | 92.69% |
| Overall | NN | 5,721 | 19,279 | 22.88% | 93.67% | 91.36% |
| Overall | MNN | 5,654 | 5,720 | 45.54% | 95.44% | 97.07% |

All 50 NN and all 50 MNN homographies were returned and evaluable. This is an
estimation/evaluation count, not a claim that every estimated homography is
accurate.

| Category | Method | Mean corner error (px) | Mean per-pair median grid error (px) | Mean per-pair P90 grid error (px) | Worst pair median grid error (px) | Worst pair P90 grid error (px) | Sampled horizon-crossing diagnostics |
|---|---:|---:|---:|---:|---:|---:|---:|
| Illumination | NN | 3.16 | 1.46 | 3.61 | 15.46 | 38.99 | 0 / 25 |
| Illumination | MNN | 1.89 | 0.96 | 2.28 | 3.50 | 10.39 | 0 / 25 |
| Viewpoint | NN | 241.32 | 77.06 | 199.62 | 889.12 | 1,917.63 | 3 / 25 |
| Viewpoint | MNN | 79.91 | 5.47 | 20.09 | 51.31 | 95.72 | 0 / 25 |
| Overall | NN | 122.24 | 39.26 | 101.61 | 889.12 | 1,917.63 | 3 / 50 |
| Overall | MNN | 40.90 | 3.22 | 11.19 | 51.31 | 95.72 | 0 / 50 |

The first three error columns are averages of per-pair statistics; the two
“worst pair” columns are maxima across pairs. The very large viewpoint errors
show why averages alone understate failure severity. For example, NN on
`v_underground/6.png` has a maximum grid error of 9,012.98 px and a sampled
horizon-crossing flag. MNN on `v_charing/6.png` has a maximum corner/grid error
of 5,128.14 px despite no sampled horizon-crossing flag. The horizon diagnostic
checks the sampled 5x5 grid and is not an analytical guarantee about the
continuous image area.

MNN improves the aggregate viewpoint geometry substantially, but the
`v_charing/6.png` extreme shows that MNN does not eliminate catastrophic
homography estimates. Conversely, strong inlier precision or retention alone
does not guarantee low image-wide geometric error.

## Runtime and descriptor storage

Extraction timings are per image. Model inference covers `detectAndCompute`;
complete feature extraction covers that same inference plus GPU-to-CPU output
transfer and NumPy conversion. Disk loading and preprocessing are measured
separately. Timing used CUDA synchronization and the actual device was CUDA.

| Category | Measurement | Mean (ms) | Median (ms) | SD (ms) | P90 (ms) | Min (ms) | Max (ms) | Throughput (images/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Illumination | Model inference | 19.149 | 12.345 | 21.339 | 23.579 | 7.295 | 102.659 | 52.22 |
| Illumination | Full extraction | 19.489 | 12.681 | 21.334 | 23.780 | 7.536 | 102.991 | 51.31 |
| Viewpoint | Model inference | 19.247 | 19.931 | 6.668 | 22.863 | 8.534 | 47.079 | 51.96 |
| Viewpoint | Full extraction | 19.489 | 20.135 | 6.649 | 23.055 | 8.769 | 47.278 | 51.31 |
| Overall | Model inference | 19.198 | 17.626 | 15.674 | 22.863 | 7.295 | 102.659 | 52.09 |
| Overall | Full extraction | 19.489 | 17.901 | 15.666 | 23.055 | 7.536 | 102.991 | 51.31 |

The mean full-extraction time exceeds model-inference time by about 0.291 ms
per image in this run. This difference includes output transfer/conversion and
small measurement-boundary overhead; it should not be interpreted as a
standalone transfer-only benchmark.

Two illumination images dominate the extraction tail:

| Image | Model inference (ms) | Full extraction (ms) |
|---|---:|---:|
| `i_castle/5.png` | 102.659 | 102.991 |
| `i_fruits/1.png` | 86.247 | 86.430 |

The viewpoint maximum is `v_underground/1.png` at 47.079 ms inference and
47.278 ms full extraction. One extraction observation per image cannot
establish whether these are repeatable image-specific costs or run-to-run
variation.

| Category | Method | Pairs | Mean (ms/pair) | Median | SD | P90 | Min | Max pair mean | Pairs/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Illumination | NN | 25 | 0.913 | 0.851 | 0.196 | 1.111 | 0.728 | 1.607 | 1,094.87 |
| Viewpoint | NN | 25 | 1.270 | 1.025 | 1.023 | 1.525 | 0.755 | 6.049 | 787.23 |
| Overall | NN | 50 | 1.092 | 0.920 | 0.751 | 1.334 | 0.728 | 6.049 | 915.91 |
| Illumination | MNN | 25 | 1.651 | 1.597 | 0.272 | 1.875 | 1.363 | 2.458 | 605.75 |
| Viewpoint | MNN | 25 | 2.307 | 1.966 | 1.620 | 2.730 | 1.415 | 9.830 | 433.37 |
| Overall | MNN | 50 | 1.979 | 1.760 | 1.197 | 2.464 | 1.363 | 9.830 | 505.27 |

Matching values summarize each pair’s 10 CPU-timed calls to the existing
`match_features()` function; the table's SD/P90/max are across pair-level mean
times. The pair `v_apprentices/2.png` is a runtime outlier: its per-pair mean is
6.049 ms for NN and 9.830 ms for MNN, with individual repetition maxima of
12.497 ms and 34.500 ms respectively. The observed overall MNN mean is about
1.81x the NN mean. These timings include the existing matching wrapper and
matcher setup, not only the inner distance calculation.

Every image produced 500 descriptors of shape 500x64 and dtype float32:

| Quantity | Value |
|---|---:|
| Descriptor-array storage per image | 128,000 bytes (125 KiB) |
| Descriptor-array storage across 60 images | 7,680,000 bytes (7.32 MiB) |
| Descriptor dimensions / dtype | 64 / float32 |

These are descriptor-array bytes only. They exclude keypoints, scores, model
weights, Python objects, and other feature-record overhead.

## Figure interpretation

The inspected figures are in
[`results/benchmarking/xfeat/figures/`](../benchmarking/xfeat/figures/). Each
has both PNG and PDF exports.

| Figure | Interpretation |
|---|---|
| [`01_extraction_mean_vs_median.png`](../benchmarking/xfeat/figures/01_extraction_mean_vs_median.png) | Illumination's mean (19.49 ms) is much higher than its median (12.68 ms), reflecting the two very slow illumination observations. Viewpoint mean and median are closer (19.49 vs. 20.13 ms). The overall mean is similar to the two category means, but the distribution is not symmetric. |
| [`02_inference_vs_extraction.png`](../benchmarking/xfeat/figures/02_inference_vs_extraction.png) | Full extraction is slightly slower than inference in all groups, consistent with the added CPU transfer/conversion. The small gap does not mean preprocessing or disk loading is included; both remain separate timings. |
| [`03_matching_nn_vs_mnn.png`](../benchmarking/xfeat/figures/03_matching_nn_vs_mnn.png) | MNN has larger mean and median matching latency than NN. The mean is higher than the median for both, particularly for MNN, indicating that slow pairs/repetitions influence average latency. |
| [`04_matching_by_category.png`](../benchmarking/xfeat/figures/04_matching_by_category.png) | Viewpoint matching has higher mean latency than illumination for both methods. This is partly sensitive to the `v_apprentices/2.png` timing outlier, so the category mean should be read alongside per-pair timing data. |
| [`05_extraction_runtime_distribution.png`](../benchmarking/xfeat/figures/05_extraction_runtime_distribution.png) | The per-image points expose two illumination observations above 80 ms and one viewpoint observation near 47 ms. The boxplot, median, mean marker, and individual points show that a single mean is not representative of the long-tailed illumination timings. |

The figures are descriptive, not uncertainty plots: they do not include
confidence intervals or repeated extraction measurements. The first four use
aggregated means/medians; figure 5 is the only one displaying all per-image
extraction observations.

## Findings, caveats, and next step

1. MNN is the stronger choice when match precision and reliable RANSAC retention
   are the priority. It gives notably higher precision for both categories,
   with the strongest absolute precision still occurring on illumination pairs.
2. NN retains more correct matches on most pairs, but its viewpoint precision
   and image-wide homography geometry are weak. MNN reduces rather than removes
   viewpoint failures.
3. Illumination performance is substantially better than viewpoint performance
   for matching and geometric accuracy. A high count of estimated/evaluable
   homographies must not be reported as a high homography success rate without
   an accuracy criterion.
4. The benchmark ran on Python 3.15.2, PyTorch 2.15.0+cu132, OpenCV 5.1.0,
   NumPy 2.5.5, CUDA 13.2, and an NVIDIA GeForce RTX 3050 Laptop GPU. Matching
   was CPU-timed; extraction ran on CUDA. These timings are not directly
   comparable to future CPU-only SIFT/ORB measurements without clearly
   qualifying hardware and execution differences.
5. This is a small development subset and a single extraction timing per image.
   The test split remains held out. The benchmark contains substantial timing
   outliers, especially for extraction on two illumination images and matching
   on one viewpoint pair. Repeat runs in a controlled environment would be
   needed to estimate stable runtime distributions.
6. The grid horizon indicator is sampled on a 5x5 grid; it is not a continuous
   geometric proof. Very large projection errors can also occur without a
   sampled horizon-crossing flag, as shown by MNN on `v_charing/6.png`.

No SIFT/ORB comparison or held-out test conclusion is made here. The next
project step is to freeze the development protocol before evaluating the
untouched test split.
