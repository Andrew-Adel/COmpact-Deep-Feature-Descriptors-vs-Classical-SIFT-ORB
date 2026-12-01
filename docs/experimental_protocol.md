# Experimental Protocol

## 1. Objective and scope

The project compares a pretrained local-feature method (XFeat) with classical
SIFT and ORB on HPatches, focusing on feature extraction, descriptor matching,
ground-truth correspondence accuracy, RANSAC-based homography estimation,
geometric error, runtime, and descriptor-array storage.

This protocol freezes the XFeat evaluation and the shared HPatches evaluation
settings before held-out test evaluation. XFeat is inference-only: no training
or fine-tuning is performed. XFeat has been evaluated on development and test.
SIFT and ORB have now been evaluated and benchmarked on development and test
using the frozen settings. No unified comparison is included here.

## 2. Dataset

The project uses the full-image HPatches sequences dataset. The prepared
project subset contains 50 sequences: 25 illumination and 25 viewpoint
sequences. Each sequence contains six PNG images and five homographies from
image 1 to images 2 through 6. This gives 300 images and 250
reference-to-target pairs.

Images were converted from PPM to RGB PNG without resizing or cropping. The
homography files were copied from the original dataset; their coordinate
systems therefore remain the original full-image coordinates.

## 3. Development and held-out test split

| Split | Illumination sequences | Viewpoint sequences | Total sequences | Unique images | Pairs |
|---|---:|---:|---:|---:|---:|
| Development | 5 | 5 | 10 | 60 | 50 |
| Test | 20 | 20 | 40 | 240 | 200 |
| Total | 25 | 25 | 50 | 300 | 250 |

Every sequence contributes five pairs: `1.png` is the reference and
`2.png`–`6.png` are targets. There are 25 development pairs and 100 test pairs
in each category.

The current manifest assigns these sequences:

| Split | Category | Sequences |
|---|---|---|
| Development | Illumination | `i_autannes`, `i_castle`, `i_fruits`, `i_porta`, `i_steps` |
| Development | Viewpoint | `v_apprentices`, `v_bip`, `v_charing`, `v_tabletop`, `v_underground` |
| Test | Illumination | `i_bologna`, `i_bridger`, `i_brooklyn`, `i_chestnuts`, `i_dc`, `i_dome`, `i_duda`, `i_fenis`, `i_lionday`, `i_lionnight`, `i_nijmegen`, `i_objects`, `i_pencils`, `i_santuario`, `i_school`, `i_smurf`, `i_toy`, `i_village`, `i_whitebuilding`, `i_zion` |
| Test | Viewpoint | `v_adam`, `v_artisans`, `v_bark`, `v_birdwoman`, `v_courses`, `v_dogman`, `v_feast`, `v_gardens`, `v_graffiti`, `v_home`, `v_machines`, `v_man`, `v_pomegranate`, `v_posters`, `v_strand`, `v_there`, `v_wapping`, `v_war`, `v_weapons`, `v_wounded` |

The manifest is authoritative for split membership and pair paths. Do not
reconstruct or resample the split during evaluation. The dataset preparation
script defaults to seed 42, samples 25 sequences per category without
replacement, uses independent random generators (seed 42 for illumination and
43 for viewpoint), and assigns the first five samples to development and the
remaining 20 to test. These are preparation-script defaults; the existing
manifest, not a rerun of sampling, defines the experiment being evaluated.

## 4. Manifest and selection validation

[`data/hpatches/manifest.csv`](../data/hpatches/manifest.csv) has the columns
`split`, `category`, `sequence`, `reference_image`, `target_image`, and
`homography`. Paths are relative to `data/hpatches`.

The current manifest was checked and contains 250 unique records: 50
development and 200 test pairs, with the category and sequence counts shown
above. All referenced reference images, target images, and homography files
exist. The source loader validates the manifest columns, supported categories,
and referenced files; the benchmark loader also rejects duplicate pair
records in the selected split. [`data/hpatches/SHA256SUMS.txt`](../data/hpatches/SHA256SUMS.txt)
contains checksums for the prepared dataset files.

Before any future evaluation, validate the manifest and files again. Do not
regenerate the subset or modify the manifest to resolve a missing or malformed
record; report the problem and preserve the original split.

## 5. Image preprocessing

The dataset images are not resized or cropped. During XFeat extraction,
`cv2.imread` loads a color image in BGR order; the extractor converts it to RGB,
casts pixels to `float32`, divides by 255, changes the array to CHW order, adds
a batch dimension, and transfers the tensor to the selected device. No
coordinate transformation is applied because image coordinates are
unchanged.

Disk loading and preprocessing are measured separately in the benchmark. SIFT
and ORB read the same source images, convert BGR to single-channel `uint8`
grayscale, and do not resize or crop. Their returned keypoint coordinates use
the original image pixel coordinate system.

## 6. Feature extraction configuration

The XFeat extractor loads the pretrained
`verlab/accelerated_features` Torch Hub entry point (`XFeat`, `pretrained=True`)
and sets the model to evaluation mode. The code invokes `detectAndCompute`
under `torch.inference_mode()`. No training or fine-tuning is performed.

The extractor selects CUDA when available and otherwise selects CPU. The model
implementation has its own device selection; the benchmark records and prints
the actual model device. The recorded development benchmark ran on `cuda`.
Do not assume that passing a CPU image tensor forces CPU inference.

The Phase 3 SIFT baseline uses `cv2.SIFT_create(nfeatures=500)`. Remaining
OpenCV SIFT parameters are left at their library defaults. Images are read in
BGR, converted to single-channel `uint8` grayscale, and processed without
resizing or cropping. SIFT runs on the CPU; returned `(x, y)` coordinates are
in the original image pixel coordinate system, and the score array contains
OpenCV keypoint responses. A stable descending-response cap enforces the 500
feature maximum if OpenCV returns more features tied at its cutoff.

The Phase 4 ORB baseline uses `cv2.ORB_create(nfeatures=500)` with the
documented OpenCV parameters recorded in its evaluation and benchmark
metadata: scale factor 1.2, 8 levels, edge threshold 31, first level 0,
`WTA_K=2`, Harris scoring, patch size 31, and FAST threshold 20. ORB runs on
the CPU and returns original-image `(x, y)` coordinates, float32 keypoint
scores, and binary descriptors. A stable descending-response cap enforces the
500-feature maximum. `WTA_K=2` selects ordinary Hamming distance.

## 7. Feature budget

The maximum feature budget is 500 for XFeat, SIFT, and ORB. This is a maximum,
not a guarantee that every image produces exactly 500 keypoints. The XFeat
benchmark validates counts within 0–500; the SIFT and ORB extractors enforce
the same maximum.

The recorded development benchmark produced 500 features per image, but that
observed count does not change the configured maximum.

## 8. Descriptor representation and storage

The XFeat extractor returns:

- Keypoints: `(N, 2)`, `float32`.
- Descriptors: `(N, 64)`, `float32`.
- Scores: `(N,)`, `float32`.

The benchmark validates the descriptor dimension and dtype and calculates
descriptor storage from the actual NumPy array's `descriptors.nbytes`. For the
recorded 500-by-64 arrays, this is 128,000 bytes per image. This is
descriptor-array storage only; it excludes keypoints, scores, model weights,
Python objects, and other feature-record overhead.

SIFT returns keypoints as `(N, 2)` `float32`, descriptors as `(N, 128)`
`float32`, and keypoint responses as `(N,)` `float32`. When no keypoints are
detected, it returns correctly shaped empty arrays. Its descriptor storage is
measured from the NumPy array's `nbytes`; 500 full descriptors occupy 256,000
bytes per image, excluding other feature data and object overhead.

ORB returns keypoints as `(N, 2)` `float32`, descriptors as `(N, 32)` `uint8`,
and keypoint responses as `(N,)` `float32`. The 32-byte descriptor contains
256 bits. Empty outputs retain these shapes and dtypes. Descriptor storage is
measured from the actual NumPy descriptor array's `nbytes`; 500 descriptors
occupy 16,000 bytes per image, excluding keypoints, scores, and other record
overhead.

The shared matcher preserves XFeat/SIFT `float32` descriptors and uses L2;
ORB `uint8` descriptors remain binary and use Hamming. It rejects mixed or
unsupported descriptor dtypes and incompatible explicit distance metrics.

## 9. NN and MNN matching

XFeat and SIFT use the shared `match_features()` function with `cv2.NORM_L2`.
ORB uses the same function with `cv2.NORM_HAMMING`; the matcher can infer the
appropriate metric from the supported descriptor dtype, and rejects an
incompatible explicit metric.

- **NN:** OpenCV `BFMatcher` with `crossCheck=False`; `match()` returns the
  nearest target descriptor for each query descriptor.
- **MNN:** OpenCV `BFMatcher` with `crossCheck=True`; a match is retained only
  when the nearest-neighbor assignment is reciprocal.

There is no ratio test in this path. Returned matches are sorted by descriptor
distance. Features are cached by unique image; matching time excludes feature
extraction. The matching benchmark uses two unmeasured warm-up calls per method
on its first pair, then ten timed calls per pair and method.

## 10. Ground-truth correspondence correctness

For each tentative match, the reference keypoint is projected into the target
image using the manifest's `H_1_k` homography. The Euclidean distance between
the projected coordinate and the matched target keypoint is the reprojection
error. A correspondence is correct only when:

```text
reprojection_error < 3.0 pixels
```

The threshold is strict. Matching precision is `correct_matches / total_matches`;
an empty match set has precision 0 in the evaluator. Ground-truth correctness
is evaluated independently of RANSAC's inlier classification.

## 11. Homography estimation and RANSAC

The evaluator estimates a homography using matched keypoint coordinates only;
the ground-truth homography is not passed to RANSAC. It calls OpenCV
`findHomography` with:

| Setting | Frozen value |
|---|---:|
| Method | `cv2.RANSAC` |
| Reprojection threshold | 3.0 pixels |
| Maximum iterations | 2,000 |
| Confidence | 0.999 |
| OpenCV RNG seed | 42 |

The evaluator calls `cv2.setRNGSeed(42)` before processing pairs. Fewer than
four correspondences or a failed OpenCV estimate yields no estimated
homography. RANSAC inliers and outliers are recorded separately from GT-correct
and GT-incorrect matches; TP, FP, FN, and TN compare those two classifications.

## 12. Geometric accuracy metrics

An estimated homography is evaluated against the ground truth using the
reference image coordinate frame:

- Reprojection errors at the four image corners.
- Reprojection error at the image center.
- Errors on a regular 5-by-5 grid spanning the reference image.
- Mean, median, P90, and maximum grid error.
- Valid and invalid grid-point counts and valid ratio.
- Homogeneous-denominator stability values.
- A possible horizon-crossing indicator based on denominator signs at the
  sampled grid locations.

Non-finite projections and grid denominators with absolute value at or below
`1e-8` are excluded from grid error statistics. The horizon indicator is
sampled, not an analytical proof that the continuous image region contains or
does not contain a projective horizon. A returned/evaluable matrix is not by
itself a successful or accurate homography; report the geometric metrics and
status separately.

## 13. Runtime benchmarking methodology

The benchmark uses `time.perf_counter()` and loads the model once. Model
loading and warm-up are excluded from the recorded extraction times. Five
images are used for extraction warm-up.

| Measurement | Included | Excluded |
|---|---|---|
| Disk loading | `cv2.imread` for the image | Preprocessing and inference |
| Preprocessing | BGR-to-RGB conversion, float conversion and scaling, tensor layout/batch creation, and device transfer | Disk read and XFeat `detectAndCompute` |
| Model inference | XFeat `detectAndCompute`; CUDA is synchronized immediately before and after the call | Disk loading, preprocessing, output transfer to CPU, and NumPy conversion |
| Full feature extraction | One inference plus transfer of keypoints, descriptors, and scores to CPU and conversion to NumPy arrays | Model loading, warm-up, disk loading, and preprocessing |
| Feature matching | The complete CPU wall-clock call to `match_features()` using cached descriptor arrays | Feature extraction and image loading |
| Descriptor-array storage | Actual NumPy descriptor array `nbytes` | Keypoints, scores, model weights, and all other record overhead |

Each of the 60 unique development images is extracted once after warm-up.
Matching uses cached CPU NumPy descriptors, L2, NN and MNN, two warm-ups per
method, and ten timed repetitions for every one of the 50 pairs. Matching
timings include the wrapper's array normalization, BFMatcher construction,
matching, and match sorting—not only the inner distance computation.

Extraction summaries are calculated over image observations. Matching
summaries are calculated over the per-pair mean runtimes; the per-pair CSV
also stores statistics across that pair's ten repetitions. Standard deviation
uses the sample standard deviation (`ddof=1`); P90 uses NumPy's default
percentile calculation. Throughput is `1000 / mean_runtime_ms`.

The benchmark checks the actual model device and synchronizes CUDA for timed
GPU inference. Its recorded run identifies the execution device as CUDA. CPU
matching times are independent of CUDA.

The SIFT benchmark is CPU-only and has no model-inference or GPU-transfer
stage. Its extraction runtime includes `detectAndCompute` and feature-array
preparation; disk loading and BGR-to-grayscale preprocessing are timed
separately. It uses five unmeasured image warm-ups, two unmeasured matching
warm-ups per method on the first pair, and ten timed matching calls per pair
and method. Descriptor storage is the SIFT descriptor array's `nbytes`.

The ORB benchmark is also CPU-only. Its extraction runtime includes
`detectAndCompute` and keypoint, descriptor, and score array preparation;
disk loading and BGR-to-grayscale preprocessing are timed separately. It uses
five unmeasured image warm-ups, two unmeasured matching warm-ups per method on
the first pair, and ten timed matching calls per pair and method. Matching
uses cached `uint8` descriptors and Hamming distance. Descriptor storage is
the ORB descriptor array's `nbytes`.

## 14. Hardware and software environment

The values below are from
[`xfeat_benchmark_metadata.json`](../results/benchmarking/xfeat/xfeat_benchmark_metadata.json),
not inferred from a different interpreter or machine:

| Component | Recorded value |
|---|---|
| Python | 3.15.2 |
| PyTorch | 2.15.0+cu132 |
| OpenCV | 5.1.0 |
| NumPy | 2.5.5 |
| CUDA | 13.2 |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU |
| CPU | Intel64 Family 6 Model 141 Stepping 1, GenuineIntel |
| CPU architecture | AMD64 |
| XFeat execution device | `cuda` |

The environment metadata records the actual hardware and software for the
development benchmark. Future runs must retain their own metadata; do not
assume these values describe another host or runtime.

## 15. Outputs and reproducibility

The split-aware evaluator writes these files under the requested split:

- `results/xfeat/<split>/matching_results.csv`
- `results/xfeat/<split>/summary.csv`
- `results/xfeat/<split>/metadata.json`

For example, development and held-out test outputs are stored separately in
`results/xfeat/dev/` and `results/xfeat/test/`. The evaluator no longer
overwrites the historical root-level development CSVs.

The benchmark writes the same five files to the selected split directory:

- `xfeat_extraction_per_image.csv`
- `xfeat_extraction_summary.csv`
- `xfeat_matching_per_pair.csv`
- `xfeat_matching_summary.csv`
- `xfeat_benchmark_metadata.json`

From the repository root, using the existing virtual environment, select the
split explicitly for either the evaluator or benchmark. Both default to
development when `--split` is omitted:

```powershell
.\.venv\Scripts\python.exe -m scripts.matching.evaluate_xfeat_dataset --split dev
.\.venv\Scripts\python.exe -m scripts.matching.evaluate_xfeat_dataset --split test
.\.venv\Scripts\python.exe -m scripts.benchmarking.benchmark_xfeat --split dev
.\.venv\Scripts\python.exe -m scripts.benchmarking.benchmark_xfeat --split test
```

The evaluation command reads only the selected manifest split and writes to
that split's output directory. The benchmark preserves the historical
development output directory `results/benchmarking/xfeat/` and writes test
benchmark files separately under `results/benchmarking/xfeat/test/`. Do not
regenerate the dataset as part of evaluation.

The SIFT evaluator writes `matching_results.csv`, `summary.csv`, and
`metadata.json` under `results/sift/<split>/`. Its benchmark writes per-image
and per-pair CSVs, summaries, and metadata under
`results/benchmarking/sift/<split>/`. Both default to development and accept
`--split dev` or `--split test`:

```powershell
.\.venv\Scripts\python.exe -m scripts.matching.evaluate_sift_dataset --split dev
.\.venv\Scripts\python.exe -m scripts.matching.evaluate_sift_dataset --split test
.\.venv\Scripts\python.exe -m scripts.benchmarking.benchmark_sift --split dev
.\.venv\Scripts\python.exe -m scripts.benchmarking.benchmark_sift --split test
```

The ORB evaluator writes `matching_results.csv`, `summary.csv`, and
`metadata.json` under `results/orb/<split>/`. Its benchmark writes per-image
and per-pair CSVs, summaries, and metadata under
`results/benchmarking/orb/<split>/`. Both default to development and accept
`--split dev` or `--split test`:

```powershell
.\.venv\Scripts\python.exe -m scripts.matching.evaluate_orb_dataset --split dev
.\.venv\Scripts\python.exe -m scripts.matching.evaluate_orb_dataset --split test
.\.venv\Scripts\python.exe -m scripts.benchmarking.benchmark_orb --split dev
.\.venv\Scripts\python.exe -m scripts.benchmarking.benchmark_orb --split test
```

SIFT and ORB test outputs are separate from their development outputs and from
each other's outputs.

## 16. Test-set protection

The test set is held out for final evaluation:

1. Do not use test images, homographies, or results to choose or tune
   thresholds, matching behavior, feature limits, or RANSAC parameters.
2. Do not inspect test performance before the protocol is frozen.
3. Use the existing manifest's test assignments only for the final test run;
   never resample or move sequences between splits.
4. Evaluate all 40 test sequences and 200 pairs using the frozen evaluator
   settings, with 400 method-level records for NN and MNN.
5. Store test outputs separately from development outputs.
6. If a necessary protocol change is discovered, document its reason and
   impact before running test evaluation. Do not tune the change using test
   results.

XFeat, SIFT, and ORB test evaluation and benchmarking have been completed
after the protocol was frozen. No test results were used to tune parameters;
the thresholds, matching modes, feature limits, and RANSAC settings remain
the development-frozen values.

## 17. Verification status and known discrepancies

| Setting or requirement | Verification |
|---|---|
| Development/test pair, sequence, and image counts | Confirmed from the current manifest; referenced files exist and manifest rows are unique. |
| Sequence assignments and category labels | Confirmed from the manifest; preparation script defaults to five development and 20 test sequences per category. |
| XFeat model loading, preprocessing, and 500 maximum | Confirmed in the extractor and evaluator. |
| XFeat descriptor output `(N, 64)`, float32 | Declared by the extractor; benchmark validates this representation. |
| NN/MNN and XFeat L2 | Confirmed in the evaluator and benchmark; matcher uses `crossCheck=False/True`. |
| Ground-truth reprojection threshold and strict comparison | 3.0 px in evaluator; the correctness function uses `< threshold`. |
| RANSAC threshold, iterations, confidence, seed | 3.0 px, 2,000, 0.999, and 42 in the evaluator and RANSAC call. |
| Geometry sampling | Confirmed: image corners, center, and a 5x5 grid; horizon indicator is sampled. |
| Runtime measurement and hardware metadata | Confirmed in the benchmark implementation and recorded metadata. |
| XFeat test execution support | Split selection and separate outputs are implemented; the XFeat test evaluator and benchmark have been run using the frozen development protocol. |
| SIFT development and test baselines | Evaluated and benchmarked on the 10-sequence development and 40-sequence test splits; test outputs and metadata are separate. |
| ORB development and test baselines | Evaluated and benchmarked on development and test; descriptors remain `(N, 32)` `uint8` and use NN/MNN Hamming matching. |
| Shared descriptor matching | Focused tests pass for float32/L2 and uint8/Hamming in NN/MNN modes, including incompatible dtypes/metrics. |
| Test result records and metadata | Each SIFT/ORB evaluator has 400 rows (200 NN and 200 MNN); each benchmark has 240 extraction rows and 400 matching rows. Manifest identities, descriptors, summaries, and metadata were validated. |
| Development and XFeat test result preservation | SHA-256 aggregate hashes for SIFT/ORB development results and XFeat test results match the pre-run baseline. |
| Pinned XFeat source/checkpoint revision | Not recorded: the Torch Hub call names the repository and entry point but does not pin a commit or checkpoint hash. |

The SIFT and ORB baselines reuse the frozen ground-truth, RANSAC, and
geometric-evaluation parameters; they do not change those protocol values.
