# Compact Deep Feature Descriptors vs. Classical SIFT/ORB

<!-- M3_FINAL_EVALUATION_START -->
## Final evaluation — Compact Deep Features vs. SIFT & ORB

[![Watch the 200-pair HPatches evaluation](assets/demo.gif)](assets/DIP_M3_Visual_Demo_Reviewed.mp4)

**[Full 3:51 video (MP4)](assets/DIP_M3_Visual_Demo_Reviewed.mp4)** · **[Final Milestone 3 report (PDF)](report/milestone3_report.pdf)** · **[Report source (LaTeX)](report/milestone3_report.tex)** · **[Reproduced Linux test results](results/final_test_ubuntu/)**

We independently executed **XFeat (CUDA, GTX 1660 Ti)**, **SIFT (CPU)**, and **ORB (CPU)** on **200 held-out HPatches image pairs**, with a **500-keypoint cap**, **NN/MNN matching**, **3-pixel GT correctness threshold**, and shared RANSAC evaluation.

| Method | NN pooled precision | MNN pooled precision | MNN mean pair-median grid error | MNN pairs with median error <= 3 px |
|---|---:|---:|---:|---:|
| **XFeat** | 19.90% | 41.91% | **26.257 px** | 73.5% |
| **SIFT** | 22.15% | **52.37%** | 90.683 px | **76.0%** |
| **ORB** | **25.58%** | 49.01% | 65.299 px | 58.5% |

**Interpretation:** ORB has the highest NN precision, SIFT the highest MNN precision and typical-pair reliability, while XFeat has the lowest *mean* pair-median geometric error. No single algorithm wins every metric. The mean error is sensitive to rare large failures; the PDF also reports robust medians.

**Evidence and limitations:** Each of the 200 pairs appears briefly in the video; highlighted correspondence examples are illustrative re-extractions. Their GT-correctness labels were withheld after a visualization audit. Numerical summaries come from the independent full evaluation CSVs. The older Windows-based performance timings are **not** claimed as timings on this Linux GPU. The original `results/comparison/test/` remains an archival result set; the fresh experiment is in `results/final_test_ubuntu/`.
<!-- M3_FINAL_EVALUATION_END -->

This repository contains the implementation and experimental results for the
CSE681 (PG2024) project **Compact Deep Feature Descriptors vs. Classical
SIFT/ORB**. It compares pretrained XFeat with OpenCV SIFT and ORB on a
manifest-defined subset of HPatches image sequences.

The project provides feature extraction, nearest-neighbor matching, geometric
evaluation, runtime and descriptor-storage benchmarks, and a unified
test-split comparison. The experimental settings and data-preparation rules
are described in [the frozen protocol](docs/experimental_protocol.md).

## Project layout

| Path | Contents |
| --- | --- |
| `data/hpatches/` | Prepared images, homographies, `manifest.csv`, and dataset checksums. |
| `scripts/prepare_team_dataset.py` | Builds the prepared subset from the official HPatches full-image ZIP. |
| `scripts/xfeat/`, `scripts/sift/`, `scripts/orb/` | Feature extractors and focused extractor checks/demos. |
| `scripts/matching/` | Shared matching and geometric-evaluation helpers, dataset evaluators, and diagnostics. |
| `scripts/benchmarking/` | Per-method benchmark scripts and the XFeat benchmark plotting script. |
| `scripts/analysis/` | Test-result loading, validation, aggregation, reporting, and comparison tests. |
| `results/` | Persisted method evaluations, benchmarks, comparison tables, figures, and metadata. |
| `docs/experimental_protocol.md` | Frozen experimental protocol. |
| `report/` | M2 progress and M3 final report sources and outputs. |

Run commands from the repository root. The scripts use repository-relative
paths. A Python environment with the libraries imported by the scripts is
required; XFeat requires PyTorch and may download its pretrained Torch Hub
model on first use. CUDA is used for XFeat when available. SIFT, ORB, and
matching run on the CPU in the benchmark workflow. No dependency lock or
requirements file is currently provided.

## Dataset

The checked-in manifest, `data/hpatches/manifest.csv`, is the authority for
sequence membership, split, category, image paths, and homography paths. The
prepared subset contains 50 sequences: 10 development sequences (5
illumination and 5 viewpoint), and 40 test sequences (20 of each category).
Each sequence contributes six images and five reference-to-target pairs:

| Split | Sequences | Unique images | Pairs |
| --- | ---: | ---: | ---: |
| Development (`dev`) | 10 | 60 | 50 |
| Held-out test (`test`) | 40 | 240 | 200 |
| Total | 50 | 300 | 250 |

Images are retained at their original dimensions, and homographies use the
same pixel coordinate system. The test split is held out: use development
results for iteration and do not tune parameters from test results.

### Rebuild the prepared dataset

If the prepared data is absent, obtain the official **full-image HPatches
sequences ZIP** (not the patch ZIP) and run:

```powershell
python -m scripts.prepare_team_dataset `
  --archive "path\to\hpatches-sequences-release.zip" `
  --out "data\hpatches"
```

The default seed and per-category split sizes produce 5 development and 20
test sequences of each category. The script creates six PNG images and five
homography files per sequence, plus `manifest.csv` and `SHA256SUMS.txt`. It
refuses to write into a non-empty output directory; do not run it over the
existing prepared dataset unless intentionally rebuilding into a clean
location.

## Typical workflow

### Evaluate methods

Each evaluator reads the selected rows from the manifest, loads the referenced
images and ground-truth homographies, extracts features once per unique image,
and produces NN and MNN geometric-evaluation records. `--split` accepts `dev`
or `test` and defaults to `dev`.

```powershell
python -m scripts.matching.evaluate_xfeat_dataset --split dev
python -m scripts.matching.evaluate_sift_dataset --split dev
python -m scripts.matching.evaluate_orb_dataset --split dev
```

To evaluate the held-out test split, explicitly replace `dev` with `test`.
Evaluation outputs are written separately to `results/{xfeat,sift,orb}/{split}/`.
Each directory contains `matching_results.csv`, `summary.csv`, and
`metadata.json`. The evaluators validate their outputs and protect other
methods' result directories.

### Benchmark methods

The benchmark scripts use the selected manifest split and report per-image
extraction measurements, per-pair matching measurements, summaries, descriptor
storage, and environment/configuration metadata. Each supports `--split dev`
or `--split test`, defaulting to `dev`.

```powershell
python -m scripts.benchmarking.benchmark_xfeat --split dev
python -m scripts.benchmarking.benchmark_sift --split dev
python -m scripts.benchmarking.benchmark_orb --split dev
```

Benchmark outputs are stored under `results/benchmarking/{method}/{split}/`.
For historical compatibility, XFeat development outputs are stored directly
under `results/benchmarking/xfeat/`; XFeat test outputs are under
`results/benchmarking/xfeat/test/`. Each benchmark writes extraction and
matching detail CSVs, summary CSVs, and a benchmark metadata JSON file.

### Generate the unified test comparison

After all three methods have test evaluation and benchmark outputs, validate
and compare those persisted results:

```powershell
python -m scripts.analysis.compare_methods
```

This command does not rerun extraction, matching, or homography experiments.
It reads the test manifest, evaluation outputs, benchmark outputs, and
metadata, validates input/output coverage, then writes tables, a report, and
figures to `results/comparison/test/`. If the named comparison outputs already
exist, pass `--force` to replace those outputs; unrelated files in that
directory are left untouched.

Generate the existing XFeat development benchmark figures with:

```powershell
python -m scripts.benchmarking.plot_xfeat_benchmark
```

This reads the XFeat development benchmark CSVs and metadata and writes PNG
and PDF figures under `results/benchmarking/xfeat/figures/`.

### Run focused unit tests

The following command runs the unit-test modules for the shared matcher,
extractor behavior, and comparison calculations:

```powershell
python -m unittest `
  scripts.matching.test_feature_matching_types `
  scripts.sift.test_feature_extraction_sift `
  scripts.orb.test_feature_extraction_orb `
  scripts.analysis.test_comparison
```

The scripts named `scripts/xfeat/test_feature_extraction.py` and
`scripts/matching/test_feature_matching.py` are visual demonstrations, not
unit-test modules. They use configured development images and write
visualizations; the XFeat feature-extraction demonstration also expects a
CUDA-capable environment.

## Script reference

The input and output descriptions below refer to repository-relative paths.
“In memory” means a helper is intended to be imported by another script and
does not write a result file itself.

### Dataset preparation and feature extraction

| Script | Purpose | Inputs | Outputs |
| --- | --- | --- | --- |
| [`scripts/prepare_team_dataset.py`](scripts/prepare_team_dataset.py) | Selects the fixed HPatches subset and converts source images without resizing. | Required `--archive` full-image ZIP; optional `--out`, `--seed`, `--dev-per-type`, `--test-per-type`. | Prepared PNGs and homographies under the output directory, `manifest.csv`, and `SHA256SUMS.txt`. |
| [`scripts/xfeat/feature_extraction_xfeat.py`](scripts/xfeat/feature_extraction_xfeat.py) | Reusable pretrained XFeat extractor; automatically chooses CUDA when available. | An image path and optional keypoint cap/device. | In memory: keypoints, float32 descriptors, and scores. No result file. |
| [`scripts/xfeat/load_xfeat.py`](scripts/xfeat/load_xfeat.py) | Extracts and visualizes XFeat keypoints for its two configured development images. | `data/hpatches/dev/i_autannes/1.png` and `2.png`; pretrained Torch Hub model. | `results/figures/xfeat_keypoints_1.png` and `xfeat_keypoints_2.png`. |
| [`scripts/xfeat/test_feature_extraction.py`](scripts/xfeat/test_feature_extraction.py) | GPU-oriented XFeat extraction/visualization demonstration for one configured image. | `data/hpatches/dev/i_autannes/1.png`; pretrained Torch Hub model and CUDA. | `results/figures/xfeat_keypoints_i_autannes_1.png`; prints tensor, feature, and storage details. |
| [`scripts/sift/feature_extraction_sift.py`](scripts/sift/feature_extraction_sift.py) | Reusable OpenCV SIFT extractor, capped at 500 features. | Image path or unscaled grayscale `uint8` array through the API. | In memory: `(N,2)` keypoints, `(N,128)` float32 descriptors, and scores. |
| [`scripts/orb/feature_extraction_orb.py`](scripts/orb/feature_extraction_orb.py) | Reusable OpenCV ORB extractor, capped at 500 features. | Image path or unscaled grayscale `uint8` array through the API. | In memory: `(N,2)` keypoints, `(N,32)` binary `uint8` descriptors, and scores. |

### Matching, evaluation, and diagnostics

| Script | Purpose | Inputs | Outputs |
| --- | --- | --- | --- |
| [`scripts/matching/feature_matching.py`](scripts/matching/feature_matching.py) | Shared NN/MNN matcher; selects L2 for float32 XFeat/SIFT descriptors and Hamming for uint8 ORB descriptors. | Two feature dictionaries and `nn` or `mnn` mode. | In memory: sorted OpenCV matches; no file. |
| [`scripts/matching/homography_evaluation.py`](scripts/matching/homography_evaluation.py) | Scores tentative matches against a ground-truth homography using reprojection error. | Two feature dictionaries, matches, homography, and threshold. | In memory: correct-match mask, errors, counts, and precision. |
| [`scripts/matching/ransac_evaluation.py`](scripts/matching/ransac_evaluation.py) | Estimates homographies from matches and evaluates estimated geometry against ground truth. | Features, matches, RANSAC settings; ground-truth homography and image dimensions for geometric comparison. | In memory: homography/inlier results and corner, center, grid, validity, and horizon diagnostics. |
| [`scripts/matching/evaluate_xfeat_dataset.py`](scripts/matching/evaluate_xfeat_dataset.py) | Evaluates XFeat NN/MNN matching and geometry on one manifest split. | `data/hpatches/manifest.csv`, selected image/homography files, and pretrained XFeat model; `--split` (default `dev`). | `results/xfeat/{split}/matching_results.csv`, `summary.csv`, and `metadata.json`. |
| [`scripts/matching/evaluate_sift_dataset.py`](scripts/matching/evaluate_sift_dataset.py) | Evaluates SIFT NN/MNN matching and geometry on one manifest split. | Manifest, selected image/homography files; `--split` (default `dev`). | `results/sift/{split}/matching_results.csv`, `summary.csv`, and `metadata.json`. |
| [`scripts/matching/evaluate_orb_dataset.py`](scripts/matching/evaluate_orb_dataset.py) | Evaluates ORB NN/MNN matching and geometry on one manifest split. | Manifest, selected image/homography files; `--split` (default `dev`). | `results/orb/{split}/matching_results.csv`, `summary.csv`, and `metadata.json`. |
| [`scripts/matching/diagnose_viewpoint_pairs.py`](scripts/matching/diagnose_viewpoint_pairs.py) | Detailed XFeat NN/MNN diagnostic for configured `v_bip` reference/target images. | `data/hpatches/dev/v_bip/1.png`, `6.png`, and `H_1_6`; pretrained XFeat model. | Per-method visualization PNGs and `results/xfeat/diagnostics/v_bip_6_comparison.csv`; does not alter main evaluation results. |
| [`scripts/matching/test_feature_matching.py`](scripts/matching/test_feature_matching.py) | Manual XFeat matching/ground-truth visualization for its configured development pair. | Configured `i_autannes/1.png`, `2.png`, `H_1_2`; pretrained XFeat model. | `results/matching/xfeat_nn_matches.png` and `xfeat_mnn_matches.png`. |

### Benchmarking and analysis

| Script | Purpose | Inputs | Outputs |
| --- | --- | --- | --- |
| [`scripts/benchmarking/benchmark_xfeat.py`](scripts/benchmarking/benchmark_xfeat.py) | Measures XFeat inference/full extraction, NN/MNN CPU matching, and descriptor storage for one split. | Manifest and split images; pretrained XFeat model; `--split` (default `dev`). | XFeat extraction/matching detail CSVs, summaries, and metadata under `results/benchmarking/xfeat/` for dev or `.../test/` for test. |
| [`scripts/benchmarking/benchmark_sift.py`](scripts/benchmarking/benchmark_sift.py) | Measures SIFT extraction, NN/MNN CPU matching, and descriptor storage for one split. | Manifest and split images; `--split` (default `dev`). | Five SIFT extraction/matching CSV and metadata files under `results/benchmarking/sift/{split}/`. |
| [`scripts/benchmarking/benchmark_orb.py`](scripts/benchmarking/benchmark_orb.py) | Measures ORB extraction, NN/MNN CPU matching, and descriptor storage for one split. | Manifest and split images; `--split` (default `dev`). | Five ORB extraction/matching CSV and metadata files under `results/benchmarking/orb/{split}/`. |
| [`scripts/benchmarking/plot_xfeat_benchmark.py`](scripts/benchmarking/plot_xfeat_benchmark.py) | Plots the XFeat development extraction and matching benchmark summaries. | XFeat development extraction/matching CSVs and metadata in `results/benchmarking/xfeat/`. | Five named benchmark figures in PNG and PDF under `results/benchmarking/xfeat/figures/`. |
| [`scripts/analysis/__init__.py`](scripts/analysis/__init__.py) | Marks the analysis directory as a Python package. | None. | No runtime output. |
| [`scripts/analysis/load_results.py`](scripts/analysis/load_results.py) | Loads and validates persisted test evaluation/benchmark records against the manifest. | Test manifest, method evaluation CSV/JSON files, and benchmark CSV/JSON files. | In memory: validated inputs and checks; no file. |
| [`scripts/analysis/calculate_metrics.py`](scripts/analysis/calculate_metrics.py) | Computes comparable evaluation, descriptor-storage, and runtime aggregates. | Validated records returned by `load_results.py`. | In memory: comparison tables; no file. |
| [`scripts/analysis/generate_outputs.py`](scripts/analysis/generate_outputs.py) | Writes comparison tables, narrative report, and figures. | Validated records, calculated tables, and an output directory; normally invoked by `compare_methods.py`. | Six comparison CSVs, `analysis_report.md`, and seven PNG figures. |
| [`scripts/analysis/compare_methods.py`](scripts/analysis/compare_methods.py) | Runs end-to-end validation and unified comparison of persisted test results; does not rerun experiments. | Test manifest and XFeat/SIFT/ORB test evaluation and benchmark outputs. Optional `--force` replaces the named comparison outputs. | `results/comparison/test/`: six CSVs, `analysis_report.md`, `validation_report.json`, and seven PNGs. |

### Automated tests

| Script | Purpose | Inputs | Outputs |
| --- | --- | --- | --- |
| [`scripts/matching/test_feature_matching_types.py`](scripts/matching/test_feature_matching_types.py) | Unit tests for float32/L2 and uint8/Hamming matching, NN/MNN, and invalid/empty input handling. | Synthetic descriptor arrays and feature dictionaries. | Test results in the console; no result files. |
| [`scripts/sift/test_feature_extraction_sift.py`](scripts/sift/test_feature_extraction_sift.py) | Unit tests for SIFT output shape/dtype, feature cap, and empty-feature handling. | Test-created image or grayscale inputs. | Test results in the console; no result files. |
| [`scripts/orb/test_feature_extraction_orb.py`](scripts/orb/test_feature_extraction_orb.py) | Unit tests for ORB output shape/dtype, feature cap, and empty-feature handling. | Test-created image or grayscale inputs. | Test results in the console; no result files. |
| [`scripts/analysis/test_comparison.py`](scripts/analysis/test_comparison.py) | Unit tests for comparison validation and aggregate metric calculations. | Synthetic rows and metric inputs. | Test results in the console; no result files. |

## Result organization

| Results | Location |
| --- | --- |
| Evaluation records, summaries, and metadata | `results/{xfeat,sift,orb}/{dev,test}/` |
| Benchmark records, summaries, and metadata | `results/benchmarking/{xfeat,sift,orb}/{dev,test}/` (XFeat dev is the historical exception: `results/benchmarking/xfeat/`) |
| Unified held-out comparison | `results/comparison/test/` |
| Diagnostic/demo figures | `results/figures/`, `results/matching/`, and `results/xfeat/diagnostics/` |

CSV files contain detailed records and summaries; JSON metadata records
configuration, dataset split, hardware/software information, and timing
methodology where applicable. See each benchmark/evaluator's output metadata
alongside its results. Do not mix development and test outputs or use test
results to tune the experimental settings.
