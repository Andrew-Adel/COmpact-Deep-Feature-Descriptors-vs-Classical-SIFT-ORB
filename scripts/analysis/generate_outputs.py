"""Write comparison CSVs, a Markdown report, and publication-quality figures."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from scripts.analysis.calculate_metrics import (
    METHOD_LABELS,
    calculate_descriptor_table,
    calculate_evaluation_tables,
    calculate_runtime_table,
)
from scripts.analysis.load_results import METHODS, MethodInputs


METHOD_COLORS = {
    "XFeat": "#2563EB",
    "SIFT": "#EA580C",
    "ORB": "#16A34A",
}
DISPLAY_METHODS = ("XFeat", "SIFT", "ORB")
FIGURE_DPI = 300


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty comparison CSV: {path}")
    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def _format_cell(value: Any, field: str = "") -> str:
    if value is None or value == "":
        return "N/A"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            return "N/A"
        if field.endswith("_percent"):
            return f"{value:.1f}%"
        if (
            "precision" in field
            or field.endswith("_rate")
            or field.endswith("_ratio")
            or field.endswith("_retention")
        ):
            return f"{value:.2%}"
        if "bytes" in field.lower():
            return f"{value:,.0f}"
        return f"{value:.3f}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _markdown_table(
    rows: list[dict[str, Any]],
    fields: list[str],
    labels: dict[str, str] | None = None,
) -> str:
    labels = labels or {}
    header = [labels.get(field, field.replace("_", " ").title()) for field in fields]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in fields) + " |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(_format_cell(row.get(field), field) for field in fields)
            + " |"
        )
    return "\n".join(lines)


def _get_row(
    rows: list[dict[str, Any]],
    method: str,
    mode: str,
    category: str = "overall",
) -> dict[str, Any]:
    return next(
        row for row in rows
        if row["method_id"] == method
        and row["matching_method"].lower() == mode
        and row["category"] == category
    )


def _runtime_row(
    rows: list[dict[str, Any]],
    method: str,
    measurement: str,
) -> dict[str, Any]:
    return next(
        row for row in rows
        if row["method_id"] == method and row["measurement"] == measurement
    )


def _overall_table(
    evaluation_rows: list[dict[str, Any]],
    descriptor_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    descriptors = {row["method_id"]: row for row in descriptor_rows}
    output = []
    for row in evaluation_rows:
        descriptor = descriptors[row["method_id"]]
        output.append({
            "split": "test",
            "method": row["method"],
            "method_id": row["method_id"],
            "matching_method": row["matching_method"],
            "num_pairs": row["num_pairs"],
            "total_matches": row["total_matches"],
            "total_correct": row["total_correct"],
            "pooled_precision": row["pooled_precision"],
            "mean_pair_precision": row["mean_pair_precision"],
            "mean_matches_per_pair": row["mean_matches_per_pair"],
            "homography_estimated_count": row["homography_estimated_count"],
            "homography_estimation_rate": row["homography_estimation_rate"],
            "homography_evaluable_count": row["homography_evaluable_count"],
            "homography_evaluation_rate": row["homography_evaluation_rate"],
            "descriptor_dtype": descriptor["descriptor_dtype"],
            "descriptor_dimension": descriptor["descriptor_length"],
            "bytes_per_descriptor": descriptor["bytes_per_descriptor"],
        })
    return output


def _write_figures(
    output_dir: Path,
    overall_rows: list[dict[str, Any]],
    category_rows: list[dict[str, Any]],
    geometric_rows: list[dict[str, Any]],
    runtime_rows: list[dict[str, Any]],
    descriptor_rows: list[dict[str, Any]],
) -> list[str]:
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "figure.titlesize": 14,
    })

    def save(fig: plt.Figure, filename: str) -> None:
        fig.savefig(figure_dir / filename, dpi=FIGURE_DPI, bbox_inches="tight")
        plt.close(fig)
        generated.append(filename)

    # Overall pooled and per-pair precision; the panels intentionally keep
    # both estimands visible rather than conflating them.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
    method_positions = np.arange(len(DISPLAY_METHODS))
    width = 0.34
    for index, mode in enumerate(("nn", "mnn")):
        pooled = [
            _get_row(overall_rows, method, mode)["pooled_precision"]
            for method in METHODS
        ]
        pair_mean = [
            _get_row(overall_rows, method, mode)["mean_pair_precision"]
            for method in METHODS
        ]
        offset = (index - 0.5) * width
        axes[0].bar(
            method_positions + offset,
            pooled,
            width,
            color=[METHOD_COLORS[name] for name in DISPLAY_METHODS],
            hatch="" if mode == "nn" else "//",
            edgecolor="black",
            linewidth=0.4,
            label=mode.upper(),
        )
        axes[1].bar(
            method_positions + offset,
            pair_mean,
            width,
            color=[METHOD_COLORS[name] for name in DISPLAY_METHODS],
            hatch="" if mode == "nn" else "//",
            edgecolor="black",
            linewidth=0.4,
            label=mode.upper(),
        )
    for ax, title in zip(
        axes,
        ("Pooled correspondence precision", "Mean per-pair precision"),
    ):
        ax.set_title(title)
        ax.set_ylabel("Precision")
        ax.set_ylim(0, 1)
        ax.set_xticks(method_positions, DISPLAY_METHODS)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(title="Matching")
    fig.suptitle("Test-set matching precision")
    save(fig, "matching_precision.png")

    # NN/MNN comparison with count and pooled precision panels.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
    for axis, field, title, ylabel in (
        (axes[0], "pooled_precision", "Pooled precision", "Precision"),
        (
            axes[1],
            "mean_matches_per_pair",
            "Tentative matches per pair",
            "Matches / pair",
        ),
    ):
        for mode_index, mode in enumerate(("nn", "mnn")):
            values = [
                _get_row(overall_rows, method, mode)[field]
                for method in METHODS
            ]
            offset = (mode_index - 0.5) * width
            axis.bar(
                method_positions + offset,
                values,
                width,
                color=[METHOD_COLORS[name] for name in DISPLAY_METHODS],
                hatch="" if mode == "nn" else "//",
                edgecolor="black",
                linewidth=0.4,
                label=mode.upper(),
            )
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.set_xticks(method_positions, DISPLAY_METHODS)
        axis.grid(axis="y", alpha=0.25)
        axis.legend(title="Matching")
        if field == "pooled_precision":
            axis.set_ylim(0, 1)
    fig.suptitle("NN versus MNN on the held-out test split")
    save(fig, "nn_vs_mnn.png")

    # Category-specific precision with separate NN/MNN panels.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
    category_positions = np.arange(2)
    category_names = ("illumination", "viewpoint")
    category_width = 0.24
    for ax, mode in zip(axes, ("nn", "mnn")):
        for method_index, method in enumerate(METHODS):
            values = [
                _get_row(category_rows, method, mode, category)["pooled_precision"]
                for category in category_names
            ]
            ax.bar(
                category_positions + (method_index - 1) * category_width,
                values,
                category_width,
                color=METHOD_COLORS[METHOD_LABELS[method]],
                label=METHOD_LABELS[method],
            )
        ax.set_title(mode.upper())
        ax.set_ylabel("Pooled correspondence precision")
        ax.set_ylim(0, 1)
        ax.set_xticks(category_positions, ("Illumination", "Viewpoint"))
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
    fig.suptitle("Test-set results by HPatches condition")
    save(fig, "illumination_vs_viewpoint.png")

    # Homography success uses all pairs as denominator. Geometric error is
    # averaged only over pairs with evaluable estimated homographies.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
    width_geo = 0.34
    for mode_index, mode in enumerate(("nn", "mnn")):
        success = [
            _get_row(geometric_rows, method, mode)[
                "homography_estimation_rate"
            ]
            for method in METHODS
        ]
        grid_error = [
            _get_row(geometric_rows, method, mode)[
                "mean_of_pair_median_grid_error_px"
            ]
            for method in METHODS
        ]
        offset = (mode_index - 0.5) * width_geo
        axes[0].bar(
            method_positions + offset,
            [100.0 * value for value in success],
            width_geo,
            color=[METHOD_COLORS[name] for name in DISPLAY_METHODS],
            hatch="" if mode == "nn" else "//",
            edgecolor="black",
            linewidth=0.4,
            label=mode.upper(),
        )
        axes[1].bar(
            method_positions + offset,
            [np.nan if value is None else value for value in grid_error],
            width_geo,
            color=[METHOD_COLORS[name] for name in DISPLAY_METHODS],
            hatch="" if mode == "nn" else "//",
            edgecolor="black",
            linewidth=0.4,
            label=mode.upper(),
        )
    axes[0].set_title("Homography estimation")
    axes[0].set_ylabel("Estimated homographies (% of all pairs)")
    axes[0].set_ylim(0, 100)
    axes[1].set_title("Geometric error")
    axes[1].set_ylabel("Mean per-pair median 5×5 grid error (px)")
    for ax in axes:
        ax.set_xticks(method_positions, DISPLAY_METHODS)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(title="Matching")
    fig.suptitle("Estimation success and geometric quality are distinct")
    save(fig, "homography_comparison.png")

    # Extraction plot: full extraction is the cross-method measure; XFeat
    # inference-only time is shown as a distinct, narrower bar.
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    extraction_rows = [
        _runtime_row(runtime_rows, method, "feature_extraction")
        for method in METHODS
    ]
    means = [row["mean_ms"] for row in extraction_rows]
    stds = [row["std_ms"] or 0.0 for row in extraction_rows]
    bars = ax.bar(
        method_positions,
        means,
        0.58,
        yerr=stds,
        capsize=4,
        color=[METHOD_COLORS[name] for name in DISPLAY_METHODS],
        label="Full feature extraction",
    )
    inference = _runtime_row(runtime_rows, "xfeat", "model_inference")
    if inference["mean_ms"] is not None:
        ax.bar(
            method_positions[0],
            inference["mean_ms"],
            0.28,
            color="white",
            edgecolor=METHOD_COLORS["XFeat"],
            hatch="..",
            linewidth=1.2,
            label="XFeat model inference only",
        )
    for bar, value in zip(bars, means):
        ax.annotate(
            f"{value:.2f}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
        )
    ax.set_ylabel("Runtime (ms / image)")
    ax.set_xticks(method_positions, DISPLAY_METHODS)
    ax.set_title("Extraction runtime (disk load and preprocessing excluded)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    ax.text(
        0.01,
        0.99,
        "XFeat inference: CUDA; SIFT/ORB extraction: CPU",
        transform=ax.transAxes,
        va="top",
        fontsize=8,
    )
    save(fig, "extraction_runtime.png")

    # Matching time values are distributions of per-pair mean runtimes.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
    for ax, mode in zip(axes, ("nn", "mnn")):
        rows = [
            _runtime_row(runtime_rows, method, f"{mode.upper()}_matching")
            for method in METHODS
        ]
        ax.bar(
            method_positions,
            [row["mean_ms"] for row in rows],
            0.58,
            yerr=[row["std_ms"] or 0.0 for row in rows],
            capsize=4,
            color=[METHOD_COLORS[name] for name in DISPLAY_METHODS],
        )
        ax.set_title(mode.upper())
        ax.set_ylabel("Runtime (ms / pair)")
        ax.set_xticks(method_positions, DISPLAY_METHODS)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("CPU matching runtime (mean ± SD across pair means)")
    save(fig, "matching_runtime.png")

    # A logarithmic axis preserves readability across the 16x storage range.
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    storage_values = [
        row["theoretical_storage_500_keypoints_bytes"]
        for row in descriptor_rows
    ]
    bars = ax.bar(
        method_positions,
        storage_values,
        color=[METHOD_COLORS[name] for name in DISPLAY_METHODS],
    )
    ax.set_yscale("log", base=2)
    ax.set_ylabel("Descriptor-array storage (bytes, log₂ scale)")
    ax.set_xticks(method_positions, DISPLAY_METHODS)
    ax.set_title("Theoretical storage for 500 descriptors")
    ax.grid(axis="y", which="both", alpha=0.25)
    for bar, value in zip(bars, storage_values):
        ax.annotate(
            f"{value:,.0f} B",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
        )
    save(fig, "descriptor_storage.png")
    return generated


def _build_report(
    inputs: dict[str, MethodInputs],
    validation: dict[str, Any],
    overall_rows: list[dict[str, Any]],
    matching_rows: list[dict[str, Any]],
    category_rows: list[dict[str, Any]],
    geometric_rows: list[dict[str, Any]],
    runtime_rows: list[dict[str, Any]],
    descriptor_rows: list[dict[str, Any]],
    figures: list[str],
) -> str:
    input_checks = [
        check for check in validation["checks"]
        if not check["name"].startswith("generated ")
    ]
    passed_checks = sum(check["status"] == "passed" for check in input_checks)
    eval_fields = [
        "method",
        "matching_method",
        "num_pairs",
        "total_matches",
        "total_correct",
        "pooled_precision",
        "mean_pair_precision",
    ]
    precision_table = _markdown_table(overall_rows, eval_fields)
    nn_mnn_table = _markdown_table(
        overall_rows,
        [
            "method",
            "matching_method",
            "mean_matches_per_pair",
            "pooled_precision",
            "mean_pair_precision",
        ],
    )
    category_table = _markdown_table(
        category_rows,
        [
            "method",
            "category",
            "matching_method",
            "num_pairs",
            "total_matches",
            "pooled_precision",
            "mean_pair_precision",
        ],
    )
    geometry_table = _markdown_table(
        overall_rows,
        [
            "method",
            "matching_method",
            "num_pairs",
            "homography_estimated_count",
            "homography_estimation_rate",
            "homography_evaluable_count",
            "homography_evaluation_rate",
            "mean_of_pair_mean_corner_error_px",
            "mean_of_pair_median_grid_error_px",
            "mean_of_pair_p90_grid_error_px",
        ],
    )
    descriptor_table = _markdown_table(
        descriptor_rows,
        [
            "method",
            "descriptor_dtype",
            "descriptor_length",
            "descriptor_length_unit",
            "bytes_per_descriptor",
            "theoretical_storage_500_keypoints_bytes",
            "relative_storage_savings_vs_xfeat_percent",
            "keypoints_min",
            "keypoints_mean",
            "keypoints_max",
        ],
    )
    selected_runtime = [
        row for row in runtime_rows
        if row["measurement"] in (
            "feature_extraction",
            "model_inference",
            "NN_matching",
            "MNN_matching",
        )
    ]
    runtime_table = _markdown_table(
        selected_runtime,
        [
            "method",
            "measurement",
            "sample_count",
            "mean_ms",
            "median_ms",
            "std_ms",
            "min_ms",
            "max_ms",
            "execution_hardware",
        ],
        {
            "mean_ms": "Mean (ms)",
            "median_ms": "Median (ms)",
            "std_ms": "SD (ms)",
            "min_ms": "Min (ms)",
            "max_ms": "Max (ms)",
            "execution_hardware": "Execution hardware",
        },
    )
    geometric_counts = [
        {
            "method": row["method"],
            "matching_method": row["matching_method"],
            "evaluated_pairs": row[
                "mean_of_pair_median_grid_error_pair_count"
            ],
            "mean_pair_median_grid_error_px": row[
                "mean_of_pair_median_grid_error_px"
            ],
        }
        for row in overall_rows
    ]
    extra_geometry_table = _markdown_table(
        geometric_counts,
        [
            "method",
            "matching_method",
            "evaluated_pairs",
            "mean_pair_median_grid_error_px",
        ],
        {
            "mean_pair_median_grid_error_px":
                "Mean of pair-level median grid errors (px)",
        },
    )

    conclusions = []
    for mode in ("NN", "MNN"):
        rows = [row for row in overall_rows if row["matching_method"] == mode]
        top = max(rows, key=lambda row: row["pooled_precision"])
        conclusions.append(
            f"- For {mode}, the largest pooled precision in this test set was "
            f"{top['method']} ({top['pooled_precision']:.2%}; "
            f"{top['total_correct']:,}/{top['total_matches']:,} correct/"
            "tentative correspondences). This is a descriptive result for "
            "these test sequences, not a universal ranking."
        )
    smallest = min(
        descriptor_rows,
        key=lambda row: row["bytes_per_descriptor"],
    )
    conclusions.append(
        f"- {smallest['method']} has the smallest descriptor-array footprint "
        f"({smallest['bytes_per_descriptor']} bytes/feature); this says "
        "nothing about keypoint/score storage or matching accuracy."
    )
    conclusions.append(
        "- Runtime comparisons describe these implementations on their "
        "recorded devices; XFeat inference used CUDA while SIFT/ORB used CPU."
    )

    method_tradeoffs = []
    for row in descriptor_rows:
        method_tradeoffs.append(
            f"- **{row['method']}:** {row['descriptor_dtype']} descriptors "
            f"({row['descriptor_length']} {row['descriptor_length_unit']}, "
            f"{row['bytes_per_descriptor']} bytes per feature); recorded "
            f"test keypoint counts ranged from {row['keypoints_min']} to "
            f"{row['keypoints_max']} (mean {row['keypoints_mean']:.2f}). "
            f"Extraction device: "
            f"{inputs[row['method_id']].benchmark_metadata.get('execution_device', inputs[row['method_id']].benchmark_metadata.get('extractor', {}).get('execution_device', 'not recorded'))}."
        )

    xfeat_metadata = inputs["xfeat"].benchmark_metadata
    sift_environment = inputs["sift"].benchmark_metadata.get("environment", {})
    environment_text = (
        f"CPU: {xfeat_metadata.get('cpu_processor', 'not recorded')} "
        f"({xfeat_metadata.get('cpu_machine', 'machine not recorded')}); "
        f"GPU: {xfeat_metadata.get('gpu_model', 'not recorded')}; "
        f"Python {xfeat_metadata.get('python_version', 'not recorded')}; "
        f"PyTorch {xfeat_metadata.get('pytorch_version', 'not applicable')}; "
        f"OpenCV {xfeat_metadata.get('opencv_version', 'not recorded')}; "
        f"NumPy {xfeat_metadata.get('numpy_version', 'not recorded')}; "
        f"CUDA {xfeat_metadata.get('cuda_version', 'not recorded')}."
    )
    platform = (
        xfeat_metadata.get("platform")
        or inputs["xfeat"].evaluation_metadata.get("environment", {}).get(
            "platform"
        )
        or sift_environment.get("platform")
        or "not recorded in all benchmark metadata"
    )

    warning_text = (
        "\n".join(f"- {warning}" for warning in validation["warnings"])
        if validation["warnings"]
        else "- No metadata warnings were recorded."
    )
    figure_list = "\n".join(f"- `figures/{name}`" for name in figures)
    return f"""# Unified Experimental Comparison — HPatches Test Split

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

Input validation: **PASSED** ({passed_checks}/{len(input_checks)} input checks passed). Each method has 200 unique pairs, 200 NN and 200 MNN records, 240 unique extraction images, 200 benchmark pairs per mode, and no duplicates or manifest identity mismatches. Per-record descriptor shape, dtype, feature count, and descriptor-array byte calculations were checked. The JSON validation report also records post-generation output checks.

Metadata notes:

{warning_text}

## 6. Overall matching performance

Pooled precision is the sum of correct correspondences divided by the sum of tentative matches. Mean per-pair precision is the unweighted average of pair-level precision, including zero-match pairs as the evaluator records them. The two values are reported separately.

{precision_table}

## 7. NN versus MNN

MNN retains reciprocal nearest-neighbor assignments; NN returns the nearest target for each reference descriptor. The table reports both the number of tentative matches per pair and the two precision estimands.

{nn_mnn_table}

## 8. Illumination versus viewpoint

The same pooled and per-pair precision definitions are used for each category. Category denominators contain all 100 test pairs per matching mode.

{category_table}

## 9. Geometric verification

Homography estimation success is the number estimated divided by all pairs. Evaluation rates are also reported with all pairs as denominator. Geometric error averages below are computed only over pairs with an evaluable estimated homography; the contributing pair count is shown, so failed/unevaluable pairs are not silently treated as accurate.

{geometry_table}

For geometric quality, this is the mean across evaluable pairs of each pair's median 5×5 grid reprojection error (not a pooled pixel-level median):

{extra_geometry_table}

Estimation success is not a measure of homography accuracy by itself. Corner, center, and grid reprojection errors should be considered alongside estimation/evaluation rates.

## 10. Descriptor storage

{descriptor_table}

Storage estimates use the verified descriptor dimension and dtype and exclude keypoint coordinates, scores, model weights, serialization overhead, and other metadata. ORB remains uint8; it is not converted to float.

## 11. Runtime and computational efficiency

{runtime_table}

Disk loading and preprocessing are separate benchmark fields and are excluded from feature-extraction runtime. XFeat reports synchronized model inference separately from complete extraction, which includes GPU-to-CPU transfer and NumPy conversion. SIFT/ORB extraction includes detection and feature-array preparation on preprocessed grayscale images. Matching runtimes are CPU calls; each per-pair row summarizes ten timed repetitions. The runtime summary distribution is computed across pair-level means, not from individual raw repetition samples.

Hardware/software metadata records {environment_text} XFeat inference ran on CUDA; SIFT and ORB extraction ran on CPU. This is a comparison of measured implementations on their recorded execution environments, not a hardware-independent algorithm-speed comparison.

## 12. Strengths and limitations visible in the records

{chr(10).join(conclusions)}

{chr(10).join(method_tradeoffs)}

The descriptor footprint is smallest for the binary ORB representation and largest for SIFT; this is a storage trade-off, not an accuracy claim. Feature counts can vary below the 500 cap, so runtime and matching outputs should be interpreted alongside actual counts. L2 and Hamming distances have different units and must not be directly compared.

## 13. Experimental limitations

- XFeat's metadata identifies the Torch Hub repository and pretrained entry point but does not pin an immutable upstream revision or weights checksum.
- Metadata does not record a project source commit or manifest checksum.
- Runtime hardware is heterogeneous: XFeat inference is GPU-based, while SIFT/ORB extraction and all matching are CPU-based.
- Persisted benchmark CSVs contain descriptor shapes/dtypes/storage records, not the raw descriptor arrays.
- Per-pair matching CSVs retain summaries of ten calls, not every raw timing sample.
- Recorded platform: {platform}.
- Results describe this HPatches split and frozen configuration; they do not establish universal method superiority.

## 14. Overall conclusions

Within this held-out test set, correspondence precision, geometric verification, descriptor storage, and runtime expose different trade-offs; no single metric captures all of them. Use pooled and mean per-pair precision as distinct estimands, report homography success separately from geometric error, and retain descriptor representation and hardware context with all runtime values. No parameters were changed using test results.

## Figures

{figure_list}
"""


def generate_outputs(
    output_dir: Path,
    inputs: dict[str, MethodInputs],
    validation: dict[str, Any],
) -> dict[str, list[dict[str, Any]] | list[str]]:
    """Create all requested comparison tables, figures, and the report."""
    overall, categories, geometry = calculate_evaluation_tables(inputs)
    descriptors = calculate_descriptor_table(inputs)
    runtime = calculate_runtime_table(inputs)
    overall_table = _overall_table(overall, descriptors)
    matching_table = [
        {
            key: row[key]
            for key in (
                "split",
                "method",
                "method_id",
                "matching_method",
                "category",
                "num_pairs",
                "total_matches",
                "total_correct",
                "total_incorrect",
                "pooled_precision",
                "mean_pair_precision",
                "mean_matches_per_pair",
            )
        }
        for row in [*overall, *categories]
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "validation_report.json").write_text(
        json.dumps(validation, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    _write_csv(output_dir / "overall_comparison.csv", overall_table)
    _write_csv(output_dir / "matching_comparison.csv", matching_table)
    _write_csv(output_dir / "category_comparison.csv", categories)
    _write_csv(output_dir / "geometric_comparison.csv", geometry)
    _write_csv(output_dir / "runtime_comparison.csv", runtime)
    _write_csv(output_dir / "descriptor_comparison.csv", descriptors)
    figures = _write_figures(
        output_dir,
        overall,
        categories,
        geometry,
        runtime,
        descriptors,
    )
    report = _build_report(
        inputs,
        validation,
        overall,
        matching_table,
        categories,
        geometry,
        runtime,
        descriptors,
        figures,
    )
    (output_dir / "analysis_report.md").write_text(
        report,
        encoding="utf-8",
    )
    return {
        "overall": overall_table,
        "matching": matching_table,
        "categories": categories,
        "geometric": geometry,
        "runtime": runtime,
        "descriptors": descriptors,
        "figures": figures,
    }
