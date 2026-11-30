
"""
Generate publication-quality visualizations for the XFeat development benchmark.

Input files:
    results/benchmarking/xfeat/xfeat_extraction_per_image.csv
    results/benchmarking/xfeat/xfeat_extraction_summary.csv
    results/benchmarking/xfeat/xfeat_matching_per_pair.csv
    results/benchmarking/xfeat/xfeat_matching_summary.csv
    results/benchmarking/xfeat/xfeat_benchmark_metadata.json

Output:
    results/benchmarking/xfeat/figures/

Figures:
    1. Mean vs. median feature extraction runtime by category.
    2. Model inference vs. full feature extraction runtime.
    3. NN vs. MNN matching runtime.
    4. Matching runtime by category and method.
    5. Per-image feature extraction runtime distribution.

All figures are saved as PNG (300 DPI) and PDF.
Original benchmark results are never modified.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Paths and configuration
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = PROJECT_ROOT / "results" / "benchmarking" / "xfeat"
FIGURES_DIR = RESULTS_DIR / "figures"

EXTRACTION_PER_IMAGE = RESULTS_DIR / "xfeat_extraction_per_image.csv"
EXTRACTION_SUMMARY = RESULTS_DIR / "xfeat_extraction_summary.csv"
MATCHING_PER_PAIR = RESULTS_DIR / "xfeat_matching_per_pair.csv"
MATCHING_SUMMARY = RESULTS_DIR / "xfeat_matching_summary.csv"
METADATA_FILE = RESULTS_DIR / "xfeat_benchmark_metadata.json"

DPI = 300
FIGURE_FORMATS = ("png", "pdf")

CATEGORY_ORDER = ["illumination", "viewpoint", "overall"]
CATEGORY_LABELS = {
    "illumination": "Illumination",
    "viewpoint": "Viewpoint",
    "overall": "Overall",
}

METHOD_ORDER = ["nn", "mnn"]
METHOD_LABELS = {
    "nn": "Nearest Neighbor (NN)",
    "mnn": "Mutual Nearest Neighbor (MNN)",
}


# ---------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------

def validate_input_files():
    """Ensure that all required benchmark outputs exist."""

    required_files = [
        EXTRACTION_PER_IMAGE,
        EXTRACTION_SUMMARY,
        MATCHING_PER_PAIR,
        MATCHING_SUMMARY,
        METADATA_FILE,
    ]

    missing = [path for path in required_files if not path.is_file()]

    if missing:
        missing_text = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(
            f"Missing required benchmark files:\n{missing_text}"
        )


def load_data():
    """Load benchmark CSV and metadata files."""

    extraction = pd.read_csv(EXTRACTION_PER_IMAGE)
    extraction_summary = pd.read_csv(EXTRACTION_SUMMARY)
    matching = pd.read_csv(MATCHING_PER_PAIR)
    matching_summary = pd.read_csv(MATCHING_SUMMARY)

    with METADATA_FILE.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    return extraction, extraction_summary, matching, matching_summary, metadata


def validate_data(
    extraction,
    extraction_summary,
    matching,
    matching_summary,
):
    """Validate required columns and expected benchmark records."""

    required_extraction_columns = {
        "sequence",
        "category",
        "image_filename",
        "feature_extraction_runtime_ms",
        "model_inference_runtime_ms",
    }

    required_extraction_summary_columns = {
        "category",
        "num_images",
        "mean_feature_extraction_runtime_ms",
        "median_feature_extraction_runtime_ms",
        "mean_model_inference_runtime_ms",
        "median_model_inference_runtime_ms",
    }

    required_matching_columns = {
        "sequence",
        "category",
        "reference_image",
        "target_image",
        "method",
        "mean_matching_runtime_ms",
    }

    required_matching_summary_columns = {
        "category",
        "method",
        "num_pairs",
        "mean_matching_runtime_ms",
        "median_matching_runtime_ms",
    }

    checks = [
        (extraction, required_extraction_columns, "extraction per-image"),
        (
            extraction_summary,
            required_extraction_summary_columns,
            "extraction summary",
        ),
        (matching, required_matching_columns, "matching per-pair"),
        (
            matching_summary,
            required_matching_summary_columns,
            "matching summary",
        ),
    ]

    for dataframe, required_columns, label in checks:
        missing = required_columns - set(dataframe.columns)

        if missing:
            raise ValueError(
                f"{label} is missing columns: {sorted(missing)}"
            )

    if len(extraction) != 60:
        raise ValueError(
            f"Expected 60 extraction records, found {len(extraction)}."
        )

    if len(matching) != 100:
        raise ValueError(
            f"Expected 100 matching records, found {len(matching)}."
        )

    if extraction["image_relative_path"].duplicated().any():
        raise ValueError("Duplicate image records found in extraction CSV.")

    for column in [
        "feature_extraction_runtime_ms",
        "model_inference_runtime_ms",
    ]:
        values = pd.to_numeric(extraction[column], errors="coerce")

        if values.isna().any() or not np.isfinite(values).all():
            raise ValueError(f"Invalid values found in {column}.")

        if (values <= 0).any():
            raise ValueError(f"Non-positive values found in {column}.")

    for column in ["mean_matching_runtime_ms"]:
        values = pd.to_numeric(matching[column], errors="coerce")

        if values.isna().any() or not np.isfinite(values).all():
            raise ValueError(f"Invalid values found in {column}.")

        if (values <= 0).any():
            raise ValueError(f"Non-positive values found in {column}.")

    if set(matching["method"].str.lower()) != set(METHOD_ORDER):
        raise ValueError("Unexpected matching methods found.")

    print("Input validation passed.")
    print(f"Extraction records: {len(extraction)}")
    print(f"Matching records: {len(matching)}")


# ---------------------------------------------------------------------
# Figure styling and export
# ---------------------------------------------------------------------

def configure_plot_style():
    """Configure consistent academic plotting defaults."""

    plt.rcParams.update({
        "figure.figsize": (9, 5.5),
        "figure.dpi": 120,
        "savefig.dpi": DPI,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.autolayout": True,
    })


def save_figure(fig, filename):
    """Save a figure in PNG and PDF formats."""

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    for extension in FIGURE_FORMATS:
        output_path = FIGURES_DIR / f"{filename}.{extension}"

        fig.savefig(
            output_path,
            dpi=DPI,
            bbox_inches="tight",
            facecolor="white",
        )

        print(f"Saved: {output_path}")

    plt.close(fig)


# ---------------------------------------------------------------------
# Figure 1: Feature extraction mean vs. median
# ---------------------------------------------------------------------

def plot_extraction_mean_vs_median(summary):
    """Compare mean and median full extraction runtime by category."""

    data = (
        summary.set_index("category")
        .reindex(CATEGORY_ORDER)
        .dropna(subset=["mean_feature_extraction_runtime_ms"])
    )

    labels = [CATEGORY_LABELS[c] for c in data.index]

    means = data["mean_feature_extraction_runtime_ms"].to_numpy()
    medians = data["median_feature_extraction_runtime_ms"].to_numpy()

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots()

    bars_mean = ax.bar(
        x - width / 2,
        means,
        width,
        label="Mean",
    )

    bars_median = ax.bar(
        x + width / 2,
        medians,
        width,
        label="Median",
    )

    ax.set_title("XFeat Feature Extraction Runtime")
    ax.set_ylabel("Runtime (ms/image)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()

    ax.bar_label(bars_mean, fmt="%.2f", padding=3)
    ax.bar_label(bars_median, fmt="%.2f", padding=3)

    save_figure(fig, "01_extraction_mean_vs_median")


# ---------------------------------------------------------------------
# Figure 2: Model inference vs. full extraction
# ---------------------------------------------------------------------

def plot_inference_vs_extraction(summary):
    """Compare model inference and full feature extraction."""

    data = (
        summary.set_index("category")
        .reindex(CATEGORY_ORDER)
        .dropna(subset=["mean_feature_extraction_runtime_ms"])
    )

    labels = [CATEGORY_LABELS[c] for c in data.index]

    inference = data["mean_model_inference_runtime_ms"].to_numpy()
    extraction = data["mean_feature_extraction_runtime_ms"].to_numpy()

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots()

    bars_inference = ax.bar(
        x - width / 2,
        inference,
        width,
        label="Model inference",
    )

    bars_extraction = ax.bar(
        x + width / 2,
        extraction,
        width,
        label="Full feature extraction",
    )

    ax.set_title("XFeat Inference vs. Full Feature Extraction")
    ax.set_ylabel("Runtime (ms/image)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()

    ax.bar_label(bars_inference, fmt="%.2f", padding=3)
    ax.bar_label(bars_extraction, fmt="%.2f", padding=3)

    save_figure(fig, "02_inference_vs_extraction")


# ---------------------------------------------------------------------
# Figure 3: Overall NN vs. MNN matching runtime
# ---------------------------------------------------------------------

def plot_matching_methods(summary):
    """Compare overall NN and MNN matching runtime."""

    data = summary[
        summary["category"] == "overall"
    ].copy()

    data["method"] = data["method"].str.lower()
    data = data.set_index("method").reindex(METHOD_ORDER)

    means = data["mean_matching_runtime_ms"].to_numpy()
    medians = data["median_matching_runtime_ms"].to_numpy()

    x = np.arange(len(METHOD_ORDER))
    width = 0.35

    fig, ax = plt.subplots()

    bars_mean = ax.bar(
        x - width / 2,
        means,
        width,
        label="Mean",
    )

    bars_median = ax.bar(
        x + width / 2,
        medians,
        width,
        label="Median",
    )

    ax.set_title("XFeat Matching Runtime: NN vs. MNN")
    ax.set_ylabel("Runtime (ms/pair)")
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABELS[m] for m in METHOD_ORDER])
    ax.legend()

    ax.bar_label(bars_mean, fmt="%.2f", padding=3)
    ax.bar_label(bars_median, fmt="%.2f", padding=3)

    save_figure(fig, "03_matching_nn_vs_mnn")


# ---------------------------------------------------------------------
# Figure 4: Matching runtime by category and method
# ---------------------------------------------------------------------

def plot_matching_by_category(summary):
    """Compare matching runtime across illumination and viewpoint."""

    data = summary[
        summary["category"].isin(["illumination", "viewpoint"])
    ].copy()

    data["method"] = data["method"].str.lower()

    x = np.arange(2)
    width = 0.35

    fig, ax = plt.subplots()

    for index, method in enumerate(METHOD_ORDER):
        method_data = (
            data[data["method"] == method]
            .set_index("category")
            .reindex(["illumination", "viewpoint"])
        )

        values = method_data["mean_matching_runtime_ms"].to_numpy()

        bars = ax.bar(
            x + (index - 0.5) * width,
            values,
            width,
            label=METHOD_LABELS[method],
        )

        ax.bar_label(bars, fmt="%.2f", padding=3)

    ax.set_title("XFeat Matching Runtime by Dataset Category")
    ax.set_ylabel("Mean Runtime (ms/pair)")
    ax.set_xticks(x)
    ax.set_xticklabels(["Illumination", "Viewpoint"])
    ax.legend()

    save_figure(fig, "04_matching_by_category")


# ---------------------------------------------------------------------
# Figure 5: Per-image extraction runtime distribution
# ---------------------------------------------------------------------

def plot_extraction_distribution(extraction):
    """Show individual extraction runtime observations."""

    data = extraction.copy()

    data["category"] = pd.Categorical(
        data["category"],
        categories=["illumination", "viewpoint"],
        ordered=True,
    )

    grouped = [
        data.loc[
            data["category"] == category,
            "feature_extraction_runtime_ms",
        ].to_numpy()
        for category in ["illumination", "viewpoint"]
    ]

    fig, ax = plt.subplots()

    box = ax.boxplot(
        grouped,
        tick_labels=["Illumination", "Viewpoint"],
        patch_artist=True,
        showmeans=True,
        showfliers=True,
    )

    # Overlay individual measurements to preserve visibility of all images.
    rng = np.random.default_rng(42)

    for index, values in enumerate(grouped, start=1):
        jitter = rng.normal(0, 0.045, size=len(values))

        ax.scatter(
            np.full(len(values), index) + jitter,
            values,
            alpha=0.65,
            s=22,
            label="Individual images" if index == 1 else None,
        )

    ax.set_title("Distribution of XFeat Feature Extraction Runtime")
    ax.set_ylabel("Runtime (ms/image)")
    ax.legend()

    save_figure(fig, "05_extraction_runtime_distribution")


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    print("=" * 65)
    print("XFeat Benchmark Visualization")
    print("=" * 65)

    validate_input_files()

    (
        extraction,
        extraction_summary,
        matching,
        matching_summary,
        metadata,
    ) = load_data()

    validate_data(
        extraction,
        extraction_summary,
        matching,
        matching_summary,
    )

    configure_plot_style()

    print("\nGenerating figures...")

    plot_extraction_mean_vs_median(extraction_summary)
    plot_inference_vs_extraction(extraction_summary)
    plot_matching_methods(matching_summary)
    plot_matching_by_category(matching_summary)
    plot_extraction_distribution(extraction)

    print("\nBenchmark environment:")
    print(f"GPU: {metadata.get('gpu_model', 'Not recorded')}")
    print(f"Device: {metadata.get('execution_device', 'Not recorded')}")
    print(f"Images: {metadata.get('development_image_count', 'Unknown')}")
    print(f"Pairs: {metadata.get('development_pair_count', 'Unknown')}")

    print("\nAll figures generated successfully.")
    print(f"Output directory: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
