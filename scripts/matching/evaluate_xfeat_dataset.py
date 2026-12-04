import argparse
import csv
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from scripts.matching.feature_matching import match_features
from scripts.matching.homography_evaluation import (
    evaluate_matches_with_homography,
)
from scripts.matching.ransac_evaluation import (
    estimate_homography_ransac,
    evaluate_homography_estimate,
)


# ============================================================
# Configuration
# ============================================================

DATASET_DIR = Path("data/hpatches")
MANIFEST_PATH = DATASET_DIR / "manifest.csv"

OUTPUT_ROOT = Path("results/xfeat")

# Feature extraction
TOP_K = 500

# Matching methods
MATCHING_METHODS = ("nn", "mnn")

# Ground-truth evaluation
GT_REPROJECTION_THRESHOLD = 3.0

# RANSAC configuration
RANSAC_REPROJECTION_THRESHOLD = 3.0
RANSAC_MAX_ITERATIONS = 2000
RANSAC_CONFIDENCE = 0.999

# Reproducibility
RANDOM_SEED = 42

EXPECTED_SPLIT_COUNTS = {
    "dev": {
        "sequences": 10,
        "images": 60,
        "pairs": 50,
        "illumination_sequences": 5,
        "viewpoint_sequences": 5,
        "illumination_pairs": 25,
        "viewpoint_pairs": 25,
    },
    "test": {
        "sequences": 40,
        "images": 240,
        "pairs": 200,
        "illumination_sequences": 20,
        "viewpoint_sequences": 20,
        "illumination_pairs": 100,
        "viewpoint_pairs": 100,
    },
}


# ============================================================
# Data loading
# ============================================================

def load_manifest(split):
    """
    Load and validate pairs from the requested HPatches manifest split.

    Manifest paths are relative to DATASET_DIR.
    """

    if split not in EXPECTED_SPLIT_COUNTS:
        raise ValueError(
            f"Unsupported split {split!r}; use 'dev' or 'test'."
        )

    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset manifest not found: {MANIFEST_PATH}"
        )

    with MANIFEST_PATH.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        reader = csv.DictReader(file)

        required_columns = {
            "split",
            "category",
            "sequence",
            "reference_image",
            "target_image",
            "homography",
        }

        available_columns = set(reader.fieldnames or [])
        missing_columns = required_columns - available_columns

        if missing_columns:
            raise ValueError(
                f"Manifest is missing columns: {sorted(missing_columns)}"
            )

        records = [
            row for row in reader
            if row["split"] == split
        ]

    if not records:
        raise ValueError(
            f"No {split!r} records were found in the manifest."
        )

    expected = EXPECTED_SPLIT_COUNTS[split]
    pair_ids = [
        (row["sequence"], row["reference_image"], row["target_image"])
        for row in records
    ]
    if len(pair_ids) != len(set(pair_ids)):
        raise ValueError(
            f"Duplicate {split!r} pair records were found in the manifest."
        )

    # Resolve manifest-relative paths.
    for record in records:
        if record["split"] != split:
            raise ValueError(
                f"Manifest split mismatch: expected {split!r}, "
                f"found {record['split']!r}"
            )
        for field in (
            "reference_image",
            "target_image",
            "homography",
        ):
            record[field] = DATASET_DIR / record[field]

    # Validate categories and referenced files.
    for record in records:

        if record["category"] not in ("illumination", "viewpoint"):
            raise ValueError(
                f"Unexpected category: {record['category']}"
            )

        for field in (
            "reference_image",
            "target_image",
            "homography",
        ):
            if not record[field].is_file():
                raise FileNotFoundError(
                    f"File referenced by manifest does not exist: "
                    f"{record[field]}"
                )

    category_pair_counts = {
        category: sum(
            record["category"] == category for record in records
        )
        for category in ("illumination", "viewpoint")
    }
    sequences_by_category = {}
    records_by_sequence = {}
    for record in records:
        sequence = record["sequence"]
        category = record["category"]
        records_by_sequence.setdefault(sequence, []).append(record)
        previous_category = sequences_by_category.setdefault(
            sequence,
            category,
        )
        if previous_category != category:
            raise ValueError(
                f"Sequence {sequence!r} has inconsistent categories."
            )

    for sequence, sequence_records in records_by_sequence.items():
        target_names = {
            record["target_image"].name for record in sequence_records
        }
        homography_names = {
            record["homography"].name for record in sequence_records
        }
        reference_paths = {
            record["reference_image"] for record in sequence_records
        }
        expected_targets = {f"{index}.png" for index in range(2, 7)}
        expected_homographies = {
            f"H_1_{index}" for index in range(2, 7)
        }
        if (
            len(sequence_records) != 5
            or target_names != expected_targets
            or homography_names != expected_homographies
            or len(reference_paths) != 1
            or next(iter(reference_paths)).name != "1.png"
        ):
            raise ValueError(
                f"Sequence {sequence!r} does not contain the expected "
                "reference and five target/homography pairs."
            )

    image_paths = {
        record[field]
        for record in records
        for field in ("reference_image", "target_image")
    }
    if len(records) != expected["pairs"]:
        raise ValueError(
            f"Expected {expected['pairs']} {split!r} pairs; "
            f"found {len(records)}."
        )
    if len(sequences_by_category) != expected["sequences"]:
        raise ValueError(
            f"Expected {expected['sequences']} {split!r} sequences; "
            f"found {len(sequences_by_category)}."
        )
    for category in ("illumination", "viewpoint"):
        expected_sequences = expected[f"{category}_sequences"]
        actual_sequences = sum(
            sequence_category == category
            for sequence_category in sequences_by_category.values()
        )
        if actual_sequences != expected_sequences:
            raise ValueError(
                f"Expected {expected_sequences} {split!r} {category} "
                f"sequences; found {actual_sequences}."
            )
    if len(image_paths) != expected["images"]:
        raise ValueError(
            f"Expected {expected['images']} unique {split!r} images; "
            f"found {len(image_paths)}."
        )
    for category in ("illumination", "viewpoint"):
        expected_pairs = expected[f"{category}_pairs"]
        if category_pair_counts[category] != expected_pairs:
            raise ValueError(
                f"Expected {expected_pairs} {split!r} {category} pairs; "
                f"found {category_pair_counts[category]}."
            )

    return records


# ============================================================
# Feature extraction and caching
# ============================================================

def extract_and_cache_features(records, extractor):
    """
    Extract features once per unique image.

    Each HPatches sequence uses one reference image and five
    target images. The reference features are reused across
    all five pairs.
    """

    image_paths = []

    for record in records:
        image_paths.append(record["reference_image"])
        image_paths.append(record["target_image"])

    # Preserve order while removing duplicate image paths.
    unique_paths = list(dict.fromkeys(image_paths))

    feature_cache = {}

    print("\n========== Feature Extraction ==========")
    print("Unique images:", len(unique_paths))

    for index, image_path in enumerate(unique_paths, start=1):

        print(
            f"[{index}/{len(unique_paths)}] "
            f"Extracting: {image_path}"
        )

        features = extractor.extract(image_path)

        # Basic feature-output validation.
        keypoints = features["keypoints"]
        descriptors = features["descriptors"]

        if keypoints.ndim != 2 or keypoints.shape[1] != 2:
            raise ValueError(
                f"Invalid keypoint shape for {image_path}: "
                f"{keypoints.shape}"
            )

        if descriptors.ndim != 2:
            raise ValueError(
                f"Invalid descriptor shape for {image_path}: "
                f"{descriptors.shape}"
            )

        if len(keypoints) != len(descriptors):
            raise ValueError(
                f"Keypoint/descriptor count mismatch for {image_path}."
            )

        feature_cache[image_path] = features

    print("Feature extraction completed.")
    print("Cached images:", len(feature_cache))

    return feature_cache


# ============================================================
# Image metadata
# ============================================================

def load_image_shape(image_path, cache):
    """
    Read and cache image dimensions.

    The reference image dimensions are required for geometric
    homography evaluation.
    """

    if image_path not in cache:

        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(
                f"Could not read image: {image_path}"
            )

        cache[image_path] = image.shape

    return cache[image_path]


# ============================================================
# RANSAC versus ground-truth classification
# ============================================================

def calculate_ransac_classification(
    gt_correct_mask,
    ransac_inlier_mask,
):
    """
    Compare RANSAC inlier classifications against ground truth.

    Ground-truth correctness:
        A match is correct if its reprojection error under the
        official HPatches homography is below the GT threshold.

    RANSAC classification:
        A match is an inlier if it agrees with the homography
        estimated independently by RANSAC.

    These are separate evaluation criteria.
    """

    if len(gt_correct_mask) != len(ransac_inlier_mask):
        raise ValueError(
            "Ground-truth and RANSAC masks must have equal lengths."
        )

    true_positive = int(
        np.count_nonzero(gt_correct_mask & ransac_inlier_mask)
    )

    false_positive = int(
        np.count_nonzero(~gt_correct_mask & ransac_inlier_mask)
    )

    false_negative = int(
        np.count_nonzero(gt_correct_mask & ~ransac_inlier_mask)
    )

    true_negative = int(
        np.count_nonzero(~gt_correct_mask & ~ransac_inlier_mask)
    )

    num_inliers = int(np.count_nonzero(ransac_inlier_mask))
    num_gt_correct = int(np.count_nonzero(gt_correct_mask))

    ransac_gt_precision = (
        true_positive / num_inliers
        if num_inliers > 0 else 0.0
    )

    correct_match_retention = (
        true_positive / num_gt_correct
        if num_gt_correct > 0 else 0.0
    )

    return {
        "tp": true_positive,
        "fp": false_positive,
        "fn": false_negative,
        "tn": true_negative,
        "ransac_gt_precision": ransac_gt_precision,
        "correct_match_retention": correct_match_retention,
    }


# ============================================================
# Homography evaluation
# ============================================================

def evaluate_estimated_homography(
    ransac_result,
    ground_truth_homography,
    image_shape,
):
    """
    Evaluate the RANSAC-estimated homography against ground truth.

    Returns:
        homography_estimated:
            Whether RANSAC returned a homography matrix.

        homography_result:
            Geometric evaluation metrics, if evaluation succeeded.

        evaluation_error:
            Error description if geometric evaluation failed.

    A returned homography is not automatically considered
    geometrically successful.
    """

    estimated_homography = ransac_result["homography"]

    if estimated_homography is None:
        return False, None, None

    try:
        homography_result = evaluate_homography_estimate(
            estimated_homography,
            ground_truth_homography,
            image_shape,
        )

        return True, homography_result, None

    except (ValueError, cv2.error, FloatingPointError) as error:

        return True, None, str(error)


# ============================================================
# Result construction
# ============================================================

def build_result_row(
    record,
    method,
    gt_result,
    matches,
    ransac_result,
    classification,
    homography_estimated,
    homography_result,
    homography_evaluation_error,
):
    """
    Construct one detailed evaluation record for an image pair
    and matching method.
    """

    mean_descriptor_distance = (
        float(np.mean([
            match.distance for match in matches
        ]))
        if matches else 0.0
    )

    # Geometric evaluation fields are unavailable when the
    # estimated homography could not be evaluated.
    geometry = homography_result or {}

    return {
        # Pair identification
        "sequence": record["sequence"],
        "category": record["category"],
        "target_image": record["target_image"].name,
        "method": method,

        # Ground-truth matching evaluation
        "num_matches": gt_result["num_matches"],
        "num_correct": gt_result["num_correct"],
        "num_incorrect": gt_result["num_incorrect"],
        "matching_precision": gt_result["precision"],

        # Descriptor distance
        "mean_descriptor_distance": mean_descriptor_distance,

        # RANSAC classification
        "num_ransac_inliers": ransac_result["num_inliers"],
        "num_ransac_outliers": ransac_result["num_outliers"],
        "ransac_inlier_ratio": ransac_result["inlier_ratio"],

        # RANSAC versus ground-truth classification
        "ransac_gt_tp": classification["tp"],
        "ransac_gt_fp": classification["fp"],
        "ransac_gt_fn": classification["fn"],
        "ransac_gt_tn": classification["tn"],

        "ransac_gt_precision": (
            classification["ransac_gt_precision"]
        ),

        "correct_match_retention": (
            classification["correct_match_retention"]
        ),

        # Homography status
        "homography_estimated": homography_estimated,
        "homography_evaluable": homography_result is not None,
        "homography_evaluation_error": homography_evaluation_error,

        # Corner reprojection errors
        "mean_corner_error": geometry.get("mean_corner_error"),
        "max_corner_error": geometry.get("max_corner_error"),

        # Image-center reprojection error
        "center_error": geometry.get("center_error"),

        # Grid reprojection errors
        "mean_grid_error": geometry.get("mean_grid_error"),
        "median_grid_error": geometry.get("median_grid_error"),
        "p90_grid_error": geometry.get("p90_grid_error"),
        "max_grid_error": geometry.get("max_grid_error"),

        # Grid projection validity
        "num_grid_points": geometry.get("num_grid_points"),
        "num_valid_grid_points": geometry.get("num_valid_grid_points"),
        "num_invalid_grid_points": geometry.get("num_invalid_grid_points"),
        "valid_grid_ratio": geometry.get("valid_grid_ratio"),

        # Projective horizon diagnostics
        "gt_has_horizon_crossing": (
            geometry.get("gt_has_horizon_crossing")
        ),

        "estimated_has_horizon_crossing": (
            geometry.get("estimated_has_horizon_crossing")
        ),

        # Homogeneous denominator diagnostics
        "gt_min_abs_denominator": (
            geometry.get("gt_min_abs_denominator")
        ),

        "estimated_min_abs_denominator": (
            geometry.get("estimated_min_abs_denominator")
        ),

        "gt_denominator_ratio": (
            geometry.get("gt_denominator_ratio")
        ),

        "estimated_denominator_ratio": (
            geometry.get("estimated_denominator_ratio")
        ),
    }


# ============================================================
# Summary utilities
# ============================================================

def mean_available(rows, field):
    """
    Calculate the mean of available numeric values.

    None values are excluded rather than interpreted as zero.
    """

    values = [
        float(row[field])
        for row in rows
        if row.get(field) is not None
    ]

    return float(np.mean(values)) if values else None


def calculate_summary(results):
    """
    Aggregate per-pair results by category and matching method.

    Produces:
        illumination / NN
        illumination / MNN
        viewpoint / NN
        viewpoint / MNN
        overall / NN
        overall / MNN

    Pair-level metrics are averaged across pairs unless explicitly
    identified as pooled metrics.
    """

    summary_results = []

    for category in ("illumination", "viewpoint", "overall"):

        for method in MATCHING_METHODS:

            if category == "overall":
                group = [
                    row for row in results
                    if row["method"] == method
                ]
            else:
                group = [
                    row for row in results
                    if row["method"] == method
                    and row["category"] == category
                ]

            if not group:
                continue

            # Matching totals
            total_matches = sum(
                row["num_matches"] for row in group
            )

            total_correct = sum(
                row["num_correct"] for row in group
            )

            total_ransac_inliers = sum(
                row["num_ransac_inliers"] for row in group
            )

            total_ransac_tp = sum(
                row["ransac_gt_tp"] for row in group
            )

            # Homography status
            estimated_homographies = [
                row for row in group
                if row["homography_estimated"]
            ]

            evaluable_homographies = [
                row for row in group
                if row["homography_evaluable"]
            ]

            horizon_crossings = [
                row for row in evaluable_homographies
                if row["estimated_has_horizon_crossing"]
            ]

            summary = {
                "category": category,
                "method": method,
                "num_pairs": len(group),

                # Matching performance
                "total_matches": total_matches,
                "total_correct": total_correct,

                # Pooled precision across all matches.
                "micro_matching_precision": (
                    total_correct / total_matches
                    if total_matches > 0 else 0.0
                ),

                # Mean precision across individual image pairs.
                "mean_pair_precision": float(np.mean([
                    row["matching_precision"]
                    for row in group
                ])),

                "mean_matches_per_pair": float(np.mean([
                    row["num_matches"]
                    for row in group
                ])),

                # RANSAC performance
                "mean_ransac_inlier_ratio": float(np.mean([
                    row["ransac_inlier_ratio"]
                    for row in group
                ])),

                "pooled_ransac_gt_precision": (
                    total_ransac_tp / total_ransac_inliers
                    if total_ransac_inliers > 0 else 0.0
                ),

                "pooled_correct_match_retention": (
                    total_ransac_tp / total_correct
                    if total_correct > 0 else 0.0
                ),

                # Homography estimation and evaluation rates
                "homography_estimated_count": len(
                    estimated_homographies
                ),

                "homography_estimation_rate": (
                    len(estimated_homographies) / len(group)
                ),

                "homography_evaluable_count": len(
                    evaluable_homographies
                ),

                "homography_evaluation_rate": (
                    len(evaluable_homographies) / len(group)
                ),

                # Corner and center errors
                "mean_corner_error": mean_available(
                    evaluable_homographies,
                    "mean_corner_error",
                ),

                "mean_max_corner_error": mean_available(
                    evaluable_homographies,
                    "max_corner_error",
                ),

                "mean_center_error": mean_available(
                    evaluable_homographies,
                    "center_error",
                ),

                # Average of per-pair grid statistics
                "mean_pair_mean_grid_error": mean_available(
                    evaluable_homographies,
                    "mean_grid_error",
                ),

                "mean_pair_median_grid_error": mean_available(
                    evaluable_homographies,
                    "median_grid_error",
                ),

                "mean_pair_p90_grid_error": mean_available(
                    evaluable_homographies,
                    "p90_grid_error",
                ),

                "mean_pair_max_grid_error": mean_available(
                    evaluable_homographies,
                    "max_grid_error",
                ),

                # Grid validity
                "mean_valid_grid_ratio": mean_available(
                    evaluable_homographies,
                    "valid_grid_ratio",
                ),

                # Horizon diagnostics
                "estimated_horizon_crossing_count": len(
                    horizon_crossings
                ),

                # Denominator stability diagnostics
                "mean_gt_denominator_ratio": mean_available(
                    evaluable_homographies,
                    "gt_denominator_ratio",
                ),

                "mean_estimated_denominator_ratio": mean_available(
                    evaluable_homographies,
                    "estimated_denominator_ratio",
                ),
            }

            summary_results.append(summary)

    return summary_results


# ============================================================
# CSV output
# ============================================================

def save_csv_results(results, output_path):
    """
    Save a list of dictionaries as a CSV file.
    """

    if not results:
        raise ValueError(
            f"No results available for writing: {output_path}"
        )

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(results)

    print("Saved:", output_path)


# ============================================================
# Main evaluation pipeline
# ============================================================

def build_run_metadata(split, records, extractor):
    """Build a reproducibility record for one split evaluation."""
    category_pair_counts = {
        category: sum(
            record["category"] == category for record in records
        )
        for category in ("illumination", "viewpoint")
    }
    image_paths = {
        record[field]
        for record in records
        for field in ("reference_image", "target_image")
    }
    model_device = getattr(
        extractor.model,
        "dev",
        getattr(extractor, "device", "unknown"),
    )
    import torch

    model_device = torch.device(model_device)
    gpu_name = (
        torch.cuda.get_device_name(model_device.index or 0)
        if model_device.type == "cuda"
        else None
    )

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "split": split,
        "dataset": {
            "manifest": str(MANIFEST_PATH),
            "sequence_count": len({
                record["sequence"] for record in records
            }),
            "image_count": len(image_paths),
            "pair_count": len(records),
            "category_pair_counts": category_pair_counts,
        },
        "model": {
            "torch_hub_repository": "verlab/accelerated_features",
            "torch_hub_entry_point": "XFeat",
            "pretrained": True,
            "top_k": TOP_K,
            "execution_device": str(model_device),
            "gpu_name": gpu_name,
        },
        "evaluation": {
            "matching_methods": list(MATCHING_METHODS),
            "descriptor_metric": "L2",
            "ground_truth_reprojection_threshold_px": (
                GT_REPROJECTION_THRESHOLD
            ),
            "ransac_method": "cv2.RANSAC",
            "ransac_reprojection_threshold_px": (
                RANSAC_REPROJECTION_THRESHOLD
            ),
            "ransac_max_iterations": RANSAC_MAX_ITERATIONS,
            "ransac_confidence": RANSAC_CONFIDENCE,
            "opencv_rng_seed": RANDOM_SEED,
        },
        "environment": {
            "python_version": platform.python_version(),
            "python_executable": sys.executable,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "pytorch_version": str(torch.__version__),
            "opencv_version": cv2.__version__,
            "numpy_version": np.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
        },
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate XFeat on one HPatches manifest split."
    )
    parser.add_argument(
        "--split",
        choices=tuple(EXPECTED_SPLIT_COUNTS),
        default="dev",
        help="Manifest split to evaluate (default: dev).",
    )
    return parser.parse_args()


def main(split="dev"):

    # Ensure deterministic OpenCV RANSAC random-number behavior.
    cv2.setRNGSeed(RANDOM_SEED)

    # --------------------------------------------------------
    # 1. Load the requested manifest split
    # --------------------------------------------------------

    records = load_manifest(split)

    sequences = {
        record["sequence"] for record in records
    }

    print("========== Dataset ==========")
    print(f"{split.capitalize()} pairs:", len(records))
    print(f"{split.capitalize()} sequences:", len(sequences))
    print("Matching methods:", ", ".join(MATCHING_METHODS))
    print("Expected result rows:", len(records) * len(MATCHING_METHODS))

    # --------------------------------------------------------
    # 2. Initialize XFeat
    # --------------------------------------------------------

    from scripts.xfeat.feature_extraction_xfeat import XFeatExtractor

    extractor = XFeatExtractor(top_k=TOP_K)
    run_metadata = build_run_metadata(split, records, extractor)

    # --------------------------------------------------------
    # 3. Extract and cache features
    # --------------------------------------------------------

    feature_cache = extract_and_cache_features(
        records,
        extractor,
    )

    # Cache image dimensions to avoid repeatedly reading images.
    image_shape_cache = {}

    results = []

    # --------------------------------------------------------
    # 4. Evaluate each reference-target pair
    # --------------------------------------------------------

    print("\n========== Matching and Evaluation ==========")

    for pair_index, record in enumerate(records, start=1):

        sequence = record["sequence"]
        category = record["category"]

        reference_path = record["reference_image"]
        target_path = record["target_image"]
        homography_path = record["homography"]

        print(
            f"\nPair [{pair_index}/{len(records)}]: "
            f"{sequence} | {target_path.name} | {category}"
        )

        # Retrieve cached features.
        features1 = feature_cache[reference_path]
        features2 = feature_cache[target_path]

        # Load official HPatches ground-truth homography.
        homography = np.loadtxt(
            homography_path
        ).astype(np.float64)

        if homography.shape != (3, 3):
            raise ValueError(
                f"Invalid ground-truth homography: {homography_path}"
            )

        if not np.all(np.isfinite(homography)):
            raise ValueError(
                f"Ground-truth homography contains invalid values: "
                f"{homography_path}"
            )

        # Reference image dimensions.
        image_shape = load_image_shape(
            reference_path,
            image_shape_cache,
        )

        # ----------------------------------------------------
        # 5. Evaluate each matching method
        # ----------------------------------------------------

        for method in MATCHING_METHODS:

            print(f"\n  Method: {method.upper()}")

            # A. Descriptor matching.
            matches = match_features(
                features1,
                features2,
                method=method,
                norm_type=cv2.NORM_L2,
            )

            # B. Evaluate matches using official ground truth.
            gt_result = evaluate_matches_with_homography(
                features1,
                features2,
                matches,
                homography,
                threshold=GT_REPROJECTION_THRESHOLD,
            )

            # C. Estimate homography independently using RANSAC.
            ransac_result = estimate_homography_ransac(
                features1,
                features2,
                matches,
                reprojection_threshold=RANSAC_REPROJECTION_THRESHOLD,
                max_iterations=RANSAC_MAX_ITERATIONS,
                confidence=RANSAC_CONFIDENCE,
            )

            # D. Compare RANSAC inliers against GT-correct matches.
            classification = calculate_ransac_classification(
                gt_result["correct_mask"],
                ransac_result["inlier_mask"],
            )

            # E. Evaluate estimated homography geometrically.
            (
                homography_estimated,
                homography_result,
                homography_evaluation_error,
            ) = evaluate_estimated_homography(
                ransac_result,
                homography,
                image_shape,
            )

            # F. Construct detailed result row.
            result = build_result_row(
                record=record,
                method=method,
                gt_result=gt_result,
                matches=matches,
                ransac_result=ransac_result,
                classification=classification,
                homography_estimated=homography_estimated,
                homography_result=homography_result,
                homography_evaluation_error=homography_evaluation_error,
            )

            results.append(result)

            # G. Print concise pair-level results.
            print(
                f"    Matches: {result['num_matches']} | "
                f"GT correct: {result['num_correct']} | "
                f"Precision: {result['matching_precision'] * 100:.2f}%"
            )

            print(
                f"    RANSAC inliers: "
                f"{result['num_ransac_inliers']} | "
                f"Inlier ratio: "
                f"{result['ransac_inlier_ratio'] * 100:.2f}%"
            )

            if homography_result is not None:

                print(
                    f"    Mean corner error: "
                    f"{homography_result['mean_corner_error']:.4f} px"
                )

                print(
                    f"    Median grid error: "
                    f"{homography_result['median_grid_error']:.4f} px"
                )

                print(
                    f"    P90 grid error: "
                    f"{homography_result['p90_grid_error']:.4f} px"
                )

                print(
                    f"    Horizon crossing: "
                    f"{homography_result['estimated_has_horizon_crossing']}"
                )

            elif homography_estimated:

                print(
                    "    Homography was estimated but could not "
                    "be evaluated:",
                    homography_evaluation_error,
                )

            else:

                print("    RANSAC homography estimation failed.")

    # --------------------------------------------------------
    # 6. Validate experiment output
    # --------------------------------------------------------

    expected_rows = len(records) * len(MATCHING_METHODS)

    if len(results) != expected_rows:
        raise RuntimeError(
            f"Unexpected result count: {len(results)}. "
            f"Expected: {expected_rows}."
        )

    # --------------------------------------------------------
    # 7. Save detailed per-pair results
    # --------------------------------------------------------

    output_dir = OUTPUT_ROOT / split
    output_dir.mkdir(parents=True, exist_ok=True)
    detailed_results_path = output_dir / "matching_results.csv"
    summary_results_path = output_dir / "summary.csv"
    metadata_path = output_dir / "metadata.json"

    save_csv_results(results, detailed_results_path)

    # --------------------------------------------------------
    # 8. Generate and save summary statistics
    # --------------------------------------------------------

    summary_results = calculate_summary(results)

    save_csv_results(summary_results, summary_results_path)
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(run_metadata, file, indent=2)
    print("Saved:", metadata_path)

    # --------------------------------------------------------
    # 9. Final experiment report
    # --------------------------------------------------------

    print("\n========== Evaluation Completed ==========")

    print(f"{split.capitalize()} pairs:", len(records))
    print(f"{split.capitalize()} sequences:", len(sequences))
    print("Matching methods:", len(MATCHING_METHODS))
    print("Detailed result rows:", len(results))
    print("Summary result rows:", len(summary_results))

    print(
        "Homographies estimated:",
        sum(row["homography_estimated"] for row in results),
    )

    print(
        "Homographies evaluable:",
        sum(row["homography_evaluable"] for row in results),
    )

    print("Detailed results:", detailed_results_path.resolve())
    print("Summary results:", summary_results_path.resolve())
    print("Metadata:", metadata_path.resolve())


if __name__ == "__main__":
    arguments = parse_args()
    main(arguments.split)
