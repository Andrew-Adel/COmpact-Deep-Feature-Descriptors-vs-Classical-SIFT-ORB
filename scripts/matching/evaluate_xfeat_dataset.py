
import csv
from pathlib import Path

import cv2
import numpy as np

from scripts.xfeat.feature_extraction_xfeat import XFeatExtractor
from scripts.matching.feature_matching import match_features
from scripts.matching.homography_evaluation import (
    evaluate_matches_with_homography,
)
from scripts.matching.ransac_evaluation import (
    estimate_homography_ransac,
    evaluate_homography_estimate,
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DATASET_DIR = Path("data/hpatches")
MANIFEST_PATH = DATASET_DIR / "manifest.csv"

OUTPUT_DIR = Path("results/xfeat")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TOP_K = 500
MATCHING_METHODS = ["nn", "mnn"]

GT_REPROJECTION_THRESHOLD = 3.0

RANSAC_REPROJECTION_THRESHOLD = 3.0
RANSAC_MAX_ITERATIONS = 2000
RANSAC_CONFIDENCE = 0.999

RANDOM_SEED = 42


# --------------------------------------------------
# Helper functions
# --------------------------------------------------

def load_dev_manifest():
    """Load only development pairs from the dataset manifest."""

    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_PATH}"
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

        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError(
                "Manifest is missing required columns."
            )

        records = [
            row for row in reader
            if row["split"] == "dev"
        ]

    if not records:
        raise ValueError(
            "No development records found in the manifest."
        )

    # Convert manifest-relative paths into filesystem paths.
    for record in records:
        for field in (
            "reference_image",
            "target_image",
            "homography",
        ):
            record[field] = DATASET_DIR / record[field]

    return records


def extract_and_cache_features(records, extractor):
    """
    Extract features once per unique image.

    The same reference image is reused across its five target pairs.
    """

    image_paths = []

    for record in records:
        image_paths.append(record["reference_image"])
        image_paths.append(record["target_image"])

    unique_paths = list(dict.fromkeys(image_paths))

    feature_cache = {}

    print("\n========== Feature Extraction ==========")
    print("Unique images:", len(unique_paths))

    for index, image_path in enumerate(unique_paths, start=1):
        print(
            f"[{index}/{len(unique_paths)}] "
            f"Extracting: {image_path}"
        )

        feature_cache[image_path] = extractor.extract(image_path)

    return feature_cache


def calculate_ransac_classification(
    gt_correct_mask,
    ransac_inlier_mask,
):
    """Compare RANSAC inliers against GT-correct matches."""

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


# --------------------------------------------------
# Main evaluation
# --------------------------------------------------

def main():

    cv2.setRNGSeed(RANDOM_SEED)

    # 1. Load development pairs.
    records = load_dev_manifest()

    sequences = {
        record["sequence"] for record in records
    }

    print("========== Dataset ==========")
    print("Development pairs:", len(records))
    print("Development sequences:", len(sequences))

    # 2. Initialize XFeat once.
    extractor = XFeatExtractor(top_k=TOP_K)

    # 3. Extract and cache features.
    feature_cache = extract_and_cache_features(
        records,
        extractor,
    )

    # Cache reference image dimensions for homography evaluation.
    image_shape_cache = {}

    results = []

    # 4. Evaluate each image pair.
    print("\n========== Matching and Evaluation ==========")

    for pair_index, record in enumerate(records, start=1):

        sequence = record["sequence"]
        category = record["category"]

        reference_path = record["reference_image"]
        target_path = record["target_image"]
        homography_path = record["homography"]

        print(
            f"\nPair [{pair_index}/{len(records)}]: "
            f"{sequence} | {target_path.name}"
        )

        features1 = feature_cache[reference_path]
        features2 = feature_cache[target_path]

        # Load the official HPatches ground-truth homography.
        homography = np.loadtxt(
            homography_path
        ).astype(np.float64)

        if homography.shape != (3, 3):
            raise ValueError(
                f"Invalid homography: {homography_path}"
            )

        # Read reference image dimensions once per image.
        if reference_path not in image_shape_cache:
            reference_image = cv2.imread(
                str(reference_path)
            )

            if reference_image is None:
                raise ValueError(
                    f"Could not read image: {reference_path}"
                )

            image_shape_cache[reference_path] = (
                reference_image.shape
            )

        image_shape = image_shape_cache[reference_path]

        # Evaluate both NN and MNN.
        for method in MATCHING_METHODS:

            print(f"\n  Method: {method.upper()}")

            # A. Descriptor matching.
            matches = match_features(
                features1,
                features2,
                method=method,
                norm_type=cv2.NORM_L2,
            )

            # B. Ground-truth matching evaluation.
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

            # D. Compare RANSAC inliers with GT-correct matches.
            classification = calculate_ransac_classification(
                gt_result["correct_mask"],
                ransac_result["inlier_mask"],
            )

            # E. Compare estimated homography with ground truth.
            mean_corner_error = None
            max_corner_error = None

            if ransac_result["homography"] is not None:

                homography_result = evaluate_homography_estimate(
                    ransac_result["homography"],
                    homography,
                    image_shape,
                )

                mean_corner_error = (
                    homography_result["mean_corner_error"]
                )

                max_corner_error = (
                    homography_result["max_corner_error"]
                )

            # F. Mean descriptor distance.
            mean_descriptor_distance = (
                float(np.mean([
                    match.distance for match in matches
                ]))
                if matches else 0.0
            )

            # G. Store one result row.
            result = {
                "sequence": sequence,
                "category": category,
                "target_image": target_path.name,
                "method": method,

                "num_matches": gt_result["num_matches"],
                "num_correct": gt_result["num_correct"],
                "num_incorrect": gt_result["num_incorrect"],
                "matching_precision": gt_result["precision"],

                "mean_descriptor_distance": (
                    mean_descriptor_distance
                ),

                "num_ransac_inliers": (
                    ransac_result["num_inliers"]
                ),
                "num_ransac_outliers": (
                    ransac_result["num_outliers"]
                ),
                "ransac_inlier_ratio": (
                    ransac_result["inlier_ratio"]
                ),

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

                "mean_corner_error": mean_corner_error,
                "max_corner_error": max_corner_error,
            }

            results.append(result)

            print(
                f"    Matches: {result['num_matches']} | "
                f"GT correct: {result['num_correct']} | "
                f"Precision: "
                f"{result['matching_precision'] * 100:.2f}%"
            )

            print(
                f"    RANSAC inliers: "
                f"{result['num_ransac_inliers']} | "
                f"Inlier ratio: "
                f"{result['ransac_inlier_ratio'] * 100:.2f}%"
            )

            if mean_corner_error is not None:
                print(
                    f"    Mean corner error: "
                    f"{mean_corner_error:.4f} px"
                )
            else:
                print("    Homography estimation failed.")

    # 5. Save detailed per-pair results.
    if not results:
        raise RuntimeError("No evaluation results were generated.")

    detailed_path = OUTPUT_DIR / "xfeat_dev_results.csv"

    fieldnames = list(results[0].keys())

    with detailed_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(results)

    print("\nDetailed results saved:", detailed_path)

    # 6. Generate summary statistics.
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

            total_gt_correct = total_correct

            successful_homographies = [
                row for row in group
                if row["mean_corner_error"] is not None
            ]

            summary = {
                "category": category,
                "method": method,
                "num_pairs": len(group),

                "total_matches": total_matches,
                "total_correct": total_correct,

                # Pooled precision across all matches.
                "micro_matching_precision": (
                    total_correct / total_matches
                    if total_matches > 0 else 0.0
                ),

                # Average precision across individual pairs.
                "mean_pair_precision": float(np.mean([
                    row["matching_precision"]
                    for row in group
                ])),

                "mean_matches_per_pair": float(np.mean([
                    row["num_matches"]
                    for row in group
                ])),

                "mean_ransac_inlier_ratio": float(np.mean([
                    row["ransac_inlier_ratio"]
                    for row in group
                ])),

                "pooled_ransac_gt_precision": (
                    total_ransac_tp / total_ransac_inliers
                    if total_ransac_inliers > 0 else 0.0
                ),

                "pooled_correct_match_retention": (
                    total_ransac_tp / total_gt_correct
                    if total_gt_correct > 0 else 0.0
                ),

                "successful_homography_count": (
                    len(successful_homographies)
                ),

                "mean_corner_error": (
                    float(np.mean([
                        row["mean_corner_error"]
                        for row in successful_homographies
                    ]))
                    if successful_homographies else None
                ),

                "mean_max_corner_error": (
                    float(np.mean([
                        row["max_corner_error"]
                        for row in successful_homographies
                    ]))
                    if successful_homographies else None
                ),
            }

            summary_results.append(summary)

    summary_path = OUTPUT_DIR / "xfeat_dev_summary.csv"

    with summary_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(summary_results[0].keys()),
        )
        writer.writeheader()
        writer.writerows(summary_results)

    print("Summary saved:", summary_path)

    print("\n========== Evaluation Completed ==========")
    print("Detailed result rows:", len(results))
    print("Expected result rows:", len(records) * len(MATCHING_METHODS))
    print("Output directory:", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
