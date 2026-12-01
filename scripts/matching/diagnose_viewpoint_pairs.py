
"""
Diagnose XFeat NN and MNN matching for a difficult HPatches pair.

The script:
1. Extracts XFeat features from the reference and target images.
2. Evaluates NN and MNN matches against the ground-truth homography.
3. Estimates homographies using RANSAC.
4. Examines correspondence statistics and spatial coverage.
5. Saves visualizations of all, correct, incorrect, and RANSAC-inlier matches.
6. Saves a CSV summary for the investigated pair.

This is a diagnostic script. It does not modify the main evaluation results.
"""

import csv
from collections import Counter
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


# ============================================================
# Configuration
# ============================================================

DATASET_DIR = Path("data/hpatches")
OUTPUT_DIR = Path("results/xfeat/diagnostics")

SEQUENCE = "v_bip"
REFERENCE_IMAGE = "1.png"
TARGET_IMAGES = ["6.png"]

TOP_K = 500
METHODS = ["nn", "mnn"]

GT_THRESHOLD = 3.0
RANSAC_THRESHOLD = 3.0

RANSAC_MAX_ITERATIONS = 2000
RANSAC_CONFIDENCE = 0.999
RANDOM_SEED = 42

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Spatial coverage
# ============================================================

def calculate_spatial_coverage(points, image_shape):
    """Calculate bounding-box and convex-hull coverage percentages."""

    height, width = image_shape[:2]
    image_area = height * width

    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)

    if len(points) < 3:
        return {
            "num_points": len(points),
            "bbox_coverage": 0.0,
            "hull_coverage": 0.0,
        }

    x_min, y_min = np.min(points, axis=0)
    x_max, y_max = np.max(points, axis=0)

    bbox_area = max(0.0, x_max - x_min) * max(0.0, y_max - y_min)

    hull = cv2.convexHull(points.reshape(-1, 1, 2))
    hull_area = cv2.contourArea(hull)

    return {
        "num_points": len(points),
        "bbox_coverage": bbox_area / image_area * 100.0,
        "hull_coverage": hull_area / image_area * 100.0,
    }


def print_coverage(label, points, image_shape):
    coverage = calculate_spatial_coverage(points, image_shape)

    print(f"\n{label}")
    print("Number of points:", coverage["num_points"])
    print(f"Bounding-box coverage: {coverage['bbox_coverage']:.2f}%")
    print(f"Convex-hull coverage: {coverage['hull_coverage']:.2f}%")


# ============================================================
# Homography inspection
# ============================================================

def inspect_homography(homography, image_shape, label):
    """Print projected image corners and homogeneous denominators."""

    height, width = image_shape[:2]

    corners = np.array(
        [
            [0, 0, 1],
            [width - 1, 0, 1],
            [width - 1, height - 1, 1],
            [0, height - 1, 1],
        ],
        dtype=np.float64,
    ).T

    projected = homography @ corners
    denominators = projected[2, :]

    print(f"\n{label}")
    print(homography)

    print("\nHomogeneous denominators:")
    print(denominators)

    print("\nProjected corners:")

    for index in range(4):
        denominator = denominators[index]

        if abs(denominator) < 1e-10:
            print(f"Corner {index + 1}: near infinity")
        else:
            x = projected[0, index] / denominator
            y = projected[1, index] / denominator

            print(f"Corner {index + 1}: ({x:.2f}, {y:.2f})")


# ============================================================
# Match utilities
# ============================================================

def get_match_points(features1, features2, matches, mask):
    """Retrieve corresponding keypoint coordinates for selected matches."""

    points1 = np.array(
        [
            features1["keypoints"][match.queryIdx]
            for match, selected in zip(matches, mask)
            if selected
        ],
        dtype=np.float32,
    ).reshape(-1, 2)

    points2 = np.array(
        [
            features2["keypoints"][match.trainIdx]
            for match, selected in zip(matches, mask)
            if selected
        ],
        dtype=np.float32,
    ).reshape(-1, 2)

    return points1, points2


def calculate_distance_statistics(matches):
    """Calculate descriptor-distance statistics for a match subset."""

    if not matches:
        return {
            "mean": None,
            "median": None,
            "minimum": None,
            "maximum": None,
        }

    distances = np.array(
        [match.distance for match in matches],
        dtype=np.float64,
    )

    return {
        "mean": float(np.mean(distances)),
        "median": float(np.median(distances)),
        "minimum": float(np.min(distances)),
        "maximum": float(np.max(distances)),
    }


def calculate_ransac_classification(gt_mask, ransac_mask):
    """Compare RANSAC inliers against ground-truth-correct matches."""

    tp = int(np.count_nonzero(gt_mask & ransac_mask))
    fp = int(np.count_nonzero(~gt_mask & ransac_mask))
    fn = int(np.count_nonzero(gt_mask & ~ransac_mask))
    tn = int(np.count_nonzero(~gt_mask & ~ransac_mask))

    inlier_count = tp + fp

    return {
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "ransac_inlier_gt_precision": (
            tp / inlier_count if inlier_count else 0.0
        ),
    }


# ============================================================
# Visualization
# ============================================================

def save_match_visualization(
    reference_image,
    target_image,
    features1,
    features2,
    matches,
    output_path,
    color,
    title,
):
    """Save a visualization of a selected set of feature matches."""

    keypoints1 = [
        cv2.KeyPoint(float(x), float(y), 1)
        for x, y in features1["keypoints"]
    ]

    keypoints2 = [
        cv2.KeyPoint(float(x), float(y), 1)
        for x, y in features2["keypoints"]
    ]

    visualization = cv2.drawMatches(
        reference_image,
        keypoints1,
        target_image,
        keypoints2,
        matches,
        None,
        matchColor=color,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )

    if visualization is None:
        raise RuntimeError(f"Failed to draw visualization: {title}")

    success = cv2.imwrite(str(output_path), visualization)

    if not success:
        raise RuntimeError(f"Failed to save image: {output_path}")

    print(f"Saved {title}: {output_path}")


# ============================================================
# Main diagnostic
# ============================================================

def main():

    cv2.setRNGSeed(RANDOM_SEED)

    reference_path = (
        DATASET_DIR / "dev" / SEQUENCE / REFERENCE_IMAGE
    )

    if not reference_path.is_file():
        raise FileNotFoundError(reference_path)

    print("=" * 65)
    print("XFeat NN vs MNN Diagnostic")
    print("=" * 65)
    print("Sequence:", SEQUENCE)
    print("Reference:", REFERENCE_IMAGE)
    print("Targets:", TARGET_IMAGES)
    print("Top K:", TOP_K)
    print("Ground-truth threshold:", GT_THRESHOLD, "pixels")
    print("RANSAC threshold:", RANSAC_THRESHOLD, "pixels")

    # --------------------------------------------------------
    # Load reference image and extract features once.
    # --------------------------------------------------------

    reference_image = cv2.imread(str(reference_path))

    if reference_image is None:
        raise ValueError(f"Cannot read reference image: {reference_path}")

    image_shape1 = reference_image.shape

    extractor = XFeatExtractor(top_k=TOP_K)

    print("\nExtracting reference features...")
    features1 = extractor.extract(reference_path)

    print("Reference keypoints:", len(features1["keypoints"]))
    print("Reference descriptors:", features1["descriptors"].shape)

    all_summaries = []

    # --------------------------------------------------------
    # Process target images.
    # --------------------------------------------------------

    for target_name in TARGET_IMAGES:

        target_path = (
            DATASET_DIR / "dev" / SEQUENCE / target_name
        )

        homography_path = (
            DATASET_DIR / "dev" / SEQUENCE /
            f"H_1_{target_name[0]}"
        )

        if not target_path.is_file():
            raise FileNotFoundError(target_path)

        if not homography_path.is_file():
            raise FileNotFoundError(homography_path)

        target_image = cv2.imread(str(target_path))

        if target_image is None:
            raise ValueError(f"Cannot read target image: {target_path}")

        image_shape2 = target_image.shape

        ground_truth_homography = np.loadtxt(
            homography_path
        ).astype(np.float64)

        if ground_truth_homography.shape != (3, 3):
            raise ValueError("Ground-truth homography must be 3x3.")

        print("\n" + "=" * 65)
        print(f"Target: {SEQUENCE}/{target_name}")
        print("=" * 65)

        print("\nExtracting target features...")
        features2 = extractor.extract(target_path)

        print("Target keypoints:", len(features2["keypoints"]))
        print("Target descriptors:", features2["descriptors"].shape)

        # ----------------------------------------------------
        # Compare NN and MNN.
        # ----------------------------------------------------

        for method in METHODS:

            print("\n" + "-" * 65)
            print(f"Method: {method.upper()}")
            print("-" * 65)

            matches = match_features(
                features1,
                features2,
                method=method,
                norm_type=cv2.NORM_L2,
            )

            # Ground-truth evaluation.
            gt_result = evaluate_matches_with_homography(
                features1,
                features2,
                matches,
                ground_truth_homography,
                threshold=GT_THRESHOLD,
            )

            gt_mask = gt_result["correct_mask"]

            correct_matches = [
                match
                for match, correct in zip(matches, gt_mask)
                if correct
            ]

            incorrect_matches = [
                match
                for match, correct in zip(matches, gt_mask)
                if not correct
            ]

            # Target keypoint assignment statistics.
            train_indices = [match.trainIdx for match in matches]
            train_counts = Counter(train_indices)

            unique_targets = len(train_counts)
            duplicate_assignments = len(matches) - unique_targets
            max_reuse = max(train_counts.values(), default=0)

            # RANSAC estimation.
            ransac_result = estimate_homography_ransac(
                features1,
                features2,
                matches,
                reprojection_threshold=RANSAC_THRESHOLD,
                max_iterations=RANSAC_MAX_ITERATIONS,
                confidence=RANSAC_CONFIDENCE,
            )

            ransac_mask = ransac_result["inlier_mask"]

            ransac_matches = [
                match
                for match, inlier in zip(matches, ransac_mask)
                if inlier
            ]

            classification = calculate_ransac_classification(
                gt_mask,
                ransac_mask,
            )

            # ------------------------------------------------
            # Print matching statistics.
            # ------------------------------------------------

            print("\nMatching statistics:")
            print("Total matches:", len(matches))
            print("GT-correct matches:", len(correct_matches))
            print("GT-incorrect matches:", len(incorrect_matches))
            print(f"Matching precision: {gt_result['precision']:.4f}")

            print("\nTarget assignment statistics:")
            print("Unique target keypoints:", unique_targets)
            print("Duplicate assignments:", duplicate_assignments)
            print("Maximum reuse of one target:", max_reuse)

            # Descriptor-distance distributions.
            all_distance_stats = calculate_distance_statistics(matches)
            correct_distance_stats = calculate_distance_statistics(
                correct_matches
            )
            incorrect_distance_stats = calculate_distance_statistics(
                incorrect_matches
            )

            print("\nDescriptor-distance statistics:")
            print("All matches:", all_distance_stats)
            print("GT-correct matches:", correct_distance_stats)
            print("GT-incorrect matches:", incorrect_distance_stats)

            # ------------------------------------------------
            # Spatial coverage.
            # ------------------------------------------------

            correct_points1, correct_points2 = get_match_points(
                features1, features2, matches, gt_mask
            )

            inlier_points1, inlier_points2 = get_match_points(
                features1, features2, matches, ransac_mask
            )

            print_coverage(
                "GT-correct points in reference image",
                correct_points1,
                image_shape1,
            )

            print_coverage(
                "GT-correct points in target image",
                correct_points2,
                image_shape2,
            )

            print_coverage(
                "RANSAC inliers in reference image",
                inlier_points1,
                image_shape1,
            )

            print_coverage(
                "RANSAC inliers in target image",
                inlier_points2,
                image_shape2,
            )

            # ------------------------------------------------
            # RANSAC classification.
            # ------------------------------------------------

            print("\nRANSAC classification against ground truth:")
            print("True positives:", classification["true_positive"])
            print("False positives:", classification["false_positive"])
            print("False negatives:", classification["false_negative"])
            print("True negatives:", classification["true_negative"])
            print(
                "RANSAC inlier GT precision:",
                f"{classification['ransac_inlier_gt_precision']:.4f}",
            )

            # ------------------------------------------------
            # Homography geometry evaluation.
            # ------------------------------------------------

            geometry_result = None

            if ransac_result["homography"] is not None:

                estimated_homography = ransac_result["homography"]

                geometry_result = evaluate_homography_estimate(
                    estimated_homography,
                    ground_truth_homography,
                    image_shape1,
                )

                print("\nHomography comparison:")

                print(
                    "Mean corner error:",
                    geometry_result["mean_corner_error"],
                )

                print(
                    "Maximum corner error:",
                    geometry_result["max_corner_error"],
                )

                print(
                    "Center error:",
                    geometry_result["center_error"],
                )

                print(
                    "Mean grid error:",
                    geometry_result["mean_grid_error"],
                )

                print(
                    "Median grid error:",
                    geometry_result["median_grid_error"],
                )

                print(
                    "P90 grid error:",
                    geometry_result["p90_grid_error"],
                )

                print(
                    "Maximum grid error:",
                    geometry_result["max_grid_error"],
                )

                print(
                    "Estimated horizon crossing:",
                    geometry_result["estimated_has_horizon_crossing"],
                )

                print(
                    "Estimated denominator ratio:",
                    geometry_result["estimated_denominator_ratio"],
                )

                inspect_homography(
                    ground_truth_homography,
                    image_shape1,
                    "Ground-truth homography",
                )

                inspect_homography(
                    estimated_homography,
                    image_shape1,
                    "RANSAC estimated homography",
                )

            else:
                print("\nRANSAC could not estimate a homography.")

            # ------------------------------------------------
            # Save visualizations.
            # ------------------------------------------------

            prefix = f"{SEQUENCE}_{target_name[:-4]}_{method}"

            visualization_sets = [
                (
                    matches,
                    "all_matches",
                    (255, 255, 0),
                    "All matches",
                ),
                (
                    correct_matches,
                    "gt_correct",
                    (0, 255, 0),
                    "Ground-truth-correct matches",
                ),
                (
                    incorrect_matches,
                    "gt_incorrect",
                    (0, 0, 255),
                    "Ground-truth-incorrect matches",
                ),
                (
                    ransac_matches,
                    "ransac_inliers",
                    (255, 0, 0),
                    "RANSAC inliers",
                ),
            ]

            for selected_matches, suffix, color, label in visualization_sets:

                output_path = OUTPUT_DIR / f"{prefix}_{suffix}.png"

                save_match_visualization(
                    reference_image,
                    target_image,
                    features1,
                    features2,
                    selected_matches,
                    output_path,
                    color,
                    label,
                )

            # ------------------------------------------------
            # Collect CSV summary.
            # ------------------------------------------------

            summary = {
                "sequence": SEQUENCE,
                "target_image": target_name,
                "method": method,
                "total_matches": len(matches),
                "correct_matches": len(correct_matches),
                "incorrect_matches": len(incorrect_matches),
                "matching_precision": gt_result["precision"],
                "unique_target_keypoints": unique_targets,
                "duplicate_assignments": duplicate_assignments,
                "maximum_target_reuse": max_reuse,
                "mean_correct_descriptor_distance": (
                    correct_distance_stats["mean"]
                ),
                "median_correct_descriptor_distance": (
                    correct_distance_stats["median"]
                ),
                "mean_incorrect_descriptor_distance": (
                    incorrect_distance_stats["mean"]
                ),
                "median_incorrect_descriptor_distance": (
                    incorrect_distance_stats["median"]
                ),
                "ransac_inliers": len(ransac_matches),
                "ransac_tp": classification["true_positive"],
                "ransac_fp": classification["false_positive"],
                "ransac_fn": classification["false_negative"],
                "ransac_tn": classification["true_negative"],
                "ransac_inlier_gt_precision": (
                    classification["ransac_inlier_gt_precision"]
                ),
                "mean_corner_error": (
                    geometry_result["mean_corner_error"]
                    if geometry_result is not None else None
                ),
                "median_grid_error": (
                    geometry_result["median_grid_error"]
                    if geometry_result is not None else None
                ),
                "p90_grid_error": (
                    geometry_result["p90_grid_error"]
                    if geometry_result is not None else None
                ),
                "max_grid_error": (
                    geometry_result["max_grid_error"]
                    if geometry_result is not None else None
                ),
                "estimated_horizon_crossing": (
                    geometry_result["estimated_has_horizon_crossing"]
                    if geometry_result is not None else None
                ),
            }

            all_summaries.append(summary)

    # --------------------------------------------------------
    # Save CSV summary.
    # --------------------------------------------------------

    if all_summaries:

        csv_path = OUTPUT_DIR / f"{SEQUENCE}_6_comparison.csv"

        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as csv_file:

            writer = csv.DictWriter(
                csv_file,
                fieldnames=list(all_summaries[0].keys()),
            )

            writer.writeheader()
            writer.writerows(all_summaries)

        print("\n" + "=" * 65)
        print("DIAGNOSTIC COMPLETED")
        print("=" * 65)

        print("CSV summary:", csv_path)
        print("Visualization directory:", OUTPUT_DIR)

        print("\nFinal comparison:")

        for summary in all_summaries:
            print(
                f"{summary['method'].upper():<5} | "
                f"Matches: {summary['total_matches']:<4} | "
                f"Correct: {summary['correct_matches']:<4} | "
                f"Precision: {summary['matching_precision']:.4f} | "
                f"RANSAC inliers: {summary['ransac_inliers']}"
            )


if __name__ == "__main__":
    main()
