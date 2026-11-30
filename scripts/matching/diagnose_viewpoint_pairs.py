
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

from collections import Counter

DATASET_DIR = Path("data/hpatches")
OUTPUT_DIR = Path("results/xfeat/diagnostics")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEQUENCE = "v_charing"
TARGET_IMAGES = ["3.png", "6.png"]

TOP_K = 500
METHODS = ["nn", "mnn"]

GT_THRESHOLD = 3.0
RANSAC_THRESHOLD = 3.0


def calculate_spatial_coverage(points, image_shape):
    """Calculate bounding-box and convex-hull coverage."""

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
        "bbox_coverage": bbox_area / image_area * 100,
        "hull_coverage": hull_area / image_area * 100,
    }


def print_coverage(label, points, image_shape):
    coverage = calculate_spatial_coverage(points, image_shape)

    print(f"\n{label}")
    print("Number of points:", coverage["num_points"])
    print(
        "Bounding-box coverage:",
        f"{coverage['bbox_coverage']:.2f}%"
    )
    print(
        "Convex-hull coverage:",
        f"{coverage['hull_coverage']:.2f}%"
    )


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
    for i in range(4):
        if abs(denominators[i]) < 1e-10:
            print(f"Corner {i + 1}: near infinity")
        else:
            x = projected[0, i] / denominators[i]
            y = projected[1, i] / denominators[i]
            print(f"Corner {i + 1}: ({x:.2f}, {y:.2f})")


def main():

    cv2.setRNGSeed(42)

    reference_path = (
        DATASET_DIR / "dev" / SEQUENCE / "1.png"
    )

    extractor = XFeatExtractor(top_k=TOP_K)

    print("\nExtracting reference image...")
    features1 = extractor.extract(reference_path)

    reference_image = cv2.imread(str(reference_path))

    if reference_image is None:
        raise ValueError(f"Cannot read {reference_path}")

    image_shape1 = reference_image.shape

    for target_name in TARGET_IMAGES:

        target_path = (
            DATASET_DIR / "dev" / SEQUENCE / target_name
        )

        homography_path = (
            DATASET_DIR / "dev" / SEQUENCE /
            f"H_1_{target_name[0]}"
        )

        target_image = cv2.imread(str(target_path))

        if target_image is None:
            raise ValueError(f"Cannot read {target_path}")

        image_shape2 = target_image.shape

        print("\n" + "=" * 60)
        print(f"Sequence: {SEQUENCE}")
        print(f"Target: {target_name}")
        print("=" * 60)

        features2 = extractor.extract(target_path)

        homography = np.loadtxt(
            homography_path
        ).astype(np.float64)

        for method in METHODS:

            print("\n" + "-" * 50)
            print("Method:", method.upper())
            print("-" * 50)

            matches = match_features(
                features1,
                features2,
                method=method,
                norm_type=cv2.NORM_L2,
            )

            train_indices = [match.trainIdx for match in matches]
            train_counts = Counter(train_indices)

            unique_targets = len(train_counts)
            duplicate_assignments = len(matches) - unique_targets

            max_reuse = max(train_counts.values(), default=0)

            print("\nTarget assignment statistics:")
            print("Total matches:", len(matches))
            print("Unique target keypoints:", unique_targets)
            print("Duplicate assignments:", duplicate_assignments)
            print("Maximum reuse of one target:", max_reuse)

            gt_result = evaluate_matches_with_homography(
                features1,
                features2,
                matches,
                homography,
                threshold=GT_THRESHOLD,
            )

            ransac_result = estimate_homography_ransac(
                features1,
                features2,
                matches,
                reprojection_threshold=RANSAC_THRESHOLD,
                max_iterations=2000,
                confidence=0.999,
            )

            gt_mask = gt_result["correct_mask"]
            ransac_mask = ransac_result["inlier_mask"]

            # GT-correct matches.
            gt_points1 = np.array([
                features1["keypoints"][m.queryIdx]
                for m, correct in zip(matches, gt_mask)
                if correct
            ], dtype=np.float32).reshape(-1, 2)

            gt_points2 = np.array([
                features2["keypoints"][m.trainIdx]
                for m, correct in zip(matches, gt_mask)
                if correct
            ], dtype=np.float32).reshape(-1, 2)

            # RANSAC inliers.
            inlier_points1 = np.array([
                features1["keypoints"][m.queryIdx]
                for m, inlier in zip(matches, ransac_mask)
                if inlier
            ], dtype=np.float32).reshape(-1, 2)

            inlier_points2 = np.array([
                features2["keypoints"][m.trainIdx]
                for m, inlier in zip(matches, ransac_mask)
                if inlier
            ], dtype=np.float32).reshape(-1, 2)

            print("\nMatch statistics:")
            print("Total matches:", len(matches))
            print("GT-correct matches:", len(gt_points1))
            print("RANSAC inliers:", len(inlier_points1))

            print_coverage(
                "GT-correct points in reference image",
                gt_points1,
                image_shape1,
            )

            print_coverage(
                "GT-correct points in target image",
                gt_points2,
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

            if ransac_result["homography"] is not None:

                corner_result = evaluate_homography_estimate(
                    ransac_result["homography"],
                    homography,
                    image_shape1,
                )

                inspect_homography(
                    homography,
                    image_shape1,
                    "Ground-truth homography",
                )

                inspect_homography(
                    ransac_result["homography"],
                    image_shape1,
                    "RANSAC estimated homography",
                )

                print("\nHomography comparison:")
                print(
                    "Mean corner error:",
                    corner_result["mean_corner_error"]
                )
                print(
                    "Maximum corner error:",
                    corner_result["max_corner_error"]
                )
                print(
                    "GT projected center:",
                    corner_result["gt_projected_center"]
                )
                print(
                    "Estimated projected center:",
                    corner_result["estimated_projected_center"]
                )
                print(
                    "Center error:",
                    corner_result["center_error"]
                )

                print("Grid validity:")
                print("Total grid points:", corner_result["num_grid_points"])
                print("Valid grid points:", corner_result["num_valid_grid_points"])
                print("Invalid grid points:", corner_result["num_invalid_grid_points"])
                print(
                    "Valid grid ratio:",
                    f"{corner_result['valid_grid_ratio']:.2%}"
                )

                print("Projective horizon indicators:")
                print(
                    "GT horizon crossing:",
                    corner_result["gt_has_horizon_crossing"]
                )
                print(
                    "Estimated horizon crossing:",
                    corner_result["estimated_has_horizon_crossing"]
                )


                print("Mean grid error:", corner_result["mean_grid_error"])
                print("Median grid error:", corner_result["median_grid_error"])
                print("90th percentile grid error:", corner_result["p90_grid_error"])
                print("Maximum grid error:", corner_result["max_grid_error"])


                print("Denominator stability:")
                print(
                    "GT minimum absolute denominator:",
                    corner_result["gt_min_abs_denominator"]
                )
                print(
                    "Estimated minimum absolute denominator:",
                    corner_result["estimated_min_abs_denominator"]
                )
                print(
                    "GT denominator ratio:",
                    corner_result["gt_denominator_ratio"]
                )
                print(
                    "Estimated denominator ratio:",
                    corner_result["estimated_denominator_ratio"]
                )

                print("\nHomography comparison:")
                print(
                    "Mean corner error:",
                    f"{corner_result['mean_corner_error']:.4f} px"
                )
                print(
                    "Maximum corner error:",
                    f"{corner_result['max_corner_error']:.4f} px"
                )

            # Draw RANSAC inliers separately from outliers.
            keypoints1 = [
                cv2.KeyPoint(float(x), float(y), 1)
                for x, y in features1["keypoints"]
            ]

            keypoints2 = [
                cv2.KeyPoint(float(x), float(y), 1)
                for x, y in features2["keypoints"]
            ]

            # Show only the RANSAC inliers.
            inlier_matches = [
                match
                for match, inlier in zip(matches, ransac_mask)
                if inlier
            ]

            # Show only the GT-correct matches.
            gt_matches = [
                match
                for match, correct in zip(matches, gt_mask)
                if correct
            ]

            inlier_visualization = cv2.drawMatches(
                reference_image,
                keypoints1,
                target_image,
                keypoints2,
                inlier_matches,
                None,
                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
            )

            gt_visualization = cv2.drawMatches(
                reference_image,
                keypoints1,
                target_image,
                keypoints2,
                gt_matches,
                None,
                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
            )

            prefix = f"{SEQUENCE}_{target_name[:-4]}_{method}"

            inlier_path = OUTPUT_DIR / f"{prefix}_ransac_inliers.png"
            gt_path = OUTPUT_DIR / f"{prefix}_gt_correct.png"

            cv2.imwrite(
                str(inlier_path),
                inlier_visualization,
            )

            cv2.imwrite(
                str(gt_path),
                gt_visualization,
            )

            print("\nVisualizations saved:")
            print(inlier_path)
            print(gt_path)


if __name__ == "__main__":
    main()
