
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

from scripts.xfeat.feature_extraction_xfeat import XFeatExtractor
from scripts.matching.feature_matching import match_features

import numpy as np

from scripts.matching.homography_evaluation import (
    evaluate_matches_with_homography,
)

from scripts.matching.ransac_evaluation import (
    estimate_homography_ransac,
    evaluate_homography_estimate,
)

# Configuration
REFERENCE_IMAGE = Path("data/hpatches/dev/i_autannes/1.png")
TARGET_IMAGE = Path("data/hpatches/dev/i_autannes/2.png")

# REFERENCE_IMAGE = Path("data/hpatches/dev/v_apprentices/1.png")
# TARGET_IMAGE = Path("data/hpatches/dev/v_apprentices/2.png")

TOP_K = 500
MAX_DISPLAY_MATCHES = 100

OUTPUT_DIR = Path("results/matching")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def visualize_matches(
    image1_path,
    image2_path,
    features1,
    features2,
    matches,
    method,
):
    image1 = cv2.imread(str(image1_path))
    image2 = cv2.imread(str(image2_path))

    if image1 is None or image2 is None:
        raise ValueError("Could not read images for visualization.")

    keypoints1 = [
        cv2.KeyPoint(float(x), float(y), 1)
        for x, y in features1["keypoints"]
    ]

    keypoints2 = [
        cv2.KeyPoint(float(x), float(y), 1)
        for x, y in features2["keypoints"]
    ]

    # Display only the best matches for readability.
    displayed_matches = matches[:MAX_DISPLAY_MATCHES]

    result = cv2.drawMatches(
        image1,
        keypoints1,
        image2,
        keypoints2,
        displayed_matches,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )

    output_path = OUTPUT_DIR / f"xfeat_{method}_matches.png"

    cv2.imwrite(str(output_path), result)

    print("Visualization saved:", output_path)


def main():

    # 1. Initialize XFeat once.
    extractor = XFeatExtractor(top_k=TOP_K)

    # 2. Extract features.
    print("\nExtracting reference image...")
    features1 = extractor.extract(REFERENCE_IMAGE)

    print("Extracting target image...")
    features2 = extractor.extract(TARGET_IMAGE)

    print("\nReference descriptors:", features1["descriptors"].shape)
    print("Target descriptors:", features2["descriptors"].shape)


    homography_path = Path("data/hpatches/dev/i_autannes/H_1_2")

    # homography_path = Path("data/hpatches/dev/v_apprentices/H_1_2")

    homography = np.loadtxt(homography_path).astype(np.float64)

    print("\nGround-truth homography:")
    print(homography)

    reference_image = cv2.imread(str(REFERENCE_IMAGE))

    # Load the reference image dimensions
    if reference_image is None:
        raise ValueError("Could not read reference image.")

    image_shape = reference_image.shape

    # 3. Perform NN and MNN matching.
    for method in ["nn", "mnn"]:

        print(f"\n========== {method.upper()} Matching ==========")

        matches = match_features(
            features1,
            features2,
            method=method,
            norm_type=cv2.NORM_L2,
        )

        print("Number of matches:", len(matches))

        if matches:
            distances = [match.distance for match in matches]

            print("Best distance:", min(distances))
            print("Worst distance:", max(distances))
            print("Mean distance:", sum(distances) / len(distances))

            # Evaluate Matches

            evaluation = evaluate_matches_with_homography(
                features1,
                features2,
                matches,
                homography,
                threshold=3.0,
            )

            # 5. Estimate Homography using RANSAC.

            ransac_result = estimate_homography_ransac(
                features1,
                features2,
                matches,
                reprojection_threshold=3.0,
                max_iterations=2000,
                confidence=0.999,
            )

            # 7. Compare RANSAC classification with ground truth.

            gt_correct_mask = evaluation["correct_mask"]
            ransac_inlier_mask = ransac_result["inlier_mask"]

            true_positive = np.count_nonzero(
                gt_correct_mask & ransac_inlier_mask
            )

            false_positive = np.count_nonzero(
                ~gt_correct_mask & ransac_inlier_mask
            )

            false_negative = np.count_nonzero(
                gt_correct_mask & ~ransac_inlier_mask
            )

            true_negative = np.count_nonzero(
                ~gt_correct_mask & ~ransac_inlier_mask
            )

            print("\nRANSAC vs Ground-truth Classification:")

            print("GT-correct matches accepted by RANSAC:", true_positive)
            print("GT-incorrect matches accepted by RANSAC:", false_positive)
            print("GT-correct matches rejected by RANSAC:", false_negative)
            print("GT-incorrect matches rejected by RANSAC:", true_negative)

            # Print RANSAC Percision and statistices
            
            ransac_gt_precision = (
                true_positive / ransac_result["num_inliers"]
                if ransac_result["num_inliers"] > 0 else 0.0
            )

            ransac_gt_recall = (
                true_positive / evaluation["num_correct"]
                if evaluation["num_correct"] > 0 else 0.0
            )

            print(
                "Ground-truth precision of RANSAC inliers:",
                f"{ransac_gt_precision * 100:.2f}%"
            )

            print(
                "Retention of GT-correct matches:",
                f"{ransac_gt_recall * 100:.2f}%"
            )


            print("\nRANSAC Evaluation:")

            print("Total matches:", ransac_result["num_matches"])
            print("RANSAC inliers:", ransac_result["num_inliers"])
            print("RANSAC outliers:", ransac_result["num_outliers"])

            print(
                "RANSAC inlier ratio:",
                f'{ransac_result["inlier_ratio"] * 100:.2f}%'
            )

            # 6. Evaluate Estimated Homography against Ground Truth.

            if ransac_result["homography"] is not None:

                print("\nEstimated Homography:")
                print(ransac_result["homography"])

                homography_evaluation = evaluate_homography_estimate(
                    ransac_result["homography"],
                    homography,
                    image_shape,
                )

                print("\nHomography Accuracy:")

                print(
                    "Mean corner error:",
                    f'{homography_evaluation["mean_corner_error"]:.4f} px'
                )

                print(
                    "Maximum corner error:",
                    f'{homography_evaluation["max_corner_error"]:.4f} px'
                )

                print(
                    "Individual corner errors:",
                    homography_evaluation["corner_errors"]
                )

            else:

                print("RANSAC could not estimate a homography.")

            # Print Evaluataion of first 10 Matches
            print("\nFirst 10 matches:")

            for i, match in enumerate(matches[:10]):

                print(
                    f"Match {i + 1}: "
                    f"QueryIdx={match.queryIdx}, "
                    f"TrainIdx={match.trainIdx}, "
                    f"Descriptor Distance={match.distance:.4f}, "
                    f"Reprojection Error={evaluation['errors'][i]:.4f} px, "
                    f"Correct={evaluation['correct_mask'][i]}"
                )

            print("\nGround-truth Evaluation:")
            print("Correct matches:", evaluation["num_correct"])
            print("Incorrect matches:", evaluation["num_incorrect"])
            print(
                "Matching precision:",
                f'{evaluation["precision"] * 100:.2f}%'
            )
        # 4. Visualize matches.
        visualize_matches(
            REFERENCE_IMAGE,
            TARGET_IMAGE,
            features1,
            features2,
            matches,
            method,
        )


           


if __name__ == "__main__":
    main()
