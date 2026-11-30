
import cv2
import numpy as np


def estimate_homography_ransac(
    features1,
    features2,
    matches,
    reprojection_threshold=3.0,
    max_iterations=2000,
    confidence=0.999
):
    """
    Estimate a homography from feature matches using RANSAC.

    IMPORTANT:
    This function does not use the ground-truth homography.
    It estimates the transformation using only feature correspondences.
    """

    num_matches = len(matches)

    # At least four correspondences are required.
    if num_matches < 4:
        return {
            "homography": None,
            "inlier_mask": np.zeros(num_matches, dtype=bool),
            "num_matches": num_matches,
            "num_inliers": 0,
            "num_outliers": num_matches,
            "inlier_ratio": 0.0
        }

    keypoints1 = features1["keypoints"]
    keypoints2 = features2["keypoints"]

    # Retrieve the corresponding keypoint coordinates.
    points1 = np.array(
        [keypoints1[m.queryIdx] for m in matches],
        dtype=np.float32
    ).reshape(-1, 1, 2)

    points2 = np.array(
        [keypoints2[m.trainIdx] for m in matches],
        dtype=np.float32
    ).reshape(-1, 1, 2)

    # Estimate the homography using RANSAC.
    estimated_homography, inlier_mask = cv2.findHomography(
        points1,
        points2,
        method=cv2.RANSAC,
        ransacReprojThreshold=reprojection_threshold,
        maxIters=max_iterations,
        confidence=confidence
    )

    # Handle estimation failure.
    if estimated_homography is None or inlier_mask is None:
        return {
            "homography": None,
            "inlier_mask": np.zeros(num_matches, dtype=bool),
            "num_matches": num_matches,
            "num_inliers": 0,
            "num_outliers": num_matches,
            "inlier_ratio": 0.0
        }

    inlier_mask = inlier_mask.ravel().astype(bool)

    num_inliers = int(np.count_nonzero(inlier_mask))
    num_outliers = num_matches - num_inliers

    return {
        "homography": estimated_homography,
        "inlier_mask": inlier_mask,
        "num_matches": num_matches,
        "num_inliers": num_inliers,
        "num_outliers": num_outliers,
        "inlier_ratio": num_inliers / num_matches
    }


def evaluate_homography_estimate(
    estimated_homography,
    ground_truth_homography,
    image_shape
):
    """
    Compare an estimated homography against the ground truth.

    Uses the four image corners and calculates their reprojection errors.
    """

    if estimated_homography is None:
        raise ValueError("Estimated homography is None.")

    if estimated_homography.shape != (3, 3):
        raise ValueError("Estimated homography must be 3x3.")

    if ground_truth_homography.shape != (3, 3):
        raise ValueError("Ground-truth homography must be 3x3.")

    if not np.all(np.isfinite(estimated_homography)):
        raise ValueError("Estimated homography contains invalid values.")

    if not np.all(np.isfinite(ground_truth_homography)):
        raise ValueError("Ground-truth homography contains invalid values.")

    height, width = image_shape[:2]

    if height <= 0 or width <= 0:
        raise ValueError("Invalid image dimensions.")

    # Four corners of the reference image.
    corners = np.array(
        [
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1],
            [0, height - 1]
        ],
        dtype=np.float32
    ).reshape(-1, 1, 2)

    # Project the same corners using both homographies.
    gt_corners = cv2.perspectiveTransform(
        corners, ground_truth_homography
    )

    estimated_corners = cv2.perspectiveTransform(
        corners, estimated_homography
    )

    if not np.all(np.isfinite(gt_corners)):
        raise ValueError("Ground-truth projection contains invalid coordinates.")

    if not np.all(np.isfinite(estimated_corners)):
        raise ValueError("Estimated projection contains invalid coordinates.")
    
    # Calculate the distance between corresponding projected corners.
    corner_errors = np.linalg.norm(
        gt_corners - estimated_corners,
        axis=2
    ).ravel()

    # Image center.
    center = np.array(
        [[(width - 1) / 2, (height - 1) / 2]],
        dtype=np.float32
    ).reshape(-1, 1, 2)

    gt_center = cv2.perspectiveTransform(
        center, ground_truth_homography
    )

    estimated_center = cv2.perspectiveTransform(
        center, estimated_homography
    )

    center_error = float(
        np.linalg.norm(gt_center - estimated_center)
    )


    return {
        "corner_errors": corner_errors,
        "mean_corner_error": float(np.mean(corner_errors)),
        "max_corner_error": float(np.max(corner_errors)),
        "gt_projected_center": gt_center.reshape(2),
        "estimated_projected_center": estimated_center.reshape(2),
        "center_error": center_error,
    }
