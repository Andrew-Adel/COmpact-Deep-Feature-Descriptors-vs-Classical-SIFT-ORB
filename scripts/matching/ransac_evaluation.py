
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

    Evaluates:
    - Four image-corner reprojection errors.
    - Image-center reprojection error.
    - Reprojection errors over a 5x5 image grid.
    - Grid projection validity and projective horizon indicators.

    Grid points with non-finite projections or near-zero homogeneous
    denominators are excluded from grid error statistics.
    """

    if estimated_homography is None:
        raise ValueError("Estimated homography is None.")

    estimated_homography = np.asarray(
        estimated_homography, dtype=np.float64
    )
    ground_truth_homography = np.asarray(
        ground_truth_homography, dtype=np.float64
    )

    if estimated_homography.shape != (3, 3):
        raise ValueError("Estimated homography must be 3x3.")

    if ground_truth_homography.shape != (3, 3):
        raise ValueError("Ground-truth homography must be 3x3.")

    if not np.all(np.isfinite(estimated_homography)):
        raise ValueError("Estimated homography contains invalid values.")

    if not np.all(np.isfinite(ground_truth_homography)):
        raise ValueError("Ground-truth homography contains invalid values.")

    if len(image_shape) < 2:
        raise ValueError("image_shape must contain height and width.")

    height, width = image_shape[:2]

    if height <= 0 or width <= 0:
        raise ValueError("Invalid image dimensions.")

    def project_checked(points, H, label):
        """Project points and reject undefined homogeneous coordinates."""
        xy = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        xy_h = np.column_stack((xy, np.ones(len(xy))))

        projected_h = xy_h @ H.T
        w = projected_h[:, 2]

        denominator_scale = np.sum(
            np.abs(xy_h * H[2, :]), axis=1
        )

        valid = (
            np.isfinite(projected_h).all(axis=1)
            & (denominator_scale > 0)
            & (np.abs(w) > 1e-12 * denominator_scale)
        )

        if not np.all(valid):
            raise ValueError(
                f"{label}: undefined or unstable projection"
            )

        projected = projected_h[:, :2] / w[:, None]

        if not np.isfinite(projected).all():
            raise ValueError(f"{label}: non-finite coordinates")

        return projected.reshape(-1, 1, 2)

    # ---------------------------------------------------------
    # 1. Evaluate the four image corners
    # ---------------------------------------------------------

    corners = np.array(
        [
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1],
            [0, height - 1]
        ],
        dtype=np.float64
    ).reshape(-1, 1, 2)

    gt_corners = project_checked(
        corners, ground_truth_homography, "GT corners"
    )

    estimated_corners = project_checked(
        corners, estimated_homography, "Estimated corners"
    )

    if not np.all(np.isfinite(gt_corners)):
        raise ValueError(
            "Ground-truth projection contains invalid corner coordinates."
        )

    if not np.all(np.isfinite(estimated_corners)):
        raise ValueError(
            "Estimated projection contains invalid corner coordinates."
        )

    corner_errors = np.linalg.norm(
        gt_corners - estimated_corners,
        axis=2
    ).ravel()

    # ---------------------------------------------------------
    # 2. Evaluate the image center
    # ---------------------------------------------------------

    center = np.array(
        [[(width - 1) / 2, (height - 1) / 2]],
        dtype=np.float64
    ).reshape(-1, 1, 2)

    gt_center = project_checked(
        center, ground_truth_homography, "GT center"
    )

    estimated_center = project_checked(
        center, estimated_homography, "Estimated center"
    )

    if not np.all(np.isfinite(gt_center)):
        raise ValueError(
            "Ground-truth projection contains invalid center coordinates."
        )

    if not np.all(np.isfinite(estimated_center)):
        raise ValueError(
            "Estimated projection contains invalid center coordinates."
        )

    center_error = float(
        np.linalg.norm(gt_center - estimated_center)
    )

    # ---------------------------------------------------------
    # 3. Generate a regular 5x5 grid over the reference image
    # ---------------------------------------------------------

    grid_x = np.linspace(0, width - 1, 5)
    grid_y = np.linspace(0, height - 1, 5)

    grid_points = np.array(
        [[x, y] for y in grid_y for x in grid_x],
        dtype=np.float64
    )

    # Convert image coordinates to homogeneous coordinates:
    # [x, y] -> [x, y, 1]
    grid_homogeneous = np.column_stack(
        [
            grid_points,
            np.ones(len(grid_points), dtype=np.float64)
        ]
    )

    # ---------------------------------------------------------
    # 4. Project grid points using both homographies
    # ---------------------------------------------------------

    gt_projected = (
        ground_truth_homography @ grid_homogeneous.T
    ).T

    estimated_projected = (
        estimated_homography @ grid_homogeneous.T
    ).T

    gt_denominators = gt_projected[:, 2]
    estimated_denominators = estimated_projected[:, 2]

    gt_min_abs_denominator = float(
        np.min(np.abs(gt_denominators))
    )

    estimated_min_abs_denominator = float(
        np.min(np.abs(estimated_denominators))
    )

    gt_denominator_range = float(
        np.max(np.abs(gt_denominators))
    )

    estimated_denominator_range = float(
        np.max(np.abs(estimated_denominators))
    )

    gt_denominator_ratio = (
        gt_min_abs_denominator / gt_denominator_range
        if gt_denominator_range > 0 else 0.0
    )

    estimated_denominator_ratio = (
        estimated_min_abs_denominator / estimated_denominator_range
        if estimated_denominator_range > 0 else 0.0
    )

    # Avoid division by zero and numerically unstable projections.
    epsilon = 1e-8

    valid_mask = (
        np.isfinite(gt_projected).all(axis=1)
        & np.isfinite(estimated_projected).all(axis=1)
        & (np.abs(gt_denominators) > epsilon)
        & (np.abs(estimated_denominators) > epsilon)
    )

    num_grid_points = len(grid_points)
    num_valid_grid_points = int(np.count_nonzero(valid_mask))
    num_invalid_grid_points = num_grid_points - num_valid_grid_points

    valid_grid_ratio = (
        num_valid_grid_points / num_grid_points
    )

    # ---------------------------------------------------------
    # 5. Calculate errors for valid grid points only
    # ---------------------------------------------------------

    if num_valid_grid_points > 0:

        gt_points = (
            gt_projected[valid_mask, :2]
            / gt_denominators[valid_mask, None]
        )

        estimated_points = (
            estimated_projected[valid_mask, :2]
            / estimated_denominators[valid_mask, None]
        )

        grid_errors = np.linalg.norm(
            gt_points - estimated_points,
            axis=1
        )

        mean_grid_error = float(np.mean(grid_errors))
        median_grid_error = float(np.median(grid_errors))
        p90_grid_error = float(np.percentile(grid_errors, 90))
        max_grid_error = float(np.max(grid_errors))

    else:
        grid_errors = np.array([], dtype=np.float64)

        mean_grid_error = None
        median_grid_error = None
        p90_grid_error = None
        max_grid_error = None

    # ---------------------------------------------------------
    # 6. Detect possible projective horizon crossings
    # ---------------------------------------------------------

    # A sign change in the homogeneous denominator indicates that
    # the projective horizon may cross the image region.
    gt_has_horizon_crossing = bool(
        np.min(gt_denominators) <= 0
        and np.max(gt_denominators) >= 0
    )

    estimated_has_horizon_crossing = bool(
        np.min(estimated_denominators) <= 0
        and np.max(estimated_denominators) >= 0
    )

    return {
        # Corner evaluation
        "corner_errors": corner_errors,
        "mean_corner_error": float(np.mean(corner_errors)),
        "max_corner_error": float(np.max(corner_errors)),

        # Center evaluation
        "gt_projected_center": gt_center.reshape(2),
        "estimated_projected_center": estimated_center.reshape(2),
        "center_error": center_error,

        # Grid evaluation
        "grid_errors": grid_errors,
        "mean_grid_error": mean_grid_error,
        "median_grid_error": median_grid_error,
        "p90_grid_error": p90_grid_error,
        "max_grid_error": max_grid_error,

        # Grid validity
        "num_grid_points": num_grid_points,
        "num_valid_grid_points": num_valid_grid_points,
        "num_invalid_grid_points": num_invalid_grid_points,
        "valid_grid_ratio": float(valid_grid_ratio),

        # Projective horizon indicators
        "gt_has_horizon_crossing": gt_has_horizon_crossing,
        "estimated_has_horizon_crossing": estimated_has_horizon_crossing,

        # measure denominator stability
        "gt_min_abs_denominator": gt_min_abs_denominator,
        "estimated_min_abs_denominator": estimated_min_abs_denominator,
        "gt_denominator_ratio": gt_denominator_ratio,
        "estimated_denominator_ratio": estimated_denominator_ratio,
    }