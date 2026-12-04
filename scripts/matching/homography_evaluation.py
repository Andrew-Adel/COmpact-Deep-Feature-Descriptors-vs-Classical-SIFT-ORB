
import cv2
import numpy as np


def evaluate_matches_with_homography(
    features1: dict,
    features2: dict,
    matches: list,
    homography: np.ndarray,
    threshold: float = 3.0,
) -> dict:
    """
    Evaluate tentative matches using a ground-truth homography.

    The homography must transform coordinates from image 1
    into image 2.

    Args:
        features1: Features from reference image.
        features2: Features from target image.
        matches: OpenCV DMatch objects.
        homography: Ground-truth 3x3 homography.
        threshold: Maximum reprojection error for a correct match.

    Returns:
        Dictionary containing correctness statistics and
        per-match reprojection errors.
    """

    if homography.shape != (3, 3):
        raise ValueError("Homography must have shape (3, 3).")

    num_matches = len(matches)

    if num_matches == 0:
        return {
            "num_matches": 0,
            "num_correct": 0,
            "num_incorrect": 0,
            "precision": 0.0,
            "errors": np.array([], dtype=np.float32),
            "correct_mask": np.array([], dtype=bool),
        }

    keypoints1 = features1["keypoints"]
    keypoints2 = features2["keypoints"]

    # Get matched keypoint coordinates using DMatch indices.
    points1 = np.array(
        [keypoints1[m.queryIdx] for m in matches],
        dtype=np.float32,
    )

    points2 = np.array(
        [keypoints2[m.trainIdx] for m in matches],
        dtype=np.float32,
    )

    # Project explicitly to detect undefined homogeneous coordinates.
    H = np.asarray(homography, dtype=np.float64)

    if not np.isfinite(H).all():
        raise ValueError("Homography contains non-finite values.")

    points1_h = np.column_stack((
        points1.astype(np.float64),
        np.ones(num_matches, dtype=np.float64),
    ))

    projected_h = points1_h @ H.T
    w = projected_h[:, 2]

    # Scale-invariant denominator validity test.
    denominator_scale = np.sum(
        np.abs(points1_h * H[2, :]), axis=1
    )

    valid = (
        np.isfinite(projected_h).all(axis=1)
        & (denominator_scale > 0)
        & (np.abs(w) > 1e-12 * denominator_scale)
    )

    errors = np.full(num_matches, np.inf, dtype=np.float64)

    projected_points2 = (
        projected_h[valid, :2] / w[valid, None]
    )

    errors[valid] = np.linalg.norm(
        projected_points2 - points2[valid].astype(np.float64),
        axis=1,
    )

    # A match is correct if its error is strictly below threshold.
    correct_mask = errors < threshold

    num_correct = int(np.count_nonzero(correct_mask))
    num_incorrect = num_matches - num_correct

    precision = num_correct / num_matches

    return {
        "num_matches": num_matches,
        "num_correct": num_correct,
        "num_incorrect": num_incorrect,
        "precision": precision,
        "errors": errors,
        "correct_mask": correct_mask,
    }
