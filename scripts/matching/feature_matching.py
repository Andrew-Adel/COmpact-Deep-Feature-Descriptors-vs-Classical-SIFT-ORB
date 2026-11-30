
import cv2
import numpy as np


def match_features(
    features1: dict,
    features2: dict,
    method: str = "nn",
    norm_type: int = cv2.NORM_L2,
) -> list:
    """
    Match descriptors between two images.

    Args:
        features1: Features extracted from the reference image.
        features2: Features extracted from the target image.
        method: "nn" for Nearest Neighbor,
                "mnn" for Mutual Nearest Neighbor.
        norm_type: Descriptor distance metric.
                   NORM_L2 for SIFT/XFeat.
                   NORM_HAMMING for ORB.

    Returns:
        List of OpenCV DMatch objects, sorted by distance.
    """

    descriptors1 = np.ascontiguousarray(
        features1["descriptors"], dtype=np.float32
    )

    descriptors2 = np.ascontiguousarray(
        features2["descriptors"], dtype=np.float32
    )

    if descriptors1.ndim != 2 or descriptors2.ndim != 2:
        raise ValueError("Descriptors must be 2-dimensional arrays.")

    if descriptors1.shape[1] != descriptors2.shape[1]:
        raise ValueError("Descriptor dimensions must match.")

    if len(descriptors1) == 0 or len(descriptors2) == 0:
        return []

    method = method.lower()

    if method == "nn":
        matcher = cv2.BFMatcher(
            normType=norm_type,
            crossCheck=False,
        )

    elif method == "mnn":
        matcher = cv2.BFMatcher(
            normType=norm_type,
            crossCheck=True,
        )

    else:
        raise ValueError(
            "Unsupported matching method. Use 'nn' or 'mnn'."
        )

    matches = matcher.match(descriptors1, descriptors2)

    matches = sorted(matches, key=lambda match: match.distance)

    return matches
