
import cv2
import numpy as np


def match_features(
    features1: dict,
    features2: dict,
    method: str = "nn",
    norm_type: int | None = None,
) -> list:
    """
    Match descriptors between two images.

    Args:
        features1: Features extracted from the reference image.
        features2: Features extracted from the target image.
        method: "nn" for Nearest Neighbor,
                "mnn" for Mutual Nearest Neighbor.
        norm_type: Optional descriptor distance metric. By default, float32
                   descriptors use NORM_L2 and uint8 descriptors use
                   NORM_HAMMING. An explicit incompatible metric is rejected.

    Returns:
        List of OpenCV DMatch objects, sorted by distance.
    """

    method = method.lower()
    if method not in ("nn", "mnn"):
        raise ValueError(
            "Unsupported matching method. Use 'nn' or 'mnn'."
        )

    descriptors1 = np.asarray(features1["descriptors"])
    descriptors2 = np.asarray(features2["descriptors"])

    if descriptors1.ndim != 2 or descriptors2.ndim != 2:
        raise ValueError("Descriptors must be 2-dimensional arrays.")

    if descriptors1.shape[1] != descriptors2.shape[1]:
        raise ValueError("Descriptor dimensions must match.")

    supported_dtypes = (np.dtype(np.float32), np.dtype(np.uint8))
    if descriptors1.dtype not in supported_dtypes:
        raise ValueError(
            "Descriptors must use float32 (L2) or uint8 (Hamming); "
            f"found {descriptors1.dtype}."
        )
    if descriptors2.dtype not in supported_dtypes:
        raise ValueError(
            "Descriptors must use float32 (L2) or uint8 (Hamming); "
            f"found {descriptors2.dtype}."
        )
    if descriptors1.dtype != descriptors2.dtype:
        raise ValueError(
            "Both descriptor arrays must use the same dtype; found "
            f"{descriptors1.dtype} and {descriptors2.dtype}."
        )

    expected_norm = (
        cv2.NORM_L2
        if descriptors1.dtype == np.dtype(np.float32)
        else cv2.NORM_HAMMING
    )
    if norm_type is None:
        norm_type = expected_norm
    elif norm_type != expected_norm:
        metric_name = (
            "L2" if expected_norm == cv2.NORM_L2 else "Hamming"
        )
        raise ValueError(
            f"{descriptors1.dtype} descriptors require the {metric_name} "
            f"distance metric (norm_type={expected_norm}); "
            f"received norm_type={norm_type}."
        )

    if len(descriptors1) == 0 or len(descriptors2) == 0:
        return []

    descriptors1 = np.ascontiguousarray(descriptors1)
    descriptors2 = np.ascontiguousarray(descriptors2)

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

    matches = matcher.match(descriptors1, descriptors2)

    matches = sorted(matches, key=lambda match: match.distance)

    return matches
