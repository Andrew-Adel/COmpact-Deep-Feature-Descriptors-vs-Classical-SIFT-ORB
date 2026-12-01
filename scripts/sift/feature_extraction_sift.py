"""OpenCV SIFT feature extraction for HPatches images."""

from pathlib import Path

import cv2
import numpy as np


SIFT_DESCRIPTOR_DIMENSION = 128


class SIFTExtractor:
    """Extract at most ``max_features`` SIFT features in original coordinates.

    OpenCV's ``nfeatures`` setting is reinforced with a stable response-ranked
    cap in case the detector returns extra features tied at its cutoff.
    """

    def __init__(self, max_features: int = 500) -> None:
        if max_features <= 0:
            raise ValueError("max_features must be a positive integer.")
        self.max_features = max_features
        self.detector = cv2.SIFT_create(nfeatures=max_features)

    def extract(self, image_path: str | Path) -> dict[str, np.ndarray]:
        """Read a BGR image, convert it to grayscale, and extract SIFT."""
        image_path = Path(image_path)
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")

        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise ValueError(f"Could not read image: {image_path}")

        image_gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        return self.extract_from_grayscale(image_gray)

    def extract_from_grayscale(
        self,
        image_gray: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Extract SIFT from an unscaled, single-channel uint8 image."""
        if image_gray.ndim != 2 or image_gray.dtype != np.uint8:
            raise ValueError("SIFT input must be a single-channel uint8 image.")

        keypoints, descriptors = self.detector.detectAndCompute(image_gray, None)
        keypoints = keypoints or ()
        if descriptors is None:
            if keypoints:
                raise RuntimeError(
                    "SIFT returned keypoints without a descriptor array."
                )
            descriptors = np.empty(
                (0, SIFT_DESCRIPTOR_DIMENSION),
                dtype=np.float32,
            )
        else:
            descriptors = np.asarray(descriptors, dtype=np.float32)

        if len(keypoints) > self.max_features:
            responses = np.asarray(
                [keypoint.response for keypoint in keypoints],
                dtype=np.float32,
            )
            selected = np.argsort(-responses, kind="stable")[
                :self.max_features
            ]
            keypoints = tuple(keypoints[int(index)] for index in selected)
            descriptors = descriptors[selected]

        points = np.asarray(
            [keypoint.pt for keypoint in keypoints],
            dtype=np.float32,
        ).reshape(-1, 2)
        scores = np.asarray(
            [keypoint.response for keypoint in keypoints],
            dtype=np.float32,
        )

        if len(points) > self.max_features:
            raise RuntimeError(
                f"SIFT returned {len(points)} keypoints; maximum is "
                f"{self.max_features}."
            )
        if (
            points.shape != (len(keypoints), 2)
            or descriptors.shape
            != (len(keypoints), SIFT_DESCRIPTOR_DIMENSION)
            or scores.shape != (len(keypoints),)
        ):
            raise RuntimeError("SIFT returned inconsistent feature arrays.")

        return {
            "keypoints": points,
            "descriptors": descriptors,
            "scores": scores,
        }
