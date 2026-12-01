from pathlib import Path
import unittest

import cv2
import numpy as np

from scripts.matching.feature_matching import match_features
from scripts.sift.feature_extraction_sift import SIFTExtractor


class SIFTExtractorTests(unittest.TestCase):
    def setUp(self):
        self.extractor = SIFTExtractor(max_features=500)

    def test_empty_image_returns_shaped_float32_arrays(self):
        features = self.extractor.extract_from_grayscale(
            np.zeros((96, 96), dtype=np.uint8)
        )

        self.assertEqual(features["keypoints"].shape, (0, 2))
        self.assertEqual(features["descriptors"].shape, (0, 128))
        self.assertEqual(features["scores"].shape, (0,))
        self.assertEqual(features["keypoints"].dtype, np.float32)
        self.assertEqual(features["descriptors"].dtype, np.float32)
        self.assertEqual(features["scores"].dtype, np.float32)
        for method in ("nn", "mnn"):
            self.assertEqual(
                match_features(
                    features,
                    features,
                    method=method,
                    norm_type=cv2.NORM_L2,
                ),
                [],
            )

    def test_keypoints_and_descriptors_preserve_sift_output(self):
        image = np.random.default_rng(42).integers(
            0,
            256,
            size=(256, 256),
            dtype=np.uint8,
        )
        expected_keypoints, expected_descriptors = (
            self.extractor.detector.detectAndCompute(image, None)
        )
        if len(expected_keypoints) > self.extractor.max_features:
            responses = np.asarray(
                [keypoint.response for keypoint in expected_keypoints],
                dtype=np.float32,
            )
            selected = np.argsort(-responses, kind="stable")[
                :self.extractor.max_features
            ]
            expected_keypoints = tuple(
                expected_keypoints[int(index)] for index in selected
            )
            expected_descriptors = expected_descriptors[selected]
        features = self.extractor.extract_from_grayscale(image)

        self.assertLessEqual(len(features["keypoints"]), 500)
        self.assertEqual(
            features["descriptors"].shape,
            (len(features["keypoints"]), 128),
        )
        self.assertEqual(features["keypoints"].dtype, np.float32)
        self.assertEqual(features["descriptors"].dtype, np.float32)
        np.testing.assert_array_equal(
            features["keypoints"],
            np.asarray([keypoint.pt for keypoint in expected_keypoints], dtype=np.float32)
            .reshape(-1, 2),
        )
        np.testing.assert_array_equal(
            features["descriptors"],
            expected_descriptors.astype(np.float32, copy=False),
        )

        for method in ("nn", "mnn"):
            matches = match_features(
                features,
                features,
                method=method,
                norm_type=cv2.NORM_L2,
            )
            self.assertTrue(matches)
            self.assertTrue(
                all(
                    0 <= match.queryIdx < len(features["keypoints"])
                    and 0 <= match.trainIdx < len(features["keypoints"])
                    for match in matches
                )
            )

    def test_development_image_respects_feature_budget(self):
        image_path = Path("data/hpatches/dev/i_autannes/1.png")
        features = self.extractor.extract(image_path)

        self.assertLessEqual(len(features["keypoints"]), 500)
        self.assertEqual(
            features["descriptors"].shape,
            (len(features["keypoints"]), 128),
        )

    def test_rejects_non_grayscale_or_non_uint8_input(self):
        with self.assertRaises(ValueError):
            self.extractor.extract_from_grayscale(
                np.zeros((16, 16, 3), dtype=np.uint8)
            )
        with self.assertRaises(ValueError):
            self.extractor.extract_from_grayscale(
                np.zeros((16, 16), dtype=np.float32)
            )


if __name__ == "__main__":
    unittest.main()
