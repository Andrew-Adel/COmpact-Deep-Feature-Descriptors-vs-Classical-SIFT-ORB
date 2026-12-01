from pathlib import Path
import unittest

import numpy as np

from scripts.orb.feature_extraction_orb import (
    ORB_DESCRIPTOR_BYTES,
    ORBExtractor,
)


class ORBExtractorTests(unittest.TestCase):
    def setUp(self):
        self.extractor = ORBExtractor(max_features=500)

    def test_empty_image_returns_shaped_arrays_and_matches_safely(self):
        features = self.extractor.extract_from_grayscale(
            np.zeros((96, 96), dtype=np.uint8)
        )

        self.assertEqual(features["keypoints"].shape, (0, 2))
        self.assertEqual(
            features["descriptors"].shape,
            (0, ORB_DESCRIPTOR_BYTES),
        )
        self.assertEqual(features["scores"].shape, (0,))
        self.assertEqual(features["keypoints"].dtype, np.float32)
        self.assertEqual(features["descriptors"].dtype, np.uint8)
        self.assertEqual(features["scores"].dtype, np.float32)

    def test_extraction_preserves_binary_descriptors_and_feature_budget(self):
        image = np.random.default_rng(42).integers(
            0,
            256,
            size=(512, 512),
            dtype=np.uint8,
        )
        features = self.extractor.extract_from_grayscale(image)

        self.assertGreater(len(features["keypoints"]), 0)
        self.assertLessEqual(len(features["keypoints"]), 500)
        self.assertEqual(
            features["keypoints"].shape,
            (len(features["descriptors"]), 2),
        )
        self.assertEqual(
            features["descriptors"].shape,
            (len(features["keypoints"]), ORB_DESCRIPTOR_BYTES),
        )
        self.assertEqual(features["keypoints"].dtype, np.float32)
        self.assertEqual(features["descriptors"].dtype, np.uint8)
        self.assertEqual(features["scores"].shape, (len(features["keypoints"]),))
        self.assertEqual(features["scores"].dtype, np.float32)

    def test_development_image_respects_feature_budget(self):
        image_path = Path("data/hpatches/dev/i_autannes/1.png")
        features = self.extractor.extract(image_path)

        self.assertLessEqual(len(features["keypoints"]), 500)
        self.assertEqual(
            features["descriptors"].shape,
            (len(features["keypoints"]), ORB_DESCRIPTOR_BYTES),
        )
        self.assertEqual(features["descriptors"].dtype, np.uint8)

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
