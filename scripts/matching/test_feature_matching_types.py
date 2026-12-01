import unittest

import cv2
import numpy as np

from scripts.matching.feature_matching import match_features


class FeatureMatchingTypeTests(unittest.TestCase):
    @staticmethod
    def make_features(descriptors: np.ndarray) -> dict:
        return {"descriptors": descriptors}

    def test_float32_descriptors_use_l2_for_nn_and_mnn(self):
        descriptors = np.asarray([[0, 0], [10, 10]], dtype=np.float32)
        features = self.make_features(descriptors)

        for method in ("nn", "mnn"):
            matches = match_features(features, features, method=method)
            self.assertEqual(len(matches), 2)
            self.assertTrue(all(match.distance == 0 for match in matches))

        with self.assertRaisesRegex(ValueError, "require the L2"):
            match_features(
                features,
                features,
                norm_type=cv2.NORM_HAMMING,
            )

    def test_xfeat_and_sift_descriptor_dimensions_keep_float32_l2(self):
        for descriptor_dimension in (64, 128):
            descriptors = np.eye(
                descriptor_dimension,
                dtype=np.float32,
            )
            features = self.make_features(descriptors)
            for method in ("nn", "mnn"):
                with self.subTest(
                    dimension=descriptor_dimension,
                    method=method,
                ):
                    matches = match_features(
                        features,
                        features,
                        method=method,
                    )
                    self.assertEqual(len(matches), descriptor_dimension)
                    self.assertTrue(
                        all(match.distance == 0 for match in matches)
                    )

    def test_uint8_descriptors_use_hamming_and_preserve_binary_values(self):
        descriptors1 = np.zeros((2, 32), dtype=np.uint8)
        descriptors1[1, 0] = 1
        descriptors2 = np.zeros((2, 32), dtype=np.uint8)
        descriptors2[1, 0] = 255
        features1 = self.make_features(descriptors1)
        features2 = self.make_features(descriptors2)

        nn_matches = match_features(features1, features2, method="nn")
        mnn_matches = match_features(features1, features2, method="mnn")

        self.assertEqual(len(nn_matches), 2)
        self.assertEqual(len(mnn_matches), 1)
        self.assertEqual(
            (mnn_matches[0].queryIdx, mnn_matches[0].trainIdx),
            (0, 0),
        )
        self.assertEqual(nn_matches[0].distance, 0)

    def test_explicit_hamming_metric_works_for_uint8_descriptors(self):
        descriptors = np.zeros((1, 32), dtype=np.uint8)
        features = self.make_features(descriptors)

        matches = match_features(
            features,
            features,
            norm_type=cv2.NORM_HAMMING,
        )
        self.assertEqual(len(matches), 1)

    def test_rejects_unsupported_or_mixed_descriptor_dtypes(self):
        with self.assertRaisesRegex(ValueError, "float32.*uint8"):
            match_features(
                self.make_features(np.zeros((1, 4), dtype=np.float64)),
                self.make_features(np.zeros((1, 4), dtype=np.float64)),
            )

        with self.assertRaisesRegex(ValueError, "same dtype"):
            match_features(
                self.make_features(np.zeros((1, 4), dtype=np.float32)),
                self.make_features(np.zeros((1, 4), dtype=np.uint8)),
            )

    def test_validates_inputs_before_handling_empty_descriptors(self):
        empty_float = self.make_features(
            np.empty((0, 4), dtype=np.float32)
        )
        empty_binary = self.make_features(
            np.empty((0, 4), dtype=np.uint8)
        )
        for method in ("nn", "mnn"):
            self.assertEqual(
                match_features(empty_float, empty_float, method=method),
                [],
            )
            self.assertEqual(
                match_features(empty_binary, empty_binary, method=method),
                [],
            )

        with self.assertRaisesRegex(ValueError, "require the Hamming"):
            match_features(
                empty_binary,
                empty_binary,
                norm_type=cv2.NORM_L2,
            )
        with self.assertRaisesRegex(ValueError, "Unsupported matching method"):
            match_features(empty_float, empty_float, method="ratio")

    def test_rejects_descriptor_dimension_mismatch(self):
        with self.assertRaisesRegex(ValueError, "dimensions must match"):
            match_features(
                self.make_features(np.zeros((1, 4), dtype=np.float32)),
                self.make_features(np.zeros((1, 8), dtype=np.float32)),
            )


if __name__ == "__main__":
    unittest.main()
