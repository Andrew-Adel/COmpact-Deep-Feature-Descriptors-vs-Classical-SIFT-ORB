"""Focused tests for comparison validation and aggregate calculations."""

from __future__ import annotations

import unittest

from scripts.analysis.calculate_metrics import (
    _group_evaluation,
    _summarize,
)
from scripts.analysis.load_results import (
    DESCRIPTOR_LAYOUTS,
    METHODS,
    MethodInputs,
    correspondence_precision,
    descriptor_storage_size,
    pair_mode_coverage,
    parse_finite,
)


def _evaluation_row(
    sequence: str,
    category: str,
    target: str,
    method: str,
    matches: int,
    correct: int,
) -> dict[str, str]:
    return {
        "sequence": sequence,
        "category": category,
        "target_image": target,
        "method": method,
        "num_matches": str(matches),
        "num_correct": str(correct),
        "num_incorrect": str(matches - correct),
        "matching_precision": str(correct / matches if matches else 0.0),
        "num_ransac_inliers": str(matches),
        "num_ransac_outliers": "0",
        "ransac_inlier_ratio": "1.0",
        "ransac_gt_tp": str(correct),
        "ransac_gt_fp": "0",
        "ransac_gt_fn": "0",
        "ransac_gt_tn": str(matches - correct),
        "ransac_gt_precision": "1.0",
        "correct_match_retention": "1.0",
        "homography_estimated": "True",
        "homography_evaluable": "True",
        "mean_corner_error": "1.0",
        "max_corner_error": "2.0",
        "center_error": "1.0",
        "mean_grid_error": "1.0",
        "median_grid_error": "1.0",
        "p90_grid_error": "2.0",
        "max_grid_error": "2.0",
        "valid_grid_ratio": "1.0",
        "estimated_has_horizon_crossing": "False",
    }


class ComparisonMetricTests(unittest.TestCase):
    def test_pooled_and_mean_pair_precision_are_distinct(self):
        rows = [
            {
                "num_matches": "100",
                "num_correct": "80",
                "matching_precision": "0.8",
            },
            {
                "num_matches": "1",
                "num_correct": "0",
                "matching_precision": "0.0",
            },
        ]
        result = correspondence_precision(rows)
        self.assertEqual(result["total_matches"], 101)
        self.assertEqual(result["total_correct"], 80)
        self.assertAlmostEqual(result["pooled_precision"], 80 / 101)
        self.assertAlmostEqual(result["mean_pair_precision"], 0.4)

    def test_pair_mode_coverage_finds_duplicates_missing_and_extra(self):
        expected = {
            (("seq1", "2.png"), "nn"),
            (("seq1", "2.png"), "mnn"),
            (("seq2", "3.png"), "nn"),
            (("seq2", "3.png"), "mnn"),
        }
        actual = [
            (("seq1", "2.png"), "nn"),
            (("seq1", "2.png"), "nn"),
            (("seq1", "2.png"), "mnn"),
            (("unexpected", "4.png"), "nn"),
        ]
        result = pair_mode_coverage(actual, expected)
        self.assertEqual(result["duplicates"], 1)
        self.assertEqual(len(result["missing"]), 2)
        self.assertEqual(result["extra"], [(("unexpected", "4.png"), "nn")])

    def test_matching_and_category_groups_use_expected_rows(self):
        rows = [
            _evaluation_row("seq_i", "illumination", "2.png", "nn", 10, 8),
            _evaluation_row("seq_v", "viewpoint", "2.png", "nn", 1, 0),
            _evaluation_row("seq_i", "illumination", "3.png", "mnn", 5, 4),
            _evaluation_row("seq_v", "viewpoint", "3.png", "mnn", 4, 1),
        ]
        data = {
            method: MethodInputs(
                method=method,
                evaluation_rows=rows,
                evaluation_summary=[],
                evaluation_metadata={},
                extraction_rows=[],
                extraction_summary=[],
                matching_rows=[],
                matching_summary=[],
                benchmark_metadata={},
            )
            for method in METHODS
        }
        nn = _group_evaluation("xfeat", data["xfeat"], "nn", "overall")
        self.assertEqual(nn["num_pairs"], 2)
        self.assertEqual(nn["total_matches"], 11)
        self.assertAlmostEqual(nn["pooled_precision"], 8 / 11)
        self.assertAlmostEqual(nn["mean_pair_precision"], 0.4)
        illumination_mnn = _group_evaluation(
            "xfeat", data["xfeat"], "mnn", "illumination"
        )
        self.assertEqual(illumination_mnn["num_pairs"], 1)
        self.assertEqual(illumination_mnn["total_correct"], 4)

    def test_descriptor_storage_uses_native_dtype(self):
        self.assertEqual(descriptor_storage_size(64, "float32", 500), 128000)
        self.assertEqual(descriptor_storage_size(128, "float32", 500), 256000)
        self.assertEqual(descriptor_storage_size(32, "uint8", 500), 16000)
        self.assertEqual(DESCRIPTOR_LAYOUTS["orb"]["dtype"], "uint8")

    def test_runtime_aggregation_matches_sample_statistics(self):
        result = _summarize([1.0, 3.0])
        self.assertEqual(result["mean_ms"], 2.0)
        self.assertEqual(result["median_ms"], 2.0)
        self.assertAlmostEqual(result["std_ms"], 2.0**0.5)
        self.assertAlmostEqual(result["p90_ms"], 2.8)
        self.assertEqual(result["min_ms"], 1.0)
        self.assertEqual(result["max_ms"], 3.0)
        self.assertEqual(result["throughput_per_second"], 500.0)

    def test_missing_and_non_finite_metrics_are_explicit(self):
        with self.assertRaisesRegex(ValueError, "Missing numeric value"):
            parse_finite({"value": ""}, "value")
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            parse_finite({"value": "NaN"}, "value")
        self.assertIsNone(parse_finite({"value": ""}, "value", allow_missing=True))

    def test_invalid_descriptor_layout_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Invalid descriptor"):
            descriptor_storage_size(32, "float64", 500)


if __name__ == "__main__":
    unittest.main()
