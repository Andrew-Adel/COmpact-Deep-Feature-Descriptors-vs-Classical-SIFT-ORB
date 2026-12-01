"""Calculate comparable metrics from validated evaluation and benchmark rows."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from scripts.analysis.load_results import (
    DESCRIPTOR_LAYOUTS,
    METHODS,
    MethodInputs,
    correspondence_precision,
    descriptor_storage_size,
    runtime_statistics_ms,
)


METHOD_LABELS = {
    "xfeat": "XFeat",
    "sift": "SIFT",
    "orb": "ORB",
}
CATEGORY_ORDER = ("overall", "illumination", "viewpoint")
MODE_ORDER = ("nn", "mnn")


def _numeric(row: dict[str, str], field: str) -> float | None:
    value = row.get(field)
    if value is None or value.strip().lower() in ("", "nan", "none", "null"):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _group_evaluation(
    method: str,
    data: MethodInputs,
    mode: str,
    category: str,
) -> dict[str, Any]:
    rows = [
        row for row in data.evaluation_rows
        if row["method"].lower() == mode
        and (category == "overall" or row["category"] == category)
    ]
    num_pairs = len(rows)
    precision = correspondence_precision(rows)
    total_matches = precision["total_matches"]
    total_correct = precision["total_correct"]
    total_inliers = sum(int(row["num_ransac_inliers"]) for row in rows)
    total_ransac_tp = sum(int(row["ransac_gt_tp"]) for row in rows)
    total_gt_correct = sum(int(row["num_correct"]) for row in rows)
    estimated = [
        row for row in rows
        if row["homography_estimated"].strip().lower() == "true"
    ]
    evaluable = [
        row for row in rows
        if row["homography_evaluable"].strip().lower() == "true"
    ]

    result: dict[str, Any] = {
        "split": "test",
        "method": METHOD_LABELS[method],
        "method_id": method,
        "matching_method": mode.upper(),
        "category": category,
        "num_pairs": num_pairs,
        "total_matches": total_matches,
        "total_correct": total_correct,
        "total_incorrect": sum(int(row["num_incorrect"]) for row in rows),
        "pooled_precision": precision["pooled_precision"],
        "mean_pair_precision": precision["mean_pair_precision"],
        "mean_matches_per_pair": (
            total_matches / num_pairs if num_pairs else None
        ),
        "mean_ransac_inliers_per_pair": _mean([
            float(row["num_ransac_inliers"]) for row in rows
        ]),
        "total_ransac_inliers": total_inliers,
        "mean_ransac_inlier_ratio": _mean([
            float(row["ransac_inlier_ratio"]) for row in rows
        ]),
        "pooled_ransac_gt_precision": (
            total_ransac_tp / total_inliers if total_inliers else 0.0
        ),
        "pooled_correct_match_retention": (
            total_ransac_tp / total_gt_correct if total_gt_correct else 0.0
        ),
        "homography_estimated_count": len(estimated),
        "homography_estimation_rate": (
            len(estimated) / num_pairs if num_pairs else None
        ),
        "homography_evaluable_count": len(evaluable),
        "homography_evaluation_rate": (
            len(evaluable) / num_pairs if num_pairs else None
        ),
    }

    geometry_fields = {
        "mean_of_pair_mean_corner_error_px": "mean_corner_error",
        "mean_of_pair_max_corner_error_px": "max_corner_error",
        "mean_of_pair_center_error_px": "center_error",
        "mean_of_pair_mean_grid_error_px": "mean_grid_error",
        "mean_of_pair_median_grid_error_px": "median_grid_error",
        "mean_of_pair_p90_grid_error_px": "p90_grid_error",
        "mean_of_pair_max_grid_error_px": "max_grid_error",
        "mean_of_pair_valid_grid_ratio": "valid_grid_ratio",
        "mean_of_pair_gt_denominator_ratio": "gt_denominator_ratio",
        "mean_of_pair_estimated_denominator_ratio":
            "estimated_denominator_ratio",
        "mean_of_pair_gt_min_abs_denominator":
            "gt_min_abs_denominator",
        "mean_of_pair_estimated_min_abs_denominator":
            "estimated_min_abs_denominator",
    }
    for output_field, input_field in geometry_fields.items():
        available = [
            value
            for row in evaluable
            if (value := _numeric(row, input_field)) is not None
        ]
        result[output_field] = _mean(available)
        result[f"{output_field.removesuffix('_px')}_pair_count"] = len(available)
    result["estimated_horizon_crossing_count"] = sum(
        row.get("estimated_has_horizon_crossing", "").strip().lower() == "true"
        for row in evaluable
    )
    result["ground_truth_horizon_crossing_count"] = sum(
        row.get("gt_has_horizon_crossing", "").strip().lower() == "true"
        for row in evaluable
    )
    for field in ("num_grid_points", "num_valid_grid_points", "num_invalid_grid_points"):
        result[f"total_{field}"] = sum(
            int(row[field]) for row in evaluable if row.get(field, "") != ""
        )
    return result


def calculate_evaluation_tables(
    inputs: dict[str, MethodInputs],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Return overall, category, and geometry aggregates for each mode."""
    groups = [
        _group_evaluation(method, inputs[method], mode, category)
        for method in METHODS
        for category in CATEGORY_ORDER
        for mode in MODE_ORDER
    ]
    overall = [row for row in groups if row["category"] == "overall"]
    categories = [row for row in groups if row["category"] != "overall"]
    geometric = [
        {
            key: value
            for key, value in row.items()
            if key
            in {
                "split",
                "method",
                "method_id",
                "matching_method",
                "category",
                "num_pairs",
                "total_ransac_inliers",
                "mean_ransac_inliers_per_pair",
                "mean_ransac_inlier_ratio",
                "pooled_ransac_gt_precision",
                "pooled_correct_match_retention",
                "homography_estimated_count",
                "homography_estimation_rate",
                "homography_evaluable_count",
                "homography_evaluation_rate",
                "mean_of_pair_mean_corner_error_px",
                "mean_of_pair_mean_corner_error_pair_count",
                "mean_of_pair_max_corner_error_px",
                "mean_of_pair_max_corner_error_pair_count",
                "mean_of_pair_center_error_px",
                "mean_of_pair_center_error_pair_count",
                "mean_of_pair_mean_grid_error_px",
                "mean_of_pair_mean_grid_error_pair_count",
                "mean_of_pair_median_grid_error_px",
                "mean_of_pair_median_grid_error_pair_count",
                "mean_of_pair_p90_grid_error_px",
                "mean_of_pair_p90_grid_error_pair_count",
                "mean_of_pair_max_grid_error_px",
                "mean_of_pair_max_grid_error_pair_count",
                "mean_of_pair_valid_grid_ratio",
                "mean_of_pair_valid_grid_ratio_pair_count",
                "mean_of_pair_gt_denominator_ratio",
                "mean_of_pair_gt_denominator_ratio_pair_count",
                "mean_of_pair_estimated_denominator_ratio",
                "mean_of_pair_estimated_denominator_ratio_pair_count",
                "mean_of_pair_gt_min_abs_denominator",
                "mean_of_pair_gt_min_abs_denominator_pair_count",
                "mean_of_pair_estimated_min_abs_denominator",
                "mean_of_pair_estimated_min_abs_denominator_pair_count",
                "total_num_grid_points",
                "total_num_valid_grid_points",
                "total_num_invalid_grid_points",
                "estimated_horizon_crossing_count",
                "ground_truth_horizon_crossing_count",
            }
        }
        for row in groups
    ]
    return overall, categories, geometric


def calculate_descriptor_table(
    inputs: dict[str, MethodInputs],
) -> list[dict[str, Any]]:
    """Calculate descriptor array sizes from recorded dimensions and dtypes."""
    output = []
    for method in METHODS:
        layout = DESCRIPTOR_LAYOUTS[method]
        rows = inputs[method].extraction_rows
        actual_counts = [int(row["keypoint_count"]) for row in rows]
        bytes_per_descriptor = descriptor_storage_size(
            layout["dimension"],
            layout["dtype"],
            1,
        )
        storage_500 = bytes_per_descriptor * 500
        xfeat_bytes_per_descriptor = descriptor_storage_size(
            DESCRIPTOR_LAYOUTS["xfeat"]["dimension"],
            DESCRIPTOR_LAYOUTS["xfeat"]["dtype"],
            1,
        )
        output.append({
            "method": METHOD_LABELS[method],
            "method_id": method,
            "descriptor_type": (
                "binary" if layout["dtype"] == "uint8" else "float"
            ),
            "descriptor_dtype": layout["dtype"],
            "descriptor_length": layout["dimension"],
            "descriptor_length_unit": (
                "bytes" if layout["dtype"] == "uint8" else "float values"
            ),
            "descriptor_bits": layout["dimension"] * (
                8 if layout["dtype"] == "uint8" else 32
            ),
            "bytes_per_descriptor": bytes_per_descriptor,
            "theoretical_storage_500_keypoints_bytes": storage_500,
            "relative_storage_savings_vs_xfeat_percent": (
                100.0
                * (1.0 - bytes_per_descriptor / xfeat_bytes_per_descriptor)
            ),
            "test_images": len(rows),
            "keypoints_min": min(actual_counts),
            "keypoints_mean": float(np.mean(actual_counts)),
            "keypoints_max": max(actual_counts),
            "mean_actual_descriptor_storage_bytes": float(np.mean([
                int(row["descriptor_storage_bytes"]) for row in rows
            ])),
            "storage_scope": (
                "descriptor array only; excludes keypoints, scores, model "
                "weights, serialization, and metadata"
            ),
        })
    return output


def _summarize(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {
            "mean_ms": None,
            "median_ms": None,
            "std_ms": None,
            "p90_ms": None,
            "min_ms": None,
            "max_ms": None,
            "throughput_per_second": None,
        }
    stats = runtime_statistics_ms(values)
    return {
        "mean_ms": stats["mean"],
        "median_ms": stats["median"],
        "std_ms": stats["std"],
        "p90_ms": stats["p90"],
        "min_ms": stats["min"],
        "max_ms": stats["max"],
        "throughput_per_second": stats["rate"],
    }


def _hardware(data: MethodInputs) -> str:
    metadata = data.benchmark_metadata
    if data.method == "xfeat":
        cpu = metadata.get("cpu_processor", "CPU not recorded")
        gpu = metadata.get("gpu_model", "GPU not recorded")
        device = metadata.get("execution_device", "unknown")
        return f"{device}; CPU {cpu}; GPU {gpu}"
    environment = metadata.get("environment", {})
    cpu = environment.get("cpu_processor", "CPU not recorded")
    device = metadata.get("extractor", {}).get("execution_device", "unknown")
    return f"{device}; CPU {cpu}"


def calculate_runtime_table(
    inputs: dict[str, MethodInputs],
) -> list[dict[str, Any]]:
    """Summarize persisted timing samples while retaining timing boundaries."""
    output: list[dict[str, Any]] = []
    measurement_definitions = (
        (
            "disk_loading",
            "disk_loading_runtime_ms",
            "per_image",
            "cv2.imread only",
        ),
        (
            "preprocessing",
            "preprocessing_runtime_ms",
            "per_image",
            "image color conversion/tensor preparation; separate from extraction",
        ),
        (
            "model_inference",
            "model_inference_runtime_ms",
            "per_image",
            "XFeat detectAndCompute only; CUDA synchronized; not applicable to SIFT/ORB",
        ),
        (
            "feature_extraction",
            "feature_extraction_runtime_ms",
            "per_image",
            "feature extraction only; excludes disk loading and preprocessing",
        ),
    )
    for method in METHODS:
        data = inputs[method]
        extraction_rows = data.extraction_rows
        for measurement, field, sample_unit, boundary in measurement_definitions:
            values = (
                [float(row[field]) for row in extraction_rows]
                if field in extraction_rows[0]
                else []
            )
            summary = _summarize(values)
            output.append({
                "split": "test",
                "method": METHOD_LABELS[method],
                "method_id": method,
                "measurement": measurement,
                "sample_unit": sample_unit,
                "sample_count": len(values),
                "repetitions_per_sample": 1 if values else None,
                "execution_hardware": _hardware(data),
                "timing_boundary": boundary,
                **summary,
            })

        for mode in MODE_ORDER:
            rows = [
                row for row in data.matching_rows
                if row["method"].lower() == mode
            ]
            values = [float(row["mean_matching_runtime_ms"]) for row in rows]
            summary = _summarize(values)
            output.append({
                "split": "test",
                "method": METHOD_LABELS[method],
                "method_id": method,
                "measurement": f"{mode.upper()}_matching",
                "sample_unit": "per_pair_mean_of_repetitions",
                "sample_count": len(values),
                "repetitions_per_sample": 10,
                "execution_hardware": "CPU matching; " + _hardware(data),
                "timing_boundary": (
                    "match_features call only; summaries describe the "
                    "distribution of per-pair means from 10 timed calls"
                ),
                **summary,
            })
    return output
