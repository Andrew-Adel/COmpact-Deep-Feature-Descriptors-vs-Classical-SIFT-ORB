"""Load and validate persisted test-split evaluation and benchmark results."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


METHODS = ("xfeat", "sift", "orb")
MATCHING_METHODS = ("nn", "mnn")
CATEGORIES = ("illumination", "viewpoint")
SUMMARY_CATEGORIES = (*CATEGORIES, "overall")
EXPECTED_TEST = {
    "sequences": 40,
    "illumination_sequences": 20,
    "viewpoint_sequences": 20,
    "images": 240,
    "pairs": 200,
    "illumination_pairs": 100,
    "viewpoint_pairs": 100,
}
DESCRIPTOR_LAYOUTS = {
    "xfeat": {"dimension": 64, "dtype": "float32", "metric": "L2"},
    "sift": {"dimension": 128, "dtype": "float32", "metric": "L2"},
    "orb": {"dimension": 32, "dtype": "uint8", "metric": "Hamming"},
}
EXPECTED_WARMUP_IMAGES = 5
EXPECTED_MATCH_WARMUPS = 2
EXPECTED_MATCH_REPETITIONS = 10


@dataclass
class MethodInputs:
    """Persisted inputs for one feature method and the test split."""

    method: str
    evaluation_rows: list[dict[str, str]]
    evaluation_summary: list[dict[str, str]]
    evaluation_metadata: dict[str, Any]
    extraction_rows: list[dict[str, str]]
    extraction_summary: list[dict[str, str]]
    matching_rows: list[dict[str, str]]
    matching_summary: list[dict[str, str]]
    benchmark_metadata: dict[str, Any]


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a CSV with a header and reject malformed or empty files."""
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if not reader.fieldnames:
                raise ValueError(f"CSV has no header: {path}")
            if len(reader.fieldnames) != len(set(reader.fieldnames)):
                raise ValueError(f"CSV has duplicate column names: {path}")
            rows = list(reader)
    except (OSError, csv.Error) as error:
        raise ValueError(f"Could not read CSV {path}: {error}") from error
    if not rows:
        raise ValueError(f"CSV has no data rows: {path}")
    return rows


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON object and reject non-object roots."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read JSON {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def load_inputs(root: Path) -> tuple[dict[str, MethodInputs], list[dict[str, str]]]:
    """Load only the persisted test-split inputs; never load development data."""
    manifest_path = root / "data" / "hpatches" / "manifest.csv"
    manifest = read_csv(manifest_path)
    inputs: dict[str, MethodInputs] = {}

    for method in METHODS:
        evaluation_dir = root / "results" / method / "test"
        benchmark_dir = root / "results" / "benchmarking" / method / "test"
        prefix = f"{method}_"
        inputs[method] = MethodInputs(
            method=method,
            evaluation_rows=read_csv(evaluation_dir / "matching_results.csv"),
            evaluation_summary=read_csv(evaluation_dir / "summary.csv"),
            evaluation_metadata=read_json(evaluation_dir / "metadata.json"),
            extraction_rows=read_csv(
                benchmark_dir / f"{prefix}extraction_per_image.csv"
            ),
            extraction_summary=read_csv(
                benchmark_dir / f"{prefix}extraction_summary.csv"
            ),
            matching_rows=read_csv(
                benchmark_dir / f"{prefix}matching_per_pair.csv"
            ),
            matching_summary=read_csv(
                benchmark_dir / f"{prefix}matching_summary.csv"
            ),
            benchmark_metadata=read_json(
                benchmark_dir / f"{prefix}benchmark_metadata.json"
            ),
        )
    return inputs, manifest


def parse_finite(
    row: dict[str, str],
    field: str,
    *,
    allow_missing: bool = False,
) -> float | None:
    """Parse a finite numeric value, optionally accepting blank/NaN cells."""
    value = row.get(field)
    if value is None or value.strip().lower() in ("", "none", "null"):
        if allow_missing:
            return None
        raise ValueError(f"Missing numeric value for {field}")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid numeric value for {field}: {value!r}") from error
    if not math.isfinite(number):
        if allow_missing and math.isnan(number):
            return None
        raise ValueError(f"Non-finite numeric value for {field}: {value!r}")
    return number


def parse_bool(value: str | None, field: str) -> bool:
    """Parse the CSV boolean spellings emitted by the evaluators."""
    if value is not None and value.strip().lower() in ("true", "1"):
        return True
    if value is not None and value.strip().lower() in ("false", "0"):
        return False
    raise ValueError(f"Invalid boolean value for {field}: {value!r}")


def descriptor_storage_size(dimension: int, dtype: str, count: int) -> int:
    """Return descriptor-array bytes without keypoint or record overhead."""
    if dimension < 0 or count < 0 or dtype not in ("float32", "uint8"):
        raise ValueError("Invalid descriptor dimension, dtype, or count.")
    bytes_per_value = 4 if dtype == "float32" else 1
    return dimension * bytes_per_value * count


def correspondence_precision(rows: list[dict[str, str]]) -> dict[str, float | int]:
    """Return pooled precision and unweighted mean per-pair precision."""
    total_matches = sum(int(row["num_matches"]) for row in rows)
    total_correct = sum(int(row["num_correct"]) for row in rows)
    mean_pair = (
        float(np.mean([float(row["matching_precision"]) for row in rows]))
        if rows
        else 0.0
    )
    return {
        "total_matches": total_matches,
        "total_correct": total_correct,
        "pooled_precision": (
            total_correct / total_matches if total_matches else 0.0
        ),
        "mean_pair_precision": mean_pair,
    }


def runtime_statistics_ms(values_ms: list[float]) -> dict[str, float]:
    """Calculate the benchmark's persisted runtime summary statistics."""
    array = np.asarray(values_ms, dtype=np.float64)
    if len(array) == 0 or not np.all(np.isfinite(array)) or np.any(array <= 0):
        raise ValueError("Runtime values must be non-empty, finite, and positive.")
    mean_ms = float(np.mean(array))
    return {
        "mean": mean_ms,
        "median": float(np.median(array)),
        "std": float(np.std(array, ddof=1)) if len(array) > 1 else 0.0,
        "p90": float(np.percentile(array, 90)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
        "rate": 1000.0 / mean_ms,
    }


def pair_mode_coverage(
    actual: list[tuple[tuple[str, str], str]],
    expected: set[tuple[tuple[str, str], str]],
) -> dict[str, Any]:
    """Summarize missing, extra, and duplicate pair/mode records."""
    actual_set = set(actual)
    return {
        "unique": len(actual_set),
        "duplicates": len(actual) - len(actual_set),
        "missing": sorted(expected - actual_set),
        "extra": sorted(actual_set - expected),
    }


def _check(
    report: dict[str, Any],
    name: str,
    expected: Any,
    actual: Any,
    passed: bool,
    details: str | None = None,
) -> None:
    item: dict[str, Any] = {
        "name": name,
        "expected": expected,
        "actual": actual,
        "status": "passed" if passed else "failed",
    }
    if details:
        item["details"] = details
    report["checks"].append(item)
    if not passed:
        report["errors"].append(f"{name}: expected {expected!r}, found {actual!r}")


def _pair_id(row: dict[str, str]) -> tuple[str, str]:
    return row.get("sequence", ""), Path(row.get("target_image", "")).name


def _expected_manifest(manifest: list[dict[str, str]]) -> tuple[
    dict[tuple[str, str], str],
    set[str],
    dict[str, str],
]:
    test_rows = [row for row in manifest if row.get("split") == "test"]
    pairs: dict[tuple[str, str], str] = {}
    image_paths: set[str] = set()
    sequence_categories: dict[str, str] = {}
    for row in test_rows:
        pair = (row["sequence"], Path(row["target_image"]).name)
        if pair in pairs:
            raise ValueError(f"Duplicate test pair in manifest: {pair}")
        pairs[pair] = row["category"]
        previous = sequence_categories.setdefault(row["sequence"], row["category"])
        if previous != row["category"]:
            raise ValueError(f"Sequence has inconsistent categories: {row['sequence']}")
        for field in ("reference_image", "target_image"):
            image_paths.add(Path(row[field]).as_posix())
    return pairs, image_paths, sequence_categories


def _evaluation_metadata_values(
    method: str,
    metadata: dict[str, Any],
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Normalize the method-specific evaluation metadata layouts."""
    if method == "xfeat":
        settings = metadata.get("evaluation", {})
        model = metadata.get("model", {})
        dataset = metadata.get("dataset", {})
        return (
            metadata.get("split"),
            dataset,
            settings.get("descriptor_metric"),
            settings.get("ground_truth_reprojection_threshold_px"),
            settings,
            model,
        )
    settings = metadata.get("evaluation", {})
    extractor = metadata.get("extractor", {})
    dataset = metadata.get("dataset", {})
    return (
        metadata.get("dataset_split"),
        dataset,
        metadata.get("matching", {}).get("descriptor_distance_metric"),
        settings.get("ground_truth_correctness_threshold_px"),
        settings,
        extractor,
    )


def validate_inputs(
    inputs: dict[str, MethodInputs],
    manifest: list[dict[str, str]],
) -> dict[str, Any]:
    """Validate identities, counts, metadata, descriptors, and numeric inputs."""
    report: dict[str, Any] = {
        "split": "test",
        "expected": EXPECTED_TEST,
        "checks": [],
        "errors": [],
        "warnings": [],
        "methods": {},
    }
    expected_pairs, expected_images, sequence_categories = _expected_manifest(manifest)
    test_manifest_rows = [row for row in manifest if row.get("split") == "test"]
    expected_image_info = {
        Path(row[field]).as_posix(): (row["sequence"], row["category"])
        for row in test_manifest_rows
        for field in ("reference_image", "target_image")
    }
    actual_sequence_counts = {
        category: sum(value == category for value in sequence_categories.values())
        for category in CATEGORIES
    }
    actual_pair_counts = {
        category: sum(value == category for value in expected_pairs.values())
        for category in CATEGORIES
    }
    manifest_counts = {
        "sequences": len(sequence_categories),
        "illumination_sequences": actual_sequence_counts["illumination"],
        "viewpoint_sequences": actual_sequence_counts["viewpoint"],
        "images": len(expected_images),
        "pairs": len(expected_pairs),
        "illumination_pairs": actual_pair_counts["illumination"],
        "viewpoint_pairs": actual_pair_counts["viewpoint"],
    }
    _check(
        report,
        "test manifest composition",
        EXPECTED_TEST,
        manifest_counts,
        manifest_counts == EXPECTED_TEST,
    )

    method_pair_sets: dict[str, set[tuple[str, str]]] = {}
    method_image_sets: dict[str, set[str]] = {}
    for method in METHODS:
        data = inputs[method]
        layout = DESCRIPTOR_LAYOUTS[method]
        method_report: dict[str, Any] = {}
        report["methods"][method] = method_report

        eval_rows = data.evaluation_rows
        eval_pairs = {_pair_id(row) for row in eval_rows}
        eval_pair_modes = [
            (_pair_id(row), row.get("method", "").strip().lower())
            for row in eval_rows
        ]
        expected_eval_pairs = {
            (pair, matching_method)
            for pair in expected_pairs
            for matching_method in MATCHING_METHODS
        }
        eval_actual_pairs = set(eval_pair_modes)
        coverage = pair_mode_coverage(eval_pair_modes, expected_eval_pairs)
        duplicate_eval = coverage["duplicates"]
        eval_modes = {
            mode: sum(row.get("method", "").strip().lower() == mode for row in eval_rows)
            for mode in MATCHING_METHODS
        }
        category_mismatches = sum(
            expected_pairs.get(_pair_id(row)) != row.get("category")
            for row in eval_rows
        )
        _check(
            report,
            f"{method} evaluation record count",
            400,
            len(eval_rows),
            len(eval_rows) == 400,
        )
        _check(
            report,
            f"{method} evaluation pair/mode identities",
            400,
            len(eval_actual_pairs),
            not coverage["missing"]
            and not coverage["extra"]
            and duplicate_eval == 0,
            f"unique pairs={len(eval_pairs)}, duplicate records={duplicate_eval}",
        )
        _check(
            report,
            f"{method} evaluation NN/MNN counts",
            {"nn": 200, "mnn": 200},
            eval_modes,
            eval_modes == {"nn": 200, "mnn": 200},
        )
        _check(
            report,
            f"{method} evaluation category consistency",
            0,
            category_mismatches,
            category_mismatches == 0,
        )
        _check(
            report,
            f"{method} evaluation summary rows",
            6,
            len(data.evaluation_summary),
            len(data.evaluation_summary) == 6
            and {
                (row.get("category"), row.get("method", "").lower())
                for row in data.evaluation_summary
            }
            == {
                (category, mode)
                for category in SUMMARY_CATEGORIES
                for mode in MATCHING_METHODS
            },
        )
        method_pair_sets[method] = eval_pairs

        required_eval_numeric = (
            "num_matches",
            "num_correct",
            "num_incorrect",
            "matching_precision",
            "num_ransac_inliers",
            "num_ransac_outliers",
            "ransac_inlier_ratio",
            "ransac_gt_tp",
            "ransac_gt_fp",
            "ransac_gt_fn",
            "ransac_gt_tn",
            "ransac_gt_precision",
            "correct_match_retention",
        )
        numeric_errors: list[str] = []
        geometry_missing: dict[str, int] = {}
        descriptor_distance_missing = 0
        geometry_fields = (
            "mean_corner_error",
            "max_corner_error",
            "center_error",
            "mean_grid_error",
            "median_grid_error",
            "p90_grid_error",
            "max_grid_error",
            "valid_grid_ratio",
            "gt_min_abs_denominator",
            "estimated_min_abs_denominator",
            "gt_denominator_ratio",
            "estimated_denominator_ratio",
            "num_grid_points",
            "num_valid_grid_points",
            "num_invalid_grid_points",
        )
        for row_index, row in enumerate(eval_rows):
            try:
                parsed = {
                    field: parse_finite(row, field)
                    for field in required_eval_numeric
                }
                matches = int(parsed["num_matches"])
                correct = int(parsed["num_correct"])
                descriptor_distance = parse_finite(
                    row,
                    "mean_descriptor_distance",
                    allow_missing=matches == 0,
                )
                if matches > 0 and descriptor_distance is None:
                    raise ValueError(
                        "mean_descriptor_distance is missing for a non-empty match set"
                    )
                if descriptor_distance is None:
                    descriptor_distance_missing += 1
                incorrect = int(parsed["num_incorrect"])
                inliers = int(parsed["num_ransac_inliers"])
                outliers = int(parsed["num_ransac_outliers"])
                gt_labels_total = sum(
                    int(parsed[field])
                    for field in (
                        "ransac_gt_tp",
                        "ransac_gt_fp",
                        "ransac_gt_fn",
                        "ransac_gt_tn",
                    )
                )
                if (
                    matches < 0
                    or correct < 0
                    or correct > matches
                    or incorrect != matches - correct
                    or inliers < 0
                    or outliers < 0
                    or inliers + outliers != matches
                    or gt_labels_total != matches
                ):
                    raise ValueError("invalid match/correct counts")
                precision = correct / matches if matches else 0.0
                if not math.isclose(
                    precision,
                    float(parsed["matching_precision"]),
                    rel_tol=1e-8,
                    abs_tol=1e-10,
                ):
                    raise ValueError("matching_precision does not match counts")
                if not 0.0 <= float(parsed["ransac_inlier_ratio"]) <= 1.0:
                    raise ValueError("ransac_inlier_ratio is outside [0, 1]")
                if not 0.0 <= float(parsed["matching_precision"]) <= 1.0:
                    raise ValueError("matching_precision is outside [0, 1]")
                if not 0.0 <= float(parsed["ransac_gt_precision"]) <= 1.0:
                    raise ValueError("ransac_gt_precision is outside [0, 1]")
                if not 0.0 <= float(parsed["correct_match_retention"]) <= 1.0:
                    raise ValueError("correct_match_retention is outside [0, 1]")
                estimated = parse_bool(row.get("homography_estimated"), "homography_estimated")
                evaluable = parse_bool(row.get("homography_evaluable"), "homography_evaluable")
                if evaluable and not estimated:
                    raise ValueError("homography is evaluable but not estimated")
                for field in geometry_fields:
                    value = parse_finite(row, field, allow_missing=True)
                    if value is None:
                        geometry_missing[field] = geometry_missing.get(field, 0) + 1
                        if evaluable:
                            raise ValueError(f"evaluable homography has no {field}")
            except ValueError as error:
                numeric_errors.append(f"row {row_index + 2}: {error}")
        _check(
            report,
            f"{method} evaluation numeric fields",
            "finite counts/metrics; geometric blanks only when not evaluable",
            len(numeric_errors),
            not numeric_errors,
            "; ".join(numeric_errors[:3]) if numeric_errors else None,
        )
        method_report["evaluation_geometry_missing_by_field"] = geometry_missing
        method_report[
            "mean_descriptor_distance_missing_on_empty_pairs"
        ] = descriptor_distance_missing

        metadata = data.evaluation_metadata
        meta_split, dataset_meta, metric, gt_threshold, settings, extractor_meta = (
            _evaluation_metadata_values(method, metadata)
        )
        _check(
            report,
            f"{method} evaluation metadata split",
            "test",
            meta_split,
            meta_split == "test",
        )
        if method == "xfeat":
            meta_counts = {
                "sequences": dataset_meta.get("sequence_count"),
                "images": dataset_meta.get("image_count"),
                "pairs": dataset_meta.get("pair_count"),
                "illumination_pairs": dataset_meta.get("category_pair_counts", {}).get(
                    "illumination"
                ),
                "viewpoint_pairs": dataset_meta.get("category_pair_counts", {}).get(
                    "viewpoint"
                ),
            }
        else:
            meta_counts = {
                "sequences": dataset_meta.get("sequence_count"),
                "images": dataset_meta.get("image_count"),
                "pairs": dataset_meta.get("pair_count"),
                "illumination_pairs": dataset_meta.get("illumination_pair_count"),
                "viewpoint_pairs": dataset_meta.get("viewpoint_pair_count"),
            }
        wanted_meta_counts = {
            "sequences": 40,
            "images": 240,
            "pairs": 200,
            "illumination_pairs": 100,
            "viewpoint_pairs": 100,
        }
        _check(
            report,
            f"{method} evaluation metadata counts",
            wanted_meta_counts,
            meta_counts,
            meta_counts == wanted_meta_counts,
        )
        _check(
            report,
            f"{method} evaluation descriptor metric",
            layout["metric"],
            metric,
            metric == layout["metric"],
        )
        evaluation_methods = (
            settings.get("matching_methods")
            if method == "xfeat"
            else metadata.get("matching", {}).get("methods")
        )
        _check(
            report,
            f"{method} evaluation matching methods",
            ["nn", "mnn"],
            [str(value).lower() for value in (evaluation_methods or [])],
            [str(value).lower() for value in (evaluation_methods or [])]
            == ["nn", "mnn"],
        )
        _check(
            report,
            f"{method} evaluation geometry parameters",
            {
                "gt_threshold": 3.0,
                "ransac_threshold": 3.0,
                "max_iterations": 2000,
                "confidence": 0.999,
                "seed": 42,
            },
            {
                "gt_threshold": gt_threshold,
                "gt_operator": settings.get(
                    "ground_truth_correctness_operator", "<"
                ),
                "ransac_method": settings.get("ransac_method"),
                "ransac_threshold": settings.get("ransac_reprojection_threshold_px"),
                "max_iterations": settings.get("ransac_max_iterations"),
                "confidence": settings.get("ransac_confidence"),
                "seed": settings.get("opencv_rng_seed"),
            },
            gt_threshold == 3.0
            and settings.get("ground_truth_correctness_operator", "<") == "<"
            and settings.get("ransac_method") == "cv2.RANSAC"
            and settings.get("ransac_reprojection_threshold_px") == 3.0
            and settings.get("ransac_max_iterations") == 2000
            and settings.get("ransac_confidence") == 0.999
            and settings.get("opencv_rng_seed") == 42,
        )
        if method == "xfeat":
            _check(
                report,
                "XFeat test evaluation model/device",
                {"top_k": 500, "device": "cuda"},
                {
                    "top_k": extractor_meta.get("top_k"),
                    "device": extractor_meta.get("execution_device"),
                },
                extractor_meta.get("top_k") == 500
                and extractor_meta.get("execution_device") == "cuda",
            )
        else:
            _check(
                report,
                f"{method} evaluation descriptor metadata",
                {
                    "dimension": layout["dimension"],
                    "dtype": layout["dtype"],
                    "device": "cpu",
                },
                {
                    "dimension": extractor_meta.get(
                        "descriptor_dimension", extractor_meta.get("descriptor_bytes")
                    ),
                    "dtype": extractor_meta.get("descriptor_dtype"),
                    "device": extractor_meta.get("execution_device"),
                },
                (
                    extractor_meta.get("descriptor_dimension") == layout["dimension"]
                    if method == "sift"
                    else extractor_meta.get("descriptor_bytes") == layout["dimension"]
                )
                and extractor_meta.get("descriptor_dtype") == layout["dtype"]
                and extractor_meta.get("execution_device") == "cpu",
            )

        extraction_rows = data.extraction_rows
        image_ids = [
            Path(row.get("image_relative_path", "").replace("\\", "/")).as_posix()
            for row in extraction_rows
        ]
        image_set = set(image_ids)
        extraction_category_errors = [
            row.get("image_relative_path", "")
            for row in extraction_rows
            if expected_image_info.get(
                Path(row.get("image_relative_path", "").replace("\\", "/")).as_posix()
            )
            != (row.get("sequence"), row.get("category"))
        ]
        method_image_sets[method] = image_set
        _check(
            report,
            f"{method} benchmark extraction image records",
            {"rows": 240, "unique_images": 240, "manifest_diff": 0},
            {
                "rows": len(extraction_rows),
                "unique_images": len(image_set),
                "manifest_diff": len(image_set.symmetric_difference(expected_images)),
            },
            len(extraction_rows) == 240
            and len(image_set) == 240
            and image_set == expected_images
            and not extraction_category_errors,
            (
                f"image metadata category/sequence mismatches="
                f"{len(extraction_category_errors)}"
            ),
        )
        descriptor_errors: list[str] = []
        extraction_numeric_errors: list[str] = []
        expected_device = "cuda" if method == "xfeat" else "cpu"
        for row_index, row in enumerate(extraction_rows):
            try:
                keypoints = int(row["keypoint_count"])
                descriptor_rows = int(row["descriptor_rows"])
                descriptor_columns = int(row["descriptor_columns"])
                storage_bytes = int(row["descriptor_storage_bytes"])
                bytes_per_descriptor = int(row["bytes_per_descriptor"])
                expected_bytes_per_descriptor = descriptor_storage_size(
                    layout["dimension"],
                    layout["dtype"],
                    1,
                )
                if (
                    keypoints < 0
                    or keypoints > 500
                    or descriptor_rows != keypoints
                    or descriptor_columns != layout["dimension"]
                    or row["descriptor_dtype"] != layout["dtype"]
                    or row["descriptor_shape"] != f"{descriptor_rows}x{descriptor_columns}"
                    or bytes_per_descriptor != expected_bytes_per_descriptor
                    or storage_bytes != descriptor_rows * expected_bytes_per_descriptor
                    or row.get("execution_device") != expected_device
                ):
                    raise ValueError("descriptor shape, dtype, storage, count, or device mismatch")
            except (KeyError, ValueError) as error:
                descriptor_errors.append(f"row {row_index + 2}: {error}")
            runtime_fields = [
                field for field in row if field.endswith("_runtime_ms")
            ]
            for field in runtime_fields:
                try:
                    value = parse_finite(row, field)
                    if value is None or value <= 0:
                        raise ValueError(f"{field} must be positive")
                except ValueError as error:
                    extraction_numeric_errors.append(
                        f"row {row_index + 2}: {error}"
                    )
        _check(
            report,
            f"{method} benchmark descriptor records",
            "dimensions/dtypes/storage match implementation and actual row counts",
            len(descriptor_errors),
            not descriptor_errors,
            "; ".join(descriptor_errors[:3]) if descriptor_errors else None,
        )
        _check(
            report,
            f"{method} benchmark extraction runtimes",
            "finite and positive",
            len(extraction_numeric_errors),
            not extraction_numeric_errors,
            "; ".join(extraction_numeric_errors[:3]) if extraction_numeric_errors else None,
        )

        matching_rows = data.matching_rows
        pair_modes: list[tuple[tuple[str, str], str]] = []
        matching_errors: list[str] = []
        for row_index, row in enumerate(matching_rows):
            pair = _pair_id(row)
            mode = row.get("method", "").strip().lower()
            pair_modes.append((pair, mode))
            if (
                pair not in expected_pairs
                or row.get("category") != expected_pairs.get(pair)
                or Path(row.get("reference_image", "")).name != "1.png"
                or mode not in MATCHING_METHODS
            ):
                matching_errors.append(f"row {row_index + 2}: pair/method/category mismatch")
                continue
            try:
                if int(row["repetition_count"]) != EXPECTED_MATCH_REPETITIONS:
                    raise ValueError("repetition_count is not 10")
                if int(row["num_matches"]) < 0:
                    raise ValueError("negative num_matches")
                for field in (
                    "mean_matching_runtime_ms",
                    "median_matching_runtime_ms",
                    "std_matching_runtime_ms",
                    "p90_matching_runtime_ms",
                    "min_matching_runtime_ms",
                    "max_matching_runtime_ms",
                    "pairs_per_second",
                ):
                    value = parse_finite(row, field)
                    if value is None or value < 0 or (
                        field != "std_matching_runtime_ms" and value == 0
                    ):
                        raise ValueError(f"{field} is not valid")
            except (KeyError, ValueError) as error:
                matching_errors.append(f"row {row_index + 2}: {error}")
        expected_pair_modes = {
            (pair, mode) for pair in expected_pairs for mode in MATCHING_METHODS
        }
        actual_pair_modes = set(pair_modes)
        matching_counts = {
            mode: sum(item[1] == mode for item in pair_modes)
            for mode in MATCHING_METHODS
        }
        _check(
            report,
            f"{method} benchmark matching records",
            {"records": 400, "per_method": {"nn": 200, "mnn": 200}},
            {
                "records": len(matching_rows),
                "per_method": matching_counts,
            },
            len(matching_rows) == 400
            and actual_pair_modes == expected_pair_modes
            and len(pair_modes) == len(actual_pair_modes)
            and matching_counts == {"nn": 200, "mnn": 200}
            and not matching_errors,
            "; ".join(matching_errors[:3]) if matching_errors else None,
        )
        _check(
            report,
            f"{method} benchmark summary row counts",
            {"extraction": 3, "matching": 6},
            {
                "extraction": len(data.extraction_summary),
                "matching": len(data.matching_summary),
            },
            len(data.extraction_summary) == 3
            and len(data.matching_summary) == 6
            and {
                row.get("category") for row in data.extraction_summary
            } == set(SUMMARY_CATEGORIES)
            and {
                (row.get("category"), row.get("method", "").lower())
                for row in data.matching_summary
            }
            == {
                (category, mode)
                for category in SUMMARY_CATEGORIES
                for mode in MATCHING_METHODS
            },
        )

        benchmark_meta = data.benchmark_metadata
        counts = benchmark_meta.get("dataset_counts", {})
        meta_split = benchmark_meta.get("dataset_split")
        metadata_counts = {
            "sequence_count": counts.get("sequence_count"),
            "image_count": counts.get("image_count"),
            "pair_count": counts.get("pair_count"),
            "illumination_pair_count": counts.get("illumination_pair_count"),
            "viewpoint_pair_count": counts.get("viewpoint_pair_count"),
        }
        wanted_counts = {
            "sequence_count": 40,
            "image_count": 240,
            "pair_count": 200,
            "illumination_pair_count": 100,
            "viewpoint_pair_count": 100,
        }
        _check(
            report,
            f"{method} benchmark metadata split/counts",
            {"split": "test", **wanted_counts},
            {"split": meta_split, **metadata_counts},
            meta_split == "test" and metadata_counts == wanted_counts,
        )
        matching_meta = benchmark_meta.get("matching", {})
        benchmark_methods = (
            benchmark_meta.get("matching_methods")
            if method == "xfeat"
            else matching_meta.get("methods")
        )
        if method == "xfeat":
            warmup_images = benchmark_meta.get("warmup_image_count")
            match_warmups = benchmark_meta.get("warmup_matching_runs_per_method")
            repetitions = benchmark_meta.get("matching_repetition_count")
            metric = benchmark_meta.get("descriptor_distance_metric")
            device = benchmark_meta.get("execution_device")
            model_inference_documented = "model_inference" in benchmark_meta.get(
                "timing_methodology", {}
            )
        else:
            warmup_images = benchmark_meta.get("timing_methodology", {}).get(
                "warmup_image_count"
            )
            match_warmups = matching_meta.get("warmup_runs_per_method")
            repetitions = matching_meta.get("repetitions_per_pair")
            metric = matching_meta.get("descriptor_distance_metric")
            device = benchmark_meta.get("extractor", {}).get("execution_device")
            model_inference_documented = (
                method == "sift"
                and "Not applicable"
                in benchmark_meta.get("timing_methodology", {}).get(
                    "model_inference", ""
                )
            ) or method == "orb"
        _check(
            report,
            f"{method} benchmark timing/matching metadata",
            {
                "warmup_images": EXPECTED_WARMUP_IMAGES,
                "match_warmups_per_method": EXPECTED_MATCH_WARMUPS,
                "repetitions_per_pair": EXPECTED_MATCH_REPETITIONS,
                "metric": layout["metric"],
                "execution_device": "cuda" if method == "xfeat" else "cpu",
            },
            {
                "warmup_images": warmup_images,
                "match_warmups_per_method": match_warmups,
                "repetitions_per_pair": repetitions,
                "metric": metric,
                "execution_device": device,
            },
            warmup_images == EXPECTED_WARMUP_IMAGES
            and match_warmups == EXPECTED_MATCH_WARMUPS
            and repetitions == EXPECTED_MATCH_REPETITIONS
            and metric == layout["metric"]
            and [str(value).lower() for value in (benchmark_methods or [])]
            == ["nn", "mnn"]
            and device == ("cuda" if method == "xfeat" else "cpu")
            and model_inference_documented,
        )

        runtime_summary_errors = validate_runtime_summaries(data)
        _check(
            report,
            f"{method} benchmark summary calculations",
            "summary statistics match detailed extraction/per-pair records",
            len(runtime_summary_errors),
            not runtime_summary_errors,
            "; ".join(runtime_summary_errors[:3]) if runtime_summary_errors else None,
        )
        method_report.update({
            "evaluation_records": len(eval_rows),
            "evaluation_unique_pairs": len(eval_pairs),
            "evaluation_modes": eval_modes,
            "extraction_records": len(extraction_rows),
            "unique_images": len(image_set),
            "matching_records": len(matching_rows),
            "matching_modes": matching_counts,
            "descriptor_dimension": layout["dimension"],
            "descriptor_dtype": layout["dtype"],
            "descriptor_metric": layout["metric"],
        })

        if method == "xfeat":
            if not benchmark_meta.get("model_revision") and not benchmark_meta.get(
                "weights_sha256"
            ):
                report["warnings"].append(
                    "XFeat checkpoint provenance is not pinned in metadata "
                    "(no model revision or weights checksum)."
                )
        environment = benchmark_meta.get("environment", {})
        if method == "xfeat":
            has_python = bool(benchmark_meta.get("python_version"))
            has_opencv = bool(benchmark_meta.get("opencv_version"))
            has_numpy = bool(benchmark_meta.get("numpy_version"))
            has_platform = bool(benchmark_meta.get("platform"))
        else:
            has_python = bool(environment.get("python_version"))
            has_opencv = bool(environment.get("opencv_version"))
            has_numpy = bool(environment.get("numpy_version"))
            has_platform = bool(environment.get("platform"))
        if not (has_python and has_opencv and has_numpy):
            report["warnings"].append(
                f"{method} benchmark metadata is missing one or more software versions."
            )
        if not has_platform:
            report["warnings"].append(
                f"{method} benchmark metadata does not record the platform string."
            )

    report["warnings"].append(
        "Method metadata does not record a project source commit or dataset "
        "manifest checksum."
    )
    for method in METHODS[1:]:
        _check(
            report,
            f"{method} evaluation identities match XFeat",
            200,
            len(method_pair_sets[method].intersection(method_pair_sets["xfeat"])),
            method_pair_sets[method] == method_pair_sets["xfeat"],
        )
        _check(
            report,
            f"{method} extraction image identities match XFeat",
            240,
            len(method_image_sets[method].intersection(method_image_sets["xfeat"])),
            method_image_sets[method] == method_image_sets["xfeat"],
        )

    report["status"] = "passed" if not report["errors"] else "failed"
    report["input_scope"] = "persisted test-split results only; no experiments run"
    return report


def validate_runtime_summaries(data: MethodInputs) -> list[str]:
    """Compare saved extraction/matching summary statistics to detailed CSVs."""
    errors: list[str] = []

    extraction_fields = [
        field for field in data.extraction_rows[0]
        if field.endswith("_runtime_ms")
        and field not in ("disk_loading_runtime_ms", "preprocessing_runtime_ms")
    ]
    for summary in data.extraction_summary:
        category = summary.get("category")
        group = [
            row for row in data.extraction_rows
            if category == "overall" or row.get("category") == category
        ]
        if int(summary.get("num_images", -1)) != len(group):
            errors.append(f"extraction {category}: num_images mismatch")
        for runtime_field in extraction_fields:
            values = [float(row[runtime_field]) for row in group]
            stats = runtime_statistics_ms(values)
            prefix = runtime_field.removesuffix("_runtime_ms")
            for stat_name, source_name in (
                ("mean", "mean"),
                ("median", "median"),
                ("std", "std"),
                ("p90", "p90"),
                ("min", "min"),
                ("max", "max"),
                ("rate", "rate"),
            ):
                saved_field = (
                    f"{prefix}_images_per_second"
                    if stat_name == "rate"
                    else f"{stat_name}_{runtime_field}"
                )
                if saved_field not in summary:
                    continue
                if not math.isclose(
                    float(summary[saved_field]),
                    stats[source_name],
                    rel_tol=1e-8,
                    abs_tol=1e-9,
                ):
                    errors.append(f"extraction {category}: {saved_field} mismatch")

    for summary in data.matching_summary:
        category = summary.get("category")
        mode = summary.get("method")
        group = [
            row for row in data.matching_rows
            if row.get("method") == mode
            and (category == "overall" or row.get("category") == category)
        ]
        if int(summary.get("num_pairs", -1)) != len(group):
            errors.append(f"matching {category}/{mode}: num_pairs mismatch")
        if int(summary.get("repetition_count", -1)) != EXPECTED_MATCH_REPETITIONS:
            errors.append(f"matching {category}/{mode}: repetitions mismatch")
        stats = runtime_statistics_ms(
            [float(row["mean_matching_runtime_ms"]) for row in group]
        )
        for stat_name, source_name in (
            ("mean", "mean"),
            ("median", "median"),
            ("std", "std"),
            ("p90", "p90"),
            ("min", "min"),
            ("max", "max"),
            ("rate", "rate"),
        ):
            saved_field = (
                "pairs_per_second"
                if stat_name == "rate"
                else f"{stat_name}_matching_runtime_ms"
            )
            if saved_field not in summary:
                continue
            if not math.isclose(
                float(summary[saved_field]),
                stats[source_name],
                rel_tol=1e-8,
                abs_tol=1e-9,
            ):
                errors.append(f"matching {category}/{mode}: {saved_field} mismatch")
    return errors


def add_evaluation_summary_check(
    report: dict[str, Any],
    inputs: dict[str, MethodInputs],
) -> None:
    """Cross-check pooled/mean precision and counts against detailed rows."""
    for method, data in inputs.items():
        errors: list[str] = []
        summary_index = {
            (row.get("category"), row.get("method", "").lower()): row
            for row in data.evaluation_summary
        }
        for category in SUMMARY_CATEGORIES:
            for mode in MATCHING_METHODS:
                group = [
                    row for row in data.evaluation_rows
                    if row.get("method", "").lower() == mode
                    and (
                        category == "overall"
                        or row.get("category") == category
                    )
                ]
                saved = summary_index.get((category, mode))
                if saved is None:
                    errors.append(f"missing summary row {category}/{mode}")
                    continue
                precision = correspondence_precision(group)
                total_matches = precision["total_matches"]
                total_correct = precision["total_correct"]
                total_inliers = sum(
                    int(row["num_ransac_inliers"]) for row in group
                )
                total_ransac_tp = sum(int(row["ransac_gt_tp"]) for row in group)
                estimated = [
                    row for row in group
                    if parse_bool(row["homography_estimated"], "homography_estimated")
                ]
                evaluable = [
                    row for row in group
                    if parse_bool(row["homography_evaluable"], "homography_evaluable")
                ]
                expected_values = {
                    "num_pairs": len(group),
                    "total_matches": total_matches,
                    "total_correct": total_correct,
                    "homography_estimated_count": len(estimated),
                    "homography_evaluable_count": len(evaluable),
                    "estimated_horizon_crossing_count": sum(
                        row.get("estimated_has_horizon_crossing", "").lower()
                        == "true"
                        for row in evaluable
                    ),
                }
                for field, expected in expected_values.items():
                    if int(saved[field]) != expected:
                        errors.append(f"{category}/{mode}: {field} mismatch")
                ratio_values = {
                    "homography_estimation_rate": (
                        len(estimated) / len(group) if group else 0.0
                    ),
                    "homography_evaluation_rate": (
                        len(evaluable) / len(group) if group else 0.0
                    ),
                    "mean_ransac_inlier_ratio": (
                        float(np.mean([
                            float(row["ransac_inlier_ratio"]) for row in group
                        ]))
                        if group else 0.0
                    ),
                    "pooled_ransac_gt_precision": (
                        total_ransac_tp / total_inliers if total_inliers else 0.0
                    ),
                    "pooled_correct_match_retention": (
                        total_ransac_tp / total_correct if total_correct else 0.0
                    ),
                }
                for field, expected in ratio_values.items():
                    if not math.isclose(
                        float(saved[field]),
                        expected,
                        rel_tol=1e-8,
                        abs_tol=1e-9,
                    ):
                        errors.append(f"{category}/{mode}: {field} mismatch")
                for field, expected in (
                    ("micro_matching_precision", precision["pooled_precision"]),
                    ("mean_pair_precision", precision["mean_pair_precision"]),
                ):
                    if not math.isclose(
                        float(saved[field]),
                        expected,
                        rel_tol=1e-8,
                        abs_tol=1e-9,
                    ):
                        errors.append(f"{category}/{mode}: {field} mismatch")
                geometry_summary_fields = {
                    "mean_corner_error": "mean_corner_error",
                    "mean_max_corner_error": "max_corner_error",
                    "mean_center_error": "center_error",
                    "mean_pair_mean_grid_error": "mean_grid_error",
                    "mean_pair_median_grid_error": "median_grid_error",
                    "mean_pair_p90_grid_error": "p90_grid_error",
                    "mean_pair_max_grid_error": "max_grid_error",
                    "mean_valid_grid_ratio": "valid_grid_ratio",
                    "mean_gt_denominator_ratio": "gt_denominator_ratio",
                    "mean_estimated_denominator_ratio":
                        "estimated_denominator_ratio",
                }
                for summary_field, pair_field in geometry_summary_fields.items():
                    available = [
                        float(row[pair_field])
                        for row in evaluable
                        if row.get(pair_field, "").strip().lower()
                        not in ("", "nan", "none", "null")
                    ]
                    expected = (
                        float(np.mean(available)) if available else None
                    )
                    try:
                        saved_value = parse_finite(
                            saved,
                            summary_field,
                            allow_missing=True,
                        )
                    except ValueError:
                        saved_value = None
                        errors.append(
                            f"{category}/{mode}: invalid {summary_field}"
                        )
                    if expected is None:
                        if saved_value is not None:
                            errors.append(
                                f"{category}/{mode}: unexpected {summary_field}"
                            )
                    elif saved_value is None or not math.isclose(
                        saved_value,
                        expected,
                        rel_tol=1e-8,
                        abs_tol=1e-9,
                    ):
                        errors.append(f"{category}/{mode}: {summary_field} mismatch")
        _check(
            report,
            f"{method} evaluation summary calculations",
            "counts, pooled precision, and mean per-pair precision match details",
            len(errors),
            not errors,
            "; ".join(errors[:3]) if errors else None,
        )
    report["status"] = "passed" if not report["errors"] else "failed"
