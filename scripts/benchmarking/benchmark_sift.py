"""Benchmark SIFT extraction and descriptor matching on HPatches dev."""

import csv
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from scripts.matching.evaluate_xfeat_dataset import (
    GT_REPROJECTION_THRESHOLD,
    MATCHING_METHODS,
    RANDOM_SEED,
    RANSAC_CONFIDENCE,
    RANSAC_MAX_ITERATIONS,
    RANSAC_REPROJECTION_THRESHOLD,
    load_manifest,
)
from scripts.matching.feature_matching import match_features
from scripts.sift.feature_extraction_sift import (
    SIFT_DESCRIPTOR_DIMENSION,
    SIFTExtractor,
)


DATASET_DIR = Path("data/hpatches")
OUTPUT_DIR = Path("results/benchmarking/sift/dev")
XFEAT_OUTPUT_ROOT = Path("results/benchmarking/xfeat")

MAX_FEATURES = 500
WARMUP_IMAGE_COUNT = 5
WARMUP_MATCH_RUNS = 2
MATCH_REPETITIONS = 10
EXPECTED_IMAGE_COUNT = 60
EXPECTED_PAIR_COUNT = 50


def unique_images(records: list[dict]) -> list[dict]:
    image_map: dict[Path, dict] = {}
    for record in records:
        for field in ("reference_image", "target_image"):
            path = record[field]
            if path not in image_map:
                image_map[path] = {
                    "path": path,
                    "sequence": record["sequence"],
                    "category": record["category"],
                }
    return list(image_map.values())


def timing_statistics(values_ms: list[float]) -> dict:
    values = np.asarray(values_ms, dtype=np.float64)
    if len(values) == 0 or not np.all(np.isfinite(values)):
        raise ValueError("Runtime values must be non-empty and finite")
    if np.any(values <= 0):
        raise ValueError("Runtime values must be positive")

    mean_ms = float(np.mean(values))
    return {
        "mean_ms": mean_ms,
        "median_ms": float(np.median(values)),
        "std_ms": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "p90_ms": float(np.percentile(values, 90)),
        "min_ms": float(np.min(values)),
        "max_ms": float(np.max(values)),
        "rate_per_second": 1000.0 / mean_ms,
    }


def load_grayscale_image(image_path: Path) -> np.ndarray:
    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f"Could not read image: {image_path}")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)


def validate_features(features: dict, image_path: Path) -> None:
    keypoints = features["keypoints"]
    descriptors = features["descriptors"]
    scores = features["scores"]

    if keypoints.ndim != 2 or keypoints.shape[1] != 2:
        raise ValueError(f"Invalid keypoint shape for {image_path}")
    if descriptors.shape != (len(keypoints), SIFT_DESCRIPTOR_DIMENSION):
        raise ValueError(f"Invalid descriptor shape for {image_path}")
    if scores.shape != (len(keypoints),):
        raise ValueError(f"Invalid score shape for {image_path}")
    if len(keypoints) > MAX_FEATURES:
        raise ValueError(f"SIFT exceeded the {MAX_FEATURES}-keypoint limit")
    if any(
        array.dtype != np.float32
        for array in (keypoints, descriptors, scores)
    ):
        raise ValueError(f"SIFT features must be float32 for {image_path}")


def extract_benchmark(
    extractor: SIFTExtractor,
    images: list[dict],
) -> tuple[list[dict], dict[Path, dict]]:
    if len(images) != EXPECTED_IMAGE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_IMAGE_COUNT} unique dev images, found "
            f"{len(images)}"
        )

    warmup_count = min(WARMUP_IMAGE_COUNT, len(images))
    print(f"Running {warmup_count} SIFT warm-up images...")
    for metadata in images[:warmup_count]:
        gray = load_grayscale_image(metadata["path"])
        extractor.extract_from_grayscale(gray)

    rows = []
    feature_cache = {}
    for index, metadata in enumerate(images, start=1):
        image_path = metadata["path"]
        print(f"Benchmarking extraction [{index}/{len(images)}]: {image_path}")

        disk_start = time.perf_counter()
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        disk_elapsed = time.perf_counter() - disk_start
        if image_bgr is None:
            raise ValueError(f"Could not read image: {image_path}")

        preprocessing_start = time.perf_counter()
        image_gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        preprocessing_elapsed = time.perf_counter() - preprocessing_start

        extraction_start = time.perf_counter()
        features = extractor.extract_from_grayscale(image_gray)
        extraction_elapsed = time.perf_counter() - extraction_start
        validate_features(features, image_path)

        descriptors = features["descriptors"]
        feature_cache[image_path] = features
        rows.append({
            "sequence": metadata["sequence"],
            "category": metadata["category"],
            "image_filename": image_path.name,
            "image_relative_path": image_path.relative_to(
                DATASET_DIR
            ).as_posix(),
            "keypoint_count": len(features["keypoints"]),
            "descriptor_rows": descriptors.shape[0],
            "descriptor_columns": descriptors.shape[1],
            "descriptor_shape": (
                f"{descriptors.shape[0]}x{descriptors.shape[1]}"
            ),
            "descriptor_dtype": str(descriptors.dtype),
            "descriptor_storage_bytes": int(descriptors.nbytes),
            "bytes_per_descriptor": int(
                descriptors.shape[1] * descriptors.dtype.itemsize
            ),
            "disk_loading_runtime_ms": disk_elapsed * 1000.0,
            "preprocessing_runtime_ms": preprocessing_elapsed * 1000.0,
            "feature_extraction_runtime_ms": extraction_elapsed * 1000.0,
            "execution_device": "cpu",
        })

    return rows, feature_cache


def benchmark_matching(
    records: list[dict],
    feature_cache: dict[Path, dict],
) -> list[dict]:
    if len(records) != EXPECTED_PAIR_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_PAIR_COUNT} dev pairs, found {len(records)}"
        )

    first_pair = records[0]
    features1 = feature_cache[first_pair["reference_image"]]
    features2 = feature_cache[first_pair["target_image"]]
    for method in MATCHING_METHODS:
        for _ in range(WARMUP_MATCH_RUNS):
            match_features(
                features1,
                features2,
                method=method,
                norm_type=cv2.NORM_L2,
            )

    rows = []
    for pair_index, record in enumerate(records, start=1):
        print(
            f"Benchmarking matching [{pair_index}/{len(records)}]: "
            f"{record['sequence']}/{record['target_image'].name}"
        )
        features1 = feature_cache[record["reference_image"]]
        features2 = feature_cache[record["target_image"]]
        for method in MATCHING_METHODS:
            runtimes_ms = []
            matches = []
            for _ in range(MATCH_REPETITIONS):
                start = time.perf_counter()
                matches = match_features(
                    features1,
                    features2,
                    method=method,
                    norm_type=cv2.NORM_L2,
                )
                runtimes_ms.append((time.perf_counter() - start) * 1000.0)

            stats = timing_statistics(runtimes_ms)
            rows.append({
                "sequence": record["sequence"],
                "category": record["category"],
                "reference_image": record["reference_image"].name,
                "target_image": record["target_image"].name,
                "method": method,
                "num_matches": len(matches),
                "repetition_count": MATCH_REPETITIONS,
                "mean_matching_runtime_ms": stats["mean_ms"],
                "median_matching_runtime_ms": stats["median_ms"],
                "std_matching_runtime_ms": stats["std_ms"],
                "p90_matching_runtime_ms": stats["p90_ms"],
                "min_matching_runtime_ms": stats["min_ms"],
                "max_matching_runtime_ms": stats["max_ms"],
                "pairs_per_second": stats["rate_per_second"],
            })
    return rows


def summarize_extraction(rows: list[dict]) -> list[dict]:
    summaries = []
    for category in ("illumination", "viewpoint", "overall"):
        group = rows if category == "overall" else [
            row for row in rows if row["category"] == category
        ]
        stats = timing_statistics([
            float(row["feature_extraction_runtime_ms"])
            for row in group
        ])
        summaries.append({
            "category": category,
            "num_images": len(group),
            "mean_feature_extraction_runtime_ms": stats["mean_ms"],
            "median_feature_extraction_runtime_ms": stats["median_ms"],
            "std_feature_extraction_runtime_ms": stats["std_ms"],
            "p90_feature_extraction_runtime_ms": stats["p90_ms"],
            "min_feature_extraction_runtime_ms": stats["min_ms"],
            "max_feature_extraction_runtime_ms": stats["max_ms"],
            "feature_extraction_images_per_second": stats["rate_per_second"],
            "total_keypoints": sum(int(row["keypoint_count"]) for row in group),
            "mean_keypoint_count": float(np.mean([
                int(row["keypoint_count"]) for row in group
            ])),
            "total_descriptor_storage_bytes": sum(
                int(row["descriptor_storage_bytes"]) for row in group
            ),
            "mean_descriptor_storage_bytes": float(np.mean([
                int(row["descriptor_storage_bytes"]) for row in group
            ])),
        })
    return summaries


def summarize_matching(rows: list[dict]) -> list[dict]:
    summaries = []
    for method in MATCHING_METHODS:
        for category in ("illumination", "viewpoint", "overall"):
            group = [
                row for row in rows
                if row["method"] == method
                and (category == "overall" or row["category"] == category)
            ]
            stats = timing_statistics([
                float(row["mean_matching_runtime_ms"]) for row in group
            ])
            summaries.append({
                "category": category,
                "method": method,
                "num_pairs": len(group),
                "mean_matching_runtime_ms": stats["mean_ms"],
                "median_matching_runtime_ms": stats["median_ms"],
                "std_matching_runtime_ms": stats["std_ms"],
                "p90_matching_runtime_ms": stats["p90_ms"],
                "min_matching_runtime_ms": stats["min_ms"],
                "max_matching_runtime_ms": stats["max_ms"],
                "pairs_per_second": stats["rate_per_second"],
                "repetition_count": MATCH_REPETITIONS,
            })
    return summaries


def build_metadata(records: list[dict], images: list[dict]) -> dict:
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_split": "dev",
        "dataset_counts": {
            "sequence_count": len({
                record["sequence"] for record in records
            }),
            "image_count": len(images),
            "pair_count": len(records),
            "illumination_pair_count": sum(
                record["category"] == "illumination" for record in records
            ),
            "viewpoint_pair_count": sum(
                record["category"] == "viewpoint" for record in records
            ),
        },
        "extractor": {
            "name": "OpenCV SIFT",
            "maximum_keypoints": MAX_FEATURES,
            "descriptor_dimension": SIFT_DESCRIPTOR_DIMENSION,
            "descriptor_dtype": "float32",
            "nfeatures": MAX_FEATURES,
            "other_opencv_sift_parameters": "OpenCV defaults",
            "execution_device": "cpu",
        },
        "matching": {
            "methods": list(MATCHING_METHODS),
            "descriptor_distance_metric": "L2",
            "warmup_runs_per_method": WARMUP_MATCH_RUNS,
            "repetitions_per_pair": MATCH_REPETITIONS,
            "timing_device": "cpu",
        },
        "timing_methodology": {
            "warmup_image_count": WARMUP_IMAGE_COUNT,
            "disk_loading": "cv2.imread timed separately",
            "preprocessing": (
                "BGR-to-grayscale conversion timed separately; no resize/crop"
            ),
            "feature_extraction": (
                "SIFT detectAndCompute plus keypoint, descriptor, and score "
                "array preparation; image loading and preprocessing excluded"
            ),
            "model_inference": (
                "Not applicable; SIFT is a classical CPU detector, not a model"
            ),
            "matching": (
                "match_features NN/MNN calls timed on CPU with perf_counter"
            ),
            "descriptor_storage": (
                "NumPy descriptor-array nbytes; excludes keypoints, scores, "
                "and object overhead"
            ),
        },
        "evaluation_settings": {
            "ground_truth_correctness_threshold_px": (
                GT_REPROJECTION_THRESHOLD
            ),
            "ground_truth_correctness_operator": "<",
            "ransac_method": "cv2.RANSAC",
            "ransac_reprojection_threshold_px": (
                RANSAC_REPROJECTION_THRESHOLD
            ),
            "ransac_max_iterations": RANSAC_MAX_ITERATIONS,
            "ransac_confidence": RANSAC_CONFIDENCE,
            "opencv_rng_seed": RANDOM_SEED,
        },
        "environment": {
            "python_version": platform.python_version(),
            "python_executable": sys.executable,
            "platform": platform.platform(),
            "cpu_processor": platform.processor(),
            "cpu_machine": platform.machine(),
            "opencv_version": cv2.__version__,
            "numpy_version": np.__version__,
        },
        "output_directory": str(OUTPUT_DIR),
    }


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No records available for {path}")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def validate_outputs(
    records: list[dict],
    images: list[dict],
    extraction_rows: list[dict],
    extraction_summary: list[dict],
    matching_rows: list[dict],
    matching_summary: list[dict],
    metadata: dict,
) -> None:
    expected_image_paths = {
        image["path"].relative_to(DATASET_DIR).as_posix()
        for image in images
    }
    image_paths = [row["image_relative_path"] for row in extraction_rows]
    if (
        len(extraction_rows) != EXPECTED_IMAGE_COUNT
        or len(set(image_paths)) != EXPECTED_IMAGE_COUNT
        or set(image_paths) != expected_image_paths
    ):
        raise RuntimeError("Extraction records are missing, duplicated, or unexpected")

    for row in extraction_rows:
        keypoint_count = int(row["keypoint_count"])
        descriptor_rows = int(row["descriptor_rows"])
        descriptor_columns = int(row["descriptor_columns"])
        if (
            not 0 <= keypoint_count <= MAX_FEATURES
            or descriptor_rows != keypoint_count
            or descriptor_columns != SIFT_DESCRIPTOR_DIMENSION
            or row["descriptor_shape"]
            != f"{descriptor_rows}x{descriptor_columns}"
            or row["descriptor_dtype"] != "float32"
            or int(row["descriptor_storage_bytes"])
            != descriptor_rows * descriptor_columns * 4
        ):
            raise RuntimeError(
                f"Invalid SIFT feature metadata for {row['image_relative_path']}"
            )
        for field in (
            "disk_loading_runtime_ms",
            "preprocessing_runtime_ms",
            "feature_extraction_runtime_ms",
        ):
            value = float(row[field])
            if not np.isfinite(value) or value <= 0:
                raise RuntimeError(
                    f"Invalid runtime in {row['image_relative_path']}: {field}"
                )

    expected_pairs = {
        (record["sequence"], record["target_image"].name)
        for record in records
    }
    pair_sets = {}
    for method in MATCHING_METHODS:
        method_rows = [row for row in matching_rows if row["method"] == method]
        method_pairs = {
            (row["sequence"], row["target_image"])
            for row in method_rows
        }
        if len(method_rows) != EXPECTED_PAIR_COUNT or method_pairs != expected_pairs:
            raise RuntimeError(
                f"{method.upper()} records are missing or duplicate pairs"
            )
        pair_sets[method] = method_pairs
        for row in method_rows:
            if int(row["repetition_count"]) != MATCH_REPETITIONS:
                raise RuntimeError("Matching repetition count mismatch")
            for field in (
                "mean_matching_runtime_ms",
                "median_matching_runtime_ms",
                "std_matching_runtime_ms",
                "p90_matching_runtime_ms",
                "min_matching_runtime_ms",
                "max_matching_runtime_ms",
            ):
                value = float(row[field])
                if not np.isfinite(value) or value <= 0:
                    raise RuntimeError(
                        f"Invalid matching runtime in {row['sequence']}/"
                        f"{row['target_image']} ({method})"
                    )
    if pair_sets["nn"] != pair_sets["mnn"]:
        raise RuntimeError("NN and MNN pair sets do not match")
    if (
        len(extraction_summary) != 3
        or {row["category"] for row in extraction_summary}
        != {"illumination", "viewpoint", "overall"}
    ):
        raise RuntimeError("SIFT extraction summary has missing categories")
    for summary in extraction_summary:
        category = summary["category"]
        group = extraction_rows if category == "overall" else [
            row for row in extraction_rows if row["category"] == category
        ]
        if int(summary["num_images"]) != len(group):
            raise RuntimeError("SIFT extraction summary image count mismatch")
        stats = timing_statistics([
            float(row["feature_extraction_runtime_ms"])
            for row in group
        ])
        expected_stats = {
            "mean_feature_extraction_runtime_ms": stats["mean_ms"],
            "median_feature_extraction_runtime_ms": stats["median_ms"],
            "std_feature_extraction_runtime_ms": stats["std_ms"],
            "p90_feature_extraction_runtime_ms": stats["p90_ms"],
            "min_feature_extraction_runtime_ms": stats["min_ms"],
            "max_feature_extraction_runtime_ms": stats["max_ms"],
            "feature_extraction_images_per_second": stats["rate_per_second"],
            "total_keypoints": sum(
                int(row["keypoint_count"]) for row in group
            ),
            "total_descriptor_storage_bytes": sum(
                int(row["descriptor_storage_bytes"]) for row in group
            ),
        }
        for field, expected_value in expected_stats.items():
            if not np.isclose(
                float(summary[field]),
                expected_value,
                rtol=1e-9,
            ):
                raise RuntimeError(
                    f"SIFT extraction summary mismatch: {category}/{field}"
                )

    expected_summary_ids = {
        (category, method)
        for category in ("illumination", "viewpoint", "overall")
        for method in MATCHING_METHODS
    }
    if (
        len(matching_summary) != 6
        or {
            (row["category"], row["method"])
            for row in matching_summary
        } != expected_summary_ids
    ):
        raise RuntimeError("SIFT benchmark summaries have unexpected row counts")
    for summary in matching_summary:
        category = summary["category"]
        method = summary["method"]
        group = [
            row for row in matching_rows
            if row["method"] == method
            and (category == "overall" or row["category"] == category)
        ]
        if int(summary["num_pairs"]) != len(group):
            raise RuntimeError("SIFT matching summary pair count mismatch")
        stats = timing_statistics([
            float(row["mean_matching_runtime_ms"])
            for row in group
        ])
        expected_stats = {
            "mean_matching_runtime_ms": stats["mean_ms"],
            "median_matching_runtime_ms": stats["median_ms"],
            "std_matching_runtime_ms": stats["std_ms"],
            "p90_matching_runtime_ms": stats["p90_ms"],
            "min_matching_runtime_ms": stats["min_ms"],
            "max_matching_runtime_ms": stats["max_ms"],
            "pairs_per_second": stats["rate_per_second"],
            "repetition_count": MATCH_REPETITIONS,
        }
        for field, expected_value in expected_stats.items():
            if not np.isclose(
                float(summary[field]),
                expected_value,
                rtol=1e-9,
            ):
                raise RuntimeError(
                    f"SIFT matching summary mismatch: {category}/{method}/{field}"
                )

    expected_counts = {
        "sequence_count": 10,
        "image_count": EXPECTED_IMAGE_COUNT,
        "pair_count": EXPECTED_PAIR_COUNT,
        "illumination_pair_count": 25,
        "viewpoint_pair_count": 25,
    }
    if metadata["dataset_split"] != "dev":
        raise RuntimeError("SIFT benchmark metadata has the wrong split")
    if metadata["dataset_counts"] != expected_counts:
        raise RuntimeError("SIFT benchmark metadata counts are incorrect")
    if metadata["extractor"]["maximum_keypoints"] != MAX_FEATURES:
        raise RuntimeError("SIFT benchmark metadata keypoint limit is incorrect")
    if metadata["matching"]["methods"] != list(MATCHING_METHODS):
        raise RuntimeError("SIFT benchmark metadata matching methods are incorrect")


def main() -> None:
    output_dir = OUTPUT_DIR.resolve()
    xfeat_output_root = XFEAT_OUTPUT_ROOT.resolve()
    if output_dir == xfeat_output_root or xfeat_output_root in output_dir.parents:
        raise RuntimeError("SIFT benchmark outputs must remain separate from XFeat")

    cv2.setRNGSeed(RANDOM_SEED)
    records = load_manifest("dev")
    images = unique_images(records)
    extractor = SIFTExtractor(max_features=MAX_FEATURES)
    extraction_rows, feature_cache = extract_benchmark(extractor, images)
    matching_rows = benchmark_matching(records, feature_cache)
    extraction_summary = summarize_extraction(extraction_rows)
    matching_summary = summarize_matching(matching_rows)
    metadata = build_metadata(records, images)

    validate_outputs(
        records,
        images,
        extraction_rows,
        extraction_summary,
        matching_rows,
        matching_summary,
        metadata,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    save_csv(output_dir / "sift_extraction_per_image.csv", extraction_rows)
    save_csv(output_dir / "sift_extraction_summary.csv", extraction_summary)
    save_csv(output_dir / "sift_matching_per_pair.csv", matching_rows)
    save_csv(output_dir / "sift_matching_summary.csv", matching_summary)
    with (output_dir / "sift_benchmark_metadata.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=2)
    print(
        "Validation passed: 60 extraction images and 100 matching rows "
        "for development."
    )


if __name__ == "__main__":
    main()
