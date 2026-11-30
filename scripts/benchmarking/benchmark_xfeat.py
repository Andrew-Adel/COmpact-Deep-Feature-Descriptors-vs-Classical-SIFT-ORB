#!/usr/bin/env python3
"""Benchmark XFeat feature extraction and matching on an HPatches split."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from scripts.matching.feature_matching import match_features
from scripts.xfeat.feature_extraction_xfeat import XFeatExtractor


DATASET_DIR = REPOSITORY_ROOT / "data" / "hpatches"
MANIFEST_PATH = DATASET_DIR / "manifest.csv"
OUTPUT_DIR = REPOSITORY_ROOT / "results" / "benchmarking" / "xfeat"

TOP_K = 500
WARMUP_IMAGE_COUNT = 5
WARMUP_MATCH_RUNS = 2
MATCH_REPETITIONS = 10
MATCHING_METHODS = ("nn", "mnn")

EXPECTED_SPLIT_COUNTS = {
    "dev": {
        "sequences": 10,
        "images": 60,
        "pairs": 50,
        "illumination_sequences": 5,
        "viewpoint_sequences": 5,
        "illumination_pairs": 25,
        "viewpoint_pairs": 25,
    },
    "test": {
        "sequences": 40,
        "images": 240,
        "pairs": 200,
        "illumination_sequences": 20,
        "viewpoint_sequences": 20,
        "illumination_pairs": 100,
        "viewpoint_pairs": 100,
    },
}


def load_manifest(split: str) -> list[dict]:
    """Load and validate image-pair records for the requested split."""
    if split not in EXPECTED_SPLIT_COUNTS:
        raise ValueError(f"Unsupported split {split!r}; use 'dev' or 'test'.")
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {MANIFEST_PATH}")

    with MANIFEST_PATH.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {
            "split",
            "category",
            "sequence",
            "reference_image",
            "target_image",
            "homography",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
        records = [row for row in reader if row["split"] == split]

    expected = EXPECTED_SPLIT_COUNTS[split]
    if len(records) != expected["pairs"]:
        raise ValueError(
            f"Expected {expected['pairs']} {split} pairs, found {len(records)}"
        )

    for record in records:
        if record["category"] not in ("illumination", "viewpoint"):
            raise ValueError(f"Unexpected category: {record['category']}")
        sequence_dir = (
            DATASET_DIR / split / record["sequence"]
        ).resolve()
        for field in ("reference_image", "target_image", "homography"):
            resolved = (DATASET_DIR / record[field]).resolve()
            try:
                resolved.relative_to(sequence_dir)
            except ValueError as error:
                raise ValueError(
                    f"Manifest {field} for {split}/{record['sequence']} "
                    f"resolves outside its sequence directory: {resolved}"
                ) from error
            if not resolved.is_file():
                raise FileNotFoundError(
                    f"Manifest file missing for {field}: {resolved}"
                )
            record[field] = resolved

    pair_ids = {
        (row["sequence"], row["reference_image"], row["target_image"])
        for row in records
    }
    if len(records) != len(pair_ids):
        raise ValueError(f"Manifest contains duplicate {split} pair records")

    sequences_by_category: dict[str, str] = {}
    records_by_sequence: dict[str, list[dict]] = {}
    category_pair_counts = {"illumination": 0, "viewpoint": 0}
    for record in records:
        category = record["category"]
        sequence = record["sequence"]
        category_pair_counts[category] += 1
        previous_category = sequences_by_category.setdefault(
            sequence,
            category,
        )
        if previous_category != category:
            raise ValueError(
                f"Sequence {sequence!r} has inconsistent categories"
            )
        records_by_sequence.setdefault(sequence, []).append(record)

    if len(sequences_by_category) != expected["sequences"]:
        raise ValueError(
            f"Expected {expected['sequences']} {split} sequences, found "
            f"{len(sequences_by_category)}"
        )
    for category in ("illumination", "viewpoint"):
        expected_sequences = expected[f"{category}_sequences"]
        actual_sequences = sum(
            sequence_category == category
            for sequence_category in sequences_by_category.values()
        )
        if actual_sequences != expected_sequences:
            raise ValueError(
                f"Expected {expected_sequences} {split} {category} sequences, "
                f"found {actual_sequences}"
            )
        expected_pairs = expected[f"{category}_pairs"]
        if category_pair_counts[category] != expected_pairs:
            raise ValueError(
                f"Expected {expected_pairs} {split} {category} pairs, "
                f"found {category_pair_counts[category]}"
            )

    for sequence, sequence_records in records_by_sequence.items():
        target_names = {
            record["target_image"].name for record in sequence_records
        }
        reference_paths = {
            record["reference_image"] for record in sequence_records
        }
        homography_names = {
            record["homography"].name for record in sequence_records
        }
        if (
            len(sequence_records) != 5
            or target_names != {f"{index}.png" for index in range(2, 7)}
            or homography_names != {f"H_1_{index}" for index in range(2, 7)}
            or len(reference_paths) != 1
            or next(iter(reference_paths)).name != "1.png"
        ):
            raise ValueError(
                f"Sequence {sequence!r} does not contain the expected "
                "reference and five target/homography pairs"
            )

    unique_paths = {
        record[field]
        for record in records
        for field in ("reference_image", "target_image")
    }
    if len(unique_paths) != expected["images"]:
        raise ValueError(
            f"Expected {expected['images']} unique {split} images, "
            f"found {len(unique_paths)}"
        )

    return records


def unique_images(records: Iterable[dict]) -> list[dict]:
    """Build an ordered list of unique image metadata for a split."""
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


def synchronize_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def validate_features(features: dict, image_path: Path) -> None:
    keypoints = features["keypoints"]
    descriptors = features["descriptors"]
    scores = features["scores"]

    if keypoints.ndim != 2 or keypoints.shape[1] != 2:
        raise ValueError(f"Invalid keypoint shape for {image_path}: {keypoints.shape}")
    if descriptors.ndim != 2 or descriptors.shape[1] != 64:
        raise ValueError(f"Invalid descriptor shape for {image_path}: {descriptors.shape}")
    if scores.ndim != 1:
        raise ValueError(f"Invalid score shape for {image_path}: {scores.shape}")
    if not 0 <= len(keypoints) <= TOP_K:
        raise ValueError(
            f"Keypoint count for {image_path} must be between 0 and {TOP_K}; "
            f"found {len(keypoints)}"
        )
    if descriptors.shape[0] != len(keypoints) or len(keypoints) != len(scores):
        raise ValueError(f"Feature count mismatch for {image_path}")
    if descriptors.shape[1] != 64:
        raise ValueError(
            f"Expected 64 descriptor columns for {image_path}; "
            f"found {descriptors.shape[1]}"
        )
    if keypoints.dtype != np.float32:
        raise ValueError(f"Invalid keypoint dtype for {image_path}: {keypoints.dtype}")
    if descriptors.dtype != np.float32:
        raise ValueError(f"Invalid descriptor dtype for {image_path}: {descriptors.dtype}")
    if scores.dtype != np.float32:
        raise ValueError(f"Invalid score dtype for {image_path}: {scores.dtype}")


def extract_benchmark(
    extractor: XFeatExtractor,
    image_metadata: list[dict],
    split: str,
) -> tuple[list[dict], dict[Path, dict], torch.device]:
    """Warm up XFeat, then extract and benchmark each unique image once."""
    device = extractor.model.dev
    if not isinstance(device, torch.device):
        device = torch.device(device)

    expected_image_count = EXPECTED_SPLIT_COUNTS[split]["images"]
    if len(image_metadata) != expected_image_count:
        raise ValueError(
            f"Expected {expected_image_count} unique {split} images, "
            f"found {len(image_metadata)}"
        )

    print(f"Actual XFeat device: {device}")
    if hasattr(extractor.model, "parameters"):
        parameter_devices = sorted({
            str(parameter.device)
            for parameter in extractor.model.parameters()
        })
        buffer_devices = sorted({
            str(buffer.device)
            for buffer in extractor.model.buffers()
        })
        print(f"Parameter devices: {parameter_devices}")
        print(f"Buffer devices: {buffer_devices}")

    # Warm-up is deliberately excluded from measured extraction and matching data.
    warmup_count = min(WARMUP_IMAGE_COUNT, len(image_metadata))
    print(f"Running {warmup_count} XFeat warm-up images...")
    for metadata in image_metadata[:warmup_count]:
        _ = read_and_extract(extractor, metadata["path"], device)
    synchronize_cuda(device)

    records: list[dict] = []
    feature_cache: dict[Path, dict] = {}

    for index, metadata in enumerate(image_metadata, start=1):
        image_path = metadata["path"]
        print(f"Benchmarking extraction [{index}/{len(image_metadata)}]: {image_path}")

        disk_start = time.perf_counter()
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        disk_elapsed = time.perf_counter() - disk_start
        if image_bgr is None:
            raise ValueError(f"Could not read image: {image_path}")

        preprocess_start = time.perf_counter()
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image_tensor = torch.from_numpy(
            image_rgb.astype(np.float32) / 255.0
        ).permute(2, 0, 1).unsqueeze(0).to(device)
        synchronize_cuda(device)
        preprocess_elapsed = time.perf_counter() - preprocess_start

        synchronize_cuda(device)
        extraction_start = time.perf_counter()
        inference_start = time.perf_counter()
        with torch.inference_mode():
            output = extractor.model.detectAndCompute(
                image_tensor,
                top_k=TOP_K,
            )[0]
        synchronize_cuda(device)
        inference_end = time.perf_counter()

        features = {
            "keypoints": output["keypoints"].detach().cpu().numpy().astype(
                np.float32, copy=False
            ),
            "descriptors": output["descriptors"].detach().cpu().numpy().astype(
                np.float32, copy=False
            ),
            "scores": output["scores"].detach().cpu().numpy().astype(
                np.float32, copy=False
            ),
        }
        extraction_elapsed = time.perf_counter() - extraction_start
        validate_features(features, image_path)

        descriptors = features["descriptors"]
        total_storage = int(descriptors.nbytes)
        descriptor_bytes = (
            int(descriptors.nbytes // descriptors.shape[0])
            if descriptors.shape[0] > 0
            else int(descriptors.shape[1] * descriptors.dtype.itemsize)
        )

        feature_cache[image_path] = features
        records.append({
            "sequence": metadata["sequence"],
            "category": metadata["category"],
            "image_filename": image_path.name,
            "image_relative_path": image_path.relative_to(DATASET_DIR).as_posix(),
            "keypoint_count": len(features["keypoints"]),
            "descriptor_rows": descriptors.shape[0],
            "descriptor_columns": descriptors.shape[1],
            "descriptor_shape": f"{descriptors.shape[0]}x{descriptors.shape[1]}",
            "descriptor_dtype": str(descriptors.dtype),
            "descriptor_storage_bytes": total_storage,
            "bytes_per_descriptor": descriptor_bytes,
            "disk_loading_runtime_ms": disk_elapsed * 1000.0,
            "preprocessing_runtime_ms": preprocess_elapsed * 1000.0,
            "model_inference_runtime_ms": (
                inference_end - inference_start
            ) * 1000.0,
            "feature_extraction_runtime_ms": extraction_elapsed * 1000.0,
            "execution_device": str(device),
        })

    return records, feature_cache, device


def read_and_extract(
    extractor: XFeatExtractor,
    image_path: Path,
    device: torch.device,
) -> dict:
    """Run one warm-up extraction without recording timing."""
    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f"Could not read warm-up image: {image_path}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_tensor = torch.from_numpy(
        image_rgb.astype(np.float32) / 255.0
    ).permute(2, 0, 1).unsqueeze(0).to(device)
    synchronize_cuda(device)
    with torch.inference_mode():
        return extractor.model.detectAndCompute(
            image_tensor,
            top_k=TOP_K,
        )[0]


def timing_statistics(values_ms: list[float]) -> dict:
    array = np.asarray(values_ms, dtype=np.float64)
    if len(array) == 0 or not np.all(np.isfinite(array)):
        raise ValueError("Runtime values must be non-empty and finite")
    if np.any(array <= 0):
        raise ValueError("Runtime values must be positive")

    mean_ms = float(np.mean(array))
    return {
        "mean_ms": mean_ms,
        "median_ms": float(np.median(array)),
        "std_ms": float(np.std(array, ddof=1)) if len(array) > 1 else 0.0,
        "p90_ms": float(np.percentile(array, 90)),
        "min_ms": float(np.min(array)),
        "max_ms": float(np.max(array)),
        "rate_per_second": 1000.0 / mean_ms,
    }


def summarize_rows(
    rows: list[dict],
    category_field: str,
    runtime_field: str,
    count_name: str,
) -> list[dict]:
    """Summarize runtime rows by illumination, viewpoint, and overall."""
    categories = ("illumination", "viewpoint", "overall")
    summaries: list[dict] = []

    for category in categories:
        group = rows if category == "overall" else [
            row for row in rows if row[category_field] == category
        ]
        if not group:
            continue

        values = [
            float(row[runtime_field])
            for row in group
            if np.isfinite(row[runtime_field]) and row[runtime_field] > 0
        ]
        if len(values) != len(group):
            raise ValueError("Invalid runtime values in benchmark records")

        stats = timing_statistics(values)
        prefix = runtime_field.removesuffix("_runtime_ms")
        summaries.append({
            "category": category,
            "num_" + count_name: len(group),
            "mean_" + runtime_field: stats["mean_ms"],
            "median_" + runtime_field: stats["median_ms"],
            "std_" + runtime_field: stats["std_ms"],
            "p90_" + runtime_field: stats["p90_ms"],
            "min_" + runtime_field: stats["min_ms"],
            "max_" + runtime_field: stats["max_ms"],
            prefix + "_images_per_second": stats["rate_per_second"],
        })

    return summaries


def benchmark_matching(
    records: list[dict],
    feature_cache: dict[Path, dict],
    split: str,
) -> list[dict]:
    """Benchmark cached NN and MNN matching for all pairs in a split."""
    expected_pair_count = EXPECTED_SPLIT_COUNTS[split]["pairs"]
    if len(records) != expected_pair_count:
        raise ValueError(
            f"Expected {expected_pair_count} {split} pairs, found {len(records)}"
        )

    # Warm up both methods without recording runtime.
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

    result_rows: list[dict] = []
    cv2.setRNGSeed(42)

    for pair_index, record in enumerate(records, start=1):
        print(
            f"Benchmarking matching [{pair_index}/{len(records)}]: "
            f"{record['sequence']}/{record['target_image'].name}"
        )
        features1 = feature_cache[record["reference_image"]]
        features2 = feature_cache[record["target_image"]]

        for method in MATCHING_METHODS:
            timings_ms: list[float] = []
            matches = None

            for _ in range(MATCH_REPETITIONS):
                start = time.perf_counter()
                matches = match_features(
                    features1,
                    features2,
                    method=method,
                    norm_type=cv2.NORM_L2,
                )
                elapsed = time.perf_counter() - start
                timings_ms.append(elapsed * 1000.0)

            stats = timing_statistics(timings_ms)
            result_rows.append({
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

    expected_rows = expected_pair_count * len(MATCHING_METHODS)
    if len(result_rows) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} matching records, found {len(result_rows)}"
        )
    return result_rows


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No records available for {path}")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {path}")


def validate_outputs(
    extraction_rows: list[dict],
    extraction_summary: list[dict],
    matching_rows: list[dict],
    matching_summary: list[dict],
    expected_image_paths: set[str],
    split: str,
    metadata: dict,
) -> None:
    split_counts = EXPECTED_SPLIT_COUNTS[split]
    if len(extraction_rows) != split_counts["images"]:
        raise RuntimeError(
            f"Extraction validation failed: {len(extraction_rows)} rows"
        )

    extracted_paths = [row["image_relative_path"] for row in extraction_rows]
    if len(set(extracted_paths)) != split_counts["images"]:
        raise RuntimeError("Extraction validation found duplicate or missing images")
    if set(extracted_paths) != expected_image_paths:
        missing_paths = sorted(expected_image_paths - set(extracted_paths))
        unexpected_paths = sorted(set(extracted_paths) - expected_image_paths)
        raise RuntimeError(
            f"Extraction image set does not match the {split} manifest; "
            f"missing={missing_paths}, unexpected={unexpected_paths}"
        )

    for row in extraction_rows:
        keypoint_count = int(row["keypoint_count"])
        descriptor_rows = int(row["descriptor_rows"])
        descriptor_columns = int(row["descriptor_columns"])
        if not 0 <= keypoint_count <= TOP_K:
            raise RuntimeError(
                f"Invalid keypoint count for {row['image_relative_path']}: "
                f"{keypoint_count}"
            )
        if descriptor_rows != keypoint_count:
            raise RuntimeError(
                f"Descriptor row count does not match keypoint count for "
                f"{row['image_relative_path']}"
            )
        if descriptor_columns != 64:
            raise RuntimeError(
                f"Expected 64 descriptor columns for "
                f"{row['image_relative_path']}, found {descriptor_columns}"
            )
        if row["descriptor_shape"] != f"{descriptor_rows}x{descriptor_columns}":
            raise RuntimeError(
                f"Descriptor shape metadata mismatch for "
                f"{row['image_relative_path']}"
            )
        if row["descriptor_dtype"] != "float32":
            raise RuntimeError("Unexpected descriptor dtype")
        if row["descriptor_storage_bytes"] != (
            descriptor_rows * descriptor_columns
            * np.dtype(np.float32).itemsize
        ):
            raise RuntimeError(
                f"Descriptor storage mismatch for {row['image_relative_path']}"
            )
        for field in (
            "disk_loading_runtime_ms",
            "preprocessing_runtime_ms",
            "model_inference_runtime_ms",
            "feature_extraction_runtime_ms",
        ):
            if not np.isfinite(row[field]) or row[field] <= 0:
                raise RuntimeError(
                    f"Invalid extraction runtime for "
                    f"{row['image_relative_path']}: {row[field]}"
                )

    expected_matching_rows = split_counts["pairs"] * len(MATCHING_METHODS)
    if len(matching_rows) != expected_matching_rows:
        raise RuntimeError("Matching validation found an incorrect record count")

    if {row["method"] for row in matching_rows} != {"nn", "mnn"}:
        raise RuntimeError("Matching validation expected NN and MNN records")
    pairs_by_method = {}
    for method in ("nn", "mnn"):
        method_rows = [row for row in matching_rows if row["method"] == method]
        pairs = [
            (row["sequence"], row["target_image"])
            for row in method_rows
        ]
        if (
            len(method_rows) != split_counts["pairs"]
            or len(set(pairs)) != split_counts["pairs"]
        ):
            raise RuntimeError(
                f"Matching validation expected {split_counts['pairs']} unique "
                f"{method.upper()} "
                f"pairs; found {len(set(pairs))} unique records"
            )
        pairs_by_method[method] = set(pairs)
    if pairs_by_method["nn"] != pairs_by_method["mnn"]:
        raise RuntimeError("NN and MNN pair sets do not match")

    for row in matching_rows:
        if int(row["repetition_count"]) != MATCH_REPETITIONS:
            raise RuntimeError(
                f"Unexpected repetition count in {row['sequence']} "
                f"{row['target_image']} {row['method']}"
            )
        for field in (
            "mean_matching_runtime_ms",
            "median_matching_runtime_ms",
            "std_matching_runtime_ms",
            "p90_matching_runtime_ms",
            "min_matching_runtime_ms",
            "max_matching_runtime_ms",
        ):
            if not np.isfinite(row[field]) or row[field] <= 0:
                raise RuntimeError(
                    f"Invalid matching runtime in {row['sequence']} "
                    f"{row['target_image']} {row['method']}: {row[field]}"
                )

    category_counts = {}
    for row in extraction_rows:
        category_counts[row["category"]] = (
            category_counts.get(row["category"], 0) + 1
        )
    expected_category_images = {
        category: split_counts[f"{category}_sequences"] * 6
        for category in ("illumination", "viewpoint")
    }
    if category_counts != expected_category_images:
        raise RuntimeError(
            f"Unexpected extraction category counts: {category_counts}"
        )

    if len(extraction_summary) != 3:
        raise RuntimeError("Extraction summary must contain three category records")
    if {row["category"] for row in extraction_summary} != {
        "illumination",
        "viewpoint",
        "overall",
    }:
        raise RuntimeError("Extraction summary has missing or duplicate categories")
    for summary in extraction_summary:
        category = summary["category"]
        group = extraction_rows if category == "overall" else [
            row for row in extraction_rows
            if row["category"] == category
        ]
        if int(summary["num_images"]) != len(group):
            raise RuntimeError("Extraction summary image count mismatch")

        for timing in ("model_inference", "feature_extraction"):
            runtime_field = timing + "_runtime_ms"
            stats = timing_statistics([
                float(row[runtime_field]) for row in group
            ])
            expected_values = {
                "mean_" + runtime_field: stats["mean_ms"],
                "median_" + runtime_field: stats["median_ms"],
                "std_" + runtime_field: stats["std_ms"],
                "p90_" + runtime_field: stats["p90_ms"],
                "min_" + runtime_field: stats["min_ms"],
                "max_" + runtime_field: stats["max_ms"],
                timing + "_images_per_second": stats["rate_per_second"],
            }
            for field, expected_value in expected_values.items():
                if field not in summary or not np.isclose(
                    float(summary[field]),
                    expected_value,
                    rtol=1e-9,
                ):
                    raise RuntimeError(
                        f"Extraction summary mismatch: {category}/{field}"
                    )

    expected_summary_ids = {
        (category, method)
        for category in ("illumination", "viewpoint", "overall")
        for method in MATCHING_METHODS
    }
    summary_ids = {
        (row["category"], row["method"])
        for row in matching_summary
    }
    if len(matching_summary) != 6 or summary_ids != expected_summary_ids:
        raise RuntimeError("Matching summary must contain six category/method records")
    for summary in matching_summary:
        category = summary["category"]
        method = summary["method"]
        group = [
            row for row in matching_rows
            if row["method"] == method
            and (category == "overall" or row["category"] == category)
        ]
        if int(summary["num_pairs"]) != len(group):
            raise RuntimeError("Matching summary pair count mismatch")
        values = [
            float(row["mean_matching_runtime_ms"])
            for row in group
        ]
        stats = timing_statistics(values)
        expected_values = {
            "mean_matching_runtime_ms": stats["mean_ms"],
            "median_matching_runtime_ms": stats["median_ms"],
            "std_matching_runtime_ms": stats["std_ms"],
            "p90_matching_runtime_ms": stats["p90_ms"],
            "min_matching_runtime_ms": stats["min_ms"],
            "max_matching_runtime_ms": stats["max_ms"],
            "pairs_per_second": stats["rate_per_second"],
            "repetition_count": MATCH_REPETITIONS,
        }
        for field, expected_value in expected_values.items():
            if not np.isclose(
                float(summary[field]),
                expected_value,
                rtol=1e-9,
            ):
                raise RuntimeError(
                    f"Matching summary mismatch: {category}/{method}/{field}"
                )

    expected_count_fields = {
        "sequence_count": split_counts["sequences"],
        "image_count": split_counts["images"],
        "pair_count": split_counts["pairs"],
        "illumination_pair_count": split_counts["illumination_pairs"],
        "viewpoint_pair_count": split_counts["viewpoint_pairs"],
    }
    if metadata.get("dataset_split") != split:
        raise RuntimeError("Benchmark metadata has the wrong dataset split")
    for field in (
        "python_version",
        "pytorch_version",
        "opencv_version",
        "numpy_version",
        "cpu_processor",
        "cpu_machine",
        "execution_device",
        "xfeat_keypoint_limit",
        "warmup_image_count",
        "warmup_matching_runs_per_method",
        "matching_repetition_count",
    ):
        if field not in metadata or metadata[field] is None:
            raise RuntimeError(f"Benchmark metadata is missing {field}")
    for field in ("gpu_model", "cuda_available", "cuda_version", "platform"):
        if field not in metadata:
            raise RuntimeError(f"Benchmark metadata is missing {field}")
    if metadata["xfeat_keypoint_limit"] != TOP_K:
        raise RuntimeError("Benchmark metadata has an unexpected keypoint limit")
    if metadata["warmup_image_count"] != WARMUP_IMAGE_COUNT:
        raise RuntimeError("Benchmark metadata has an unexpected image warm-up")
    if metadata["warmup_matching_runs_per_method"] != WARMUP_MATCH_RUNS:
        raise RuntimeError("Benchmark metadata has an unexpected matching warm-up")
    if metadata["matching_repetition_count"] != MATCH_REPETITIONS:
        raise RuntimeError("Benchmark metadata has an unexpected repetition count")
    if metadata.get("matching_methods") != list(MATCHING_METHODS):
        raise RuntimeError("Benchmark metadata has unexpected matching methods")
    if metadata.get("descriptor_distance_metric") != "L2":
        raise RuntimeError("Benchmark metadata has an unexpected distance metric")
    if metadata.get("dataset_counts") != expected_count_fields:
        raise RuntimeError("Benchmark metadata dataset counts are incorrect")
    expected_timing_fields = {
        "disk_loading",
        "preprocessing",
        "model_inference",
        "feature_extraction",
        "matching",
        "extraction_sampling",
        "device_selection",
    }
    if set(metadata.get("timing_methodology", {})) != expected_timing_fields:
        raise RuntimeError("Benchmark metadata timing methodology is incomplete")


def output_dir_for_split(split: str) -> Path:
    if split not in EXPECTED_SPLIT_COUNTS:
        raise ValueError(f"Unsupported split {split!r}; use 'dev' or 'test'.")
    return OUTPUT_DIR if split == "dev" else OUTPUT_DIR / split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark XFeat on one HPatches manifest split."
    )
    parser.add_argument(
        "--split",
        choices=tuple(EXPECTED_SPLIT_COUNTS),
        default="dev",
        help="Manifest split to benchmark (default: dev).",
    )
    return parser.parse_args()


def main(split: str = "dev") -> None:
    records = load_manifest(split)
    images = unique_images(records)
    output_dir = output_dir_for_split(split)

    if split == "test" and output_dir.resolve() == OUTPUT_DIR.resolve():
        raise RuntimeError("Test benchmark output path cannot be the dev directory")

    print("========== XFeat Benchmark ==========")
    print(f"Split: {split}")
    print(f"Pairs: {len(records)}")
    print(f"Unique images: {len(images)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    extractor = XFeatExtractor(top_k=TOP_K)

    extraction_rows, feature_cache, device = extract_benchmark(
        extractor,
        images,
        split,
    )
    matching_rows = benchmark_matching(records, feature_cache, split)

    feature_extraction_summary = summarize_rows(
        extraction_rows,
        category_field="category",
        runtime_field="feature_extraction_runtime_ms",
        count_name="images",
    )
    model_inference_summary = summarize_rows(
        extraction_rows,
        category_field="category",
        runtime_field="model_inference_runtime_ms",
        count_name="images",
    )
    inference_by_category = {
        row["category"]: row for row in model_inference_summary
    }
    extraction_summary = []
    for row in feature_extraction_summary:
        combined = dict(row)
        combined.update({
            key: value
            for key, value in inference_by_category[row["category"]].items()
            if key != "category" and key != "num_images"
        })
        extraction_summary.append(combined)
    matching_summary_rows: list[dict] = []
    for method in MATCHING_METHODS:
        for category in ("illumination", "viewpoint", "overall"):
            group = [
                row for row in matching_rows
                if row["method"] == method
                and (category == "overall" or row["category"] == category)
            ]
            if not group:
                continue
            values = [
                float(row["mean_matching_runtime_ms"])
                for row in group
            ]
            stats = timing_statistics(values)
            matching_summary_rows.append({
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

    extraction_path = output_dir / "xfeat_extraction_per_image.csv"
    extraction_summary_path = output_dir / "xfeat_extraction_summary.csv"
    matching_path = output_dir / "xfeat_matching_per_pair.csv"
    matching_summary_path = output_dir / "xfeat_matching_summary.csv"

    save_csv(extraction_path, extraction_rows)
    save_csv(extraction_summary_path, extraction_summary)
    save_csv(matching_path, matching_rows)
    save_csv(matching_summary_path, matching_summary_rows)

    gpu_model = (
        torch.cuda.get_device_name(0)
        if torch.cuda.is_available()
        else None
    )
    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "pytorch_version": torch.__version__,
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
        "cpu_processor": platform.processor(),
        "cpu_machine": platform.machine(),
        "platform": platform.platform(),
        "gpu_model": gpu_model,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "execution_device": str(device),
        "xfeat_keypoint_limit": TOP_K,
        "warmup_image_count": WARMUP_IMAGE_COUNT,
        "warmup_matching_runs_per_method": WARMUP_MATCH_RUNS,
        "matching_repetition_count": MATCH_REPETITIONS,
        "timing_methodology": {
            "disk_loading": "cv2.imread timing excluded from feature extraction",
            "preprocessing": "BGR-to-RGB conversion, float32 conversion, tensor creation, and device transfer timed separately",
            "model_inference": "Only XFeat detectAndCompute; CUDA synchronized immediately before and after inference",
            "feature_extraction": "One XFeat inference plus keypoint, descriptor, and score GPU-to-CPU transfer and NumPy conversion; disk loading and preprocessing excluded",
            "matching": "Existing match_features NN/MNN calls timed on CPU with perf_counter",
            "extraction_sampling": (
                f"Each unique {split} image extracted once after warm-up"
            ),
            "device_selection": "The upstream XFeat implementation selects CUDA when available; the actual model device is recorded in execution_device",
        },
        "dataset_split": split,
        "dataset_counts": {
            "sequence_count": len({
                row["sequence"] for row in records
            }),
            "image_count": len(images),
            "pair_count": len(records),
            "illumination_pair_count": sum(
                row["category"] == "illumination" for row in records
            ),
            "viewpoint_pair_count": sum(
                row["category"] == "viewpoint" for row in records
            ),
        },
        "matching_methods": list(MATCHING_METHODS),
        "descriptor_distance_metric": "L2",
        "output_directory": str(output_dir),
        "illumination_pair_count": sum(
            row["category"] == "illumination" for row in records
        ),
        "viewpoint_pair_count": sum(
            row["category"] == "viewpoint" for row in records
        ),
    }
    if split == "dev":
        metadata.update({
            "development_sequence_count": len({
                row["sequence"] for row in records
            }),
            "development_image_count": len(images),
            "development_pair_count": len(records),
        })
    metadata_path = output_dir / "xfeat_benchmark_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
    print(f"Saved: {metadata_path}")

    validate_outputs(
        extraction_rows,
        extraction_summary,
        matching_rows,
        matching_summary_rows,
        {
            image["path"].relative_to(DATASET_DIR).as_posix()
            for image in images
        },
        split,
        metadata,
    )
    print(
        f"Validation passed: {len(extraction_rows)} extraction images and "
        f"{len(matching_rows)} matching records for {split}."
    )


if __name__ == "__main__":
    arguments = parse_args()
    main(arguments.split)
