#!/usr/bin/env python3
"""Benchmark XFeat feature extraction and descriptor matching on the HPatches dev split."""

from __future__ import annotations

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


def load_dev_manifest() -> list[dict]:
    """Load and validate development image-pair records."""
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
        records = [row for row in reader if row["split"] == "dev"]

    if len(records) != 50:
        raise ValueError(f"Expected 50 development pairs, found {len(records)}")

    for record in records:
        if record["category"] not in ("illumination", "viewpoint"):
            raise ValueError(f"Unexpected category: {record['category']}")
        for field in ("reference_image", "target_image", "homography"):
            resolved = DATASET_DIR / record[field]
            if not resolved.is_file():
                raise FileNotFoundError(
                    f"Manifest file missing for {field}: {resolved}"
                )
            record[field] = resolved

    if len(records) != len({
        (row["sequence"], row["reference_image"], row["target_image"])
        for row in records
    }):
        raise ValueError("Manifest contains duplicate development pair records")

    return records


def unique_dev_images(records: Iterable[dict]) -> list[dict]:
    """Build an ordered list of unique development image metadata."""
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
) -> tuple[list[dict], dict[Path, dict], torch.device]:
    """Warm up XFeat, then extract and benchmark each unique image once."""
    device = extractor.model.dev
    if not isinstance(device, torch.device):
        device = torch.device(device)

    if len(image_metadata) != 60:
        raise ValueError(
            f"Expected 60 unique development images, found {len(image_metadata)}"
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
) -> list[dict]:
    """Benchmark cached NN and MNN matching for all development pairs."""
    if len(records) != 50:
        raise ValueError(f"Expected 50 development pairs, found {len(records)}")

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

    if len(result_rows) != 100:
        raise RuntimeError(
            f"Expected 100 matching records, found {len(result_rows)}"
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
) -> None:
    if len(extraction_rows) != 60:
        raise RuntimeError(
            f"Extraction validation failed: {len(extraction_rows)} rows"
        )

    extracted_paths = [row["image_relative_path"] for row in extraction_rows]
    if len(set(extracted_paths)) != 60:
        raise RuntimeError("Extraction validation found duplicate or missing images")
    if set(extracted_paths) != expected_image_paths:
        missing_paths = sorted(expected_image_paths - set(extracted_paths))
        unexpected_paths = sorted(set(extracted_paths) - expected_image_paths)
        raise RuntimeError(
            "Extraction image set does not match the development manifest; "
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

    if len(matching_rows) != 100:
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
        if len(method_rows) != 50 or len(set(pairs)) != 50:
            raise RuntimeError(
                f"Matching validation expected 50 unique {method.upper()} "
                f"pairs; found {len(set(pairs))} unique records"
            )
        pairs_by_method[method] = set(pairs)
    if pairs_by_method["nn"] != pairs_by_method["mnn"]:
        raise RuntimeError("NN and MNN pair sets do not match")

    for row in matching_rows:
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
    if category_counts != {"illumination": 30, "viewpoint": 30}:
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
            for field, expected in expected_values.items():
                if field not in summary or not np.isclose(
                    float(summary[field]),
                    expected,
                    rtol=1e-9,
                ):
                    raise RuntimeError(
                        f"Extraction summary mismatch: {category}/{field}"
                    )

    if len(matching_summary) != 6:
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
        if not np.isclose(
            float(summary["mean_matching_runtime_ms"]),
            stats["mean_ms"],
            rtol=1e-9,
        ):
            raise RuntimeError(
                f"Matching summary mismatch: {category}/{method}"
            )


def main() -> None:
    records = load_dev_manifest()
    images = unique_dev_images(records)

    print("========== XFeat Benchmark ==========")
    print(f"Development pairs: {len(records)}")
    print(f"Unique development images: {len(images)}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    extractor = XFeatExtractor(top_k=TOP_K)

    extraction_rows, feature_cache, device = extract_benchmark(
        extractor,
        images,
    )
    matching_rows = benchmark_matching(records, feature_cache)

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

    extraction_path = OUTPUT_DIR / "xfeat_extraction_per_image.csv"
    extraction_summary_path = OUTPUT_DIR / "xfeat_extraction_summary.csv"
    matching_path = OUTPUT_DIR / "xfeat_matching_per_pair.csv"
    matching_summary_path = OUTPUT_DIR / "xfeat_matching_summary.csv"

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
            "extraction_sampling": "Each unique development image extracted once after warm-up",
            "device_selection": "The upstream XFeat implementation selects CUDA when available; the actual model device is recorded in execution_device",
        },
        "dataset_split": "dev",
        "development_sequence_count": len({
            row["sequence"] for row in records
        }),
        "development_image_count": len(images),
        "development_pair_count": len(records),
        "illumination_pair_count": sum(
            row["category"] == "illumination" for row in records
        ),
        "viewpoint_pair_count": sum(
            row["category"] == "viewpoint" for row in records
        ),
    }
    metadata_path = OUTPUT_DIR / "xfeat_benchmark_metadata.json"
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
    )
    print("Validation passed: 60 extraction images and 100 matching records.")


if __name__ == "__main__":
    main()
