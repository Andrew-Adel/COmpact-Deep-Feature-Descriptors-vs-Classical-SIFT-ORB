"""Evaluate ORB on one frozen HPatches manifest split."""

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from scripts.matching.evaluate_xfeat_dataset import (
    EXPECTED_SPLIT_COUNTS,
    GT_REPROJECTION_THRESHOLD,
    MATCHING_METHODS,
    RANDOM_SEED,
    RANSAC_CONFIDENCE,
    RANSAC_MAX_ITERATIONS,
    RANSAC_REPROJECTION_THRESHOLD,
    build_result_row,
    calculate_ransac_classification,
    calculate_summary,
    evaluate_estimated_homography,
    extract_and_cache_features,
    load_image_shape,
    load_manifest,
    save_csv_results,
)
from scripts.matching.feature_matching import match_features
from scripts.matching.homography_evaluation import (
    evaluate_matches_with_homography,
)
from scripts.matching.ransac_evaluation import estimate_homography_ransac
from scripts.orb.feature_extraction_orb import (
    ORB_DESCRIPTOR_BITS,
    ORB_DESCRIPTOR_BYTES,
    ORBExtractor,
)


MAX_FEATURES = 500
OUTPUT_ROOT = Path("results/orb")
XFEAT_OUTPUT_ROOT = Path("results/xfeat")
SIFT_OUTPUT_ROOT = Path("results/sift")


def build_metadata(
    records: list[dict],
    extractor: ORBExtractor,
    split: str,
    output_dir: Path,
) -> dict:
    """Capture the ORB configuration and environment for this run."""
    sequences = {record["sequence"] for record in records}
    image_paths = {
        record[field]
        for record in records
        for field in ("reference_image", "target_image")
    }

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_split": split,
        "dataset": {
            "manifest": "data/hpatches/manifest.csv",
            "sequence_count": len(sequences),
            "image_count": len(image_paths),
            "pair_count": len(records),
            "illumination_pair_count": sum(
                record["category"] == "illumination" for record in records
            ),
            "viewpoint_pair_count": sum(
                record["category"] == "viewpoint" for record in records
            ),
        },
        "extractor": {
            "name": "OpenCV ORB",
            "maximum_keypoints": extractor.max_features,
            "descriptor_bytes": ORB_DESCRIPTOR_BYTES,
            "descriptor_bits": ORB_DESCRIPTOR_BITS,
            "descriptor_dtype": "uint8",
            "nfeatures": extractor.max_features,
            "scale_factor": 1.2,
            "levels": 8,
            "edge_threshold": 31,
            "first_level": 0,
            "wta_k": 2,
            "score_type": "HARRIS_SCORE",
            "patch_size": 31,
            "fast_threshold": 20,
            "input_preprocessing": (
                "Read BGR image, convert to uint8 grayscale; no resize or crop"
            ),
            "coordinate_system": "Original image pixel coordinates (x, y)",
            "execution_device": "cpu",
        },
        "matching": {
            "methods": list(MATCHING_METHODS),
            "descriptor_distance_metric": "Hamming",
            "ratio_test": False,
        },
        "evaluation": {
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
            "geometry_metrics": [
                "corner reprojection errors",
                "center reprojection error",
                "5x5 grid reprojection errors",
                "grid validity and horizon diagnostics",
            ],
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
        "output_directory": str(output_dir),
    }


def validate_results(
    records: list[dict],
    results: list[dict],
    split: str,
    metadata: dict,
) -> None:
    expected_counts = EXPECTED_SPLIT_COUNTS[split]
    expected_pair_count = expected_counts["pairs"]
    expected_pairs = {
        (record["sequence"], record["target_image"].name)
        for record in records
    }
    if (
        len(records) != expected_pair_count
        or len(expected_pairs) != expected_pair_count
    ):
        raise RuntimeError(
            f"Expected {expected_pair_count} unique {split} pairs, "
            f"found {len(expected_pairs)}"
        )
    expected_result_count = expected_pair_count * len(MATCHING_METHODS)
    if len(results) != expected_result_count:
        raise RuntimeError(
            f"Expected {expected_result_count} result rows, found "
            f"{len(results)}"
        )

    for method in MATCHING_METHODS:
        method_rows = [row for row in results if row["method"] == method]
        method_pairs = {
            (row["sequence"], row["target_image"])
            for row in method_rows
        }
        if (
            len(method_rows) != expected_pair_count
            or method_pairs != expected_pairs
        ):
            raise RuntimeError(
                f"{method.upper()} results do not contain each {split} pair "
                "once"
            )

    if {row["method"] for row in results} != set(MATCHING_METHODS):
        raise RuntimeError("Results must contain both NN and MNN methods")
    expected_dataset_counts = {
        "sequence_count": expected_counts["sequences"],
        "image_count": expected_counts["images"],
        "pair_count": expected_pair_count,
        "illumination_pair_count": expected_counts["illumination_pairs"],
        "viewpoint_pair_count": expected_counts["viewpoint_pairs"],
    }
    if metadata["dataset_split"] != split:
        raise RuntimeError("ORB evaluation metadata has the wrong split")
    if {
        key: metadata["dataset"][key]
        for key in expected_dataset_counts
    } != expected_dataset_counts:
        raise RuntimeError("ORB evaluation metadata dataset counts are wrong")
    if (
        metadata["extractor"]["maximum_keypoints"] != MAX_FEATURES
        or metadata["extractor"]["descriptor_bytes"] != ORB_DESCRIPTOR_BYTES
        or metadata["extractor"]["descriptor_bits"] != ORB_DESCRIPTOR_BITS
        or metadata["extractor"]["descriptor_dtype"] != "uint8"
        or metadata["extractor"]["wta_k"] != 2
        or metadata["matching"]["descriptor_distance_metric"] != "Hamming"
        or metadata["matching"]["methods"] != list(MATCHING_METHODS)
        or metadata["output_directory"] != str(OUTPUT_ROOT / split)
    ):
        raise RuntimeError("ORB evaluation metadata configuration is incorrect")
    evaluation = metadata["evaluation"]
    if (
        evaluation["ground_truth_correctness_threshold_px"] != 3.0
        or evaluation["ground_truth_correctness_operator"] != "<"
        or evaluation["ransac_reprojection_threshold_px"] != 3.0
        or evaluation["ransac_max_iterations"] != 2000
        or evaluation["ransac_confidence"] != 0.999
        or evaluation["opencv_rng_seed"] != 42
    ):
        raise RuntimeError("ORB evaluation metadata protocol is incorrect")
    for field in (
        "python_version",
        "python_executable",
        "platform",
        "cpu_processor",
        "cpu_machine",
        "opencv_version",
        "numpy_version",
    ):
        if not metadata["environment"].get(field):
            raise RuntimeError(
                f"ORB evaluation metadata is missing environment field "
                f"{field}"
            )


def output_dir_for_split(split: str) -> Path:
    if split not in EXPECTED_SPLIT_COUNTS:
        raise ValueError(f"Unsupported split {split!r}; use 'dev' or 'test'.")
    return OUTPUT_ROOT / split


def validate_output_directory(output_dir: Path, split: str) -> None:
    resolved_output = output_dir.resolve()
    for reserved_root in (
        XFEAT_OUTPUT_ROOT.resolve(),
        SIFT_OUTPUT_ROOT.resolve(),
    ):
        if (
            resolved_output == reserved_root
            or reserved_root in resolved_output.parents
        ):
            raise RuntimeError(
                f"ORB outputs must remain separate from {reserved_root}"
            )
    development_output = (OUTPUT_ROOT / "dev").resolve()
    if split == "test" and resolved_output == development_output:
        raise RuntimeError("ORB test outputs must not overwrite development")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate ORB on one HPatches manifest split."
    )
    parser.add_argument(
        "--split",
        choices=tuple(EXPECTED_SPLIT_COUNTS),
        default="dev",
        help="Manifest split to evaluate (default: dev).",
    )
    return parser.parse_args()


def main(split: str = "dev") -> None:
    output_dir = output_dir_for_split(split)
    validate_output_directory(output_dir, split)
    cv2.setRNGSeed(RANDOM_SEED)
    records = load_manifest(split)
    extractor = ORBExtractor(max_features=MAX_FEATURES)
    metadata = build_metadata(records, extractor, split, output_dir)

    print(f"========== ORB {split.capitalize()} Evaluation ==========")
    print(f"{split.capitalize()} pairs:", len(records))
    print("Matching methods:", ", ".join(MATCHING_METHODS))

    feature_cache = extract_and_cache_features(records, extractor)
    image_shape_cache = {}
    results = []

    for pair_index, record in enumerate(records, start=1):
        sequence = record["sequence"]
        reference_path = record["reference_image"]
        target_path = record["target_image"]
        homography_path = record["homography"]
        print(
            f"\nPair [{pair_index}/{len(records)}]: "
            f"{sequence} | {target_path.name} | {record['category']}"
        )

        features1 = feature_cache[reference_path]
        features2 = feature_cache[target_path]
        homography = np.loadtxt(homography_path).astype(np.float64)
        if homography.shape != (3, 3) or not np.all(np.isfinite(homography)):
            raise ValueError(f"Invalid ground-truth homography: {homography_path}")

        image_shape = load_image_shape(reference_path, image_shape_cache)
        for method in MATCHING_METHODS:
            matches = match_features(
                features1,
                features2,
                method=method,
                norm_type=cv2.NORM_HAMMING,
            )
            gt_result = evaluate_matches_with_homography(
                features1,
                features2,
                matches,
                homography,
                threshold=GT_REPROJECTION_THRESHOLD,
            )
            ransac_result = estimate_homography_ransac(
                features1,
                features2,
                matches,
                reprojection_threshold=RANSAC_REPROJECTION_THRESHOLD,
                max_iterations=RANSAC_MAX_ITERATIONS,
                confidence=RANSAC_CONFIDENCE,
            )
            classification = calculate_ransac_classification(
                gt_result["correct_mask"],
                ransac_result["inlier_mask"],
            )
            (
                homography_estimated,
                homography_result,
                homography_evaluation_error,
            ) = evaluate_estimated_homography(
                ransac_result,
                homography,
                image_shape,
            )
            results.append(build_result_row(
                record=record,
                method=method,
                gt_result=gt_result,
                matches=matches,
                ransac_result=ransac_result,
                classification=classification,
                homography_estimated=homography_estimated,
                homography_result=homography_result,
                homography_evaluation_error=homography_evaluation_error,
            ))
            print(
                f"  {method.upper()}: {results[-1]['num_matches']} matches, "
                f"{results[-1]['num_correct']} GT-correct"
            )

    validate_results(records, results, split, metadata)
    summary_results = calculate_summary(results)
    if len(summary_results) != 6:
        raise RuntimeError(
            f"Expected six ORB summary rows, found {len(summary_results)}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    save_csv_results(results, output_dir / "matching_results.csv")
    save_csv_results(summary_results, output_dir / "summary.csv")
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
    print("Saved:", output_dir / "metadata.json")
    print(
        f"Validation passed: {len(records)} {split} pairs and "
        f"{len(results)} NN/MNN result rows."
    )


if __name__ == "__main__":
    arguments = parse_args()
    main(arguments.split)
