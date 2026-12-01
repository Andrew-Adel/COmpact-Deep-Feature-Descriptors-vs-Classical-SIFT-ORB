"""Evaluate ORB on the frozen HPatches development split."""

import json
import platform
import sys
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
OUTPUT_DIR = Path("results/orb/dev")
XFEAT_OUTPUT_ROOT = Path("results/xfeat")
SIFT_OUTPUT_ROOT = Path("results/sift")


def build_metadata(records: list[dict], extractor: ORBExtractor) -> dict:
    """Capture the ORB configuration and environment for this run."""
    sequences = {record["sequence"] for record in records}
    image_paths = {
        record[field]
        for record in records
        for field in ("reference_image", "target_image")
    }

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_split": "dev",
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
        "output_directory": str(OUTPUT_DIR),
    }


def validate_results(records: list[dict], results: list[dict]) -> None:
    expected_pairs = {
        (record["sequence"], record["target_image"].name)
        for record in records
    }
    if len(records) != 50 or len(expected_pairs) != 50:
        raise RuntimeError(
            f"Expected 50 unique development pairs, found {len(expected_pairs)}"
        )
    if len(results) != 100:
        raise RuntimeError(f"Expected 100 result rows, found {len(results)}")

    for method in MATCHING_METHODS:
        method_rows = [row for row in results if row["method"] == method]
        method_pairs = {
            (row["sequence"], row["target_image"])
            for row in method_rows
        }
        if len(method_rows) != 50 or method_pairs != expected_pairs:
            raise RuntimeError(
                f"{method.upper()} results do not contain each dev pair once"
            )

    if {row["method"] for row in results} != set(MATCHING_METHODS):
        raise RuntimeError("Results must contain both NN and MNN methods")


def validate_output_directory() -> None:
    output_dir = OUTPUT_DIR.resolve()
    for reserved_root in (
        XFEAT_OUTPUT_ROOT.resolve(),
        SIFT_OUTPUT_ROOT.resolve(),
    ):
        if output_dir == reserved_root or reserved_root in output_dir.parents:
            raise RuntimeError(
                f"ORB outputs must remain separate from {reserved_root}"
            )


def main() -> None:
    validate_output_directory()
    cv2.setRNGSeed(RANDOM_SEED)
    records = load_manifest("dev")
    extractor = ORBExtractor(max_features=MAX_FEATURES)
    metadata = build_metadata(records, extractor)

    print("========== ORB Development Evaluation ==========")
    print("Development pairs:", len(records))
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

    validate_results(records, results)
    summary_results = calculate_summary(results)
    if len(summary_results) != 6:
        raise RuntimeError(
            f"Expected six ORB summary rows, found {len(summary_results)}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_csv_results(results, OUTPUT_DIR / "matching_results.csv")
    save_csv_results(summary_results, OUTPUT_DIR / "summary.csv")
    with (OUTPUT_DIR / "metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
    print("Saved:", OUTPUT_DIR / "metadata.json")
    print("Validation passed: 50 pairs and 100 NN/MNN result rows.")


if __name__ == "__main__":
    main()
