"""Generate a validated unified comparison from persisted test results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from scripts.analysis.generate_outputs import generate_outputs
from scripts.analysis.load_results import (
    add_evaluation_summary_check,
    load_inputs,
    validate_inputs,
)


EXPECTED_OUTPUT_ROWS = {
    "overall_comparison.csv": 6,
    "matching_comparison.csv": 18,
    "category_comparison.csv": 12,
    "geometric_comparison.csv": 18,
    "runtime_comparison.csv": 18,
    "descriptor_comparison.csv": 3,
}
EXPECTED_FIGURES = (
    "matching_precision.png",
    "nn_vs_mnn.png",
    "illumination_vs_viewpoint.png",
    "homography_comparison.png",
    "extraction_runtime.png",
    "matching_runtime.png",
    "descriptor_storage.png",
)


def _record_check(
    report: dict[str, Any],
    name: str,
    expected: Any,
    actual: Any,
    passed: bool,
) -> None:
    report["checks"].append({
        "name": name,
        "expected": expected,
        "actual": actual,
        "status": "passed" if passed else "failed",
    })
    if not passed:
        report["errors"].append(
            f"{name}: expected {expected!r}, found {actual!r}"
        )
    report["status"] = "passed" if not report["errors"] else "failed"


def _write_validation_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _check_destination(output_dir: Path, force: bool) -> None:
    if not output_dir.exists():
        return
    expected_paths = [
        output_dir / "validation_report.json",
        output_dir / "analysis_report.md",
        *(output_dir / name for name in EXPECTED_OUTPUT_ROWS),
        *(
            output_dir / "figures" / name
            for name in EXPECTED_FIGURES
        ),
    ]
    existing = [path for path in expected_paths if path.exists()]
    if existing and not force:
        raise FileExistsError(
            "Comparison outputs already exist; pass --force to replace only "
            "the named Phase 6 outputs. Existing files outside that list "
            "will be left untouched."
        )


def run_comparison(root: Path, force: bool = False) -> dict[str, Any]:
    """Validate persisted test inputs, generate outputs, and verify them."""
    output_dir = root / "results" / "comparison" / "test"
    _check_destination(output_dir, force)

    inputs, manifest = load_inputs(root)
    validation = validate_inputs(inputs, manifest)
    add_evaluation_summary_check(validation, inputs)
    validation["output_directory"] = output_dir.relative_to(root).as_posix()
    validation["input_files"] = [
        "data/hpatches/manifest.csv",
        *[
            f"results/{method}/test/{name}"
            for method in ("xfeat", "sift", "orb")
            for name in ("matching_results.csv", "summary.csv", "metadata.json")
        ],
        *[
            f"results/benchmarking/{method}/test/{method}_{name}"
            for method in ("xfeat", "sift", "orb")
            for name in (
                "extraction_per_image.csv",
                "extraction_summary.csv",
                "matching_per_pair.csv",
                "matching_summary.csv",
                "benchmark_metadata.json",
            )
        ],
    ]
    if validation["status"] != "passed":
        _write_validation_report(output_dir / "validation_report.json", validation)
        details = "\n".join(validation["errors"])
        raise ValueError(f"Comparison input validation failed:\n{details}")

    generated = generate_outputs(output_dir, inputs, validation)
    for filename, expected_rows in EXPECTED_OUTPUT_ROWS.items():
        path = output_dir / filename
        try:
            import csv

            with path.open(encoding="utf-8-sig", newline="") as file:
                actual_rows = sum(1 for _ in csv.DictReader(file))
        except OSError as error:
            actual_rows = f"unreadable: {error}"
        _record_check(
            validation,
            f"generated {filename} row count",
            expected_rows,
            actual_rows,
            actual_rows == expected_rows,
        )

    expected_figures = set(EXPECTED_FIGURES)
    actual_figures = {
        path.name
        for path in (output_dir / "figures").glob("*.png")
        if path.is_file() and path.stat().st_size > 0
    }
    _record_check(
        validation,
        "generated PNG figures",
        sorted(expected_figures),
        sorted(actual_figures),
        actual_figures == expected_figures,
    )
    for filename in ("analysis_report.md", "validation_report.json"):
        path = output_dir / filename
        _record_check(
            validation,
            f"generated {filename}",
            "non-empty file",
            path.stat().st_size if path.exists() else 0,
            path.exists() and path.stat().st_size > 0,
        )
    _write_validation_report(output_dir / "validation_report.json", validation)
    if validation["status"] != "passed":
        raise RuntimeError(
            "Comparison outputs were generated but output verification failed: "
            + "; ".join(validation["errors"])
        )
    return {
        "validation": validation,
        "output_directory": output_dir,
        "generated": generated,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare persisted XFeat, SIFT, and ORB HPatches test results "
            "without rerunning experiments."
        )
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Replace the named Phase 6 outputs if they already exist; other "
            "files in the comparison directory are left untouched."
        ),
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    result = run_comparison(root, force=args.force)
    validation = result["validation"]
    passed = sum(
        check["status"] == "passed" for check in validation["checks"]
    )
    print(
        f"Validation passed: {passed}/{len(validation['checks'])} checks; "
        "test inputs only."
    )
    print(f"Output directory: {result['output_directory']}")
    print("Generated figures:", ", ".join(result["generated"]["figures"]))
    print("No extraction, matching, or homography experiment was run.")


if __name__ == "__main__":
    main()
