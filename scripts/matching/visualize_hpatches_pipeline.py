#!/usr/bin/env python3
"""Reproducible HPatches visual review using the project's real feature pipeline.

Run from the project/validation root (where scripts/ and data/hpatches/ exist):
  python visualize_hpatches_pipeline.py --methods sift orb
  python visualize_hpatches_pipeline.py --methods xfeat  # needs PyTorch + model

Uses the project's extractors, matcher, GT evaluator and RANSAC estimator.
Writes *new* images under visual_review/pipeline; never edits results/*.csv.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import inspect
from pathlib import Path

import cv2
import numpy as np


COLORS = {
    "correct": (0, 210, 0),       # BGR
    "incorrect": (0, 0, 235),
    "all": (245, 205, 65),
    "inlier": (0, 165, 255),
    "gt_quad": (0, 210, 0),
    "estimated_quad": (20, 140, 255),
}


def get_extractor(method: str):
    """Instantiate the *repository's* extractor; never use a substitute detector."""
    import_path = {
        "sift": "scripts.sift.feature_extraction_sift",
        "orb": "scripts.orb.feature_extraction_orb",
        "xfeat": "scripts.xfeat.feature_extraction_xfeat",
    }[method]
    mod = importlib.import_module(import_path)
    class_name = {"sift": "SIFTExtractor", "orb": "ORBExtractor", "xfeat": "XFeatExtractor"}[method]
    cls = getattr(mod, class_name, None)
    if cls is None:
        candidates = [
            obj for name, obj in vars(mod).items()
            if inspect.isclass(obj) and name.lower().endswith("extractor")
            and method in name.lower() and obj.__module__ == mod.__name__
        ]
        if len(candidates) != 1:
            raise RuntimeError(f"Cannot uniquely locate a {method} extractor in {import_path}")
        cls = candidates[0]
    parameters = inspect.signature(cls).parameters
    kw = {}
    if "max_features" in parameters:
        kw["max_features"] = 500
    elif "top_k" in parameters:
        kw["top_k"] = 500
    elif "nfeatures" in parameters:
        kw["nfeatures"] = 500
    else:
        raise RuntimeError(f"Unknown feature-budget parameter for {cls}: {list(parameters)}")
    return cls(**kw)


def header(image: np.ndarray, title: str, secondary: str = "") -> np.ndarray:
    band = np.full((76, image.shape[1], 3), (28, 28, 28), np.uint8)
    cv2.putText(band, title[:110], (12, 29), cv2.FONT_HERSHEY_SIMPLEX,
                0.64, (245, 245, 245), 2, cv2.LINE_AA)
    cv2.putText(band, secondary[:155], (12, 58), cv2.FONT_HERSHEY_SIMPLEX,
                0.50, (200, 200, 200), 1, cv2.LINE_AA)
    return np.vstack((band, image))


def side_by_side(img1: np.ndarray, img2: np.ndarray) -> tuple[np.ndarray, int]:
    h = max(img1.shape[0], img2.shape[0])
    w = img1.shape[1] + img2.shape[1]
    canvas = np.full((h, w, 3), 23, np.uint8)
    canvas[:img1.shape[0], :img1.shape[1]] = img1
    canvas[:img2.shape[0], img1.shape[1]:] = img2
    return canvas, img1.shape[1]


def save_keypoints(img1, img2, f1, f2, output: Path, prefix: str):
    def visualize(img, features):
        pts = [cv2.KeyPoint(float(x), float(y), 5.0)
               for x, y in np.asarray(features["keypoints"]).reshape(-1, 2)]
        return cv2.drawKeypoints(img, pts, None, color=(0, 215, 255),
                                 flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    picture, _ = side_by_side(visualize(img1, f1), visualize(img2, f2))
    title = f"{prefix} | Keypoints"
    details = f"Reference: {len(f1['keypoints'])}  |  Target: {len(f2['keypoints'])}"
    write_image(output, header(picture, title, details))


def write_image(path: Path, image: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise IOError(f"Could not write {path}")


def save_matches(img1, img2, f1, f2, matches, selected, path,
                 title, details, max_lines: int, labels=None):
    """Draw only representative closest-distance lines, but report ALL-match stats."""
    canvas, offset_x = side_by_side(img1, img2)
    order = sorted(selected, key=lambda i: matches[i].distance)[:max_lines]
    # Red first, green second: easier to spot GT-correct matches.
    if labels is not None:
        order = sorted(order, key=lambda i: bool(labels[i]))
    for i in order:
        m = matches[i]
        x1, y1 = f1["keypoints"][m.queryIdx]
        x2, y2 = f2["keypoints"][m.trainIdx]
        first = (int(round(float(x1))), int(round(float(y1))))
        second = (int(round(float(x2))) + offset_x, int(round(float(y2))))
        color = (COLORS["correct"] if labels[i] else COLORS["incorrect"]) if labels is not None else COLORS["all"]
        if "RANSAC" in title:
            color = COLORS["inlier"]
        cv2.line(canvas, first, second, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, first, 3, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, second, 3, color, -1, cv2.LINE_AA)
    write_image(path, header(canvas, title, f"{details} | displayed: {len(order)}/{len(selected)}"))


def valid_quad(H: np.ndarray, shape) -> np.ndarray | None:
    """Don't render misleading quadrilaterals when a horizon crosses the image."""
    height, width = shape[:2]
    pts = np.array([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]], np.float64)
    ph = np.column_stack([pts, np.ones(4)]) @ np.asarray(H, np.float64).T
    w = ph[:, 2]
    scale = np.sum(np.abs(np.column_stack([pts, np.ones(4)]) * np.asarray(H, np.float64)[2]), axis=1)
    if (not np.isfinite(ph).all() or np.any(scale <= 0) or
        np.any(np.abs(w) <= 1e-12*scale) or np.min(w) <= 0 <= np.max(w)):
        return None
    projected = ph[:, :2] / w[:, None]
    if not np.isfinite(projected).all():
        return None
    return np.round(projected).astype(np.int32).reshape(-1, 1, 2)


def save_homography_view(target_img, Hgt, Hest, ref_shape, path, prefix, score):
    view = target_img.copy()
    target_overlay = []
    for H, color, label in [(Hgt, COLORS["gt_quad"], "GT"),
                             (Hest, COLORS["estimated_quad"], "Estimated")]:
        if H is None:
            target_overlay.append(f"{label}: not estimated")
            continue
        quad = valid_quad(H, ref_shape)
        if quad is None:
            target_overlay.append(f"{label}: undefined/horizon-crossing")
            continue
        cv2.polylines(view, [quad], True, color, 3, cv2.LINE_AA)
        target_overlay.append(f"{label}: drawn")
    write_image(path, header(view, f"{prefix} | GT green vs estimated orange",
                             f"{score} | {'; '.join(target_overlay)}"))


def find_existing_counts(method, sequence, target, matching):
    path = Path(f"results/{method}/dev/matching_results.csv")
    if not path.exists():
        return None
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            if (row["sequence"] == sequence and
                Path(row["target_image"]).name == target and
                row["method"] == matching):
                return (int(row["num_matches"]), int(row["num_correct"]))
    return None


def run(method, sequence, target_name, matching, max_lines, out_root):
    from scripts.matching.feature_matching import match_features
    from scripts.matching.homography_evaluation import evaluate_matches_with_homography
    from scripts.matching.ransac_evaluation import estimate_homography_ransac

    root = Path("data/hpatches/dev") / sequence
    reference_path = root / "1.png"
    target_path = root / target_name
    H_path = root / f"H_1_{Path(target_name).stem}"
    for p in (reference_path, target_path, H_path):
        if not p.is_file():
            raise FileNotFoundError(p)
    img1, img2 = cv2.imread(str(reference_path)), cv2.imread(str(target_path))
    if img1 is None or img2 is None:
        raise RuntimeError(f"Failed to read images for {sequence}/{target_name}")
    Hgt = np.loadtxt(H_path).reshape(3, 3)

    cv2.setRNGSeed(42)
    extractor = get_extractor(method)
    f1 = extractor.extract(reference_path)
    f2 = extractor.extract(target_path)
    matches = match_features(f1, f2, method=matching)
    gt = evaluate_matches_with_homography(f1, f2, matches, Hgt, threshold=3.0)
    cv2.setRNGSeed(42)
    estimate = estimate_homography_ransac(f1, f2, matches,
                                          reprojection_threshold=3.0,
                                          max_iterations=2000, confidence=0.999)
    corr_mask = np.asarray(gt["correct_mask"], bool)
    inlier_mask = np.asarray(estimate["inlier_mask"], bool)
    correct = np.flatnonzero(corr_mask).tolist()
    incorrect = np.flatnonzero(~corr_mask).tolist()
    inliers = np.flatnonzero(inlier_mask).tolist()
    all_idx = list(range(len(matches)))
    name = f"{method.upper()} | {sequence}/{target_name} | {matching.upper()}"
    details = (f"Matches={len(matches)}  GT-correct={len(correct)}  GT-incorrect={len(incorrect)}  "
               f"Precision={100*gt['precision']:.2f}%  RANSAC-inliers={len(inliers)}")
    out_dir = out_root / f"{sequence}_{Path(target_name).stem}" / method / matching
    save_keypoints(img1, img2, f1, f2, out_dir / "01_keypoints.png", name)
    save_matches(img1, img2, f1, f2, matches, all_idx, out_dir / "02_all_matches.png",
                 name + " | ALL", details, max_lines)
    save_matches(img1, img2, f1, f2, matches, correct, out_dir / "03_gt_correct.png",
                 name + " | GT CORRECT (green)", details, max_lines,
                 labels=corr_mask)
    save_matches(img1, img2, f1, f2, matches, incorrect, out_dir / "04_gt_incorrect.png",
                 name + " | GT INCORRECT (red)", details, max_lines,
                 labels=corr_mask)
    save_matches(img1, img2, f1, f2, matches, all_idx, out_dir / "05_gt_combined.png",
                 name + " | GREEN correct / RED incorrect", details, max_lines,
                 labels=corr_mask)
    save_matches(img1, img2, f1, f2, matches, inliers, out_dir / "06_ransac_inliers.png",
                 name + " | RANSAC INLIERS (orange)", details, max_lines)
    save_homography_view(img2, Hgt, estimate["homography"], img1.shape,
                         out_dir / "07_homography_corners.png", name, details)

    expected = find_existing_counts(method, sequence, target_name, matching)
    actual = (len(matches), len(correct))
    if expected is None:
        verdict = "no saved comparison CSV found"
    elif actual == expected:
        verdict = "MATCH with saved CSV"
    else:
        verdict = f"DIFF from saved CSV {expected} (check software/runtime versions)"
    print(f"{name}: matches={actual[0]}, GT-correct={actual[1]}, "
          f"RANSAC={len(inliers)} | {verdict}\n  images: {out_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--methods", nargs="+", choices=("sift", "orb", "xfeat"),
                    default=["sift", "orb"], help="Use actual repository extractors")
    ap.add_argument("--pairs", nargs="+", default=["i_fruits:2", "v_bip:6", "v_charing:5"],
                    help="HPatches dev scene:target index; e.g. v_bip:6")
    ap.add_argument("--matching", choices=("nn", "mnn", "both"), default="mnn")
    ap.add_argument("--max-lines", type=int, default=100)
    ap.add_argument("--out", type=Path, default=Path("visual_review/pipeline"))
    args = ap.parse_args()
    if not Path("scripts").is_dir() or not Path("data/hpatches/dev").is_dir():
        ap.error("Run from the project/validation root containing scripts/ and data/hpatches/dev/")
    for pair in args.pairs:
        if ":" not in pair:
            ap.error(f"Expected sequence:index, got {pair!r}")
        sequence, index = pair.rsplit(":", 1)
        target = index if index.endswith(".png") else f"{index}.png"
        for method in args.methods:
            for matching in (("nn", "mnn") if args.matching == "both" else (args.matching,)):
                run(method, sequence, target, matching, args.max_lines, args.out)
    print(f"\nFinished. Open: {args.out.resolve()}")


if __name__ == "__main__":
    main()
