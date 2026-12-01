from pathlib import Path

import matplotlib.pyplot as plt

from feature_extraction_xfeat import XFeatExtractor


# Configuration
IMAGE_PATHS = [
    Path("data/hpatches/dev/i_autannes/1.png"),
    Path("data/hpatches/dev/i_autannes/2.png"),
]

TOP_K = 500

OUTPUT_DIR = Path("results/figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    # Initialize model ONCE.
    extractor = XFeatExtractor(top_k=TOP_K)

    for image_path in IMAGE_PATHS:

        print(f"\nExtracting: {image_path}")

        features = extractor.extract(image_path)

        keypoints = features["keypoints"]
        descriptors = features["descriptors"]
        scores = features["scores"]

        print("Keypoints:", keypoints.shape)
        print("Descriptors:", descriptors.shape)
        print("Scores:", scores.shape)

        print("Descriptor dtype:", descriptors.dtype)
        print("Descriptor dimension:", descriptors.shape[1])

        # Visualize keypoints.
        import cv2

        image_bgr = cv2.imread(str(image_path))
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        plt.figure(figsize=(12, 8))
        plt.imshow(image_rgb)

        plt.scatter(
            keypoints[:, 0],
            keypoints[:, 1],
            s=8,
            c="red",
            linewidths=0,
        )

        plt.title(
            f"XFeat Keypoints: {image_path.name} "
            f"(N={len(keypoints)})"
        )

        plt.axis("off")

        output_path = OUTPUT_DIR / (
            f"xfeat_keypoints_{image_path.stem}.png"
        )

        plt.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close()

        print("Visualization saved:", output_path)


if __name__ == "__main__":
    main()

    print("\nDone.")