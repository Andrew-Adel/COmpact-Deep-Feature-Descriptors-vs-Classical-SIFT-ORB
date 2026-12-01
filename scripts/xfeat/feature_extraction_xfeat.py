
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch


class XFeatExtractor:
    """
    Reusable XFeat feature extractor.

    Loads the pretrained XFeat model once and reuses it
    to extract features from multiple images.
    """

    def __init__(
        self,
        top_k: int = 500,
        device: Optional[str] = None,
    ):
        """
        Initialize the pretrained XFeat model.

        Args:
            top_k: Maximum number of features to extract.
            device: Device to use ('cuda' or 'cpu').
                    If None, automatically selects CUDA when available.
        """

        self.top_k = top_k

        if device is None:
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = torch.device(device)

        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")

        print("Loading pretrained XFeat...")

        self.model = torch.hub.load(
            "verlab/accelerated_features",
            "XFeat",
            pretrained=True,
            top_k=self.top_k,
        )

        self.model.eval()

        print("XFeat loaded successfully.")
        print("Device:", self.device)

    def extract(self, image_path: str | Path) -> dict:
        """
        Extract XFeat keypoints, descriptors, and scores.

        Args:
            image_path: Path to the input image.

        Returns:
            Dictionary containing:
                keypoints:   (N, 2), float32
                descriptors: (N, 64), float32
                scores:      (N,), float32
        """

        image_path = Path(image_path)

        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")

        image_bgr = cv2.imread(str(image_path))

        if image_bgr is None:
            raise ValueError(f"Could not read image: {image_path}")

        image_rgb = cv2.cvtColor(
            image_bgr,
            cv2.COLOR_BGR2RGB,
        )

        image_tensor = torch.from_numpy(
            image_rgb.astype(np.float32) / 255.0
        ).permute(2, 0, 1).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            output = self.model.detectAndCompute(
                image_tensor,
                top_k=self.top_k,
            )[0]

        # Convert PyTorch tensors to NumPy arrays.
        keypoints = output["keypoints"].cpu().numpy().astype(np.float32)
        descriptors = output["descriptors"].cpu().numpy().astype(np.float32)
        scores = output["scores"].cpu().numpy().astype(np.float32)

        return {
            "keypoints": keypoints,
            "descriptors": descriptors,
            "scores": scores,
        }
