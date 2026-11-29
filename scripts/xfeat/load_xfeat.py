
from pathlib import Path

import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt

# 0. Configuration
IMAGE_PATH = Path("data/hpatches/dev/i_autannes/1.png")
TOP_K = 500

OUTPUT_DIR = Path("results/figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load pretrained XFeat
print("Loading pretrained XFeat...")

xfeat = torch.hub.load(
    "verlab/accelerated_features",
    "XFeat",
    pretrained=True,
    top_k=TOP_K
)

xfeat.eval()
device = xfeat.dev

print("Device:", device)
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
print(torch.cuda.current_device())
print("Allocated GPU memory:",
      torch.cuda.memory_allocated() / 1024**2, "MB")
# 2. Load image

print("\nLoading image:", IMAGE_PATH)

image_bgr = cv2.imread(str(IMAGE_PATH))

if image_bgr is None:
    raise FileNotFoundError(f"Cannot read image: {IMAGE_PATH}")

image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

height, width = image_rgb.shape[:2]

# 3. Preprocess image
image_tensor = torch.from_numpy(
    image_rgb.astype(np.float32) / 255.0
).permute(2, 0, 1).unsqueeze(0).to(device)

print(f"Image size: {width} x {height}")
print("Input tensor:", tuple(image_tensor.shape))

# 4. Extract features
print("\nExtracting features...")

with torch.inference_mode():
    output = xfeat.detectAndCompute(
        image_tensor,
        top_k=TOP_K
    )[0]

keypoints = output["keypoints"]
descriptors = output["descriptors"]
scores = output["scores"]

# 5. Inspect results
num_keypoints = keypoints.shape[0]
descriptor_dim = descriptors.shape[1]
bytes_per_descriptor = descriptors.element_size() * descriptor_dim
total_descriptor_bytes = descriptors.numel() * descriptors.element_size()

print("\n========== XFeat Results ==========")
print("Number of keypoints:", num_keypoints)
print("Keypoints shape:", tuple(keypoints.shape))
print("Descriptors shape:", tuple(descriptors.shape))
print("Scores shape:", tuple(scores.shape))
print("Keypoints dtype:", keypoints.dtype)
print("Descriptors dtype:", descriptors.dtype)
print("Scores dtype:", scores.dtype)
print("Descriptor dimension:", descriptor_dim)
print("Bytes per descriptor:", bytes_per_descriptor)
print("Total descriptor storage:", total_descriptor_bytes, "bytes")

# 6. Visualize keypoints
keypoints_np = keypoints.detach().cpu().numpy()

plt.figure(figsize=(12, 8))
plt.imshow(image_rgb)

plt.scatter(
    keypoints_np[:, 0],
    keypoints_np[:, 1],
    s=8,
    c="red",
    linewidths=0
)

plt.title(f"XFeat Keypoints (N={num_keypoints})")
plt.axis("off")

output_path = OUTPUT_DIR / "xfeat_keypoints_i_autannes_1.png"

plt.savefig(output_path, dpi=200, bbox_inches="tight")
plt.show()

print("\nVisualization saved:", output_path)
print("Feature extraction completed successfully!")
