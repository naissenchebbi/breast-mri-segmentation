import cv2
import numpy as np
from pathlib import Path

# 1. Load the original MRI image
image_path = "data/raw_images/ACR5/ACR5_3_W0_15.jpg"
image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(f"Image not found: {image_path}")

# 2. Create an initial rectangle around the ROI
# We will adjust these coordinates after viewing the image.
height, width = image.shape[:2]

rect = (9, 168, 53, 50)


# 3. Initialize GrabCut
mask = np.zeros((height, width), np.uint8)
background_model = np.zeros((1, 65), np.float64)
foreground_model = np.zeros((1, 65), np.float64)

cv2.grabCut(
    image,
    mask,
    rect,
    background_model,
    foreground_model,
    5,
    cv2.GC_INIT_WITH_RECT
)

# 4. Convert the result into a binary mask
binary_mask = np.where(
    (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD),
    255,
    0
).astype(np.uint8)

# 5. Save the mask
output_dir = Path("data/masks")
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "ACR5_3_W0_15_mask.png"
cv2.imwrite(str(output_path), binary_mask)

# 6. Save an overlay to inspect the result
overlay = image.copy()
overlay[binary_mask == 255] = (
    0.5 * overlay[binary_mask == 255] +
    0.5 * np.array([0, 255, 0])
).astype(np.uint8)

cv2.imwrite(
    str(Path("data") / "ACR5_3_W0_15_overlay.png"),
    overlay
)

print("Segmentation finished!")
print(f"Mask saved at: {output_path}")
print("Overlay saved at: data/ACR5_3_W0_15_overlay.png")