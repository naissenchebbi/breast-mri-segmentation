
import nrrd
import numpy as np
from PIL import Image

mask, header = nrrd.read("data/masks/Segmentation.nrrd")

# Convert to binary values
mask = np.where(mask > 0, 255, 0).astype(np.uint8)

# Remove the single-slice dimension
mask = np.squeeze(mask)

# Correct the axis order
mask = mask.T

# Save corrected PNG
Image.fromarray(mask).save(
    "data/masks/ACR5_3_W0_15_mask_slicer.png"
)

print("Corrected shape:", mask.shape)
