
import csv
from pathlib import Path
from PIL import Image
import numpy as np

# Project paths
ROOT = Path(r"C:\Users\Lenovo\breast-mri-segmentation")

IMAGES = ROOT / "data" / "selection" / "choisies"
MASKS = ROOT / "data" / "annotations_masks"
SEGMENTATIONS = ROOT / "data" / "annotations"
PROGRESS = ROOT / "data" / "annotation_progress.csv"

# Read progress, keeping the latest status for each image
latest_status = {}

if PROGRESS.exists():
    with open(PROGRESS, newline="", encoding="utf-8-sig") as f:
        sample = f.read(2048)
        f.seek(0)
        delimiter = ";" if sample.count(";") > sample.count(",") else ","
        reader = csv.DictReader(f, delimiter=delimiter)

        for row in reader:
            key = (row["patient"], row["filename"])
            latest_status[key] = row["status"]

total = 0
annotated = 0
skipped = 0
errors = 0
missing_masks = 0
missing_segmentations = 0
empty_masks = 0
dimension_errors = 0

for image_path in sorted(IMAGES.glob("Patient_*/*.jpg")):
    total += 1

    patient = image_path.parent.name
    key = (patient, image_path.name)
    status = latest_status.get(key, "not_recorded")

    mask_path = MASKS / patient / (image_path.stem + "_mask.png")
    seg_path = SEGMENTATIONS / patient / (image_path.stem + ".seg.nrrd")

    if status == "annotated":
        annotated += 1
    elif status == "skipped":
        skipped += 1
    elif status == "error":
        errors += 1

    if status == "annotated":
        if not mask_path.exists():
            missing_masks += 1
        else:
            try:
                with Image.open(mask_path) as mask_image:
                    mask = np.array(mask_image)

                if not np.any(mask > 0):
                    empty_masks += 1

                with Image.open(image_path) as original:
                    if mask.shape[:2] != (
                        original.height, original.width
                    ):
                        dimension_errors += 1

            except Exception as e:
                print("Mask inspection error:", mask_path, e)

        if not seg_path.exists():
            missing_segmentations += 1

print("\n========== DATASET AUDIT ==========")
print("Total original images:", total)
print("Annotated:", annotated)
print("Skipped:", skipped)
print("Errors:", errors)
print("Not recorded:", total - annotated - skipped - errors)
print("-----------------------------------")
print("Missing masks:", missing_masks)
print("Missing segmentations:", missing_segmentations)
print("Empty masks:", empty_masks)
print("Dimension mismatches:", dimension_errors)
print("===================================")
