
import csv
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(r"C:\Users\Lenovo\breast-mri-segmentation")

IMAGES = ROOT / "data/selection/choisies"
MASKS = ROOT / "data/annotations_masks"
SEGS = ROOT / "data/annotations"
PROGRESS = ROOT / "data/annotation_progress.csv"

statuses = {}

with open(PROGRESS, newline="", encoding="utf-8-sig") as f:
    sample = f.read(2048)
    f.seek(0)
    delimiter = ";" if sample.count(";") > sample.count(",") else ","

    for row in csv.DictReader(f, delimiter=delimiter):
        statuses[(row["patient"], row["filename"])] = row["status"]

empty_masks = []
missing_segs = []
unrecorded = []

for img in sorted(IMAGES.glob("Patient_*/*.jpg")):
    patient = img.parent.name
    key = (patient, img.name)

    status = statuses.get(key, "not_recorded")

    mask = MASKS / patient / (img.stem + "_mask.png")
    seg = SEGS / patient / (img.stem + ".seg.nrrd")

    if status == "not_recorded":
        unrecorded.append(img)

    if status == "annotated":
        if mask.exists():
            with Image.open(mask) as im:
                arr = np.array(im)

            if not np.any(arr > 0):
                empty_masks.append(img)
        else:
            print("MISSING MASK:", img)

        if not seg.exists():
            missing_segs.append(img)

print("\n========== DIAGNOSTICS ==========")

print("\nEMPTY MASKS:", len(empty_masks))
for p in empty_masks:
    print(p.relative_to(ROOT))

print("\nMISSING NRRD:", len(missing_segs))
for p in missing_segs:
    print(p.relative_to(ROOT))

print("\nUNRECORDED:", len(unrecorded))
for p in unrecorded:
    print(p.relative_to(ROOT))

print("\n=================================")
