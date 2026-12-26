
import csv
import re
from pathlib import Path
from collections import defaultdict

# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_DIR = Path(r"C:\Users\Lenovo\breast-mri-segmentation")

DATA_DIR = PROJECT_DIR / "data" / "selection" / "choisies"
CSV_FILE = PROJECT_DIR / "data" / "selection" / "choix.csv"

OUTPUT_DIR = PROJECT_DIR / "data" / "slicer_prepared"
REPORT_FILE = OUTPUT_DIR / "preparation_report.csv"

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# ==========================================
# CHECK INPUT
# ==========================================

if not CSV_FILE.exists():
    raise FileNotFoundError(f"CSV not found: {CSV_FILE}")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# READ CSV AND CHECK IMAGES
# ==========================================

patients = defaultdict(lambda: defaultdict(list))
missing = []
invalid = []

with open(CSV_FILE, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file, delimiter=";")

    required = {"filename", "patient"}

    if not required.issubset(reader.fieldnames or []):
        raise ValueError("CSV columns must be: filename;patient")

    for row in reader:
        filename = row["filename"].strip()
        patient = row["patient"].strip()

        if not filename or not patient:
            invalid.append(filename)
            continue

        match = re.match(
            r"^ACR5_(\d+)_W(\d+)_(\d+)\.(jpg|jpeg|png)$",
            filename,
            re.IGNORECASE
        )

        if not match:
            invalid.append(filename)
            continue

        filename_patient = match.group(1)
        phase = f"W{match.group(2)}"
        index = int(match.group(3))

        if filename_patient != patient:
            invalid.append(filename)
            continue

        image_path = DATA_DIR / f"Patient_{patient}" / filename

        if not image_path.exists():
            missing.append(filename)
            continue

        patients[patient][phase].append({
            "filename": filename,
            "index": index,
            "path": str(image_path)
        })

# ==========================================
# SORT AND CREATE INVENTORY
# ==========================================

report_rows = []

for patient in sorted(patients, key=int):
    for phase in sorted(
        patients[patient],
        key=lambda p: int(p[1:])
    ):
        images = sorted(
            patients[patient][phase],
            key=lambda item: item["index"]
        )

        for image in images:
            report_rows.append({
                "patient": patient,
                "phase": phase,
                "index": image["index"],
                "filename": image["filename"],
                "path": image["path"]
            })

# ==========================================
# SAVE REPORT
# ==========================================

with open(REPORT_FILE, "w", encoding="utf-8-sig", newline="") as file:
    fieldnames = ["patient", "phase", "index", "filename", "path"]
    writer = csv.DictWriter(file, fieldnames=fieldnames, delimiter=";")

    writer.writeheader()
    writer.writerows(report_rows)

# ==========================================
# DISPLAY SUMMARY
# ==========================================

print("\n========== PREPARATION REPORT ==========")
print(f"Images found: {len(report_rows)}")
print(f"Missing images: {len(missing)}")
print(f"Invalid CSV entries: {len(invalid)}")

for patient in sorted(patients, key=int):
    total = sum(len(images) for images in patients[patient].values())
    phases = ", ".join(
        sorted(patients[patient], key=lambda p: int(p[1:]))
    )

    print(f"\nPatient {patient}: {total} images")
    print(f"Phases: {phases}")

if missing:
    print("\nMissing files:")
    for filename in missing:
        print(filename)

if invalid:
    print("\nInvalid entries:")
    for filename in invalid:
        print(filename)

print("\nInventory saved to:")
print(REPORT_FILE)
print("\nPreparation completed.")
