
import csv
import re
from pathlib import Path
import slicer

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_DIR = Path(r"C:\Users\Lenovo\breast-mri-segmentation")

IMAGES_DIR = PROJECT_DIR / "data" / "selection" / "choisies"
CSV_FILE = PROJECT_DIR / "data" / "selection" / "choix.csv"

# Change this number to load another patient
PATIENT_ID = "19"

# ==========================================
# 2. CHECK PATHS
# ==========================================

if not CSV_FILE.exists():
    raise FileNotFoundError(f"CSV not found: {CSV_FILE}")

PATIENT_DIR = IMAGES_DIR / f"Patient_{PATIENT_ID}"

if not PATIENT_DIR.exists():
    raise FileNotFoundError(f"Patient folder not found: {PATIENT_DIR}")

# ==========================================
# 3. READ CSV
# ==========================================

selected_images = []

with open(CSV_FILE, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file, delimiter=";")

    if not {"filename", "patient"}.issubset(reader.fieldnames or []):
        raise ValueError(
            "CSV must contain the columns: filename;patient"
        )

    for row in reader:
        if row["patient"].strip() == PATIENT_ID:
            selected_images.append(row["filename"].strip())

# ==========================================
# 4. SORT IMAGES BY PHASE AND INDEX
# ==========================================

def image_sort_key(filename):
    match = re.search(r"_W(\d+)_(\d+)\.jpg$", filename, re.IGNORECASE)

    if match:
        return int(match.group(1)), int(match.group(2))

    return 999, 999


selected_images.sort(key=image_sort_key)

# ==========================================
# 5. LOAD IMAGES INTO 3D SLICER
# ==========================================

loaded = 0
missing = []

for filename in selected_images:

    image_path = PATIENT_DIR / filename

    if not image_path.exists():
        missing.append(filename)
        continue

    match = re.search(r"_W(\d+)_(\d+)\.jpg$", filename, re.IGNORECASE)

    if match:
        phase = match.group(1)
        index = match.group(2)
        node_name = f"Patient_{PATIENT_ID}_W{phase}_Image_{index}"
    else:
        node_name = Path(filename).stem

    try:
        node = slicer.util.loadVolume(str(image_path))

        if node:
            node.SetName(node_name)
            loaded += 1
            print(f"Loaded: {node_name}")
        else:
            missing.append(filename)

    except Exception as error:
        print(f"Error loading {filename}: {error}")
        missing.append(filename)

# ==========================================
# 6. DISPLAY RESULTS
# ==========================================

print("\n================================")
print(f"PATIENT {PATIENT_ID} - LOADING REPORT")
print("================================")
print(f"Images selected: {len(selected_images)}")
print(f"Images loaded:   {loaded}")
print(f"Images missing:  {len(missing)}")

if missing:
    print("\nMissing or failed images:")
    for filename in missing:
        print(filename)

print("\nLoading completed.")
