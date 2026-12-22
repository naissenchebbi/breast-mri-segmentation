
from pathlib import Path
import re
import pandas as pd
from PIL import Image

# Project directory
PROJECT_DIR = Path(__file__).resolve().parents[2]

# Your MRI database
DATA_DIR = PROJECT_DIR / "data" / "raw_images" / "ACR5"

# Results folder
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True, parents=True)

# Expected filename format
PATTERN = re.compile(
    r"^(ACR[345])_(\d+)_W([0-7])_(\d+)(?:_(.*))?$",
    re.IGNORECASE
)

records = []
invalid_files = []

files = list(DATA_DIR.rglob("*.jpg"))

print(f"Found {len(files)} JPG images.")

for file in files:
    try:
        with Image.open(file) as img:
            width, height = img.size
            image_format = img.format

        match = PATTERN.match(file.stem)

        if match:
            acr, patient_id, phase, image_id, extra = match.groups()
        else:
            acr = patient_id = phase = image_id = extra = None

        records.append({
            "filename": file.name,
            "acr": acr,
            "patient_id": patient_id,
            "phase": f"W{phase}" if phase else None,
            "image_id": image_id,
            "extra": extra,
            "width": width,
            "height": height,
            "format": image_format,
            "valid_name": match is not None
        })

    except Exception as error:
        invalid_files.append({
            "filename": file.name,
            "error": str(error)
        })

df = pd.DataFrame(records)

df.to_csv(RESULTS_DIR / "dataset_inventory.csv", index=False)
pd.DataFrame(invalid_files).to_csv(
    RESULTS_DIR / "invalid_files.csv", index=False
)

print("\n===== DATABASE REPORT =====")
print("Readable images:", len(df))
print("Invalid images:", len(invalid_files))

if not df.empty:
    print("\nACR categories:")
    print(df["acr"].value_counts(dropna=False))

    print("\nImage dimensions:")
    print(df.groupby(["width", "height"]).size())

    print("\nUnique patients:", df["patient_id"].nunique())
    print("Invalid filename patterns:", (~df["valid_name"]).sum())

print("\nCSV files saved in:", RESULTS_DIR)
