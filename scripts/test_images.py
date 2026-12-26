
from pathlib import Path
import cv2

PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT_DIR = PROJECT_DIR / "data" / "selection" / "choisies"

EXTENSIONS = {".jpg", ".jpeg", ".png"}

print("INPUT DIRECTORY:")
print(INPUT_DIR)
print("Directory exists:", INPUT_DIR.exists())

if not INPUT_DIR.exists():
    raise FileNotFoundError("Input directory does not exist!")

patients = sorted(
    p for p in INPUT_DIR.iterdir()
    if p.is_dir() and p.name.lower().startswith("patient")
)

print("\nPATIENTS FOUND:", len(patients))

for patient in patients:

    images = sorted(
        p for p in patient.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )

    print("\nPATIENT:", patient.name)
    print("NUMBER OF IMAGES:", len(images))

    for i, image_path in enumerate(images, start=1):

        image = cv2.imread(str(image_path))

        print(f"{i}. {image_path.name}")

        if image is None:
            print("   ERROR: Cannot read image")
        else:
            print("   SIZE:", image.shape)

print("\nIMAGE DISCOVERY TEST COMPLETED")
