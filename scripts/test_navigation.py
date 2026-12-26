
import cv2
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT_DIR = PROJECT_DIR / "data" / "selection" / "choisies"

EXTENSIONS = {".jpg", ".jpeg", ".png"}

images = sorted(
    path
    for patient_dir in INPUT_DIR.iterdir()
    if patient_dir.is_dir()
    and patient_dir.name.lower().startswith("patient")
    for path in patient_dir.rglob("*")
    if path.is_file()
    and path.suffix.lower() in EXTENSIONS
)

print("TOTAL IMAGES:", len(images))

for index, image_path in enumerate(images, start=1):

    image = cv2.imread(str(image_path))

    if image is None:
        continue

    # Add image number and filename to the displayed image
    display = image.copy()

    cv2.putText(
        display,
        f"IMAGE {index}/{len(images)}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

    cv2.putText(
        display,
        image_path.name,
        (10, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 255, 255),
        1
    )

    cv2.imshow("IMAGE NAVIGATION TEST", display)

    print(f"\nDisplaying {index}/{len(images)}: {image_path}")

    print("SPACE = NEXT IMAGE | Q = QUIT")

    while True:

        key = cv2.waitKey(0) & 0xFF

        if key == ord("q"):
            cv2.destroyAllWindows()
            print("Test stopped.")
            raise SystemExit

        elif key == 32:
            break

cv2.destroyAllWindows()

print("\nALL IMAGES DISPLAYED SUCCESSFULLY!")
