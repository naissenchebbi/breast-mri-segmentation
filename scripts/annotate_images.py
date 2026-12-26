
import cv2
import numpy as np
from pathlib import Path

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = PROJECT_DIR / "data" / "selection" / "choisies"
MASK_DIR = PROJECT_DIR / "data" / "annotations" / "masks"
OVERLAY_DIR = PROJECT_DIR / "data" / "annotations" / "overlays"

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}

GRABCUT_ITERATIONS = 10
MIN_COMPONENT_RATIO = 0.001
OVERLAY_ALPHA = 0.40

# ============================================================
# 2. IMAGE PREPROCESSING
# ============================================================

def preprocess_image(image):
    """
    Improve local contrast while preserving the original image
    for display and saving.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    # GrabCut expects a 3-channel image.
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)


# ============================================================
# 3. MASK CLEANING
# ============================================================

def clean_mask(mask, roi):
    """
    Remove very small isolated components inside the selected ROI.
    Keep all remaining components, not only the largest one.
    """
    x, y, w, h = map(int, roi)

    roi_mask = np.zeros_like(mask)
    roi_mask[y:y+h, x:x+w] = 255

    mask = cv2.bitwise_and(mask, roi_mask)

    # Remove isolated noise.
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel,
        iterations=1
    )

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8
    )

    cleaned = np.zeros_like(mask)
    minimum_area = max(3, int(w * h * MIN_COMPONENT_RATIO))

    for label in range(1, count):
        area = stats[label, cv2.CC_STAT_AREA]

        if area >= minimum_area:
            cleaned[labels == label] = 255

    return cleaned


# ============================================================
# 4. GRABCUT WITH RECTANGLE INITIALIZATION
# ============================================================

def grabcut_rectangle(image, roi):
    """
    First attempt: standard GrabCut initialization with a rectangle.
    """
    x, y, w, h = map(int, roi)

    mask = np.zeros(image.shape[:2], dtype=np.uint8)

    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)

    cv2.grabCut(
        image,
        mask,
        (x, y, w, h),
        bg_model,
        fg_model,
        GRABCUT_ITERATIONS,
        cv2.GC_INIT_WITH_RECT
    )

    result = np.where(
        (mask == cv2.GC_FGD) |
        (mask == cv2.GC_PR_FGD),
        255,
        0
    ).astype(np.uint8)

    return clean_mask(result, roi)


# ============================================================
# 5. GRABCUT WITH CONTROLLED MASK INITIALIZATION
# ============================================================

def grabcut_mask_initialization(image, roi):
    """
    Fallback attempt.

    The ROI interior is probable foreground.
    The ROI border is probable background.
    A small central seed is marked as definite foreground.

    IMPORTANT:
    The central seed is only an initialization hint.
    It does not establish that the tumor is actually there.
    The result must be visually checked.
    """
    height, width = image.shape[:2]
    x, y, w, h = map(int, roi)

    mask = np.full(
        (height, width),
        cv2.GC_BGD,
        dtype=np.uint8
    )

    # Entire ROI starts as probable foreground.
    mask[y:y+h, x:x+w] = cv2.GC_PR_FGD

    # Mark a border as probable background.
    margin_x = max(2, int(w * 0.10))
    margin_y = max(2, int(h * 0.10))

    mask[y:y+margin_y, x:x+w] = cv2.GC_PR_BGD
    mask[y+h-margin_y:y+h, x:x+w] = cv2.GC_PR_BGD
    mask[y:y+h, x:x+margin_x] = cv2.GC_PR_BGD
    mask[y:y+h, x+w-margin_x:x+w] = cv2.GC_PR_BGD

    # Small central definite-foreground seed.
    seed_w = max(2, int(w * 0.12))
    seed_h = max(2, int(h * 0.12))

    center_x = x + w // 2
    center_y = y + h // 2

    sx1 = max(x + margin_x, center_x - seed_w // 2)
    sy1 = max(y + margin_y, center_y - seed_h // 2)
    sx2 = min(x + w - margin_x, sx1 + seed_w)
    sy2 = min(y + h - margin_y, sy1 + seed_h)

    if sx2 > sx1 and sy2 > sy1:
        mask[sy1:sy2, sx1:sx2] = cv2.GC_FGD

    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)

    cv2.grabCut(
        image,
        mask,
        None,
        bg_model,
        fg_model,
        GRABCUT_ITERATIONS,
        cv2.GC_INIT_WITH_MASK
    )

    result = np.where(
        (mask == cv2.GC_FGD) |
        (mask == cv2.GC_PR_FGD),
        255,
        0
    ).astype(np.uint8)

    return clean_mask(result, roi)


# ============================================================
# 6. ROBUST GRABCUT FUNCTION
# ============================================================

def apply_grabcut(original_image, roi):
    """
    Generate a candidate segmentation using two GrabCut attempts.

    Returns:
        Binary mask (0 = background, 255 = candidate foreground)
    """
    if original_image is None or original_image.size == 0:
        raise ValueError("Invalid image.")

    height, width = original_image.shape[:2]
    x, y, w, h = map(int, roi)

    if w < 10 or h < 10:
        raise ValueError("ROI is too small. Select a larger region.")

    if x < 0 or y < 0 or x + w > width or y + h > height:
        raise ValueError("ROI is outside the image.")

    print("[INFO] Improving MRI contrast...")
    working_image = preprocess_image(original_image)

    # Attempt 1: standard rectangle initialization.
    print("[INFO] GrabCut attempt 1: rectangle initialization...")

    try:
        result = grabcut_rectangle(working_image, roi)

        if cv2.countNonZero(result) > 0:
            print("[SUCCESS] First GrabCut attempt produced a mask.")
            return result

        print("[WARNING] First attempt produced an empty mask.")

    except cv2.error as error:
        print("[WARNING] First GrabCut attempt failed:", error)

    # Attempt 2: controlled mask initialization.
    print("[INFO] GrabCut attempt 2: mask initialization...")

    try:
        result = grabcut_mask_initialization(working_image, roi)

        if cv2.countNonZero(result) > 0:
            print("[SUCCESS] Second GrabCut attempt produced a mask.")
            return result

        print("[WARNING] Second attempt also produced an empty mask.")

    except cv2.error as error:
        print("[WARNING] Second GrabCut attempt failed:", error)

    print("[ERROR] No foreground pixels were detected.")
    return np.zeros((height, width), dtype=np.uint8)


# ============================================================
# 7. CREATE OVERLAY
# ============================================================

def create_overlay(image, mask):
    """
    Display the candidate segmentation in green.
    """
    overlay = image.copy()

    green = np.zeros_like(image)
    green[:, :] = (0, 255, 0)

    selected = mask > 0

    overlay[selected] = cv2.addWeighted(
        image[selected],
        1.0 - OVERLAY_ALPHA,
        green[selected],
        OVERLAY_ALPHA,
        0
    )

    # Draw the mask boundary in red for visibility.
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    cv2.drawContours(
        overlay,
        contours,
        -1,
        (0, 0, 255),
        1
    )

    return overlay


# ============================================================
# 8. DISPLAY RESULTS
# ============================================================

def display_results(image, mask):
    """
    Show original image, binary mask and overlay.
    """
    overlay = create_overlay(image, mask)

    cv2.imshow("Original MRI", image)
    cv2.imshow("GrabCut Candidate Mask", mask)
    cv2.imshow("Segmentation Overlay", overlay)

    print("\nChoose an action:")
    print("  S = Save this mask")
    print("  R = Retry with another ROI")
    print("  N = Skip this image")
    print("  Q = Quit the program")

    while True:
        key = cv2.waitKey(0) & 0xFF

        if key in (ord("s"), ord("S")):
            cv2.destroyAllWindows()
            return "save"

        if key in (ord("r"), ord("R")):
            cv2.destroyAllWindows()
            return "retry"

        if key in (ord("n"), ord("N")):
            cv2.destroyAllWindows()
            return "skip"

        if key in (ord("q"), ord("Q")):
            cv2.destroyAllWindows()
            return "quit"


# ============================================================
# 9. SAVE MASK AND OVERLAY
# ============================================================

def save_results(image, mask, patient_name, image_path):
    """
    Save the binary mask and its overlay in patient-specific folders.
    """
    mask_patient_dir = MASK_DIR / patient_name
    overlay_patient_dir = OVERLAY_DIR / patient_name

    mask_patient_dir.mkdir(parents=True, exist_ok=True)
    overlay_patient_dir.mkdir(parents=True, exist_ok=True)

    stem = image_path.stem

    mask_path = mask_patient_dir / f"{stem}_mask.png"
    overlay_path = overlay_patient_dir / f"{stem}_overlay.png"

    overlay = create_overlay(image, mask)

    mask_saved = cv2.imwrite(str(mask_path), mask)
    overlay_saved = cv2.imwrite(str(overlay_path), overlay)

    if not mask_saved or not overlay_saved:
        raise IOError(f"Could not save results for {image_path.name}")

    # Verify that the files exist and are readable.
    saved_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if saved_mask is None:
        raise IOError(f"Saved mask could not be verified: {mask_path}")

    print("[SAVED] Mask:", mask_path)
    print("[SAVED] Overlay:", overlay_path)


# ============================================================
# 10. PROCESS ONE IMAGE
# ============================================================

def process_image(image_path, patient_name):
    print("\n" + "=" * 60)
    print("[IMAGE]", image_path.name)
    print("[PATIENT]", patient_name)
    print("=" * 60)

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

    if image is None:
        print("[ERROR] Could not load image. Skipping.")
        return "skip"

    mask_patient_dir = MASK_DIR / patient_name
    overlay_patient_dir = OVERLAY_DIR / patient_name

    mask_path = mask_patient_dir / f"{image_path.stem}_mask.png"
    overlay_path = overlay_patient_dir / f"{image_path.stem}_overlay.png"

    # Do not overwrite an already completed annotation.
    if mask_path.exists() and overlay_path.exists():
        print("[INFO] Annotation already exists. Skipping.")
        return "skip"

    while True:
        print("\n[STEP 1] Select a rectangle around the suspected lesion.")
        print("[TIP] Keep the ROI reasonably tight around the region.")

        roi = cv2.selectROI(
            "Select suspected lesion - ENTER to confirm, C to cancel",
            image,
            showCrosshair=True,
            fromCenter=False
        )

        cv2.destroyAllWindows()

        x, y, w, h = map(int, roi)

        if w == 0 or h == 0:
            print("[INFO] ROI selection cancelled.")
            return "skip"

        print("[INFO] Selected ROI:", roi)
        print("[INFO] Running GrabCut...")

        try:
            mask = apply_grabcut(image, roi)
        except (ValueError, cv2.error) as error:
            print("[ERROR]", error)
            print("[INFO] Please select another ROI.")
            continue

        foreground_pixels = cv2.countNonZero(mask)
        roi_area = w * h

        if foreground_pixels == 0:
            print("[WARNING] Empty mask. Nothing will be saved.")
            print("[INFO] Try a different, tighter ROI.")
            continue

        foreground_ratio = foreground_pixels / roi_area

        print("[INFO] Foreground pixels:", foreground_pixels)
        print("[INFO] Foreground ratio:", round(foreground_ratio, 4))

        if foreground_ratio < 0.01:
            print("[WARNING] Very small candidate region. Review carefully.")

        if foreground_ratio > 0.90:
            print("[WARNING] Almost the entire ROI was selected. Review carefully.")

        print("[IMPORTANT] Check that the green region follows the suspected lesion.")
        print("[IMPORTANT] Do not save if the segmentation is incorrect.")

        action = display_results(image, mask)

        if action == "save":
            save_results(image, mask, patient_name, image_path)
            return "saved"

        if action == "retry":
            print("[INFO] Restarting ROI selection...")
            continue

        if action == "skip":
            print("[INFO] Image skipped.")
            return "skip"

        if action == "quit":
            return "quit"


# ============================================================
# 11. MAIN
# ============================================================

def main():
    print("\n==============================================")
    print(" BREAST MRI - SEMI-AUTOMATIC ANNOTATION")
    print(" OpenCV GrabCut")
    print("==============================================\n")

    if not INPUT_DIR.exists():
        print("[ERROR] Input directory does not exist:")
        print(INPUT_DIR)
        return

    MASK_DIR.mkdir(parents=True, exist_ok=True)
    OVERLAY_DIR.mkdir(parents=True, exist_ok=True)

    patient_dirs = sorted(
        [folder for folder in INPUT_DIR.iterdir() if folder.is_dir()],
        key=lambda folder: folder.name.lower()
    )

    if not patient_dirs:
        print("[ERROR] No patient folders found in:", INPUT_DIR)
        return

    total_images = 0
    saved_images = 0
    skipped_images = 0

    for patient_dir in patient_dirs:
        patient_name = patient_dir.name

        image_paths = sorted(
            [
                path for path in patient_dir.rglob("*")
                if path.is_file()
                and path.suffix.lower() in SUPPORTED_EXTENSIONS
            ],
            key=lambda path: path.name.lower()
        )

        if not image_paths:
            continue

        print("\n\n############################################")
        print("[PATIENT]", patient_name)
        print("[IMAGES FOUND]", len(image_paths))
        print("############################################")

        for image_path in image_paths:
            total_images += 1

            result = process_image(image_path, patient_name)

            if result == "saved":
                saved_images += 1
            elif result == "skip":
                skipped_images += 1
            elif result == "quit":
                print("\n[INFO] User requested program termination.")
                print_summary(total_images, saved_images, skipped_images)
                return

    print_summary(total_images, saved_images, skipped_images)


# ============================================================
# 12. SUMMARY
# ============================================================

def print_summary(total, saved, skipped):
    print("\n==============================================")
    print(" ANNOTATION SUMMARY")
    print("==============================================")
    print("Images processed :", total)
    print("Masks saved      :", saved)
    print("Images skipped   :", skipped)
    print("Masks directory  :", MASK_DIR)
    print("Overlays directory:", OVERLAY_DIR)
    print("==============================================")


if __name__ == "__main__":
    main()
