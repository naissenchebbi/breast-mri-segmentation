
import slicer
import qt
import vtk
import csv
import numpy as np

from pathlib import Path

# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

PROJECT_DIR = Path(r"C:\Users\Lenovo\breast-mri-segmentation")

IMAGES_DIR = PROJECT_DIR / "data" / "selection" / "choisies"
ANNOTATIONS_DIR = PROJECT_DIR / "data" / "annotations"
MASKS_DIR = PROJECT_DIR / "data" / "annotations_masks"
OVERLAYS_DIR = PROJECT_DIR / "data" / "overlays"

PROGRESS_FILE = PROJECT_DIR / "data" / "annotation_progress.csv"

for folder in [
    ANNOTATIONS_DIR,
    MASKS_DIR,
    OVERLAYS_DIR
]:
    folder.mkdir(parents=True, exist_ok=True)

# =====================================================
# 2. FIND IMAGES
# =====================================================

images = sorted(IMAGES_DIR.glob("Patient_*/*.jpg"))

if not images:
    raise RuntimeError(
        "No JPG images found in: " + str(IMAGES_DIR)
    )

# =====================================================
# 3. READ PREVIOUS PROGRESS
# =====================================================

completed = set()

if PROGRESS_FILE.exists():

    with open(
        PROGRESS_FILE,
        "r",
        newline="",
        encoding="utf-8"
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            if row.get("status") == "annotated":

                completed.add(
                    (row["patient"], row["filename"])
                )

# Do not reload already annotated images or images
# that already have a saved binary mask.

pending = []

for path in images:

    key = (path.parent.name, path.name)

    existing_mask = (
        MASKS_DIR /
        path.parent.name /
        (path.stem + "_mask.png")
    )

    if key in completed:
        continue

    if existing_mask.exists():
        print("Already has a mask, skipping:", path.name)
        continue

    pending.append(path)

# =====================================================
# 4. GLOBAL VARIABLES
# =====================================================

index = 0

current_path = None
current_volume = None
current_segmentation = None

window = None
status_label = None

# =====================================================
# 5. PROGRESS RECORDING
# =====================================================

def record_progress(path, status):

    file_exists = PROGRESS_FILE.exists()

    with open(
        PROGRESS_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "patient",
                "filename",
                "status"
            ]
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow({
            "patient": path.parent.name,
            "filename": path.name,
            "status": status
        })

# =====================================================
# 6. CREATE PNG FROM NUMPY ARRAY
# =====================================================

def save_png(array, output_path):

    height, width = array.shape[:2]

    channels = 1 if array.ndim == 2 else array.shape[2]

    image = vtk.vtkImageData()

    image.SetDimensions(width, height, 1)

    if channels == 1:

        image.AllocateScalars(
            vtk.VTK_UNSIGNED_CHAR,
            1
        )

    else:

        image.AllocateScalars(
            vtk.VTK_UNSIGNED_CHAR,
            3
        )

    for y in range(height):

        for x in range(width):

            pixel = array[height - 1 - y, x]

            if channels == 1:

                image.SetScalarComponentFromDouble(
                    x, y, 0, 0, int(pixel)
                )

            else:

                for c in range(3):

                    image.SetScalarComponentFromDouble(
                        x, y, 0, c, int(pixel[c])
                    )

    writer = vtk.vtkPNGWriter()

    writer.SetFileName(str(output_path))
    writer.SetInputData(image)
    writer.Write()

# =====================================================
# 7. LOAD NEXT IMAGE
# =====================================================

def load_next():

    global index
    global current_path
    global current_volume
    global current_segmentation

    slicer.mrmlScene.Clear(0)

    current_volume = None
    current_segmentation = None
    current_path = None

    while index < len(pending):

        path = pending[index]
        index += 1

        try:

            current_path = path

            current_volume = slicer.util.loadVolume(
                str(path),
                {"singleFile": True}
            )

            current_volume.SetName(path.stem)

            current_segmentation = (
                slicer.mrmlScene.AddNewNodeByClass(
                    "vtkMRMLSegmentationNode",
                    path.stem + "_Segmentation"
                )
            )

            current_segmentation.CreateDefaultDisplayNodes()

            current_segmentation.SetReferenceImageGeometryParameterFromVolumeNode(
                current_volume
            )

            current_segmentation.GetSegmentation().AddEmptySegment(
                "Tumor",
                "Tumor"
            )

            slicer.util.setSliceViewerLayers(
                background=current_volume
            )

            slicer.util.resetSliceViews()

            # Open Segment Editor automatically

            slicer.util.selectModule("SegmentEditor")

            editor_widget = (
                slicer.modules.segmenteditor
                .widgetRepresentation()
                .self()
                .editor
            )

            editor_widget.setSegmentationNode(
                current_segmentation
            )

            editor_widget.setSourceVolumeNode(
                current_volume
            )

            segment_id = (
                current_segmentation
                .GetSegmentation()
                .GetNthSegmentID(0)
            )

            editor_widget.setCurrentSegmentID(
                segment_id
            )

            status_label.setText(
                "Patient: " + path.parent.name +
                "\nImage: " + path.name +
                "\nProgress: " + str(index) +
                " / " + str(len(pending))
            )

            print("--------------------------------")
            print("CURRENT IMAGE:", path.name)
            print("PATIENT:", path.parent.name)
            print("PROGRESS:", index, "/", len(pending))
            print("--------------------------------")

            return

        except Exception as e:

            print("ERROR LOADING:", path)
            print(e)

            record_progress(path, "error")

            current_path = None
            current_volume = None
            current_segmentation = None

    status_label.setText(
        "All pending images processed."
    )

    print("ALL PENDING IMAGES PROCESSED.")

# =====================================================
# 8. SAVE ANNOTATION
# =====================================================

def save_current():

    global current_path
    global current_volume
    global current_segmentation

    if (
        current_path is None
        or current_volume is None
        or current_segmentation is None
    ):

        print("No image is currently loaded.")
        return False

    path = current_path
    patient = path.parent.name

    seg_folder = ANNOTATIONS_DIR / patient
    mask_folder = MASKS_DIR / patient
    overlay_folder = OVERLAYS_DIR / patient

    for folder in [
        seg_folder,
        mask_folder,
        overlay_folder
    ]:

        folder.mkdir(parents=True, exist_ok=True)

    seg_path = seg_folder / (
        path.stem + ".seg.nrrd"
    )

    mask_path = mask_folder / (
        path.stem + "_mask.png"
    )

    overlay_path = overlay_folder / (
        path.stem + "_overlay.png"
    )

    try:

        # Save segmentation

        if not slicer.util.saveNode(
            current_segmentation,
            str(seg_path)
        ):

            raise RuntimeError(
                "Could not save segmentation."
            )

        # Extract binary mask

        segment_id = (
            current_segmentation
            .GetSegmentation()
            .GetNthSegmentID(0)
        )

        mask = (
            slicer.util.arrayFromSegmentBinaryLabelmap(
                current_segmentation,
                segment_id,
                current_volume
            )
        )

        if mask.shape[0] != 1:

            raise RuntimeError(
                "Expected a single-slice image."
            )

        mask_2d = (
            mask[0].astype(np.uint8) * 255
        )

        # Save binary mask

        save_png(
            mask_2d,
            mask_path
        )

        # Prepare grayscale MRI image

        image_array = slicer.util.arrayFromVolume(
            current_volume
        )

        image_2d = image_array[0].astype(np.float32)

        minimum = float(image_2d.min())
        maximum = float(image_2d.max())

        if maximum > minimum:

            image_8bit = (
                (image_2d - minimum) /
                (maximum - minimum) * 255
            ).astype(np.uint8)

        else:

            image_8bit = np.zeros_like(
                image_2d,
                dtype=np.uint8
            )

        # Create RGB overlay

        overlay = np.stack(
            [image_8bit] * 3,
            axis=-1
        )

        # Draw red contour around tumor mask

        binary = mask_2d > 0

        interior = np.zeros_like(
            binary,
            dtype=bool
        )

        interior[1:-1, 1:-1] = (
            binary[1:-1, 1:-1] &
            binary[:-2, 1:-1] &
            binary[2:, 1:-1] &
            binary[1:-1, :-2] &
            binary[1:-1, 2:]
        )

        contour = binary & ~interior

        overlay[contour] = [255, 0, 0]

        # Save overlay

        save_png(
            overlay,
            overlay_path
        )

        # Record successful annotation

        record_progress(
            path,
            "annotated"
        )

        print("--------------------------------")
        print("ANNOTATION SAVED:", path.name)
        print("SEGMENTATION:", seg_path)
        print("MASK:", mask_path)
        print("OVERLAY:", overlay_path)
        print("--------------------------------")

        return True

    except Exception as e:

        print("ERROR SAVING ANNOTATION:")
        print(e)

        return False

# =====================================================
# 9. SAVE & NEXT
# =====================================================

def save_and_next():

    success = save_current()

    if success:
        load_next()
    else:
        print(
            "Image not advanced. Fix the saving error first."
        )

# =====================================================
# 10. SKIP IMAGE
# =====================================================

def skip_current():

    global current_path

    if current_path is None:
        return

    record_progress(
        current_path,
        "skipped"
    )

    print("SKIPPED:", current_path.name)

    load_next()

# =====================================================
# 11. USER INTERFACE
# =====================================================

window = qt.QWidget()

window.setWindowTitle(
    "Breast MRI - Batch Annotation"
)

layout = qt.QVBoxLayout(window)

status_label = qt.QLabel(
    "Preparing annotation workflow..."
)

layout.addWidget(status_label)

save_button = qt.QPushButton(
    "Save & Next"
)

skip_button = qt.QPushButton(
    "Skip Image"
)

layout.addWidget(save_button)
layout.addWidget(skip_button)

save_button.clicked.connect(
    save_and_next
)

skip_button.clicked.connect(
    skip_current
)

window.resize(350, 150)

window.show()

# =====================================================
# 12. START WORKFLOW
# =====================================================

print("================================")
print("BREAST MRI BATCH ANNOTATION")
print("================================")

print("Total images:", len(images))
print("Already annotated:", len(completed))
print("Remaining:", len(pending))

if pending:

    load_next()

else:

    status_label.setText(
        "No pending images to annotate."
    )

    print("No pending images found.")
