import slicer
import numpy as np
from pathlib import Path
import re
import vtk

# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(
    r"C:\Users\Lenovo\breast-mri-segmentation"
)

ANNOTATIONS_DIR = PROJECT_DIR / "data" / "annotations"
OUTPUT_DIR = PROJECT_DIR / "data" / "annotations_masks"

SEGMENT_NAME = "Tumor"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2. RECHERCHER LES ANNOTATIONS
# ============================================================

segmentation_files = list(
    ANNOTATIONS_DIR.rglob("*.seg.nrrd")
)

print("\n========== EXPORT DES MASQUES ==========")
print("Segmentations trouvées :", len(segmentation_files))

success = 0
errors = 0

# ============================================================
# 3. TRAITEMENT
# ============================================================

for seg_file in segmentation_files:

    seg_node = None

    try:
        print("\nTraitement :", seg_file.name)

        # Charger segmentation
        seg_node = slicer.util.loadSegmentation(
            str(seg_file)
        )

        # Identifier patient, phase et image
        match = re.search(
            r"Patient_(\d+)_W(\d+)_Image_(\d+)",
            seg_file.name
        )

        if not match:
            raise ValueError("Nom de segmentation incorrect.")

        patient_id, phase, image_number = match.groups()

        image_name = (
            f"Patient_{patient_id}_W{phase}_Image_{image_number}"
        )

        # Trouver image originale déjà chargée
        image_node = slicer.util.getNode(image_name)

        # Définir géométrie de référence
        seg_node.SetReferenceImageGeometryParameterFromVolumeNode(
            image_node
        )

        # Trouver segment Tumor
        segmentation = seg_node.GetSegmentation()

        segment_id = (
            segmentation.GetSegmentIdBySegmentName(SEGMENT_NAME)
        )

        if not segment_id:
            raise ValueError("Segment Tumor introuvable.")

        # Extraire masque
        mask = slicer.util.arrayFromSegmentBinaryLabelmap(
            seg_node,
            segment_id,
            image_node
        )

        # Exporter uniquement les coupes non vides
        exported = 0

        patient_output = OUTPUT_DIR / f"Patient_{patient_id}"
        patient_output.mkdir(parents=True, exist_ok=True)

        for slice_index in range(mask.shape[0]):

            mask_slice = (
                mask[slice_index] > 0
            ).astype(np.uint8) * 255

            if not np.any(mask_slice):
                continue

            output_name = (
                f"ACR5_{patient_id}_W{phase}_{image_number}"
                f"_mask.png"
            )

            output_path = patient_output / output_name

            # Créer un volume temporaire 2D
            vtk_array = vtk.vtkImageData()
            vtk_array.SetDimensions(
                mask_slice.shape[1],
                mask_slice.shape[0],
                1
            )
            vtk_array.AllocateScalars(vtk.VTK_UNSIGNED_CHAR, 1)

            for y in range(mask_slice.shape[0]):
                for x in range(mask_slice.shape[1]):
                    vtk_array.SetScalarComponentFromDouble(
                        x, y, 0, 0,
                        int(mask_slice[y, x])
                    )

            writer = vtk.vtkPNGWriter()
            writer.SetFileName(str(output_path))
            writer.SetInputData(vtk_array)
            writer.Write()

            print(
                "Masque exporté :",
                output_path,
                "| Coupe :",
                slice_index,
                "| Pixels :",
                int(np.count_nonzero(mask_slice))
            )

            exported += 1

        if exported == 0:
            raise ValueError("Aucun masque non vide.")

        success += 1

    except Exception as error:
        print("ERREUR :", error)
        errors += 1

    finally:
        if seg_node is not None:
            slicer.mrmlScene.RemoveNode(seg_node)

# ============================================================
# 4. BILAN
# ============================================================

print("\n========== BILAN FINAL ==========")
print("Segmentations exportées :", success)
print("Erreurs :", errors)
print("Dossier :", OUTPUT_DIR)
print("================================")