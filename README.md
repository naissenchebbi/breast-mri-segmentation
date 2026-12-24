# Breast MRI Segmentation Using Deep Learning

## 1. Project Overview

This project aims to develop a Deep Learning-based system for the automatic segmentation of Regions of Interest (ROI) in Breast Magnetic Resonance Imaging (MRI).

The project focuses on the complete medical image segmentation pipeline, including dataset exploration, manual Ground Truth annotation, image preprocessing, Deep Learning model development, evaluation, and integration into an interactive application.

This is an academic project developed as part of the Computer Science Data Science curriculum (2026–2027).

**Dataset:** Breast MRI – ACR5 category  
**Image format:** JPEG (.jpg)  
**Annotation tool:** 3D Slicer

## 2. Project Objectives

- Explore and analyze the provided Breast MRI dataset.
- Understand the organization of images and patient identifiers.
- Create segmentation Ground Truth masks using 3D Slicer.
- Build and validate an annotated dataset.
- Develop an image preprocessing pipeline.
- Implement and compare at least three segmentation approaches.
- Train and evaluate Deep Learning models.
- Analyze segmentation performance and prediction errors.
- Develop an interactive application for automatic segmentation.

## 3. Dataset Description

The project uses an anonymized Breast MRI dataset provided for academic purposes.

The assigned subset belongs to the **ACR5 category**.

Images are provided in JPEG format and follow a naming convention containing information such as:

- ACR category.
- Anonymized patient identifier.
- MRI acquisition phase (W0–W7).
- Image index.

Example:

`ACR5_72_W7_36.jpg`

The dataset contains more than 1,000 images.

**Important:** Images belonging to the same patient must remain in the same dataset split to prevent data leakage.

Medical images and their associated annotations are confidential and must not be published or redistributed without explicit authorization.

## 4. Ground Truth Annotation

Segmentation masks will be manually created using 3D Slicer.

Each annotated image will be associated with a corresponding PNG mask.

Mask convention:

- 0: Background
- 1 or 255: Region of Interest (ROI)

The annotation process includes:

- Image visualization.
- ROI identification.
- Manual segmentation.
- Mask verification.
- Annotation quality control.

The original annotations and corresponding visualizations will be preserved.

## 5. Data Preprocessing

The preprocessing pipeline will include:

- Loading image-mask pairs.
- Checking image-mask correspondence.
- Image resizing when necessary.
- Intensity normalization.
- Data augmentation.
- Train/Validation/Test splitting at patient level.

All geometric transformations will be applied consistently to images and masks.

## 6. Deep Learning Models

At least three segmentation approaches will be implemented and compared.

### Approach 1: Classical U-Net
- U-Net architecture implementation.
- Encoder-decoder structure.
- Skip connections.
- Model training and evaluation.

### Approach 2: Advanced Architecture
An advanced segmentation architecture will be investigated, such as:

- U-Net++
- Attention U-Net
- ResUNet

### Approach 3: Model Improvement
An improvement strategy will be explored, such as:

- Loss function optimization.
- Data augmentation.
- Hyperparameter tuning.
- Pretrained encoder.
- Regularization.

## 7. Model Evaluation

Models will be evaluated using:

- Dice Similarity Coefficient (DSC).
- Intersection over Union (IoU).
- Precision.
- Recall.
- Validation Loss.

Experiments will include learning curves, prediction visualizations, and comparative analysis.

The final evaluation will use an independent test set.

## 8. Interactive Application

An interactive application will be developed to:

- Upload a Breast MRI image.
- Display the original image.
- Generate a segmentation mask using the trained model.
- Display the predicted mask.
- Visualize the overlay between the original image and prediction.

The application may use React.js and FastAPI or another suitable framework.

## 9. Technologies

- Python
- PyTorch
- MONAI
- NumPy
- Pandas
- Matplotlib
- Pillow
- 3D Slicer
- FastAPI
- React.js
- Git and GitHub

## 10. Project Structure

```text
Breast-MRI-Segmentation/
│
├── data/
│   ├── raw_images/
│   ├── images/
│   ├── masks/
│   ├── slicer_annotations/
│   ├── overlays/
│   └── splits/
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_evaluation.ipynb
│
├── src/
│   ├── models/
│   ├── dataset.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── validate_masks.py
│
├── backend/
├── frontend/
├── configs/
├── experiments/
├── models/
├── results/
├── docs/
│
├── README.md
└── requirements.txt
```

## 11. Deliverables

- Annotated Breast MRI dataset.
- Ground Truth segmentation masks.
- Editable annotation files.
- Dataset validation scripts.
- Preprocessing scripts.
- Three trained and evaluated segmentation approaches.
- Comparative experimental results.
- Final trained model.
- Functional interactive application.
- Technical report.
- GitHub repository containing source code and documentation.

## 12. Collaboration

This project is developed collaboratively by two students.

Both contributors participate in the understanding, implementation, experimentation, evaluation, and documentation of the project.

## 13. Project Status

**Current stage:** Dataset exploration and project initialization.

## 14. Disclaimer

This project is an academic research prototype intended exclusively for educational purposes.

It is not designed, validated, or intended for clinical diagnosis or medical decision-making.