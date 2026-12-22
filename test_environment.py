
import torch
import monai
import numpy as np
import pandas as pd
import cv2

print("===== BREAST MRI SEGMENTATION =====")
print("PyTorch:", torch.__version__)
print("MONAI:", monai.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("OpenCV:", cv2.__version__)

print("GPU available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("\nEnvironment successfully initialized!")
