import torch
import cv2
import numpy as np
from ultralytics import YOLO
from degradation_layer import DegradationLayer

# Load model
model = YOLO(r"D:\fruit_copy\runs\detect\yolo_runs\fruit_degradation_v4\weights\best.pt")

# Load image
img_path = r"D:\fruit_copy\pom.jpg"
img = cv2.imread(img_path)

if img is None:
    raise ValueError("Image not found")

# Convert to tensor [0,1]
img_tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
img_tensor = img_tensor.unsqueeze(0)

# Apply degradation
deg = DegradationLayer(severity=0.7)
deg.train()  # force degradation ON

with torch.no_grad():
    degraded_tensor = deg(img_tensor)

# Convert back to image
degraded = (degraded_tensor.squeeze(0).permute(1, 2, 0).numpy() * 255).astype("uint8")

# ✅ FIX: make contiguous (prevents crash)
degraded = np.ascontiguousarray(degraded)

# Run YOLO (NO saving)
results = model(degraded, conf=0.4)

# Show only (safe display)
try:
    results[0].show()
except:
    # fallback if show() fails
    cv2.imshow("Result", results[0].plot())
    cv2.waitKey(0)
    cv2.destroyAllWindows()