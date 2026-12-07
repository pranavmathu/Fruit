import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO
from model import FruitFreshnessModel
from degradation_layer import DegradationLayer   # ✅ NEW

device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------
# LOAD YOLO
# ---------------------------
yolo_model = YOLO("best.pt")

# ---------------------------
# LOAD STAGE 4 MODEL
# ---------------------------
model = FruitFreshnessModel().to(device)

checkpoint = torch.load("stage4_best.pth", map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])

model.set_test_mode()
model.eval()

type_names  = ["apple","banana","orange"]
fresh_names = ["rotten","fresh"]

# ---------------------------
# INIT DEGRADATION
# ---------------------------
deg_layer = DegradationLayer(severity=0.6).to(device)
deg_layer.train()   # simulate real-world degradation

# ---------------------------
# LOAD IMAGE
# ---------------------------
img_path = r"D:\fruit_copy\apple_orange.jpg"
img = cv2.imread(img_path)

# ---------------------------
# APPLY DEGRADATION
# ---------------------------
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

img_tensor = torch.from_numpy(img_rgb).float() / 255.0
img_tensor = img_tensor.permute(2,0,1).unsqueeze(0).to(device)

with torch.no_grad():
    degraded_tensor = deg_layer(img_tensor)

img_deg = degraded_tensor.squeeze(0).permute(1,2,0).cpu().numpy()
img_deg = (img_deg * 255).astype(np.uint8)

img_deg_bgr = cv2.cvtColor(img_deg, cv2.COLOR_RGB2BGR)

# ---------------------------
# YOLO ON DEGRADED IMAGE
# ---------------------------
results = yolo_model(img_deg_bgr, conf=0.25)

img_display = results[0].plot()
img_display = cv2.cvtColor(img_display, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(8,6))
plt.imshow(img_display)
plt.title("YOLO on Degraded Image")
plt.axis("off")
plt.show()

# ---------------------------
# PROCESS EACH DETECTION
# ---------------------------
for i, box in enumerate(results[0].boxes):

    x1, y1, x2, y2 = map(int, box.xyxy[0])
    crop = img_deg_bgr[y1:y2, x1:x2]

    if crop.size == 0:
        continue

    crop_resized = cv2.resize(crop, (224, 224))
    crop_rgb = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2RGB)

    crop_tensor = torch.from_numpy(crop_rgb).float() / 255.0
    crop_tensor = crop_tensor.permute(2,0,1).unsqueeze(0).to(device)

    # Normalize
    mean = torch.tensor([0.485,0.456,0.406]).view(1,3,1,1).to(device)
    std  = torch.tensor([0.229,0.224,0.225]).view(1,3,1,1).to(device)
    crop_tensor = (crop_tensor - mean) / std

    # ---------------------------
    # STAGE 4 INFERENCE
    # ---------------------------
    with torch.no_grad():
        outputs = model(crop_tensor)

    type_pred  = torch.argmax(outputs['type'], dim=1).item()
    fresh_pred = torch.argmax(outputs['fresh'], dim=1).item()
    score      = outputs['score'].item()

    fruit_name = type_names[type_pred]
    freshness  = fresh_names[fresh_pred]

    print(f"\nFruit {i}:")
    print(f"Type       : {fruit_name}")
    print(f"Freshness  : {freshness}")
    print(f"Score      : {score:.2f}")

    plt.figure()
    plt.imshow(crop_rgb)
    plt.title(f"{fruit_name} | {freshness} ({score:.2f})")
    plt.axis("off")
    plt.show()