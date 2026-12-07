import torch
from torchvision import transforms
from PIL import Image
import os
import matplotlib.pyplot as plt

from degradation_layer import DegradationLayer

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
DATASET_DIR = 'dataset/train'

# ── AUTO PICK IMAGE ──────────────────────
def get_sample_image():
    for root, _, files in os.walk(DATASET_DIR):
        for f in files:
            if f.lower().endswith(('.jpg', '.png', '.jpeg')):
                return os.path.join(root, f)
    return None

img_path = get_sample_image()
print("Using:", img_path)

# ── LOAD IMAGE ───────────────────────────
img = Image.open(img_path).convert('RGB')

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

input_tensor = transform(img).unsqueeze(0).to(DEVICE)

# ── LOAD YOUR DEGRADATION LAYER ──────────
degradation = DegradationLayer(severity=1.0).to(DEVICE)

# 🚨 THIS IS THE MOST IMPORTANT LINE
degradation.train()   # MUST BE TRAIN MODE

# ── APPLY MULTIPLE TIMES (to force visible effect) ──
with torch.no_grad():
    degraded = input_tensor.clone()
    for _ in range(3):   # apply multiple times for stronger effect
        degraded = degradation(degraded)

# ── CONVERT BACK ─────────────────────────
to_pil = transforms.ToPILImage()

original = to_pil(input_tensor.squeeze().cpu())
degraded_img = to_pil(degraded.squeeze().cpu())

# ── SHOW SIDE BY SIDE ────────────────────
plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.title("Original")
plt.imshow(original)
plt.axis('off')

plt.subplot(1,2,2)
plt.title("Degraded (VISIBLE)")
plt.imshow(degraded_img)
plt.axis('off')

plt.show()

# ── SAVE ALSO ────────────────────────────
original.save("original.png")
degraded_img.save("degraded.png")

print("✅ Saved: original.png & degraded.png")