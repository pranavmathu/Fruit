"""
train_with_degradation.py  —  DEFINITIVE v4
=============================================
YOLOv8n trained on CLEAN + DEGRADED fruit images.

ROOT CAUSE OF PREVIOUS ERROR:
  trainer.batch does NOT exist as an attribute in modern Ultralytics.
  The previous fix (collate_fn wrap) also risks issues across versions.

THIS VERSION uses the OFFICIAL Ultralytics pattern:
  → Subclass DetectionTrainer and override preprocess_batch()
  → preprocess_batch() is called by Ultralytics on EVERY batch,
    it receives the fully-formed batch dict, and you return it modified.
  → This is exactly how YOLOWorld does it (from official docs).
  → Zero hacks. Zero version-specific assumptions.

Usage:
  python train_with_degradation.py
  python train_with_degradation.py --epochs 60 --batch 2
  python train_with_degradation.py --resume
"""

import os
import sys
import signal
import shutil
import argparse
import time
import atexit
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer

# ── Import your degradation layer ────────────────────────────────────────────
try:
    from degradation_layer import DegradationLayer
except ImportError:
    print("\n[ERROR] degradation_layer.py not found in this folder!\n")
    sys.exit(1)


# ═════════════════════════════════════════════════════════════════════════════
#  ARGUMENT PARSING
# ═════════════════════════════════════════════════════════════════════════════
parser = argparse.ArgumentParser()
parser.add_argument("--data",   default="yolo_fruit_dataset/data.yaml")
parser.add_argument("--epochs", type=int, default=80)
parser.add_argument("--imgsz",  type=int, default=416)
parser.add_argument("--batch",  type=int, default=4)
parser.add_argument("--resume", action="store_true")
args = parser.parse_args()

# ═════════════════════════════════════════════════════════════════════════════
#  CONFIG
# ═════════════════════════════════════════════════════════════════════════════
DATA_YAML = args.data
SAVE_AS   = "best_fruit_model.pt"
PROJECT   = "yolo_runs"
RUN_NAME  = "fruit_degradation_v4"
EPOCHS    = args.epochs
IMG_SIZE  = args.imgsz
BATCH     = args.batch
WORKERS   = 0
PATIENCE  = 25

CLASS_NAMES = ["apple", "banana", "orange"]
MAX_TRAINING_SECONDS = 6.5 * 3600

WEIGHTS_DIR = Path(PROJECT) / RUN_NAME / "weights"
BEST_PT     = WEIGHTS_DIR / "best.pt"
LAST_PT     = WEIGHTS_DIR / "last.pt"

# ── Curriculum: (end_epoch, severity, mix_ratio) ─────────────────────────────
CURRICULUM = [
    (15, 0.00, 0.00),   # Stage 1: 100% clean
    (35, 0.35, 0.30),   # Stage 2: mild,   30% degraded
    (55, 0.65, 0.50),   # Stage 3: medium, 50% degraded
    (80, 1.00, 0.70),   # Stage 4: heavy,  70% degraded
]


# ═════════════════════════════════════════════════════════════════════════════
#  GLOBAL STATE  (shared between trainer and callbacks)
# ═════════════════════════════════════════════════════════════════════════════
_state = {
    "severity"      : 0.0,
    "mix_ratio"     : 0.0,
    "current_epoch" : 0,
    "stage"         : 1,
    "train_start"   : time.time(),
    "best_map50"    : 0.0,
    "epoch_times"   : [],
}

# One shared DegradationLayer instance
_degrad = DegradationLayer(severity=0.0)
_degrad.train()


# ═════════════════════════════════════════════════════════════════════════════
#  SAFE EXIT
# ═════════════════════════════════════════════════════════════════════════════
_exit_called = False

def _safe_exit(signum=None, frame=None):
    global _exit_called
    if _exit_called:
        return
    _exit_called = True

    print("\n" + "━" * 55)
    print("  STOPPED  →  saving best model…")
    saved = False
    for candidate in [BEST_PT, LAST_PT]:
        if candidate.exists():
            shutil.copy(str(candidate), SAVE_AS)
            elapsed = (time.time() - _state["train_start"]) / 60
            print(f"  ✓ Saved        → {SAVE_AS}")
            print(f"  ✓ Best mAP@50  → {_state['best_map50']*100:.1f}%")
            print(f"  ✓ Epoch        → {_state['current_epoch']}")
            print(f"  ✓ Time elapsed → {elapsed:.1f} min")
            saved = True
            break
    if not saved:
        print("  ✗ No weights yet (training didn't finish epoch 1).")
    print("━" * 55)
    if signum is not None:
        os._exit(0)

signal.signal(signal.SIGINT,  _safe_exit)
signal.signal(signal.SIGTERM, _safe_exit)
atexit.register(_safe_exit)


# ═════════════════════════════════════════════════════════════════════════════
#  CURRICULUM HELPER
# ═════════════════════════════════════════════════════════════════════════════
def get_curriculum_params(epoch: int):
    prev_end, prev_sev = 0, 0.0
    for end_ep, sev, mix in CURRICULUM:
        if epoch <= end_ep:
            stage_len  = max(end_ep - prev_end, 1)
            stage_pos  = epoch - prev_end
            interp_sev = prev_sev + (sev - prev_sev) * (stage_pos / stage_len)
            return round(interp_sev, 3), mix
        prev_end, prev_sev = end_ep, sev
    return 1.0, 0.70


# ═════════════════════════════════════════════════════════════════════════════
#  CUSTOM TRAINER  ←  THE ACTUAL FIX
#
#  preprocess_batch() is the OFFICIAL Ultralytics override point.
#  It is called internally by the training loop on every single batch.
#  It receives the complete batch dict and must return it (modified or not).
#  Source: https://docs.ultralytics.com/reference/engine/trainer/
#          https://docs.ultralytics.com/reference/models/yolo/world/train/
#
#  No trainer.batch attribute. No collate_fn hacks. This is the right way.
# ═════════════════════════════════════════════════════════════════════════════
class DegradationTrainer(DetectionTrainer):
    def preprocess_batch(self, batch):
        # Step 1: standard Ultralytics preprocessing (moves to device, normalises)
        batch = super().preprocess_batch(batch)

        mix_ratio = _state["mix_ratio"]
        if mix_ratio < 0.01:
            return batch   # Stage 1 — pure clean, skip degradation entirely

        imgs = batch["img"]    # (B, 3, H, W) float32, already on device
        B    = imgs.shape[0]
        n_deg = max(1, int(B * mix_ratio))
        deg_idx = torch.randperm(B, device=imgs.device)[:n_deg]

        # Move degradation layer to same device as images
        _degrad.to(imgs.device)
        _degrad.train()

        with torch.no_grad():
            for idx in deg_idx:
                img_in    = imgs[idx].unsqueeze(0)         # (1, 3, H, W)
                degraded  = _degrad(img_in).squeeze(0).clamp(0.0, 1.0)
                imgs[idx] = degraded

        batch["img"] = imgs
        return batch


# ═════════════════════════════════════════════════════════════════════════════
#  YOLO CALLBACKS  (epoch-level only)
# ═════════════════════════════════════════════════════════════════════════════
def on_train_epoch_start(trainer):
    epoch = trainer.epoch + 1
    _state["current_epoch"] = epoch

    severity, mix_ratio = get_curriculum_params(epoch)
    _degrad.update_severity(severity)
    _state["severity"]  = severity
    _state["mix_ratio"] = mix_ratio

    for i, (end_ep, *_) in enumerate(CURRICULUM, 1):
        if epoch <= end_ep:
            _state["stage"] = i
            break

    elapsed = time.time() - _state["train_start"]
    if elapsed > MAX_TRAINING_SECONDS:
        print(f"\n  ⏱  Time limit reached ({elapsed/3600:.1f}h). Stopping…")
        trainer.stop = True
        return

    if _state["epoch_times"]:
        avg     = sum(_state["epoch_times"]) / len(_state["epoch_times"])
        eta_min = avg * (EPOCHS - epoch) / 60
        eta_str = f"ETA ≈ {eta_min:.0f} min"
    else:
        eta_str = "calculating…"

    if epoch == 1 or epoch % 5 == 0:
        print(f"\n  ┌─ Epoch {epoch:>3}/{EPOCHS}  "
              f"Stage {_state['stage']}  "
              f"Severity={severity:.2f}  "
              f"Degraded={int(mix_ratio*100)}%  {eta_str}")

    _state["_ep_t"] = time.time()


def on_train_epoch_end(trainer):
    if "_ep_t" in _state:
        _state["epoch_times"].append(time.time() - _state["_ep_t"])
        _state["epoch_times"] = _state["epoch_times"][-10:]

    metrics = getattr(trainer, "metrics", {})
    map50   = metrics.get("metrics/mAP50(B)", 0.0)
    if map50 > _state["best_map50"]:
        _state["best_map50"] = map50

    ep = _state["current_epoch"]
    if ep == 1 or ep % 5 == 0:
        box = metrics.get("train/box_loss", 0)
        cls = metrics.get("train/cls_loss", 0)
        print(f"  └─ mAP@50={map50*100:.1f}%  "
              f"box={box:.3f}  cls={cls:.3f}  "
              f"best={_state['best_map50']*100:.1f}%")


# ═════════════════════════════════════════════════════════════════════════════
#  BANNER
# ═════════════════════════════════════════════════════════════════════════════
device = "cuda" if torch.cuda.is_available() else "cpu"

print()
print("═" * 62)
print("  YOLO FRUIT DETECTION  —  CURRICULUM DEGRADATION  v4 FINAL")
print("═" * 62)
print(f"  Device  : {device.upper()}")
print(f"  Epochs  : {EPOCHS}  |  Batch: {BATCH}  |  ImgSz: {IMG_SIZE}")
print(f"  Output  : {SAVE_AS}")
print(f"  Method  : preprocess_batch() override (official Ultralytics API)")
print()
print(f"  Curriculum:")
prev = 0
for i, (end, sev, mix) in enumerate(CURRICULUM, 1):
    print(f"    Stage {i}: epochs {prev+1:>2}–{end:<3}  "
          f"severity={sev:.2f}  {int(mix*100)}% degraded")
    prev = end
print()
print("  Ctrl+C any time → best model auto-saved")
print("═" * 62)
print()


# ═════════════════════════════════════════════════════════════════════════════
#  BUILD MODEL + REGISTER CALLBACKS
# ═════════════════════════════════════════════════════════════════════════════
if args.resume and LAST_PT.exists():
    print(f"  Resuming from {LAST_PT}…\n")
    model = YOLO(str(LAST_PT))
else:
    model = YOLO("yolov8n.pt")

model.add_callback("on_train_epoch_start", on_train_epoch_start)
model.add_callback("on_train_epoch_end",   on_train_epoch_end)


# ═════════════════════════════════════════════════════════════════════════════
#  TRAIN  — trainer=DegradationTrainer is the key parameter
# ═════════════════════════════════════════════════════════════════════════════
_state["train_start"] = time.time()

model.train(
    data     = DATA_YAML,
    epochs   = EPOCHS,
    imgsz    = IMG_SIZE,
    batch    = BATCH,
    patience = PATIENCE,
    device   = device,
    workers  = WORKERS,
    project  = PROJECT,
    name     = RUN_NAME,
    exist_ok = True,
    save     = True,
    plots    = True,
    cache    = True,

    # ← THE KEY LINE: use our custom trainer with preprocess_batch override
    trainer  = DegradationTrainer,

    # Optimizer
    optimizer      = "SGD",
    lr0            = 0.01,
    lrf            = 0.01,
    momentum       = 0.937,
    weight_decay   = 0.0005,
    warmup_epochs  = 3.0,
    warmup_bias_lr = 0.1,

    # Geometric augmentation
    degrees   = 10.0,
    translate = 0.1,
    scale     = 0.5,
    shear     = 2.0,
    flipud    = 0.05,
    fliplr    = 0.5,

    # Colour (mild — DegradationLayer already handles noise/JPEG)
    hsv_h = 0.015,
    hsv_s = 0.5,
    hsv_v = 0.3,

    # Mosaic
    mosaic       = 0.8,
    mixup        = 0.1,
    copy_paste   = 0.0,
    close_mosaic = 10,

    label_smoothing = 0.05,
)


# ═════════════════════════════════════════════════════════════════════════════
#  POST-TRAINING EVALUATION
# ═════════════════════════════════════════════════════════════════════════════
elapsed_min = (time.time() - _state["train_start"]) / 60
print(f"\n  Training done in {elapsed_min:.1f} minutes.\n")

best_model = YOLO(str(BEST_PT)) if BEST_PT.exists() else model

print("  Validating on CLEAN images (honest mAP)…\n")
metrics = best_model.val(
    data    = DATA_YAML,
    imgsz   = IMG_SIZE,
    conf    = 0.001,
    iou     = 0.6,
    verbose = False,
)

mp      = metrics.box.mp
mr      = metrics.box.mr
map50   = metrics.box.map50
map5095 = metrics.box.map
ap50    = metrics.box.ap50
p_cls   = metrics.box.p
r_cls   = metrics.box.r

print()
print("═" * 62)
print("  FINAL RESULTS")
print("═" * 62)
print(f"  Precision (avg)  : {mp*100:.1f}%")
print(f"  Recall (avg)     : {mr*100:.1f}%")
print(f"  mAP@50           : {map50*100:.1f}%  ← key metric")
print(f"  mAP@50-95        : {map5095*100:.1f}%")
print()
print(f"  {'Class':<14} {'P':>8} {'R':>8} {'AP@50':>8}")
print(f"  {'─'*42}")
for i, name in enumerate(CLASS_NAMES):
    p  = p_cls[i] if i < len(p_cls) else 0.0
    r  = r_cls[i] if i < len(r_cls) else 0.0
    ap = ap50[i]  if i < len(ap50)  else 0.0
    print(f"  {name:<14} {p*100:>7.1f}% {r*100:>7.1f}% {ap*100:>7.1f}%")
print()

if   map50 >= 0.90: grade = "EXCELLENT ★★★"
elif map50 >= 0.80: grade = "GOOD — deploy ready ★★"
elif map50 >= 0.70: grade = "ACCEPTABLE ★"
else:               grade = "NEEDS MORE DATA"
print(f"  Result: {map50*100:.1f}% mAP@50  →  {grade}")
print()
print(f"  {'mAP@50 >= 80%':<22}: {'PASS' if map50 >= 0.80 else 'not reached'}")
print(f"  {'Precision >= 80%':<22}: {'PASS' if mp    >= 0.80 else 'not reached'}")
print(f"  {'Recall >= 75%':<22}: {'PASS' if mr    >= 0.75 else 'not reached'}")
print()

if BEST_PT.exists():
    shutil.copy(str(BEST_PT), SAVE_AS)
    print(f"  ✓ Model saved  → {SAVE_AS}")
    print(f"  ✓ Curves       → {PROJECT}/{RUN_NAME}/results.png")

print()
print("  Test on a photo:")
print("    from ultralytics import YOLO")
print("    model = YOLO('best_fruit_model.pt')")
print("    results = model('your_photo.jpg', conf=0.4)")
print("    results[0].show()")
print("═" * 62)