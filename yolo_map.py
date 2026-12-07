"""
Step 1: Remap Fruitectives dataset (26 classes) → 3 classes only
         apple=0, banana=1, orange=2  — everything else discarded
"""

import shutil
import yaml
from pathlib import Path

# ── CONFIG — change these if your paths are different ─────────────────────────
SRC_ROOT = Path('dataset2')
OUT_ROOT = Path('yolo_fruit_dataset')
# ─────────────────────────────────────────────────────────────────────────────

# From data.yaml you ran earlier:
# 0=Apple Overripe, 1=Apple Ripe, 2=Apple Rotten, 3=Apple Unripe
# 4=Banana Overripe, 5=Banana Ripe, 6=Banana Rotten, 7=Banana Unripe
# 16=Orange Overripe, 17=Orange Ripe, 18=Orange Rotten, 19=Orange Unripe
# Everything else → skip

REMAP = {
    0: 0,  1: 0,  2: 0,  3: 0,   # apple variants  → 0
    4: 1,  5: 1,  6: 1,  7: 1,   # banana variants → 1
    16: 2, 17: 2, 18: 2, 19: 2,  # orange variants → 2
}

NEW_NAMES = ['apple', 'banana', 'orange']


def remap_label_file(src_path):
    """Returns list of remapped label lines, or empty list if nothing to keep."""
    try:
        text = src_path.read_text(encoding='utf-8')
    except UnicodeDecodeError:
        text = src_path.read_bytes().decode('latin-1')

    out_lines = []
    for line in text.strip().splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        old_id = int(parts[0])
        new_id = REMAP.get(old_id, -1)
        if new_id == -1:
            continue
        out_lines.append(f"{new_id} " + " ".join(parts[1:]))
    return out_lines


# Track counts
box_counts   = {0: 0, 1: 0, 2: 0}
image_counts = {}

for split in ['train', 'valid', 'test']:
    lbl_src = SRC_ROOT / split / 'labels'
    img_src = SRC_ROOT / split / 'images'

    out_split = 'val' if split == 'valid' else split
    lbl_dst   = OUT_ROOT / out_split / 'labels'
    img_dst   = OUT_ROOT / out_split / 'images'
    lbl_dst.mkdir(parents=True, exist_ok=True)
    img_dst.mkdir(parents=True, exist_ok=True)

    if not lbl_src.exists():
        print(f"  {split}: not found, skipping")
        continue

    kept = skipped = 0

    for lbl_file in sorted(lbl_src.glob('*.txt')):
        stem = lbl_file.stem

        # Find image
        img_file = None
        for ext in ['.jpg', '.jpeg', '.png']:
            c = img_src / (stem + ext)
            if c.exists():
                img_file = c
                break
        if img_file is None:
            continue

        new_lines = remap_label_file(lbl_file)

        if not new_lines:
            skipped += 1
            continue

        # Count boxes
        for line in new_lines:
            cid = int(line.split()[0])
            box_counts[cid] += 1

        (lbl_dst / lbl_file.name).write_text(
            '\n'.join(new_lines), encoding='utf-8'
        )
        shutil.copy(img_file, img_dst / img_file.name)
        kept += 1

    image_counts[out_split] = kept
    print(f"  {split:6s} → {out_split:5s} : {kept:5d} kept  |  {skipped:5d} skipped (no apple/banana/orange)")

print("\n── Box counts ──────────────────────────")
for cid, name in enumerate(NEW_NAMES):
    print(f"  {name:8s}: {box_counts[cid]:6d} boxes")

print("\n── Image counts ────────────────────────")
for split, count in image_counts.items():
    print(f"  {split:6s}: {count} images")

# Write data.yaml
data_yaml = {
    'path':  str(OUT_ROOT.resolve()),
    'train': 'train/images',
    'val':   'val/images',
    'test':  'test/images',
    'nc':    3,
    'names': NEW_NAMES,
}
out_yaml = OUT_ROOT / 'data.yaml'
with open(out_yaml, 'w') as f:
    yaml.dump(data_yaml, f, default_flow_style=False, sort_keys=False)

print(f"\n✓ data.yaml written  →  {out_yaml}")
print(f"✓ Dataset ready      →  {OUT_ROOT}/")
print("\nRun next: python yolo_2_train.py")