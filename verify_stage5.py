"""
verify_stage5_dataset.py
========================
Run AFTER build_stage5_dataset.py.
Counts every class, flags problems, saves a visual grid (stage5_grid.png).

Open stage5_grid.png and check:
  - Each row is the correct fruit
  - Rotten images look rotten (not fresh)
  - Augmented apple/orange look natural

Run:
    python verify_stage5_dataset.py
"""

import random
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

OUTPUT_DIR = 'stage5_dataset'
FRUITS     = ['apple','banana','orange']
STAGES     = ['unripe','ripe','overripe','rotten']
SCORES     = {'unripe':0.6,'ripe':1.0,'overripe':0.3,'rotten':0.0}
FRESH      = {'unripe':'fresh','ripe':'fresh','overripe':'rotten','rotten':'rotten'}

def main():
    out = Path(OUTPUT_DIR)
    print("\n"+"█"*55)
    print("  STAGE 5 DATASET VERIFICATION")
    print("█"*55+"\n")
    if not out.exists():
        print(f"  ✗ {OUTPUT_DIR}/ not found. Run build_stage5_dataset.py first."); return

    print(f"  {'Class':<22} {'Train':>7}  {'Val':>6}  {'Total':>7}  Status")
    print(f"  {'-'*52}")
    problems=[]; all_ok=True; grand_total=0
    for fruit in FRUITS:
        for stage in STAGES:
            folder=f"{fruit}_{stage}"
            td=out/'train'/folder; vd=out/'val'/folder
            tn=len(list(td.glob('*.jpg'))) if td.exists() else 0
            vn=len(list(vd.glob('*.jpg'))) if vd.exists() else 0
            total=tn+vn; grand_total+=total
            if   total==0:  status="✗ MISSING";   all_ok=False; problems.append(f"MISSING: {folder}")
            elif total<50:  status="⚠ VERY LOW";  all_ok=False; problems.append(f"VERY LOW ({total}): {folder}")
            elif total<100: status="⚠ LOW"
            else:           status="✓"
            print(f"  {folder:<22} {tn:>7}  {vn:>6}  {total:>7}  {status}")
    print(f"\n  Grand total: {grand_total:,} images")
    if problems:
        print(f"\n  PROBLEMS:")
        for p in problems: print(f"    {p}")
    else:
        print(f"\n  ✓ All classes healthy — ready for training")

    # Visual grid: 3 rows (fruits) × 4 cols (stages) × 2 samples
    print(f"\n  Generating visual grid...")
    n_rows = len(FRUITS)*len(STAGES); n_cols = 2
    fig = plt.figure(figsize=(n_cols*4, n_rows*2.2))
    gs  = gridspec.GridSpec(n_rows, n_cols, figure=fig, hspace=0.5, wspace=0.1)
    row=0
    for fruit in FRUITS:
        for stage in STAGES:
            folder=f"{fruit}_{stage}"; td=out/'train'/folder
            if not td.exists(): row+=1; continue
            files=list(td.glob('*.jpg'))
            samples=random.sample(files,min(n_cols,len(files)))
            for col,fp in enumerate(samples):
                ax=fig.add_subplot(gs[row,col])
                try: ax.imshow(Image.open(fp))
                except: ax.text(0.5,0.5,'Error',transform=ax.transAxes,ha='center')
                ax.axis('off')
                if col==0:
                    ax.set_title(f"{folder}\nscore={SCORES[stage]} {FRESH[stage]}",
                                 fontsize=7.5, pad=2)
            row+=1
    plt.savefig('stage5_grid.png', dpi=100, bbox_inches='tight')
    plt.close()
    print(f"  Saved → stage5_grid.png")
    print(f"\n  Open stage5_grid.png and check each row visually.")
    print(f"  If all looks good: python preprocess_roboflow.py → python train_stage5.py")

if __name__=='__main__':
    main()