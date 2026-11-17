"""python tools/pixel_stats.py: fraction of pixels per region over the training samples (192 x 192 slices, no augmentation;
flips do not change the fractions) -> results/train_pixel_stats.csv. Used for the class-imbalance numbers in the paper."""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.getcwd())
from data import REGIONS, TrainSlices

ds = TrainSlices(augment=False)
pos, brain, n = np.zeros(3), 0, 0
for p in sorted({p for p, _ in ds.samples}):
    zs = [z for q, z in ds.samples if q == p]
    seg, img = np.load(f'cache/{p}_seg.npy')[zs], np.load(f'cache/{p}_img.npy', mmap_mode='r')[zs]
    pos += [np.isin(seg, l).sum() for l in REGIONS]
    brain += int((img != 0).any(1).sum())
    n += seg.size
rows = [dict(region=r, pixels=int(c), frac_all=c / n, frac_brain=c / brain) for r, c in zip(('WT', 'TC', 'ET'), pos)]
df = pd.DataFrame(rows).assign(samples=len(ds), total_pixels=n, brain_pixels=brain)
df.to_csv('results/train_pixel_stats.csv', index=False, float_format='%.6g')
print(df.to_string(index=False))
