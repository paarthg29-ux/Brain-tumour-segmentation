"""Paper figures -> figures/<name>.png (300 dpi) + .pdf

python visualize.py data_sample [--patient BraTS20_Training_XXX]
python visualize.py data_stats
python visualize.py augment [--patient BraTS20_Training_XXX]
"""
import argparse, json, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

REGIONS = {'WT': ((1, 2, 4), '#2a78d6'), 'TC': ((1, 4), '#eb6834'), 'ET': ((4,), '#1baf7a')}  # validated CVD-safe
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#52514e',
                     'xtick.color': '#52514e', 'ytick.color': '#52514e', 'legend.frameon': False,
                     'savefig.dpi': 300, 'savefig.bbox': 'tight'})


def save(fig, name):
    os.makedirs('figures', exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(f'figures/{name}.{ext}')
    print(f'saved figures/{name}.png + .pdf')


def show_mri(ax, x, window=None):  # z-scored slice: background (0) black, brain windowed to its 1-99th percentile
    lo, hi = window or np.percentile(x[x != 0], [1, 99])
    ax.imshow(np.ma.masked_equal(x, 0), cmap=plt.get_cmap('gray').with_extremes(bad='black'), vmin=lo, vmax=hi)
    ax.axis('off')


def data_sample(args):
    pid = args.patient or json.load(open('split.json'))['train'][0]
    z = int(np.argmax(json.load(open('cache/index.json'))[pid]['wt_pixels']))
    img = np.load(f'cache/{pid}_img.npy', mmap_mode='r')[z].astype(np.float32)
    seg = np.load(f'cache/{pid}_seg.npy', mmap_mode='r')[z]
    fig, ax = plt.subplots(1, 3, figsize=(7, 2.7))
    for a, x, t in zip(ax, (img[0], img[1], img[0]), ('FLAIR', 'T1ce', 'GT on FLAIR (WT ⊃ TC ⊃ ET)')):
        show_mri(a, x)
        a.set_title(t)
    lab = sum(np.isin(seg, labels) for labels, _ in REGIONS.values())  # nested: 1 = WT only, 2 = TC only, 3 = ET
    ax[2].imshow(np.ma.masked_equal(lab, 0), cmap=ListedColormap([c for _, c in REGIONS.values()]),
                 vmin=0.5, vmax=3.5, alpha=0.6, interpolation='nearest')
    ax[2].legend(handles=[Patch(color=c, label=r) for r, (_, c) in REGIONS.items()],
                 loc='lower right', labelcolor='white', fontsize=7, handlelength=1, handleheight=1)
    fig.suptitle(f'{pid}, axial slice {z}', fontsize=8, color='#52514e')
    save(fig, 'fig_data_sample')


def augment(args):
    import torch, data
    torch.manual_seed(42)
    pid = args.patient or json.load(open('split.json'))['train'][0]
    z = int(np.argmax(json.load(open('cache/index.json'))[pid]['wt_pixels']))
    img = torch.from_numpy(np.load(f'cache/{pid}_img.npy', mmap_mode='r')[z].astype(np.float32))
    tgt = data.target(np.load(f'cache/{pid}_seg.npy', mmap_mode='r')[z])
    window = tuple(np.percentile(img[0][img[0] != 0], [1, 99]))  # same display window for all panels
    fig, ax = plt.subplots(1, 5, figsize=(7.5, 1.9))
    for k, a in enumerate(ax):
        x, y = (img, tgt) if k == 0 else data.augment(img, tgt)
        show_mri(a, x[0].numpy(), window)
        a.contour(y[0].numpy(), levels=[0.5], colors=REGIONS['WT'][1], linewidths=0.8)
        a.set_title('Original' if k == 0 else f'Augmented {k}')
    fig.suptitle(f'{pid}, axial slice {z}: FLAIR channel with WT contour', fontsize=8, color='#52514e')
    save(fig, 'fig_augment')


def data_stats(args):
    vol = np.array([e['vol_cc'] for e in json.load(open('cache/index.json')).values()])
    fig, ax = plt.subplots(1, 3, figsize=(7, 2.3), sharey=True)
    for i, (a, (r, (_, c))) in enumerate(zip(ax, REGIONS.items())):
        a.hist(vol[:, i], bins=30, color=c, edgecolor='white', linewidth=0.6)
        a.set_title(f'{r}  (median {np.median(vol[:, i]):.1f} cm³)')
        a.set_xlabel('Volume (cm³)')
        a.grid(axis='y', color='#e6e5e0', linewidth=0.5)
        a.set_axisbelow(True)
    ax[0].set_ylabel(f'Patients (n = {len(vol)})')
    save(fig, 'fig_data_stats')


if __name__ == '__main__':
    FIGURES = {'data_sample': data_sample, 'data_stats': data_stats, 'augment': augment}
    ap = argparse.ArgumentParser()
    ap.add_argument('figure', choices=FIGURES)
    ap.add_argument('--patient')
    args = ap.parse_args()
    FIGURES[args.figure](args)
