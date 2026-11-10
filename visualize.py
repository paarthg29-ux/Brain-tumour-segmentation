"""Paper figures -> figures/<name>.png (300 dpi) + .pdf

python visualize.py all | data_sample | data_stats | augment | curves | qualitative | boundary | false_et | cacf_maps
                    | boxplots | efficiency | failures | seeds   [--patient BraTS20_Training_XXX]
Result figures use the test results WITHOUT ET post-processing (et_pp == False) for numbers and case selection.
"""
import argparse, json, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

REGIONS = {'WT': ((1, 2, 4), '#2a78d6'), 'TC': ((1, 4), '#eb6834'), 'ET': ((4,), '#1baf7a')}  # validated CVD-safe
MODEL_COLORS = {'unet': '#2a78d6', 'attn_unet': '#eb6834', 'unet_wide': '#1baf7a', 'dual_unet_concat': '#eda100',
                'dual_unet_cross': '#e87ba4', 'dual_unet_cacf': '#008300'}  # palette slots 1-6 in fixed order, validated
LABEL = {'unet': 'U-Net', 'attn_unet': 'Attn U-Net', 'unet_wide': 'U-Net (wide)', 'dual_unet_concat': 'Dual concat',
         'dual_unet_cross': 'Dual cross', 'dual_unet_cacf': 'Dual CACF', 'uxnet_concat': 'UX concat', 'uxnet_cross': 'UX cross',
         'uxnet_cross_ds': 'UX cross+DS', 'uxnet_cacf': 'UX CACF'}
MAIN, SHOWN = list(MODEL_COLORS), ['unet', 'dual_unet_concat', 'dual_unet_cross', 'dual_unet_cacf']
INK, MUTED, FP_C, FN_C = '#52514e', '#9a9893', '#eda100', '#6250d6'  # FP / FN error colours: palette yellow / violet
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
    paint(ax[2], gt_masks(seg))
    ax[2].legend(handles=region_handles(), loc='lower right', labelcolor='white', fontsize=7, handlelength=1, handleheight=1)
    fig.suptitle(f'{pid}, axial slice {z}', fontsize=8, color='#52514e')
    save(fig, 'fig_data_sample')


# ---------- shared helpers for the result figures ----------
def gt_masks(seg):  # raw labels [..., H, W] -> bool [3, ..., H, W] (WT, TC, ET)
    return np.stack([np.isin(seg, l) for l, _ in REGIONS.values()])


def paint(ax, m3, alpha=0.6):  # filled overlay; each pixel takes its innermost predicted region (ET > TC > WT)
    lab = np.select([m3[2], m3[1], m3[0]], [3, 2, 1], 0)
    ax.imshow(np.ma.masked_equal(lab, 0), cmap=ListedColormap([c for _, c in REGIONS.values()]),
              vmin=0.5, vmax=3.5, alpha=alpha, interpolation='nearest')


def region_handles():
    return [Patch(color=c, label=r) for r, (_, c) in REGIONS.items()]


def results(split='test'):  # per-patient results WITHOUT ET post-processing
    d = pd.read_csv(f'results/{split}/per_patient.csv')
    return d[~d.et_pp]


def volume(pid):  # cached image [155, 2, 192, 192] and GT masks [3, 155, 192, 192]
    return np.load(f'cache/{pid}_img.npy').astype(np.float32), gt_masks(np.load(f'cache/{pid}_seg.npy'))


_models, _preds = {}, {}


def model(name):
    import torch
    from models import get_model
    if name not in _models:
        _models[name] = get_model(name).cuda().eval()
        _models[name].load_state_dict(torch.load(f'runs/{name}/best.pth'))
    return _models[name]


def pred(name, pid):  # bool [3, 155, 192, 192]: evaluate.py's prediction (bf16, sigmoid > 0.5, brain slices) on the crop
    if (name, pid) not in _preds:
        from evaluate import predict
        from prepare_data import C
        _preds[name, pid] = predict(model(name), pid)[:, :, C, C].cpu().numpy()
    return _preds[name, pid]


def cases():  # test case selection from dual_unet_cacf's per-patient mean Dice (WT, TC, ET; no post-processing)
    d = results()
    c = d[d.model == 'dual_unet_cacf'].groupby('patient').dice.mean()
    near = (c - c.median()).abs().sort_values().index[:2].tolist()
    wt = d[(d.model == 'dual_unet_cacf') & (d.region == 'WT')].set_index('patient').gt_voxels
    small = wt[(wt > 0) & ~wt.index.isin(near)].idxmin()
    hard = d[d.model.isin(SHOWN)].groupby('patient').dice.mean().drop(near + [small]).idxmin()  # hardest for all 4 shown
    return [('median', near[0]), ('median', near[1]), ('small tumour', small), ('hard case', hard)]


def largest_slice(gt):  # axial slice with the largest GT whole tumour
    return int(gt[0].sum((1, 2)).argmax())


def dice_text(d, name, pid):
    r = d[(d.model == name) & (d.patient == pid)].set_index('region')
    return ' / '.join(f'{r.dice[k]:.2f}' for k in REGIONS)


def bbox(mask, margin, shape=(192, 192)):  # row / col slices around a 2D mask
    ys, xs = np.nonzero(mask)
    return (slice(max(ys.min() - margin, 0), min(ys.max() + margin + 1, shape[0])),
            slice(max(xs.min() - margin, 0), min(xs.max() + margin + 1, shape[1])))


# ---------- result figures ----------
def curves(args):
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    for name in ['unet', 'unet_wide', 'dual_unet_concat', 'dual_unet_cross', 'dual_unet_cacf']:
        for run, ls in ((f'runs/{name}', '-'), (f'runs/{name}_s1', '--')):
            if os.path.exists(f'{run}/log.csv'):
                log = pd.read_csv(f'{run}/log.csv')
                ax.plot(log.epoch, log.val_dice_mean, ls, color=MODEL_COLORS[name], lw=1.4)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Val mean Dice (WT, TC, ET)')
    ax.set_ylim(0.70, 0.82)
    ax.grid(axis='y', color='#e6e5e0', linewidth=0.5)
    handles = [Line2D([], [], color=MODEL_COLORS[n], lw=1.6, label=LABEL[n]) for n in
               ['unet', 'unet_wide', 'dual_unet_concat', 'dual_unet_cross', 'dual_unet_cacf']]
    handles += [Line2D([], [], color=INK, ls='-', label='seed 42'), Line2D([], [], color=INK, ls='--', label='seed 1')]
    ax.legend(handles=handles, fontsize=6.5, loc='lower right', ncol=2)
    save(fig, 'fig_curves')


def qualitative(args):
    d, cols = results(), ['FLAIR', 'T1ce', 'GT'] + [LABEL[n] for n in SHOWN]
    sel = cases()
    fig, ax = plt.subplots(len(sel), len(cols), figsize=(7.5, 1.2 * len(sel) + 0.4), gridspec_kw=dict(wspace=0.03, hspace=0.12))
    for i, (why, pid) in enumerate(sel):
        img, gt = volume(pid)
        z = largest_slice(gt)
        rs, cs = bbox(img[z].any(0), 4)  # crop to the brain
        for j, a in enumerate(ax[i]):
            show_mri(a, img[z, 1 if j == 1 else 0][rs, cs])
            if j >= 2:
                m3 = gt[:, z] if j == 2 else pred(SHOWN[j - 3], pid)[:, z]
                paint(a, m3[:, rs, cs])
            if j >= 3:
                a.text(0.5, 0.02, dice_text(d, SHOWN[j - 3], pid), transform=a.transAxes, ha='center', va='bottom',
                       fontsize=5.5, color='white')
            if i == 0:
                a.set_title(cols[j], fontsize=7.5)
        ax[i, 0].text(-0.06, 0.5, f'{why}\n#{pid.split("_")[-1]}', transform=ax[i, 0].transAxes, rotation=90,
                      ha='right', va='center', fontsize=6.5, color=INK)
    fig.legend(handles=region_handles(), loc='lower center', ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle('Test cases (slice with the largest tumour); numbers: per-patient 3D Dice, WT / TC / ET', fontsize=7.5, color=INK)
    save(fig, 'fig_qualitative')


def boundary(args):
    d, sel = results(), [pid for why, pid in cases() if why == 'median']
    fig, ax = plt.subplots(len(sel), 4, figsize=(7.2, 1.9 * len(sel) + 0.4), gridspec_kw=dict(wspace=0.04, hspace=0.15))
    for i, pid in enumerate(sel):
        img, gt = volume(pid)
        z = largest_slice(gt)
        p = {n: pred(n, pid)[:, z] for n in ('unet', 'dual_unet_cacf')}
        rs, cs = bbox(gt[0, z] | p['unet'][0] | p['dual_unet_cacf'][0], 8)
        for k, n in enumerate(('unet', 'dual_unet_cacf')):
            a, b = ax[i, 2 * k], ax[i, 2 * k + 1]
            r = d[(d.model == n) & (d.patient == pid) & (d.region == 'WT')].iloc[0]
            for x, panel in ((a, 'contour'), (b, 'error')):
                show_mri(x, img[z, 0][rs, cs])
            for (rname, (_, c)), g, q in zip(REGIONS.items(), gt[:, z], p[n]):
                if g[rs, cs].any():
                    a.contour(g[rs, cs], levels=[0.5], colors=c, linewidths=0.9, linestyles='--')
                if q[rs, cs].any():
                    a.contour(q[rs, cs], levels=[0.5], colors=c, linewidths=0.9)
            fp, fn = (p[n][0] & ~gt[0, z])[rs, cs], (gt[0, z] & ~p[n][0])[rs, cs]
            b.imshow(np.ma.masked_equal(fp + 2 * fn, 0), cmap=ListedColormap([FP_C, FN_C]), vmin=0.5, vmax=2.5,
                     interpolation='nearest')
            a.set_title(f'{LABEL[n]}: contours' if i == 0 else '', fontsize=7.5)
            b.set_title(f'{LABEL[n]}: WT errors' if i == 0 else '', fontsize=7.5)
            b.text(0.5, 0.02, f'WT Dice {r.dice:.3f}\nHD95 {r.hd95:.1f} mm', transform=b.transAxes, ha='center',
                   va='bottom', fontsize=5.5, color='white')
        ax[i, 0].text(-0.05, 0.5, f'#{pid.split("_")[-1]}', transform=ax[i, 0].transAxes, rotation=90, ha='right',
                      va='center', fontsize=6.5, color=INK)
    handles = region_handles() + [Line2D([], [], color=INK, ls='--', label='GT'), Line2D([], [], color=INK, label='prediction'),
                                  Patch(color=FP_C, label='false positive'), Patch(color=FN_C, label='false negative')]
    fig.legend(handles=handles, loc='lower center', ncol=7, fontsize=6.5, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle('Two median test cases (Dual CACF), zoomed to the tumour; dashed = GT, solid = prediction', fontsize=7.5, color=INK)
    save(fig, 'fig_boundary')


def false_et(args):
    d, names = results(), ['unet', 'dual_unet_cross', 'dual_unet_cacf']
    absent = d[(d.model == 'dual_unet_cacf') & (d.region == 'ET') & (d.gt_voxels == 0)].patient.tolist()
    fig, ax = plt.subplots(len(absent), 3, figsize=(4.6, 1.55 * len(absent) + 0.4), gridspec_kw=dict(wspace=0.04, hspace=0.18))
    ax = np.atleast_2d(ax)
    for i, pid in enumerate(absent):
        img, gt = volume(pid)
        for j, n in enumerate(names):
            q = pred(n, pid)
            z = int(q[2].sum((1, 2)).argmax()) if q[2].any() else largest_slice(gt)
            rs, cs = bbox(img[z].any(0), 4)
            show_mri(ax[i, j], img[z, 0][rs, cs])
            if gt[0, z].any():
                ax[i, j].contour(gt[0, z][rs, cs], levels=[0.5], colors='white', linewidths=0.7, linestyles='--')
            ax[i, j].imshow(np.ma.masked_equal(q[2, z][rs, cs].astype(int), 0), cmap=ListedColormap([REGIONS['ET'][1]]),
                            vmin=0.5, vmax=1.5, interpolation='nearest')
            n_et = int(d[(d.model == n) & (d.patient == pid) & (d.region == 'ET')].pred_voxels.iloc[0])
            ax[i, j].text(0.5, 0.02, f'false ET: {n_et} vox' if n_et else 'no ET predicted', transform=ax[i, j].transAxes,
                          ha='center', va='bottom', fontsize=5.5, color='white')
            if i == 0:
                ax[i, j].set_title(LABEL[n], fontsize=7.5)
        ax[i, 0].text(-0.05, 0.5, f'#{pid.split("_")[-1]}', transform=ax[i, 0].transAxes, rotation=90, ha='right',
                      va='center', fontsize=6.5, color=INK)
    fig.legend(handles=[Patch(color=REGIONS['ET'][1], label='predicted ET (false positive)'),
                        Line2D([], [], color=INK, ls='--', label='GT whole tumour')], loc='lower center', ncol=2, fontsize=6.5,
               bbox_to_anchor=(0.5, -0.03))
    fig.suptitle('Test patients without ET: slice with the most predicted ET', fontsize=7.5, color=INK)
    save(fig, 'fig_false_et')


def cacf_maps(args):
    import torch
    pid = args.patient or cases()[0][1]
    img, gt = volume(pid)
    z = largest_slice(gt)
    m = model('dual_unet_cacf')
    m.keep_attn = True
    with torch.no_grad():
        m(torch.from_numpy(img[z:z + 1]).cuda())
    m.keep_attn = False
    P = [p[0].cpu().numpy() for p in m.last_p]  # levels 2-5: [4, s, s]
    A = m.last_attn[0][0, :, 0].float().cpu().numpy()  # level 2, FLAIR <- T1ce, head 0: [4 categories, 64, 64]
    cats = ['Background', 'Edema', 'Necrosis', 'Enhancing']
    fig = plt.figure(figsize=(7.2, 7.4))
    gs = fig.add_gridspec(5, 6, wspace=0.08, hspace=0.25, height_ratios=[1, 1, 1, 1, 1.15], width_ratios=[1.35, 0.45, 1, 1, 1, 1])
    a = fig.add_subplot(gs[0:2, 0])
    show_mri(a, img[z, 0])
    paint(a, gt[:, z])
    a.set_title('FLAIR + GT', fontsize=7.5)
    a = fig.add_subplot(gs[2:4, 0])
    show_mri(a, img[z, 1])
    a.set_title('T1ce', fontsize=7.5)
    for lvl, p in enumerate(P):
        for k in range(4):
            a = fig.add_subplot(gs[lvl, k + 2])
            im = a.imshow(p[k], cmap='Blues', vmin=0, vmax=1, interpolation='nearest')
            a.set_xticks([]), a.set_yticks([])
            if lvl == 0:
                a.set_title(cats[k], fontsize=7.5)
            if k == 0:
                a.set_ylabel(f'P, level {lvl + 2}\n({p.shape[-1]}×{p.shape[-1]})', fontsize=7)
    fig.colorbar(im, ax=fig.axes[2:], shrink=0.5, pad=0.02, label='region probability P')
    vmax = A.max()
    for k in range(4):
        a = fig.add_subplot(gs[4, k + 2])
        im2 = a.imshow(A[k], cmap='Blues', vmin=0, vmax=vmax, interpolation='nearest')
        a.set_xticks([]), a.set_yticks([])
        a.set_xlabel('T1ce channel (key)', fontsize=6)
        if k == 0:
            a.set_ylabel('FLAIR channel (query)\nattention, level 2', fontsize=7)
    fig.colorbar(im2, ax=fig.axes[-4:], shrink=0.8, pad=0.02, label='attention weight')
    fig.suptitle(f'Dual CACF on test case #{pid.split("_")[-1]}, slice {z}: region maps P and per-category '
                 f'FLAIR ← T1ce channel attention', fontsize=7.5, color=INK)
    save(fig, 'fig_cacf_maps')


def stars(p):
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''


def boxplots(args):
    d = results()
    w = pd.read_csv('results/test/wilcoxon.csv')
    w = w[~w.et_pp & (w.a == 'dual_unet_cacf')].set_index(['b', 'region', 'metric']).p_holm
    fig, ax = plt.subplots(2, 3, figsize=(7.5, 4.6), sharex=True)
    for row, metric in enumerate(('dice', 'hd95')):
        for col, r in enumerate(REGIONS):
            a = ax[row, col]
            vals = [d[(d.model == n) & (d.region == r)].sort_values('patient')[metric].to_numpy() for n in MAIN]
            bp = a.boxplot(vals, patch_artist=True, widths=0.6, medianprops=dict(color='white', lw=1.2),
                           flierprops=dict(marker='o', ms=2, mec=MUTED, mfc='none', alpha=0.7), whiskerprops=dict(color=INK, lw=0.7),
                           capprops=dict(color=INK, lw=0.7))
            for patch, n in zip(bp['boxes'], MAIN):
                patch.set(facecolor=MODEL_COLORS[n], edgecolor=MODEL_COLORS[n])
            if metric == 'hd95':
                a.set_yscale('symlog', linthresh=1)
            top = a.get_ylim()[1]
            for k, n in enumerate(MAIN[:-1]):
                s = stars(w.get((n, r, metric), 1.0))
                if s:
                    a.text(k + 1, top, s, ha='center', va='top', fontsize=8, color=INK)
            a.set_title(f'{r} {"Dice" if metric == "dice" else "HD95 (mm, symlog)"}', fontsize=8)
            a.grid(axis='y', color='#e6e5e0', linewidth=0.5)
            a.set_axisbelow(True)
            a.set_xticks(range(1, len(MAIN) + 1), [LABEL[n] for n in MAIN], rotation=40, ha='right', fontsize=6.5)
    fig.legend(handles=[Patch(color=MODEL_COLORS[n], label=LABEL[n]) for n in MAIN], loc='upper center', ncol=6, fontsize=6.5,
               bbox_to_anchor=(0.5, 1.03))
    fig.text(0.5, -0.02, 'Test set, 56 patients, no ET post-processing. Stars: Holm-corrected Wilcoxon vs Dual CACF '
             '(* p<0.05, ** p<0.01, *** p<0.001).', ha='center', fontsize=6.5, color=INK)
    fig.tight_layout()
    save(fig, 'fig_boxplots')


def efficiency(args):
    d, sp = results(), pd.read_csv('results/test/speed.csv').set_index('model')
    md = d.groupby('model').dice.mean()
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    for n in sp.index:
        c = MODEL_COLORS.get(n, MUTED)
        ax.scatter(sp.throughput[n], md[n], s=sp.params_m[n] * 18, color=c, alpha=0.85, edgecolor='white', lw=0.8, zorder=3)
        left = n == 'uxnet_cacf'  # avoid the Dual cross label
        ax.annotate(LABEL[n], (sp.throughput[n], md[n]), xytext=(-7, 7) if left else (7, 4), textcoords='offset points',
                    ha='right' if left else 'left', fontsize=6, color=INK)
    ax.margins(0.1)
    ax.set_xlabel('Throughput (slices/s, batch 32, bf16)')
    ax.set_ylabel('Test mean Dice (WT, TC, ET)')
    ax.grid(color='#e6e5e0', linewidth=0.5)
    ax.set_axisbelow(True)
    ax.text(0.99, 0.02, 'marker area ∝ parameters (7.8-16.1 M); UX-Net variants in grey', transform=ax.transAxes,
            ha='right', fontsize=5.8, color=INK)
    save(fig, 'fig_efficiency')


def failures(args):
    d = results()
    c = d[d.model == 'dual_unet_cacf'].groupby('patient').dice.mean().sort_values()
    fig, ax = plt.subplots(3, 4, figsize=(5.6, 4.6), gridspec_kw=dict(wspace=0.03, hspace=0.15))
    for i, pid in enumerate(c.index[:3]):
        img, gt = volume(pid)
        z = largest_slice(gt)
        rs, cs = bbox(img[z].any(0), 4)
        q = pred('dual_unet_cacf', pid)
        for j, (title, ch, m3) in enumerate((('FLAIR', 0, None), ('T1ce', 1, None), ('GT', 0, gt[:, z]), ('Dual CACF', 0, q[:, z]))):
            show_mri(ax[i, j], img[z, ch][rs, cs])
            if m3 is not None:
                paint(ax[i, j], m3[:, rs, cs])
            if i == 0:
                ax[i, j].set_title(title, fontsize=7.5)
        r = d[(d.model == 'dual_unet_cacf') & (d.patient == pid)].set_index('region')
        ax[i, 3].text(0.5, 0.02, dice_text(d, 'dual_unet_cacf', pid), transform=ax[i, 3].transAxes, ha='center',
                      va='bottom', fontsize=5, color='white')
        ax[i, 0].text(-0.05, 0.5, f'#{pid.split("_")[-1]}\nmean Dice {c[pid]:.2f}\nGT ET {r.gt_voxels["ET"]} vox',
                      transform=ax[i, 0].transAxes, rotation=90, ha='right', va='center', fontsize=6, color=INK)
    fig.legend(handles=region_handles(), loc='lower center', ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle('Three worst test patients for Dual CACF; numbers: 3D Dice, WT / TC / ET', fontsize=7.5, color=INK)
    save(fig, 'fig_failures')


def seeds(args):
    s = pd.read_csv('results/test/seeds.csv')
    s = s[~s.et_pp]
    names = [n for n in ('unet', 'dual_unet_cross', 'dual_unet_cacf') if n in set(s.model)]
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.5))
    width = 0.8 / len(names)
    for a, metric, ylabel in ((ax[0], 'dice', 'Test Dice'), (ax[1], 'hd95', 'Test HD95 (mm)')):
        for k, n in enumerate(names):
            v = s[s.model == n].set_index('region').loc[list(REGIONS)]
            bars = a.bar(np.arange(3) + (k - (len(names) - 1) / 2) * width, v[f'{metric}_mean'], width * 0.92,
                  yerr=v[f'{metric}_std'], color=MODEL_COLORS[n], ecolor=INK, capsize=2, error_kw=dict(lw=0.7), label=LABEL[n])
            a.bar_label(bars, fmt='%.3f' if metric == 'dice' else '%.1f', fontsize=4.5, color=INK, padding=1.5)
        a.set_xticks(range(3), list(REGIONS))
        a.set_ylabel(ylabel)
        a.grid(axis='y', color='#e6e5e0', linewidth=0.5)
        a.set_axisbelow(True)
    ax[0].set_ylim(0, 1.05)
    ax[1].legend(fontsize=6.5, loc='upper left')
    ax[1].set_ylim(0, ax[1].get_ylim()[1] * 1.1)
    fig.suptitle(f'Mean ± std over seeds {s.seeds.iloc[0].replace(" ", " and ")} (test, no ET post-processing)',
                 fontsize=7.5, color=INK)
    fig.tight_layout()
    save(fig, 'fig_seeds')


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
    FIGURES = {'data_sample': data_sample, 'data_stats': data_stats, 'augment': augment, 'curves': curves,
               'qualitative': qualitative, 'boundary': boundary, 'false_et': false_et, 'cacf_maps': cacf_maps,
               'boxplots': boxplots, 'efficiency': efficiency, 'failures': failures, 'seeds': seeds}
    ap = argparse.ArgumentParser()
    ap.add_argument('figure', choices=['all'] + list(FIGURES))
    ap.add_argument('--patient')
    args = ap.parse_args()
    for name in FIGURES if args.figure == 'all' else [args.figure]:
        FIGURES[name](args)
        plt.close('all')
