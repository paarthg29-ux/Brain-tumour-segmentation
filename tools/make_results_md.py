"""python tools/make_results_md.py: write RESULTS.md from the CSVs in results/ (run from the project root). No number is typed by hand."""
import glob, json, os
import numpy as np
import pandas as pd

R = 'results/test/'
pp = pd.read_csv(R + 'per_patient.csv')
sp = pd.read_csv(R + 'speed.csv').set_index('model')
w = pd.read_csv(R + 'wilcoxon.csv')
seeds = pd.read_csv(R + 'seeds.csv')
per_seed = pd.read_csv(R + 'seeds_per_seed.csv')
T = json.load(open('results/val/et_threshold.json'))
idx, split = json.load(open('cache/index.json')), json.load(open('split.json'))
NAME = {'unet': 'U-Net', 'attn_unet': 'Attention U-Net', 'unet_wide': 'U-Net (wide)', 'dual_unet_concat': 'Dual U-Net, concat',
        'dual_unet_cross': 'Dual U-Net, cross', 'dual_unet_cacf': 'Dual U-Net, CACF', 'uxnet_concat': 'UX-Net, concat',
        'uxnet_cross': 'UX-Net, cross', 'uxnet_cross_ds': 'UX-Net, cross + region aux loss', 'uxnet_cacf': 'UX-Net, CACF'}
MAIN, UX, REG = list(NAME)[:6], list(NAME)[6:], ['WT', 'TC', 'ET']
raw, post = pp[~pp.et_pp], pp[pp.et_pp]
g = lambda d: d.groupby(['model', 'region'])[['dice', 'hd95']].agg(['mean', 'std'])
G, GP = g(raw), g(post)


def table(header, rows):
    return '\n'.join(['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)] + ['| ' + ' | '.join(map(str, r)) + ' |' for r in rows])


def region_table(models, G):
    def cell(m, r, k, d, best):
        txt = f'{G.loc[(m, r), (k, "mean")]:.{d}f} ± {G.loc[(m, r), (k, "std")]:.{d}f}'
        return f'**{txt}**' if G.loc[(m, r), (k, 'mean')] == best else txt
    best = {(r, k): (max if k == 'dice' else min)(G.loc[(m, r), (k, 'mean')] for m in models) for r in REG for k in ('dice', 'hd95')}
    return table(['Model'] + [f'{r} Dice' for r in REG] + [f'{r} HD95 (mm)' for r in REG],
                 [[NAME[m]] + [cell(m, r, 'dice', 3, best[r, 'dice']) for r in REG] + [cell(m, r, 'hd95', 2, best[r, 'hd95']) for r in REG]
                  for m in models])


def et_stats(d, m):
    e = d[(d.model == m) & (d.region == 'ET')]
    absent = e[e.gt_voxels == 0]
    return dict(all=e.dice.mean(), present=e.dice[e.gt_voxels > 0].mean(), n_present=int((e.gt_voxels > 0).sum()), n_absent=len(absent),
                fp=int((absent.pred_voxels > 0).sum()), fp50=int((absent.pred_voxels >= 50).sum()), hd=e.hd95.mean())


def analysis_md():  # section 13 from results/analysis/ (written by analysis.py)
    A, f, cats = 'results/analysis/', lambda v: f'{v:.3f}', ['bg', 'edema', 'necrosis', 'et']
    bg, dv, rh = pd.read_csv(A + 'bg_dominance.csv'), pd.read_csv(A + 'attn_diversity_summary.csv'), pd.read_csv(A + 'region_head.csv')
    et, gr, ab = pd.read_csv(A + 'et_detection.csv'), pd.read_csv(A + 'by_grade.csv'), pd.read_csv(A + 'et_absent_by_grade.csv')
    bg = bg[(bg['head'].astype(str) == 'all') & (bg.slices == 'tumour')]
    arrow = lambda d: d.replace('<-', ' ← ')
    t_glob = table(['Model', 'Level', 'Direction', 'Share from background (outside brain)', 'Share from WT', 'WT pixel fraction'],
                   [[NAME[r.model], f'L{r.level}', arrow(r.direction), f'{f(r.share_bg)} ({f(r.share_outside)})', f(r.share_wt),
                     f(r.pixfrac_wt)] for r in bg[bg.category == 'all'].itertuples()])
    pu = bg[bg.weighting == 'w*P_k^2'].set_index(['level', 'category', 'direction'])
    dirs = list(pu.index.get_level_values(2).unique())
    t_pur = table(['Level'] + [f'{c} purity (pixel fraction)' for c in ('Background', 'Edema', 'Necrosis', 'ET')],
                  [[f'L{l}'] + [' / '.join(f(pu.loc[(l, c, d), 'purity']) for d in dirs) + f' ({f(pu.loc[(l, c, dirs[0]), "pixfrac_cat"])})'
                                for c in cats] for l in (2, 3, 4, 5)])
    t_div = table(['Level', 'Direction', 'Mean pairwise cos(A_i, A_j)', 'Mean pairwise Frobenius', 'Mean cos(A_k, A_cross)',
                   'Entropy A_bg / A_ed / A_nec / A_ET', 'Entropy A_cross', 'Max entropy'],
                  [[f'L{r.level}', arrow(r.direction), f(r.pair_cos_mean), f(r.pair_frob_mean),
                    f(np.mean([getattr(r, f'cos_vs_cross_{c}') for c in cats])), ' / '.join(f(getattr(r, f'entropy_{c}')) for c in cats),
                    f(r.entropy_cross), f(r.entropy_max)] for r in dv[dv.slices == 'tumour'].itertuples()])
    t_rh = table(['Level (size)', 'Background', 'Edema', 'Necrosis', 'ET'],
                 [[f'L{l} ({g["size"].iloc[0]})'] + [f'{r.dice_mean:.3f} ± {r.dice_std:.3f} ({r.dice_pooled:.3f})' for r in g.itertuples()]
                  for l, g in rh.groupby('level')])
    sets = list(et.set.unique())  # test, then val + test pooled
    e = et.set_index(['model', 'set'])
    t_et = table(['Model', 'Test AUROC', 'Test sens / spec at > 0 voxels', 'Pooled AUROC', 'Pooled sens / spec at > 0 voxels'],
                 [[NAME[m]] + sum([[f(e.loc[(m, s), 'auroc']), f"{f(e.loc[(m, s), 'sens_gt0'])} / {f(e.loc[(m, s), 'spec_gt0'])}"]
                                   for s in sets], []) for m in NAME])
    n = {s: et[et.set == s].iloc[0] for s in sets}
    g = gr.set_index(['model', 'grade'])
    t_gr = table(['Model'] + [f'{r} Dice HGG / LGG' for r in REG] + [f'{r} HD95 HGG / LGG' for r in REG]
                 + [f"False ET (of {int(g.loc[('unet', 'LGG'), 'n_et_absent'])} ET-absent LGG)"],
                 [[NAME[m]] + [f"{g.loc[(m, 'HGG'), f'{r}_dice']:.3f} / {g.loc[(m, 'LGG'), f'{r}_dice']:.3f}" for r in REG]
                  + [f"{g.loc[(m, 'HGG'), f'{r}_hd95']:.2f} / {g.loc[(m, 'LGG'), f'{r}_hd95']:.2f}" for r in REG]
                  + [int(g.loc[(m, 'LGG'), 'false_et'])] for m in MAIN])
    a = ab.set_index('split')
    return f"""
## 13. Analysis

`analysis.py` analyses the existing seed-42 checkpoints (`runs/<model>/best.pth`, fp32 inference on every brain slice of the {n_test} test
patients) and the existing results CSVs. Nothing is trained, tuned or selected; the test split is read for analysis only.
Outputs in `results/analysis/`. Ground truth is nearest-downsampled to each fusion level (96, 48, 24, 12 pixels at levels 2-5).

**A. Background dominance.** The channel affinity is QK^T = Σ_n q_n k_n^T over pixels n; pixel n enters with weight
w_n = ‖q_n‖·‖k_n‖ (per head, after the model's own LayerNorm and Q/K projections, captured with forward hooks). Tables: tumour-containing
slices, weights summed over heads, mean over patients. `bg_dominance.csv` also has all brain slices and every head.

Global cross-fusion (and, for reference, the same unweighted w inside the CACF model):

{t_glob}

CACF: category k weights pixel n by w_n · P_k(n)²; purity = share of that weight from pixels whose GT class is k (background includes
pixels outside the brain), mean over the patients that have class k at that level. Cells: FLAIR ← T1ce / T1ce ← FLAIR (pixel fraction of the class).

{t_pur}

**B. Are the four category attentions different?** Dual U-Net CACF, tumour slices, mean over patients and heads (`attn_diversity.csv`:
per patient and head; `attn_diversity_summary.csv`). A_cross is the global-cross model's attention on the same slice, level, direction
and head. Entropy: mean row entropy in nats; the maximum, log(C/h), is that of uniform rows.

{t_div}

**C. Region-head accuracy.** Dual U-Net CACF, Dice of argmax P against the 4-class GT at each level, all brain slices.
Cells: mean ± std over {n_test} patients (pooled Dice over all test pixels). A class absent from both GT and prediction counts as Dice 1.

{t_rh}

**D. ET detection as patient-level classification.** From `results/test/per_patient.csv` and `results/val/per_patient.csv` (no post-processing,
no re-inference). Label: GT ET voxels > 0; score: predicted ET voxels. Test: {n[sets[0]].n_pos} patients with ET, {n[sets[0]].n_neg} without.
Pooled val + test: {n[sets[1]].n_pos} with ET, {n[sets[1]].n_neg} without; **the validation split was used for model selection**, so the pooled
numbers are not independent of it.

{t_et}

**E. Tumour grade** (from `name_mapping.csv`). Test: {int(g.loc[('unet', 'HGG'), 'n_patients'])} HGG and {int(g.loc[('unet', 'LGG'), 'n_patients'])} LGG patients.
**All {int(a.loc['all', ['HGG', 'LGG']].sum())} ET-absent patients in the dataset are LGG** ({int(a.loc['all', 'HGG'])} HGG): train {int(a.loc['train', 'LGG'])} of
{int(a.loc['train', 'patients_LGG'])} LGG, val {int(a.loc['val', 'LGG'])} of {int(a.loc['val', 'patients_LGG'])}, test {int(a.loc['test', 'LGG'])} of
{int(a.loc['test', 'patients_LGG'])}. Every false ET therefore occurs in an LGG patient. HD95 is in mm.

{t_gr}
"""


E, EP = {m: et_stats(raw, m) for m in NAME}, {m: et_stats(post, m) for m in NAME}
n_test = raw.patient.nunique()
rows_split = [[k, len(ids), sum(sum(idx[p]['has_brain']) for p in ids), sum(sum(x > 0 for x in idx[p]['wt_pixels']) for p in ids),
               sum(idx[p]['vol_cc'][2] == 0 for p in ids)] for k, ids in split.items()]
n_tum = rows_split[0][3]
n_empty = round(0.2 * sum(b and x == 0 for p in split['train'] for b, x in zip(idx[p]['has_brain'], idx[p]['wt_pixels'])))
wr = w[~w.et_pp]
sig = wr[wr.p_holm < 0.05]
s_raw = seeds[~seeds.et_pp].set_index(['model', 'region'])
ps = per_seed[~per_seed.et_pp].set_index(['model', 'region', 'seed'])
seed_models = [m for m in NAME if m in set(seeds.model)]
seed_list = sorted(per_seed.seed.unique(), reverse=True)
best = lambda m: pd.read_csv(f'runs/{m}/log.csv').pipe(lambda l: l.loc[l.val_dice_mean.idxmax()])
c, x, u = E['dual_unet_cacf'], E['dual_unet_cross'], E['unet']
cp = EP['dual_unet_cacf']
wu = wr[wr.b == 'unet'].set_index(['region', 'metric'])
wx = wr[wr.b == 'dual_unet_cross'].set_index(['region', 'metric'])
sm = lambda m, k: s_raw.loc[(m, 'ET'), k]
pse = lambda m, seed, k: ps.loc[(m, 'ET', seed), k]
runs = sorted(d for d in glob.glob('runs/*') if not os.path.basename(d).startswith('_'))
logs = {os.path.basename(d): pd.read_csv(f'{d}/log.csv') for d in runs}
resumed = [n for n, l in logs.items()  # wall-clock from log creation to the last checkpoint exceeds the logged epoch time by > 10 min
           if os.path.getmtime(f'runs/{n}/last.pth') - os.path.getctime(f'runs/{n}/log.csv') > l.epoch_seconds.sum() + 600]
lr_same = all((l.lr.round(9).values == logs['unet'].lr.round(9).values).all() for l in logs.values())
assert all(len(l) == 50 for l in logs.values()) and lr_same

md = f"""# Results: FLAIR + T1ce brain tumour segmentation on BraTS 2020

Every number in this file is read from `results/`, `runs/*/log.csv`, `cache/index.json` or `split.json` by a script; none is typed by hand.
Unless stated otherwise, results are on the **test split ({n_test} patients), seed 42, without ET post-processing**.

## 1. Dataset and split

BraTS 2020 training data, 369 patients, FLAIR + T1ce only, 2D axial slices centre-cropped 240 → 192, per-volume z-score over brain voxels.
Patient-level split 70 / 15 / 15, seed 42 (`split.json`).

{table(['Split', 'Patients', 'Brain slices', 'Tumour slices (WT > 0)', 'Patients without ET'], rows_split)}

Training samples: {n_tum + n_empty} slices = all {n_tum} train tumour slices + a fixed random 20% ({n_empty}) of train brain slices without tumour.
Labels are three overlapping binary regions: WT = {{1, 2, 4}}, TC = {{1, 4}}, ET = {{4}}.

## 2. Training and evaluation setup

- **Training (identical code path for all models, `train.py` defaults):** 50 epochs, batch size 16, AdamW (lr 3e-4, weight decay 1e-4),
  1-epoch linear warm-up then cosine decay per step, BCE + soft Dice (per channel over the batch), bf16 autocast, random H/V flips and
  per-channel intensity scale (0.9-1.1) / shift (±0.1). Region-head models add 0.2 × mean cross-entropy over stages.
- **Model selection:** best validation mean Dice (WT, TC, ET) over the 50 epochs; the test split is not read by `train.py`.
- **Metrics:** per-patient 3D Dice, IoU and HD95 (mm) against the original uncropped 240 × 240 × 155 labels; predictions are zero outside
  the crop and on slices without brain. BraTS convention: both empty → Dice 1, HD95 0; exactly one empty → Dice 0, HD95 373.13.
- **Statistics:** two-sided Wilcoxon signed-rank test, paired by patient, Dual U-Net CACF against each of the other 9 models,
  3 regions × 2 metrics = {len(wr)} tests, Holm-corrected.
- **Test protocol:** `evaluate.py --split test` was run once (commit `0f40c7d`). The LaTeX tables were later rebuilt from the saved
  per-patient CSV with `evaluate.py --split test --tex` (no inference).

## 3. Main results (test, no post-processing)

Mean ± std over {n_test} patients. Best mean per column in bold.

{region_table(MAIN, G)}

Selected checkpoints (best validation epoch): {', '.join(f'{NAME[m]} epoch {int(best(m).epoch)}' for m in MAIN)}.

## 4. UX-Net backbone ablation (test, no post-processing)

{region_table(UX, G)}

## 5. Enhancing tumour (test, no post-processing)

{n_test} test patients: {c['n_present']} with ET, {c['n_absent']} without. A patient without ET scores ET Dice 1 if the model predicts no ET and 0 otherwise.

{table(['Model', 'ET Dice (all)', f'ET Dice (ET present, n = {c["n_present"]})', f'False ET, any voxel (of {c["n_absent"]})', 'False ET, ≥ 50 voxels', 'ET HD95 (mm)'],
       [[NAME[m], f'{E[m]["all"]:.3f}', f'{E[m]["present"]:.3f}', E[m]['fp'], E[m]['fp50'], f'{E[m]["hd"]:.2f}'] for m in NAME])}

## 6. Seeds (test, no post-processing)

Mean ± std over seeds {' and '.join(map(str, seed_list))} (std of 2 values). Seed changes initialisation, shuffling, augmentation and drop path; the data subset is fixed.

{table(['Model'] + [f'{r} Dice' for r in REG] + [f'{r} HD95 (mm)' for r in REG],
       [[NAME[m]] + [f'{s_raw.loc[(m, r), "dice_mean"]:.3f} ± {s_raw.loc[(m, r), "dice_std"]:.3f}' for r in REG]
        + [f'{s_raw.loc[(m, r), "hd95_mean"]:.2f} ± {s_raw.loc[(m, r), "hd95_std"]:.2f}' for r in REG] for m in seed_models])}

ET per seed:

{table(['Model'] + [f'ET Dice, seed {s}' for s in seed_list] + [f'ET HD95, seed {s}' for s in seed_list],
       [[NAME[m]] + [f'{ps.loc[(m, "ET", s), "dice"]:.3f}' for s in seed_list] + [f'{ps.loc[(m, "ET", s), "hd95"]:.2f}' for s in seed_list]
        for m in seed_models])}

## 7. ET post-processing (thresholds chosen on validation)

A predicted ET smaller than T voxels is removed. T was chosen per model on the validation split from {{0, 50, 100, 200, 300, 500}} by mean ET Dice
(`results/val/et_threshold.json`) and applied unchanged to test.

{table(['Model', 'T', 'ET Dice: none → post-processed', 'ET Dice (ET present): none → post-processed', 'ET HD95 (mm): none → post-processed', f'False ET (of {c["n_absent"]}): none → post-processed'],
       [[NAME[m], T[m], f'{E[m]["all"]:.3f} → {EP[m]["all"]:.3f}', f'{E[m]["present"]:.3f} → {EP[m]["present"]:.3f}',
         f'{E[m]["hd"]:.2f} → {EP[m]["hd"]:.2f}', f'{E[m]["fp"]} → {EP[m]["fp"]}'] for m in NAME])}

Post-processing lowered ET Dice on ET-present patients for all {sum(EP[m]['present'] < E[m]['present'] for m in NAME)} of {len(NAME)} models and raised ET HD95 for {sum(EP[m]['hd'] > E[m]['hd'] for m in NAME)} of {len(NAME)}.
LaTeX: `results/test/table_postproc.tex`. All other tables and all figures use the outputs without post-processing.

## 8. Efficiency

Batch-1 latency and batch-32 throughput on an RTX 4050 Laptop GPU (6 GB), bf16, measured once during the test run.

{table(['Model', 'Params (M)', 'GFLOPs / slice', 'Latency (ms / slice)', 'Throughput (slices / s)', 'Test mean Dice'],
       [[NAME[m], f'{sp.params_m[m]:.2f}', f'{sp.gflops[m]:.2f}', f'{sp.latency_ms[m]:.2f}', f'{sp.throughput[m]:.0f}',
         f'{raw[raw.model == m].dice.mean():.3f}'] for m in NAME])}

GFLOPs count convolutions and matrix multiplies only (1 FLOP = half a multiply-add).

## 9. Wilcoxon / Holm summary (Dual U-Net CACF vs each model, test, no post-processing)

- {len(wr)} tests; {int((wr.p_value < 0.05).sum())} have uncorrected p < 0.05 and {len(sig)} remain significant after Holm correction.
{chr(10).join(f'- Holm-significant: {r.region} {r.metric.upper()} vs {NAME[r.b]}: {r.mean_a:.2f} vs {r.mean_b:.2f}, p = {r.p_value:.2g}, Holm p = {r.p_holm:.2g}.' for r in sig.itertuples())}
- Against U-Net: Dice p = {wu.p_value['WT', 'dice']:.2f} (WT), {wu.p_value['TC', 'dice']:.2f} (TC), {wu.p_value['ET', 'dice']:.2f} (ET); all Holm p = {wu.p_holm.min():.0f}.
- Against Dual U-Net cross: Dice p = {wx.p_value['WT', 'dice']:.2f} (WT), {wx.p_value['TC', 'dice']:.2f} (TC), {wx.p_value['ET', 'dice']:.2f} (ET); all Holm p = {wx.p_holm.min():.0f}.

Uncorrected p < 0.05:

{table(['vs', 'Region', 'Metric', 'CACF mean', 'Other mean', 'p', 'Holm p'],
       [[NAME[r.b], r.region, r.metric, f'{r.mean_a:.3f}', f'{r.mean_b:.3f}', f'{r.p_value:.4f}', f'{r.p_holm:.3f}'] for r in wr[wr.p_value < 0.05].itertuples()])}

Full table: `results/test/wilcoxon.csv`.

## 10. Conclusion

The proposed category-aware cross-fusion (Dual U-Net CACF) **matches the plain U-Net and is not significantly better**: test Dice is
{G.loc[('dual_unet_cacf', 'WT'), ('dice', 'mean')]:.3f} / {G.loc[('dual_unet_cacf', 'TC'), ('dice', 'mean')]:.3f} / {c['all']:.3f} (WT / TC / ET) against
{G.loc[('unet', 'WT'), ('dice', 'mean')]:.3f} / {G.loc[('unet', 'TC'), ('dice', 'mean')]:.3f} / {u['all']:.3f}, and the only Holm-significant result among {len(wr)} tests is a lower
WT HD95 than the capacity-matched wide U-Net ({sig.mean_a.iloc[0]:.2f} vs {sig.mean_b.iloc[0]:.2f} mm, Holm p = {sig.p_holm.iloc[0]:.3f}).
**CACF consistently improves ET over global cross-fusion across both seeds**: mean ET Dice {sm('dual_unet_cacf', 'dice_mean'):.3f} vs {sm('dual_unet_cross', 'dice_mean'):.3f}
({pse('dual_unet_cacf', 42, 'dice'):.3f} vs {pse('dual_unet_cross', 42, 'dice'):.3f} for seed 42, {pse('dual_unet_cacf', 1, 'dice'):.3f} vs {pse('dual_unet_cross', 1, 'dice'):.3f} for seed 1) and ET HD95 {sm('dual_unet_cacf', 'hd95_mean'):.2f} vs {sm('dual_unet_cross', 'hd95_mean'):.2f} mm.
For seed 42, where per-patient results are available, this gain comes from fewer false ET predictions and not from better delineation:
on the {c['n_present']} patients with ET the two are equal ({c['present']:.3f} vs {x['present']:.3f}), CACF predicts false ET in {c['fp']} of the {c['n_absent']} patients without ET
and cross-fusion in {x['fp']}, and the paired test on ET Dice gives p = {wx.p_value['ET', 'dice']:.2f}.
**U-Net's ET varies strongly between seeds** (ET Dice {pse('unet', 42, 'dice'):.3f} and {pse('unet', 1, 'dice'):.3f}, ET HD95 {pse('unet', 42, 'hd95'):.2f} and {pse('unet', 1, 'hd95'):.2f} mm), so its
seed-1 run equals CACF on ET Dice. The **{c['n_absent']} ET-absent test patients dominate the ET variance**: each one moves the mean ET Dice by
{1 / n_test:.3f} and the mean ET HD95 by {373.13 / n_test:.1f} mm.
**ET post-processing tuned on validation did not transfer to test** (CACF: ET Dice {c['all']:.3f} → {cp['all']:.3f}, ET HD95 {c['hd']:.2f} → {cp['hd']:.2f} mm;
ET-present Dice fell for all {len(NAME)} models), so the raw outputs are reported as primary.
**Limitations:** 2D slices without through-plane context, 2 seeds for three models and 1 for the rest, {n_test} test patients, and a single dataset.

## 11. Audit

Checked on the final repository state. "Fixed" marks what was changed; everything else is reported as found.

**a. Test split**

1. `train.py` reads only the train and validation splits; checkpoints are selected on validation mean Dice.
2. ET thresholds were chosen on validation; `evaluate.py` asserts that `--tune-et` is never used with `--split test`.
3. `results/test/*.csv` were written by one commit (`0f40c7d`). Rebuilding the tables with `--tex` reproduced every CSV byte for byte.
4. **Post-hoc reporting choice.** The pre-specified protocol reported post-processed results. Presenting the raw outputs as primary was
   decided after the test results were seen. Both are reported (sections 5 and 7).
5. **`visualize.py` reads the test split** (inference on test patients, case selection from `results/test/`), after the final evaluation
   and without tuning anything. **Fixed:** CLAUDE.md now states that the test split is read by `evaluate.py` and `visualize.py` (figures only).

**b. Same setup for all models**

6. All {len(logs)} runs have 50 logged epochs and an identical per-epoch learning-rate column (checked from `log.csv`). Data, split, loss and
   augmentation are fixed in code with no command-line switch.
7. **Batch size, workers, code version and environment are not recorded** in any log or checkpoint; batch size 16 rests on the `train.py` default.
8. **Software environments differ.** torch 2.14.1 throughout; CUDA build and Python differ. Sources: log creation times, the install time of
   torch in `ml` (29 Oct 01:45), and the console log of the final UX-Net training session.

| Run | Environment | Basis |
|---|---|---|
| unet (seed 42) | .venv, cu132, Python 3.13 | trained 27 Oct, before the venv rebuild |
| attn_unet | .venv, cu132, Python 3.12 | trained 27 Oct, after the venv rebuild |
| uxnet_cacf | epochs 1-4 .venv cu132; epochs 5-50 `ml` cu130 | started 28 Oct 23:18; at most 4 epochs fit before the next run started at 00:12; `ml` did not exist until 01:45. Inferred. |
| uxnet_cross | epoch 1 .venv cu132; epochs 2-50 `ml` cu130 | started 29 Oct 00:12; 1 epoch fits before the next run started at 00:27. Inferred. |
| uxnet_concat | epochs 1-6 .venv cu132; epochs 7-50 `ml` cu130 | started 29 Oct 00:27; console log: "resumed ... at epoch 6" in `ml`. Recorded. |
| uxnet_cross_ds | `ml`, cu130, Python 3.11 | console log: all 50 epochs in `ml` |
| dual_unet_concat / cross / cacf, unet_wide | `ml`, cu130, Python 3.11 | trained 31 Oct - 2 Nov, after the move to `ml` |
| unet_s1, dual_unet_cross_s1, dual_unet_cacf_s1 | `ml`, cu130, Python 3.11 | trained 4 - 7 Nov |
| all evaluation and figures | `ml`, cu130, Python 3.11 | |

9. **Interrupted runs.** {len(resumed)} of {len(logs)} runs were resumed from `last.pth` ({', '.join(resumed)}): wall-clock time from log creation to
   the last checkpoint exceeds the logged epoch time by more than 10 minutes. Model, optimiser and schedule are restored; the random-number
   state is not, so a resumed run is not bit-identical to an uninterrupted one.
10. **Seeds.** Only U-Net, Dual U-Net cross and Dual U-Net CACF have a second seed; each std in section 6 comes from 2 values. Per-patient
    results of the seed-1 runs were not saved, so the seed table is computed from per-seed means stored with 4 decimals.

**c. LaTeX tables**

11. **Fixed:** the tables reported post-processed numbers while the figures and this file used raw outputs. `evaluate.py` now writes the six
    primary tables without post-processing and `table_postproc.tex` with it.
12. All 535 cells of the 7 tables in `results/test/` match values recomputed from the CSVs, including which cell is bold; Holm p-values
    were recomputed from the raw p-values and agree.

**d. Figures**

13. `python visualize.py all` regenerates all 12 result figures (PNG + PDF); the PNGs are byte-identical to the committed ones.
    `python tools/make_architecture.py` regenerates `fig_architecture`.
14. **Fixed:** `fig_cacf_maps` no longer shows the attention-matrix row (region maps only).

## 12. Figures

All in `figures/` as 300-dpi PNG and PDF. Result figures use test results without post-processing.

| File | Caption |
|---|---|
| `fig_architecture` | System overview: (a) pipeline, (b) Dual-U-Net with CACF at L2–L5, (c) CACF block. |
| `fig_data_sample` | One training patient, slice with the largest tumour: FLAIR, T1ce and ground truth (WT, TC, ET) on FLAIR. |
| `fig_data_stats` | Per-patient WT, TC and ET volumes over all 369 patients. |
| `fig_augment` | One training slice and four augmented versions (FLAIR with WT contour). |
| `fig_curves` | Validation mean Dice per epoch for U-Net, wide U-Net and the Dual U-Net family; seed 42 solid, seed 1 dashed. |
| `fig_qualitative` | Four test patients (two at the median Dice of Dual U-Net CACF, the smallest tumour, the hardest case): FLAIR, T1ce, ground truth and four models, with per-patient 3D Dice (WT / TC / ET). |
| `fig_boundary` | The two median test cases zoomed to the tumour: ground-truth and predicted contours, and WT false-positive / false-negative maps, for U-Net and Dual U-Net CACF. |
| `fig_false_et` | The {c['n_absent']} test patients without ET: for U-Net, Dual U-Net cross and Dual U-Net CACF, the slice with the most predicted ET. |
| `fig_cacf_maps` | Dual U-Net CACF on one median test case: FLAIR with ground truth, T1ce, and the region probability maps P (background, edema, necrosis, enhancing) at levels 2-5. |
| `fig_boxplots` | Per-patient test Dice and HD95 per region for the six main models; stars mark Holm-corrected Wilcoxon p < 0.05 against Dual U-Net CACF. |
| `fig_efficiency` | Test mean Dice against batch-32 throughput; marker area proportional to parameters. |
| `fig_failures` | The three test patients with the lowest mean Dice for Dual U-Net CACF. |
| `fig_seeds` | Test Dice and HD95 per region, mean ± std over seeds 42 and 1, for U-Net, Dual U-Net cross and Dual U-Net CACF. |
| `fig_bg_dominance` | Where the channel-affinity weight comes from (test, tumour slices): global cross-fusion share from background vs WT pixels, and CACF purity per category, at levels 2-5, against the pixel fraction. |
| `fig_attn_diversity` | Dual U-Net CACF: cosine similarity between the four category attention matrices per level and direction (test, tumour slices, mean over patients and heads). |
| `fig_et_detection` | ET presence as patient-level classification (score = predicted ET voxels): ROC curves on test and on val + test pooled. |
""" + analysis_md()
open('RESULTS.md', 'w', encoding='utf-8', newline='\n').write(md)
print(md[md.index('## 3.'):md.index('## 8.')])
print(md[md.index('## 9.'):md.index('## 11.')])
