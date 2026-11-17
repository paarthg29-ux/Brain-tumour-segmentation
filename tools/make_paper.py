"""python tools/make_paper.py: write paper/numbers.tex (one macro per number, used as \\V{key} in main.tex),
paper/tables/*.tex (booktabs; best per column bold, ties at displayed precision all bold) and paper/number_sources.csv
(key, value, source) from the CSVs in results/, cache/index.json and split.json. No number is typed by hand."""
import json, os, re, shutil
import pandas as pd

R, V = 'results/test/', 'results/val/'
os.makedirs('paper/tables', exist_ok=True)
pp, sp = pd.read_csv(R + 'per_patient.csv'), pd.read_csv(R + 'speed.csv').set_index('model')
w, et = pd.read_csv(R + 'wilcoxon.csv'), pd.read_csv(R + 'et_false_positives.csv')
seeds, per_seed = pd.read_csv(R + 'seeds.csv'), pd.read_csv(R + 'seeds_per_seed.csv')
vs, pix = pd.read_csv(V + 'summary.csv'), pd.read_csv('results/train_pixel_stats.csv').set_index('region')
T = json.load(open(V + 'et_threshold.json'))
idx, split = json.load(open('cache/index.json')), json.load(open('split.json'))
HD_MAX = float(re.search(r'HD_MAX = .*?([\d.]+)', open('evaluate.py').read()).group(1))

NAME = {'unet': 'U-Net', 'attn_unet': 'Attention U-Net', 'unet_wide': 'U-Net (wide)', 'dual_unet_concat': 'Dual concat',
        'dual_unet_cross': 'Dual cross', 'dual_unet_cacf': 'Dual CACF (ours)', 'uxnet_concat': 'UX concat',
        'uxnet_cross': 'UX cross', 'uxnet_cross_ds': 'UX cross + aux', 'uxnet_cacf': 'UX CACF'}
MAIN, UX, REG = list(NAME)[:6], list(NAME)[6:], ['WT', 'TC', 'ET']
raw, post = pp[~pp.et_pp], pp[pp.et_pp]
G = raw.groupby(['model', 'region'])[['dice', 'hd95']].agg(['mean', 'std'])
GP = post.groupby(['model', 'region'])[['dice', 'hd95']].agg(['mean', 'std'])
E = et.set_index(['et_pp', 'model'])
wr = w[~w.et_pp].set_index(['b', 'region', 'metric'])
S = seeds[~seeds.et_pp].set_index(['model', 'region'])
PS = per_seed[~per_seed.et_pp].set_index(['model', 'region', 'seed'])
n_test = raw.patient.nunique()

nums = []  # (key, text, source)
def num(key, value, fmt, source):
    nums.append((key, format(value, fmt), source))
    return value

# ---- dataset ----
PPC = 'results/test/per_patient.csv (et_pp=False)'
num('patients', len(idx), 'd', 'cache/index.json: number of patients')
for k, ids in split.items():
    num(f'n.{k}', len(ids), 'd', f'split.json: len({k})')
    num(f'brain.{k}', sum(sum(idx[p]['has_brain']) for p in ids), 'd', f'cache/index.json has_brain, {k} patients')
    num(f'tumour.{k}', sum(sum(x > 0 for x in idx[p]['wt_pixels']) for p in ids), 'd', f'cache/index.json wt_pixels > 0, {k} patients')
    num(f'noet.{k}', sum(idx[p]['vol_cc'][2] == 0 for p in ids), 'd', f'cache/index.json vol_cc[ET] == 0, {k} patients')
num('samples', int(pix.samples.iloc[0]), 'd', 'results/train_pixel_stats.csv samples')
num('samples.empty', int(pix.samples.iloc[0]) - sum(sum(x > 0 for x in idx[p]['wt_pixels']) for p in split['train']), 'd',
    'results/train_pixel_stats.csv samples - train tumour slices')
for r in REG:
    num(f'pix.{r}', 100 * pix.frac_all[r], '.2f', f'results/train_pixel_stats.csv frac_all[{r}] x 100')
    num(f'pixbrain.{r}', 100 * pix.frac_brain[r], '.1f', f'results/train_pixel_stats.csv frac_brain[{r}] x 100')
num('hdmax', HD_MAX, '.2f', 'evaluate.py HD_MAX')
num('ntest', n_test, 'd', PPC + ': patients')

# ---- parameters / efficiency ----
for m in NAME:
    for c, f in (('params_m', '.2f'), ('gflops', '.2f'), ('latency_ms', '.2f'), ('throughput', '.0f')):
        num(f'{c}.{m}', sp.loc[m, c], f, f'results/test/speed.csv {c}[{m}]')
for a, b in (('dual_unet_cacf', 'dual_unet_cross'), ('dual_unet_cacf', 'dual_unet_concat'), ('uxnet_cacf', 'uxnet_cross'),
             ('unet_wide', 'dual_unet_cacf')):
    num(f'paramgap.{a}.{b}', 100 * abs(sp.params_m[a] - sp.params_m[b]) / sp.params_m[b], '.2g',
        f'results/test/speed.csv 100*|params_m[{a}]-params_m[{b}]|/params_m[{b}]')

# ---- main results (seed 42, no post-processing) ----
for m in NAME:
    for r in REG:
        num(f'dice.{m}.{r}', G.loc[(m, r), ('dice', 'mean')], '.3f', f'{PPC}: mean dice, {m}, {r}')
        num(f'hd.{m}.{r}', G.loc[(m, r), ('hd95', 'mean')], '.2f', f'{PPC}: mean hd95, {m}, {r}')
    num(f'meandice.{m}', raw[raw.model == m].dice.mean(), '.3f', f'{PPC}: mean dice over regions and patients, {m}')

# ---- Wilcoxon / Holm (dual_unet_cacf vs each model) ----
W = w[~w.et_pp]
num('wil.n', len(W), 'd', 'results/test/wilcoxon.csv (et_pp=False): rows')
num('wil.raw', int((W.p_value < 0.05).sum()), 'd', 'results/test/wilcoxon.csv (et_pp=False): p_value < 0.05')
num('wil.holm', int((W.p_holm < 0.05).sum()), 'd', 'results/test/wilcoxon.csv (et_pp=False): p_holm < 0.05')
sig = W[W.p_holm < 0.05].iloc[0]
assert (sig.b, sig.region, sig.metric) == ('unet_wide', 'WT', 'hd95')
num('sig.p', sig.p_value, '.2g', 'results/test/wilcoxon.csv: p_value, cacf vs unet_wide, WT hd95')
num('sig.holm', sig.p_holm, '.3f', 'results/test/wilcoxon.csv: p_holm, cacf vs unet_wide, WT hd95')
for b in ('unet', 'dual_unet_cross'):
    for r in REG:
        for mt in ('dice', 'hd95'):
            num(f'p.{b}.{r}.{mt}', wr.loc[(b, r, mt), 'p_value'], '.2g', f'results/test/wilcoxon.csv: p_value, cacf vs {b}, {r} {mt}')
            num(f'ph.{b}.{r}.{mt}', wr.loc[(b, r, mt), 'p_holm'], '.2f', f'results/test/wilcoxon.csv: p_holm, cacf vs {b}, {r} {mt}')
num('p.unet.TC.hd95.3', wr.loc[('unet', 'TC', 'hd95'), 'p_value'], '.3f', 'results/test/wilcoxon.csv: p_value, cacf vs unet, TC hd95')

# ---- ET analysis ----
for m in NAME:
    for pfx, flag in (('', False), ('pp', True)):
        num(f'etpres{pfx}.{m}', E.loc[(flag, m), 'et_present_dice'], '.3f', f'results/test/et_false_positives.csv et_present_dice, et_pp={flag}, {m}')
        num(f'fp{pfx}.{m}', E.loc[(flag, m), 'et_absent_fp_any'], 'd', f'results/test/et_false_positives.csv et_absent_fp_any, et_pp={flag}, {m}')
    num(f'fp50.{m}', E.loc[(False, m), 'et_absent_fp_ge50'], 'd', f'results/test/et_false_positives.csv et_absent_fp_ge50, et_pp=False, {m}')
num('etpresent', E.loc[(False, 'unet'), 'et_present_n'], 'd', 'results/test/et_false_positives.csv et_present_n')
num('etabsent', E.loc[(False, 'unet'), 'et_absent_n'], 'd', 'results/test/et_false_positives.csv et_absent_n')
num('perpat.dice', 1 / n_test, '.3f', f'1 / {n_test} test patients ({PPC})')
num('perpat.hd', HD_MAX / n_test, '.1f', f'evaluate.py HD_MAX / {n_test} test patients')

# ---- seeds ----
for m in sorted(set(seeds.model)):
    for r in REG:
        for k, f in (('dice', '.3f'), ('hd95', '.2f')):
            num(f's.{k}.{m}.{r}', S.loc[(m, r), f'{k}_mean'], f, f'results/test/seeds.csv (et_pp=False) {k}_mean, {m}, {r}')
            num(f'ssd.{k}.{m}.{r}', S.loc[(m, r), f'{k}_std'], f, f'results/test/seeds.csv (et_pp=False) {k}_std, {m}, {r}')
        for s in (42, 1):
            num(f'ps.dice.{m}.{r}.{s}', PS.loc[(m, r, s), 'dice'], '.3f', f'results/test/seeds_per_seed.csv (et_pp=False) dice, {m}, {r}, seed {s}')
            num(f'ps.hd95.{m}.{r}.{s}', PS.loc[(m, r, s), 'hd95'], '.2f', f'results/test/seeds_per_seed.csv (et_pp=False) hd95, {m}, {r}, seed {s}')

# ---- ET post-processing ----
num('pp.fell', sum(E.loc[(True, m), 'et_present_dice'] < E.loc[(False, m), 'et_present_dice'] for m in NAME), 'd',
    'results/test/et_false_positives.csv: models whose et_present_dice fell with et_pp')
num('pp.hdrose', sum(GP.loc[(m, 'ET'), ('hd95', 'mean')] > G.loc[(m, 'ET'), ('hd95', 'mean')] for m in NAME), 'd',
    'results/test/per_patient.csv: models whose mean ET hd95 rose with et_pp')
num('nmodels', len(NAME), 'd', 'number of models evaluated (results/test/speed.csv rows)')
for m in NAME:
    num(f'T.{m}', T[m], 'd', f'results/val/et_threshold.json [{m}]')
    num(f'ppdice.{m}', GP.loc[(m, 'ET'), ('dice', 'mean')], '.3f', f'results/test/per_patient.csv (et_pp=True): mean ET dice, {m}')
    num(f'pphd.{m}', GP.loc[(m, 'ET'), ('hd95', 'mean')], '.2f', f'results/test/per_patient.csv (et_pp=True): mean ET hd95, {m}')
    v = vs[(vs.model == m) & (vs.region == 'ET')].set_index('et_pp').dice_mean
    num(f'val.et.{m}', v[False], '.3f', f'results/val/summary.csv dice_mean, ET, et_pp=False, {m}')
    num(f'val.etpp.{m}', v[True], '.3f', f'results/val/summary.csv dice_mean, ET, et_pp=True, {m}')
num('val.n', len(split['val']), 'd', 'split.json: len(val)')
num('val.noet', sum(idx[p]['vol_cc'][2] == 0 for p in split['val']), 'd', 'cache/index.json vol_cc[ET] == 0, val patients')

# ---- best validation epochs ----
for m in MAIN:
    l = pd.read_csv(f'runs/{m}/log.csv')
    num(f'bestep.{m}', int(l.loc[l.val_dice_mean.idxmax(), 'epoch']), 'd', f'runs/{m}/log.csv: epoch of max val_dice_mean')

with open('paper/numbers.tex', 'w', encoding='utf-8') as f:
    f.write('% generated by tools/make_paper.py from results/ -- do not edit\n')
    for k, t, _ in nums:
        f.write(f'\\expandafter\\def\\csname num@{k}\\endcsname{{{t}}}\n')
pd.DataFrame(nums, columns=['key', 'value', 'source']).to_csv('paper/number_sources.csv', index=False)


# ---- tables ----
def bold(cells, better):  # cells: list of (value, text); bold every cell whose text equals the best value's text
    if better is None:
        return [t for _, t in cells]
    best = (max if better == 'max' else min)(cells, key=lambda c: c[0])[1]
    return [rf'\textbf{{{t}}}' if t == best else t for _, t in cells]


def table(path, header, rows, cols):  # rows: [(label, [(value, text)...])] or a str (midrule/subheader); cols: [better per col]
    lines = [r'\begin{tabular}{l' + 'c' * len(cols) + '}', r'\toprule', ' & '.join(header) + r' \\', r'\midrule']
    blocks, cur = [], []
    for r in rows:
        if isinstance(r, str):
            blocks.append(cur), blocks.append(r)
            cur = []
        else:
            cur.append(r)
    blocks.append(cur)
    for b in blocks:
        if isinstance(b, str):
            lines.append(b)
            continue
        if not b:
            continue
        colt = [bold([r[1][j] for r in b], cols[j]) for j in range(len(cols))]
        for i, (label, _) in enumerate(b):
            lines.append(label + ' & ' + ' & '.join(colt[j][i] for j in range(len(cols))) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', '']
    open(f'paper/tables/{path}', 'w', encoding='utf-8').write('\n'.join(lines))


pm = lambda m, s, d: (m, f'{m:.{d}f}$\\pm${s:.{d}f}')


def region_rows(models, key):  # key(model, region, metric) -> (mean, std)
    rows = [r'\multicolumn{4}{l}{\textit{Dice} $\uparrow$} \\']
    rows += [(NAME[m], [pm(*key(m, r, 'dice'), 3) for r in REG]) for m in models]
    rows += [r'\midrule', r'\multicolumn{4}{l}{\textit{HD95 (mm)} $\downarrow$} \\']
    rows += [(NAME[m], [pm(*key(m, r, 'hd95'), 2) for r in REG]) for m in models]
    return rows


def region_table(path, models, src, key=None):  # Dice block: best = max; HD95 block: best = min
    rows = region_rows(models, key or (lambda m, r, k: (src.loc[(m, r), (k, 'mean')], src.loc[(m, r), (k, 'std')])))
    dice, hd = rows[:1 + len(models)], rows[1 + len(models):]
    lines = [r'\begin{tabular}{lccc}', r'\toprule', r'Model & WT & TC & ET \\', r'\midrule']
    for blk, better in ((dice, 'max'), (hd, 'min')):
        body = [r for r in blk if not isinstance(r, str)]
        lines += [r for r in blk if isinstance(r, str)]
        colt = [bold([r[1][j] for r in body], better) for j in range(3)]
        lines += [lab + ' & ' + ' & '.join(colt[j][i] for j in range(3)) + r' \\' for i, (lab, _) in enumerate(body)]
    lines += [r'\bottomrule', r'\end{tabular}', '']
    open(f'paper/tables/{path}', 'w', encoding='utf-8').write('\n'.join(lines))


region_table('main.tex', MAIN, G)
region_table('uxnet.tex', ['unet'] + UX, G)
seed_models = [m for m in MAIN if m in set(seeds.model)]
region_table('seeds.tex', seed_models, None, key=lambda m, r, k: (S.loc[(m, r), f'{k}_mean'], S.loc[(m, r), f'{k}_std']))

table('et.tex', ['Model', 'ET Dice', r'ET Dice\textsuperscript{p}', 'False ET', r'$\geq$50 vox', 'ET HD95'],
      [(NAME[m], [(G.loc[(m, 'ET'), ('dice', 'mean')], f"{G.loc[(m, 'ET'), ('dice', 'mean')]:.3f}"),
                  (E.loc[(False, m), 'et_present_dice'], f"{E.loc[(False, m), 'et_present_dice']:.3f}"),
                  (E.loc[(False, m), 'et_absent_fp_any'], f"{E.loc[(False, m), 'et_absent_fp_any']}/{E.loc[(False, m), 'et_absent_n']}"),
                  (E.loc[(False, m), 'et_absent_fp_ge50'], f"{E.loc[(False, m), 'et_absent_fp_ge50']}/{E.loc[(False, m), 'et_absent_n']}"),
                  (G.loc[(m, 'ET'), ('hd95', 'mean')], f"{G.loc[(m, 'ET'), ('hd95', 'mean')]:.2f}")]) for m in MAIN]
      + [r'\midrule'] +
      [(NAME[m], [(G.loc[(m, 'ET'), ('dice', 'mean')], f"{G.loc[(m, 'ET'), ('dice', 'mean')]:.3f}"),
                  (E.loc[(False, m), 'et_present_dice'], f"{E.loc[(False, m), 'et_present_dice']:.3f}"),
                  (E.loc[(False, m), 'et_absent_fp_any'], f"{E.loc[(False, m), 'et_absent_fp_any']}/{E.loc[(False, m), 'et_absent_n']}"),
                  (E.loc[(False, m), 'et_absent_fp_ge50'], f"{E.loc[(False, m), 'et_absent_fp_ge50']}/{E.loc[(False, m), 'et_absent_n']}"),
                  (G.loc[(m, 'ET'), ('hd95', 'mean')], f"{G.loc[(m, 'ET'), ('hd95', 'mean')]:.2f}")]) for m in UX],
      ['max', 'max', 'min', 'min', 'min'])

table('postproc.tex', ['Model', '$T$', 'ET Dice', r'ET Dice\textsuperscript{p}', 'ET HD95'],
      [(NAME[m], [(0, str(T[m])),
                  (GP.loc[(m, 'ET'), ('dice', 'mean')], f"{G.loc[(m, 'ET'), ('dice', 'mean')]:.3f}$\\to${GP.loc[(m, 'ET'), ('dice', 'mean')]:.3f}"),
                  (E.loc[(True, m), 'et_present_dice'], f"{E.loc[(False, m), 'et_present_dice']:.3f}$\\to${E.loc[(True, m), 'et_present_dice']:.3f}"),
                  (GP.loc[(m, 'ET'), ('hd95', 'mean')], f"{G.loc[(m, 'ET'), ('hd95', 'mean')]:.2f}$\\to${GP.loc[(m, 'ET'), ('hd95', 'mean')]:.2f}")])
       for m in MAIN], [None, None, None, None])

table('efficiency.tex', ['Model', 'Params (M)', 'GFLOPs', 'ms/slice', 'slices/s'],
      [(NAME[m], [(sp.params_m[m], f'{sp.params_m[m]:.2f}'), (sp.gflops[m], f'{sp.gflops[m]:.2f}'),
                  (sp.latency_ms[m], f'{sp.latency_ms[m]:.2f}'), (sp.throughput[m], f'{sp.throughput[m]:.0f}')]) for m in MAIN]
      + [r'\midrule'] +
      [(NAME[m], [(sp.params_m[m], f'{sp.params_m[m]:.2f}'), (sp.gflops[m], f'{sp.gflops[m]:.2f}'),
                  (sp.latency_ms[m], f'{sp.latency_ms[m]:.2f}'), (sp.throughput[m], f'{sp.throughput[m]:.0f}')]) for m in UX],
      [None, None, None, None])
os.makedirs('paper/figures', exist_ok=True)
for f in ('qualitative', 'cacf_maps', 'seeds', 'false_et'):  # architecture: TikZ sources in paper/figures/
    shutil.copy(f'figures/fig_{f}.pdf', f'paper/figures/fig_{f}.pdf')
print(f'{len(nums)} numbers ->paper/numbers.tex, paper/number_sources.csv; tables -> paper/tables/')
