"""python tools/check_tex.py: compare every cell of results/test/table_*.tex with values recomputed from the CSVs."""
import re, pandas as pd, numpy as np
R = 'results/test/'
def rows(f):  # {model: [cells]} with \textbf{} recorded
    out = {}
    for line in open(R + f, encoding='utf-8'):
        if '&' in line and not line.lstrip().startswith('&') and line.rstrip().endswith(chr(92) * 2):
            c = [x.strip() for x in line.rstrip().removesuffix(chr(92) * 2).split('&')]
            out[c[0].replace(chr(92) + '_', '_')] = c[1:]
    return out
strip = lambda c: c[8:-1] if c.startswith(chr(92) + 'textbf{') else c
pm = lambda m, s, d: f'{m:.{d}f} $' + chr(92) + f'pm$ {s:.{d}f}'
bad = n = 0
def check(table, model, col, got, exp, best=None):
    global bad, n
    n += 1
    if strip(got) != exp or (best is not None and got.startswith(chr(92) + 'textbf') != best):
        bad += 1; print(f'  MISMATCH {table} {model} {col}: tex {got!r} vs expected {exp!r} bold-expected {best}')
pp = pd.read_csv(R + 'per_patient.csv'); d = pp[~pp.et_pp]
g = d.groupby(['model', 'region'])[['dice', 'hd95']].agg(['mean', 'std'])
for table, in (('table_main.tex',), ('table_uxnet.tex',)):
    t = rows(table)
    for j, (metric, dec, hib) in enumerate([('dice', 3, True)] * 3 + [('hd95', 2, False)] * 3):
        r = ['WT', 'TC', 'ET'][j % 3]
        means = {m: g.loc[(m, r), (metric, 'mean')] for m in t}
        best = max(means.values()) if hib else min(means.values())
        for m in t:
            check(table, m, f'{r} {metric}', t[m][j], pm(means[m], g.loc[(m, r), (metric, 'std')], dec), means[m] == best)
    print(table, 'models', list(t))
# ET tables: table_et (no PP) and table_postproc (PP)
T = pd.read_json('results/val/et_threshold.json', typ='series')
for table, flag in (('table_et.tex', False), ('table_postproc.tex', True)):
    t = rows(table); e = pp[(pp.region == 'ET') & (pp.et_pp == flag)]
    st = {m: e[e.model == m] for m in t}
    val = {m: (a.dice.mean(), a.hd95.mean(), a.dice[a.gt_voxels > 0].mean(), ((a.gt_voxels == 0) & (a.pred_voxels > 0)).sum()) for m, a in st.items()}
    bestv = [max(v[0] for v in val.values()), min(v[1] for v in val.values()), max(v[2] for v in val.values()), min(v[3] for v in val.values())]
    for m, a in st.items():
        v = val[m]
        check(table, m, 'ET dice', t[m][0], pm(v[0], a.dice.std(), 3), v[0] == bestv[0])
        check(table, m, 'ET HD95', t[m][1], pm(v[1], a.hd95.std(), 2), v[1] == bestv[1])
        check(table, m, 'present dice', t[m][2], f'{v[2]:.3f}', v[2] == bestv[2])
        check(table, m, 'false ET', t[m][3], f'{v[3]}/{(a.gt_voxels == 0).sum()}', v[3] == bestv[3])
        if flag: check(table, m, 'T', t[m][4], str(T[m]))
    print(table, 'models', len(t), 'columns', len(next(iter(t.values()))))
# seeds (seeds.csv is the only source: per-seed per-patient values were not saved)
t = rows('table_seeds.tex'); s = pd.read_csv(R + 'seeds.csv'); s = s[~s.et_pp].set_index(['model', 'region'])
for m in t:
    check('table_seeds', m, 'seeds', t[m][0], s.loc[(m, 'WT'), 'seeds'].replace(' ', ', '))
    for j, (metric, dec, hib) in enumerate([('dice', 3, True)] * 3 + [('hd95', 2, False)] * 3):
        r = ['WT', 'TC', 'ET'][j % 3]; col = [s.loc[(k, r), f'{metric}_mean'] for k in t]
        check('table_seeds', m, f'{r} {metric}', t[m][j + 1], pm(s.loc[(m, r), f'{metric}_mean'], s.loc[(m, r), f'{metric}_std'], dec),
              s.loc[(m, r), f'{metric}_mean'] == (max(col) if hib else min(col)))
# seeds.csv itself vs seeds_per_seed.csv (4-decimal inputs)
q = pd.read_csv(R + 'seeds_per_seed.csv'); q = q[q.model.isin(t)].groupby(['et_pp', 'model', 'region'])[['dice', 'hd95']].agg(['mean', 'std'])
sa = pd.read_csv(R + 'seeds.csv')
print('seeds.csv vs seeds_per_seed.csv: max abs difference %.1e' % max(abs(getattr(r, f'{a}_{b}') - q.loc[(r.et_pp, r.model, r.region), (a, b)]) for r in sa.itertuples() for a in ('dice', 'hd95') for b in ('mean', 'std')))
print('table_seeds.tex models', list(t))
t = rows('table_efficiency.tex'); sp = pd.read_csv(R + 'speed.csv').set_index('model')
for m in t:
    for j, (c, f) in enumerate([('params_m', '.2f'), ('gflops', '.2f'), ('latency_ms', '.2f'), ('throughput', '.0f')]):
        check('table_efficiency', m, c, t[m][j], format(sp.loc[m, c], f))
print('table_efficiency.tex models', len(t))
w = pd.read_csv(R + 'wilcoxon.csv'); w = w[~w.et_pp]
lines = [l for l in open(R + 'table_wilcoxon.tex') if l.startswith('dual')]
assert len(lines) == len(w)
for l, r in zip(lines, w.itertuples()):
    c = [x.strip().replace(chr(92) + '_', '_') for x in l.rstrip().removesuffix(chr(92) * 2).split('&')]
    assert c[:4] == [r.a, r.b, r.region, r.metric] and int(c[4]) == r.n, c
    for got, exp in zip(c[5:], [r.mean_a, r.mean_b, r.median_diff, r.statistic, r.p_value, r.p_holm]):
        n += 1
        if not np.isclose(float(got), exp, rtol=6e-3, atol=1e-12): bad += 1; print('  MISMATCH wilcoxon', c[:4], got, exp)
# Holm recomputed from the raw p-values of the no-PP family
pv = w.p_value.values; o = np.argsort(pv); adj = np.empty(len(pv)); adj[o] = np.minimum(1, np.maximum.accumulate((len(pv) - np.arange(len(pv))) * pv[o]))
print('Holm recomputed: max abs difference %.1e; Holm-significant: %d' % (abs(adj - w.p_holm.values).max(), (w.p_holm < 0.05).sum()))
# summary.csv itself vs per_patient
sm = pd.read_csv(R + 'summary.csv'); gg = pp.groupby(['et_pp', 'model', 'region'])[['dice', 'iou', 'hd95']].agg(['mean', 'std', 'median'])
dmax = max(abs(getattr(r, f'{a}_{b}') - gg.loc[(r.et_pp, r.model, r.region), (a, b)]) for r in sm.itertuples() for a in ('dice', 'iou', 'hd95') for b in ('mean', 'std', 'median'))
print(f'summary.csv vs per_patient.csv: max abs difference {dmax:.1e} (CSV is rounded to 4 decimals)')
print(f'cells checked {n}, mismatches {bad}')
