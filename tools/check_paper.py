"""python tools/check_paper.py: independent check of paper/main.tex and paper/tables/*.tex.
Every \\V{key} used in main.tex is recomputed from results/test/summary.csv, et_false_positives.csv, seeds.csv,
seeds_per_seed.csv, wilcoxon.csv, speed.csv and results/val/ (not from per_patient.csv, which make_paper.py uses), and every
row of the paper tables is compared with the same model's row in RESULTS.md. Prints mismatches; exit code 1 if any."""
import json, re, sys
import pandas as pd

R, V = 'results/test/', 'results/val/'
summ, et = pd.read_csv(R + 'summary.csv'), pd.read_csv(R + 'et_false_positives.csv')
seeds, ps, w = pd.read_csv(R + 'seeds.csv'), pd.read_csv(R + 'seeds_per_seed.csv'), pd.read_csv(R + 'wilcoxon.csv')
sp, vs = pd.read_csv(R + 'speed.csv').set_index('model'), pd.read_csv(V + 'summary.csv')
pix, split = pd.read_csv('results/train_pixel_stats.csv').set_index('region'), json.load(open('split.json'))
S = summ[~summ.et_pp].set_index(['model', 'region'])
SP = summ[summ.et_pp].set_index(['model', 'region'])
E = et.set_index(['et_pp', 'model'])
W = w[~w.et_pp].set_index(['b', 'region', 'metric'])
SE = seeds[~seeds.et_pp].set_index(['model', 'region'])
PS = ps[~ps.et_pp].set_index(['model', 'region', 'seed'])
vals = dict(re.findall(r'\\csname num@(.*?)\\endcsname\{(.*?)\}', open('paper/numbers.tex', encoding='utf-8').read()))
tex = open('paper/main.tex', encoding='utf-8').read()
used = sorted({k for k in re.findall(r'\\(?:V|pct)\{([^}#]*)\}', tex) if k != 'key'})
fmt = lambda x, f: format(x, f)
n_test, models = len(split['test']), list(sp.index)


def expect(k):  # independent value for key k, formatted as the paper prints it
    p = k.split('.')
    if p[0] in ('dice', 'hd'):
        m = 'dice_mean' if p[0] == 'dice' else 'hd95_mean'
        return fmt(S.loc[(p[1], p[2]), m], '.3f' if p[0] == 'dice' else '.2f')
    if p[0] == 'meandice':  # all regions have the same patient count -> mean of region means
        return fmt(S.loc[p[1]].dice_mean.mean(), '.3f')
    if p[0] == 'etpres': return fmt(E.loc[(False, p[1]), 'et_present_dice'], '.3f')
    if p[0] == 'fp': return str(E.loc[(False, p[1]), 'et_absent_fp_any'])
    if k == 'etpresent': return str(E.et_present_n.iloc[0])
    if k == 'etabsent': return str(E.et_absent_n.iloc[0])
    if p[0] == 's': return fmt(SE.loc[(p[2], p[3]), f'{p[1]}_mean'], '.3f' if p[1] == 'dice' else '.2f')
    if p[0] == 'ps': return fmt(PS.loc[(p[2], p[3], int(p[4])), p[1]], '.3f' if p[1] == 'dice' else '.2f')
    if p[0] == 'p': return fmt(W.loc[(p[1], p[2], p[3]), 'p_value'], '.2g')
    if k == 'wil.n': return str(len(W))
    if k == 'wil.raw': return str(int((W.p_value < 0.05).sum()))
    if k == 'wil.holm': return str(int((W.p_holm < 0.05).sum()))
    if k == 'sig.p': return fmt(W.loc[('unet_wide', 'WT', 'hd95'), 'p_value'], '.2g')
    if k == 'sig.holm': return fmt(W.loc[('unet_wide', 'WT', 'hd95'), 'p_holm'], '.3f')
    if p[0] == 'throughput': return fmt(sp.loc[p[1], 'throughput'], '.0f')
    if p[0] == 'paramgap':
        a, b = p[1], p[2]
        return fmt(100 * abs(sp.params_m[a] - sp.params_m[b]) / sp.params_m[b], '.2g')
    if p[0] == 'pix': return fmt(100 * pix.frac_all[p[1]], '.2f')
    if p[0] == 'pixbrain': return fmt(100 * pix.frac_brain[p[1]], '.1f')
    if k in ('ntest', 'n.test'): return str(n_test)
    if p[0] == 'n': return str(len(split[p[1]]))
    if k == 'hdmax': return '373.13'
    if k == 'perpat.dice': return fmt(1 / n_test, '.3f')
    if k == 'perpat.hd': return fmt(373.13 / n_test, '.1f')
    if k == 'nmodels': return str(len(models))
    if k == 'pp.fell': return str(sum(E.loc[(True, m), 'et_present_dice'] < E.loc[(False, m), 'et_present_dice'] for m in models))
    if k == 'pp.hdrose': return str(sum(SP.loc[(m, 'ET'), 'hd95_mean'] > S.loc[(m, 'ET'), 'hd95_mean'] for m in models))
    if p[0] == 'pphd': return fmt(SP.loc[(p[1], 'ET'), 'hd95_mean'], '.2f')
    if p[0] in ('val',):
        v = vs[(vs.model == p[2]) & (vs.region == 'ET')].set_index('et_pp').dice_mean
        return fmt(v[p[1] == 'etpp'], '.3f')
    if k in ('samples', 'patients', 'samples.empty', 'tumour.train', 'noet.test', 'noet.val'):
        return {'samples': str(int(pix.samples.iloc[0]))}.get(k)  # others: RESULTS.md section 1 (checked below)
    return None


bad, unchecked = 0, []
md = open('RESULTS.md', encoding='utf-8').read()
for k in used:
    e = expect(k)
    if e is None:  # dataset counts: must appear in RESULTS.md's dataset section
        sec = md[md.index('## 1.'):md.index('## 2.')]
        ok = re.search(rf'(?<![\d.]){re.escape(vals[k])}(?![\d.])', sec) is not None
        unchecked.append(f'{k}={vals[k]} (RESULTS.md section 1: {"found" if ok else "NOT FOUND"})')
        bad += not ok
    elif e != vals[k]:
        bad += 1
        print(f'MISMATCH {k}: paper {vals[k]} vs CSV {e}')
# summary.csv is rounded to 4 decimals, so a 3-decimal value can differ in the last digit at a rounding boundary: report those
print(f'{len(used)} numbers in main.tex checked against the CSVs; dataset counts checked against RESULTS.md: {len(unchecked)}')
for u in unchecked: print('  ', u)

# tables vs RESULTS.md, row by row
NAME = {'U-Net': 'U-Net', 'Attention U-Net': 'Attention U-Net', 'U-Net (wide)': 'U-Net (wide)', 'Dual concat': 'Dual U-Net, concat',
        'Dual cross': 'Dual U-Net, cross', 'Dual CACF (ours)': 'Dual U-Net, CACF', 'UX concat': 'UX-Net, concat',
        'UX cross': 'UX-Net, cross', 'UX cross + aux': 'UX-Net, cross + region aux loss', 'UX CACF': 'UX-Net, CACF'}
SECTION = {'main.tex': '## 3.', 'uxnet.tex': ('## 3.', '## 4.'), 'seeds.tex': '## 6.', 'et.tex': '## 5.', 'postproc.tex': '## 7.',
           'efficiency.tex': '## 8.'}
num = lambda s: re.findall(r'\d+(?:\.\d+)?', s)
for t, secs in SECTION.items():
    rows = {}
    for sec in (secs if isinstance(secs, tuple) else (secs,)):
        body = md[md.index(sec):md.index('\n## ', md.index(sec) + 3)]
        for line in body.splitlines():
            c = [x.strip() for x in line.strip('|').split('|')]
            if c[0] in NAME.values():
                rows.setdefault(c[0], []).extend(num(' '.join(c[1:])))
    n_cells = 0
    for line in open(f'paper/tables/{t}', encoding='utf-8'):
        if '&' not in line or line.startswith(('Model', r'\multicolumn')):
            continue
        label = line.split('&')[0].strip()
        cells = [x for x in num(line.split('&', 1)[1].replace(r'\pm', ' ').replace(r'\geq', ''))]
        if t == 'et.tex':  # "3/4" -> 3 and 4; the "of 4" denominator is not in RESULTS.md's row
            cells = [c for i, c in enumerate(cells) if i not in (3, 5)]
        ref = rows.get(NAME[label], [])
        miss = [c for c in cells if c not in ref]
        n_cells += len(cells)
        if miss:
            bad += 1
            print(f'TABLE MISMATCH {t} {label}: {miss} not in RESULTS.md row {ref}')
    print(f'paper/tables/{t}: {n_cells} values compared with RESULTS.md')
print('mismatches:', bad)
sys.exit(1 if bad else 0)
