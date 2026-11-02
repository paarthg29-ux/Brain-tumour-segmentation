"""Per-patient 3D evaluation on the ORIGINAL uncropped labels + ET post-processing + efficiency + Wilcoxon (Holm).

python evaluate.py [--split val|test] [--models unet attn_unet ...] [--ref dual_unet_cacf]
-> results/<split>/per_patient.csv, summary.csv, et_analysis.csv, wilcoxon.csv, [seeds.csv] (+ .tex tables for test)
ET post-processing: a predicted ET with total volume < T voxels is removed. T per model is chosen on val only
(best mean ET Dice over ET_T), saved to results/val/et_threshold.json and reused unchanged by --split test.
Seeds: runs/<model>/ is seed 42; extra runs/<model>_s<seed>/ are evaluated too and summarised in seeds.csv
(per-seed means + mean +- std across seeds). All other tables use seed 42 only.
"""
import argparse, glob, json, os, re, time
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from monai.metrics import compute_hausdorff_distance
from scipy.stats import wilcoxon
from torch.utils.flop_counter import FlopCounterMode
from data import REGIONS
from models import MODELS, get_model
from prepare_data import C, files

NAMES, HD_MAX = ('WT', 'TC', 'ET'), 373.13  # HD_MAX = diagonal of the 240 x 240 x 155 volume (mm)
ET_T = (0, 50, 100, 200, 300, 500)  # candidate ET thresholds (voxels)


def scores(p, g):  # bool [155, 240, 240] -> dice, iou, hd95 with the BraTS empty-mask convention
    ps, gs, inter = p.sum().item(), g.sum().item(), (p & g).sum().item()
    if ps + gs == 0:
        return 1.0, 1.0, 0.0
    if ps == 0 or gs == 0:
        return 0.0, 0.0, HD_MAX
    hd = compute_hausdorff_distance(p[None, None].cpu(), g[None, None].cpu(), include_background=True, percentile=95)
    return 2 * inter / (ps + gs), inter / (ps + gs - inter), hd.item()


@torch.no_grad()
def predict(m, pid):  # -> bool [3, 155, 240, 240] in the cache's (z, y, x) layout, zero outside the crop
    img = torch.from_numpy(np.load(f'cache/{pid}_img.npy').astype(np.float32)).cuda()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        logits = torch.cat([m(img[i:i + 32]) for i in range(0, len(img), 32)])
    pred = (logits > 0) & (img != 0).flatten(1).any(1)[:, None, None, None]  # sigmoid > 0.5, brain slices only
    full = torch.zeros(3, len(img), 240, 240, dtype=torch.bool, device='cuda')
    full[:, :, C, C] = pred.permute(1, 0, 2, 3)
    return full


@torch.no_grad()
def efficiency(m):  # params (M), GFLOPs/slice, GPU latency ms/slice (batch 1), throughput slices/s (batch 32)
    x = torch.zeros(1, 2, 192, 192, device='cuda')
    with FlopCounterMode(display=False) as fc:
        m(x)
    sec = []
    with torch.autocast('cuda', dtype=torch.bfloat16):
        for inp, warm, n in ((x, 20, 100), (x.expand(32, -1, -1, -1).contiguous(), 5, 20)):
            for _ in range(warm):
                m(inp)
            torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(n):
                m(inp)
            torch.cuda.synchronize()
            sec.append((time.perf_counter() - t) / n)
    return sum(p.numel() for p in m.parameters()) / 1e6, fc.get_total_flops() / 1e9, 1000 * sec[0], 32 / sec[1]


def et_postprocess(df, T):  # T: {model: voxels}; a predicted ET smaller than T is removed, i.e. scored as an empty ET
    df = df.copy()
    rm = (df.region == 'ET') & (df.pred_voxels < df.model.map(T))
    df.loc[rm, ['dice', 'iou', 'hd95']] = np.where((df.gt_voxels[rm] == 0).to_numpy()[:, None], [1.0, 1.0, 0.0], [0.0, 0.0, HD_MAX])
    df.loc[rm, 'pred_voxels'] = 0
    return df


def holm(p):  # Holm-Bonferroni adjusted p-values
    p = np.asarray(p, dtype=float)
    o, adj = np.argsort(p), np.empty(len(p))
    adj[o] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o]))
    return adj


def seed_table(df):  # per (et_pp, model, region): per-seed patient means, then mean +- std across seeds
    per_seed = df.groupby(['et_pp', 'model', 'region', 'seed'], sort=False)[['dice', 'hd95']].mean().reset_index()
    agg = per_seed.groupby(['et_pp', 'model', 'region'], sort=False).agg(
        n_seeds=('seed', 'nunique'), seeds=('seed', lambda s: ' '.join(map(str, sorted(s)))), dice_mean=('dice', 'mean'),
        dice_std=('dice', 'std'), hd95_mean=('hd95', 'mean'), hd95_std=('hd95', 'std')).reset_index()
    return per_seed, agg[agg.n_seeds > 1]


def write_tex(summ, wil, out):
    for pp, s in summ.groupby('et_pp'):
        t = {}
        for r in s.itertuples():
            t.setdefault(r.model.replace('_', r'\_'), {}).update({f'{r.region} Dice': f'{r.dice_mean:.3f} $\\pm$ {r.dice_std:.3f}',
                                                                    f'{r.region} HD95': f'{r.hd95_mean:.2f} $\\pm$ {r.hd95_std:.2f}'})
        for r in s.drop_duplicates('model').itertuples():
            t[r.model.replace('_', r'\_')].update({'Params (M)': f'{r.params_m:.2f}', 'GFLOPs': f'{r.gflops:.2f}', 'ms/slice': f'{r.latency_ms:.2f}',
                                                   'slices/s': f'{r.throughput:.0f}', **({'ET $T$': str(r.et_T)} if pp else {})})
        pd.DataFrame(t).T.to_latex(f'{out}/table_main{"_etpp" if pp else ""}.tex')
    wil.to_latex(f'{out}/table_wilcoxon.tex', index=False, float_format='%.3g', escape=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=('val', 'test'), default='val')
    ap.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    ap.add_argument('--ref', choices=MODELS, default='dual_unet_cacf', help='Wilcoxon: this model vs each other model')
    args = ap.parse_args()
    REF = args.ref
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = True
    out = f'results/{args.split}'
    os.makedirs(out, exist_ok=True)
    ids = json.load(open('split.json'))[args.split]

    gts = {}
    for pid in ids:  # original labels, transposed to the cache's (z, y, x) layout
        seg = np.asarray(nib.load(files(pid)[2]).dataobj).transpose(2, 1, 0)
        assert (np.load(f'cache/{pid}_seg.npy') == seg[:, C, C]).all(), f'{pid}: cache and original seg misaligned'
        gts[pid] = torch.from_numpy(np.stack([np.isin(seg, l) for l in REGIONS]))

    rows, eff = [], []
    for name in args.models:
        extra = sorted((int(mt.group(1)), d) for d in glob.glob(f'runs/{name}_s*')
                       if (mt := re.fullmatch(rf'{re.escape(name)}_s(\d+)', os.path.basename(d))))
        for seed, run in [(42, f'runs/{name}')] + extra:
            t0 = time.time()
            m = get_model(name).cuda().eval()
            m.load_state_dict(torch.load(f'{run}/best.pth'))
            for pid in ids:
                pred, gt = predict(m, pid).cpu(), gts[pid]
                for k, region in enumerate(NAMES):
                    d, iou, hd = scores(pred[k], gt[k])
                    rows.append(dict(model=name, seed=seed, patient=pid, region=region, dice=d, iou=iou, hd95=hd,
                                     gt_voxels=int(gt[k].sum()), pred_voxels=int(pred[k].sum())))
            if seed == 42:
                params, gflops, ms, tput = efficiency(m)
                eff.append(dict(model=name, params_m=params, gflops=gflops, latency_ms=ms, throughput=tput))
            print(f'{name} (seed {seed}, {run}): {len(ids)} patients in {time.time() - t0:.0f}s', flush=True)
    all_raw = pd.DataFrame(rows)
    raw = all_raw[all_raw.seed == 42].drop(columns='seed')  # every table below except seeds.csv uses seed 42

    if args.split == 'val':  # choose T on val; ties -> smallest T
        sweep = pd.DataFrame({T: et_postprocess(raw, dict.fromkeys(args.models, T)).query('region == "ET"')
                              .groupby('model', sort=False).dice.mean() for T in ET_T})
        best_T = {m: int(t) for m, t in sweep.idxmax(axis=1).items()}
        json.dump(best_T, open(f'{out}/et_threshold.json', 'w'), indent=1)
    else:
        best_T = json.load(open('results/val/et_threshold.json'))  # never tuned on test
        assert set(args.models) <= set(best_T), 'run --split val for these models first'
    df = pd.concat([raw.assign(et_pp=False), et_postprocess(raw, best_T).assign(et_pp=True)], ignore_index=True)
    df.to_csv(f'{out}/per_patient.csv', index=False)
    seeds = None
    if (all_raw.seed != 42).any():  # each model's seed-42 T is applied to all of its seeds
        sd = pd.concat([all_raw.assign(et_pp=False), et_postprocess(all_raw, best_T).assign(et_pp=True)], ignore_index=True)
        per_seed, seeds = seed_table(sd)
        per_seed.to_csv(f'{out}/seeds_per_seed.csv', index=False, float_format='%.4f')
        seeds.to_csv(f'{out}/seeds.csv', index=False, float_format='%.4f')

    summ = df.groupby(['et_pp', 'model', 'region'], sort=False)[['dice', 'iou', 'hd95']].agg(['mean', 'std', 'median'])
    summ.columns = ['_'.join(c) for c in summ.columns]
    summ = summ.reset_index().merge(pd.DataFrame(eff), on='model')
    summ['et_T'] = np.where(summ.et_pp, summ.model.map(best_T), 0)
    summ.to_csv(f'{out}/summary.csv', index=False, float_format='%.4f')

    e = df[df.region == 'ET'].assign(present=lambda d: d.gt_voxels > 0)
    et_tab = e.assign(present_dice=e.dice.where(e.present), absent=~e.present, fp_any=~e.present & (e.pred_voxels > 0),
                      fp_ge50=~e.present & (e.pred_voxels >= 50)).groupby(['et_pp', 'model'], sort=False).agg(
        et_present_n=('present', 'sum'), et_present_dice=('present_dice', 'mean'), et_absent_n=('absent', 'sum'),
        et_absent_fp_any=('fp_any', 'sum'), et_absent_fp_ge50=('fp_ge50', 'sum')).reset_index()
    et_tab.to_csv(f'{out}/et_analysis.csv', index=False, float_format='%.4f')

    wil = []
    for pp, d in df.groupby('et_pp'):  # one Holm family per post-processing variant
        tests = []
        for other in [m for m in args.models if m != REF] if REF in args.models else []:
            for region in NAMES:
                for metric in ('dice', 'hd95'):
                    v = d[d.region == region].pivot(index='patient', columns='model', values=metric)
                    res = wilcoxon(v[REF], v[other])
                    tests.append(dict(et_pp=pp, a=REF, b=other, region=region, metric=metric, n=len(v), mean_a=v[REF].mean(),
                                      mean_b=v[other].mean(), median_diff=(v[REF] - v[other]).median(),
                                      statistic=res.statistic, p_value=res.pvalue))
        wil += [dict(t, p_holm=h) for t, h in zip(tests, holm([t['p_value'] for t in tests]))]
    wil = pd.DataFrame(wil)
    wil.to_csv(f'{out}/wilcoxon.csv', index=False, float_format='%.4g')
    if args.split == 'test':
        write_tex(summ, wil, out)

    pd.set_option('display.width', 250, 'display.max_columns', 30)
    if args.split == 'val':
        print('\n== ET threshold sweep: val mean ET Dice per T (voxels) ==')
        print(sweep.to_string(float_format='%.4f'), '\nchosen T:', best_T)
    print(f'\n== efficiency (bf16) ==\n' + pd.DataFrame(eff).to_string(index=False, float_format='%.2f'))
    cols = ['model', 'region', 'dice_mean', 'dice_std', 'dice_median', 'iou_mean', 'hd95_mean', 'hd95_std', 'hd95_median']
    for pp in (False, True):
        print(f'\n== summary.csv ({args.split}, {len(ids)} patients) {"AFTER ET post-processing (T per model above)" if pp else "BEFORE ET post-processing"} ==')
        print(summ[summ.et_pp == pp][cols + (['et_T'] if pp else [])].to_string(index=False, float_format='%.4f'))
    print('\n== ET analysis (false positives = predicted ET in ET-absent patients) ==')
    print(et_tab.to_string(index=False, float_format='%.4f'))
    print(f'\n== wilcoxon.csv ({REF} vs each model; two-sided, paired by patient; Holm within each et_pp family of {len(wil) // 2} tests) ==')
    print(wil.to_string(index=False, float_format='%.4g'))
    if seeds is not None:
        print('\n== seeds.csv (per-seed patient means -> mean +- std across seeds; seed 42 = runs/<model>/) ==')
        print(seeds.to_string(index=False, float_format='%.4f'))
