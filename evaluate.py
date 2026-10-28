"""Per-patient 3D evaluation on the ORIGINAL uncropped labels + efficiency + Wilcoxon tests.

python evaluate.py [--split val|test] [--models unet attn_unet uxnet_concat uxnet_cross]
-> results/<split>/per_patient.csv, summary.csv, wilcoxon.csv (+ table_main.tex, table_wilcoxon.tex for test)
"""
import argparse, json, os, time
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
def efficiency(m):  # params (M), GFLOPs per slice, GPU latency ms/slice at batch 1
    x = torch.zeros(1, 2, 192, 192, device='cuda')
    with FlopCounterMode(display=False) as fc:
        m(x)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        for _ in range(20):
            m(x)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(100):
            m(x)
        torch.cuda.synchronize()
    return sum(p.numel() for p in m.parameters()) / 1e6, fc.get_total_flops() / 1e9, (time.perf_counter() - t) * 10


def write_tex(summ, wil, out):
    t = {}
    for r in summ.itertuples():
        t.setdefault(r.model.replace('_', r'\_'), {}).update({f'{r.region} Dice': f'{r.dice_mean:.3f} $\\pm$ {r.dice_std:.3f}',
                                                                f'{r.region} HD95': f'{r.hd95_mean:.2f} $\\pm$ {r.hd95_std:.2f}'})
    for r in summ.drop_duplicates('model').itertuples():
        t[r.model.replace('_', r'\_')].update({'Params (M)': f'{r.params_m:.2f}', 'GFLOPs': f'{r.gflops:.2f}', 'ms/slice': f'{r.latency_ms:.2f}'})
    pd.DataFrame(t).T.to_latex(f'{out}/table_main.tex')
    wil.to_latex(f'{out}/table_wilcoxon.tex', index=False, float_format='%.3g', escape=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=('val', 'test'), default='val')
    ap.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    args = ap.parse_args()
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

    rows, per_model = [], []
    for name in args.models:
        t0 = time.time()
        m = get_model(name).cuda().eval()
        m.load_state_dict(torch.load(f'runs/{name}/best.pth'))
        for pid in ids:
            pred, gt = predict(m, pid).cpu(), gts[pid]
            for k, region in enumerate(NAMES):
                d, iou, hd = scores(pred[k], gt[k])
                rows.append(dict(model=name, patient=pid, region=region, dice=d, iou=iou, hd95=hd,
                                 gt_voxels=int(gt[k].sum()), pred_voxels=int(pred[k].sum())))
        et = pd.DataFrame(rows).query('model == @name and region == "ET"')
        present, absent = et[et.gt_voxels > 0], et[et.gt_voxels == 0]
        params, gflops, ms = efficiency(m)
        per_model.append(dict(model=name, params_m=params, gflops=gflops, latency_ms=ms,
                              et_present_n=len(present), et_present_dice=present.dice.mean(), et_absent_n=len(absent),
                              et_absent_fp_any=int((absent.pred_voxels > 0).sum()), et_absent_fp_ge50=int((absent.pred_voxels >= 50).sum())))
        print(f'{name}: {len(ids)} patients in {time.time() - t0:.0f}s', flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(f'{out}/per_patient.csv', index=False)
    summ = df.groupby(['model', 'region'], sort=False)[['dice', 'iou', 'hd95']].agg(['mean', 'std', 'median'])
    summ.columns = ['_'.join(c) for c in summ.columns]
    summ = summ.reset_index().merge(pd.DataFrame(per_model), on='model')
    summ.to_csv(f'{out}/summary.csv', index=False, float_format='%.4f')

    wil = []
    for other in [m for m in args.models if m != 'uxnet_cross'] if 'uxnet_cross' in args.models else []:
        for region in NAMES:
            for metric in ('dice', 'hd95'):
                v = df[df.region == region].pivot(index='patient', columns='model', values=metric)
                res = wilcoxon(v['uxnet_cross'], v[other])
                wil.append(dict(a='uxnet_cross', b=other, region=region, metric=metric, n=len(v),
                                mean_a=v['uxnet_cross'].mean(), mean_b=v[other].mean(),
                                median_diff=(v['uxnet_cross'] - v[other]).median(), statistic=res.statistic, p_value=res.pvalue))
    wil = pd.DataFrame(wil)
    wil.to_csv(f'{out}/wilcoxon.csv', index=False, float_format='%.4g')
    if args.split == 'test':
        write_tex(summ, wil, out)

    pd.set_option('display.width', 250, 'display.max_columns', 30)
    print(f'\n== summary.csv ({args.split}, {len(ids)} patients) ==')
    print(summ.drop(columns=[c for c in summ if c.startswith('et_')]).to_string(index=False, float_format='%.4f'))
    print('\n== ET analysis ==')
    print(pd.DataFrame(per_model)[['model', 'et_present_n', 'et_present_dice', 'et_absent_n', 'et_absent_fp_any',
                                   'et_absent_fp_ge50']].to_string(index=False, float_format='%.4f'))
    print('\n== wilcoxon.csv (two-sided, paired by patient, uncorrected) ==')
    print(wil.to_string(index=False, float_format='%.4g'))
