"""5-fold CV evaluation: each finished runs/cv/<model>_f<k>/last.pth predicts its held-out fold (cv_folds.json).

python cv_eval.py [--models ...] [--redo]
Scored exactly like evaluate.py (original uncropped labels, Dice / IoU / HD95, BraTS empty convention), NO ET post-processing,
no epoch selection (last epoch). Runs on whatever (model, fold) runs have finished; already scored pairs are kept from
results/cv/per_patient.csv unless --redo. Comparisons are paired over the patients both models have been scored on.
-> results/cv/per_patient.csv, summary.csv, et_false_positives.csv, et_detection.csv, wilcoxon.csv
"""
import argparse, json, os, time
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score
from data import REGIONS
from evaluate import NAMES, holm, predict, scores
from models import get_model
from prepare_data import C, RAW, files

MODELS = ['dual_unet_cacf', 'dual_unet_cross', 'unet', 'unet_wide', 'dual_unet_noattn']
REF, OUT, EPOCHS, NB = 'dual_unet_cacf', 'results/cv', 50, 2000  # NB bootstrap resamples, seed 42


def finished(m, k):
    p = f'runs/cv/{m}_f{k}/last.pth'
    return os.path.exists(p) and torch.load(p, map_location='cpu', weights_only=False)['epoch'] >= EPOCHS


def boot_ci(x, stat=np.mean):  # 95% percentile CI over patients, NB resamples, seed 42
    i = np.random.default_rng(42).integers(0, len(x), (NB, len(x)))
    return tuple(np.percentile(stat(x[i], axis=1), [2.5, 97.5]))


def detection(y, s):  # AUROC, sens / spec at > 0 voxels for one (stratified) resample
    return roc_auc_score(y, s), ((s > 0) & y).sum() / y.sum(), ((s == 0) & ~y).sum() / (~y).sum()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=MODELS)
    ap.add_argument('--redo', action='store_true', help='re-score pairs already in per_patient.csv')
    args = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    os.makedirs(OUT, exist_ok=True)
    folds = json.load(open('cv_folds.json'))
    grade = pd.read_csv(f'{RAW}/name_mapping.csv').set_index('BraTS_2020_subject_ID').Grade
    old = pd.read_csv(f'{OUT}/per_patient.csv') if os.path.exists(f'{OUT}/per_patient.csv') and not args.redo else None
    done = set() if old is None else set(zip(old.model, old.fold))
    rows = []
    for k, ids in enumerate(folds):
        todo = [m for m in args.models if (m, k) not in done and finished(m, k)]
        if not todo:
            continue
        t0, nets = time.time(), {}
        for m in todo:
            nets[m] = get_model(m).cuda().eval()
            nets[m].load_state_dict(torch.load(f'runs/cv/{m}_f{k}/last.pth', weights_only=False)['model'])
        for pid in ids:
            seg = np.asarray(nib.load(files(pid)[2]).dataobj).transpose(2, 1, 0)  # original labels, cache (z, y, x) layout
            assert (np.load(f'cache/{pid}_seg.npy') == seg[:, C, C]).all(), f'{pid}: cache and original seg misaligned'
            gt = torch.from_numpy(np.stack([np.isin(seg, l) for l in REGIONS]))
            for m, net in nets.items():
                pred = predict(net, pid).cpu()
                for r, region in enumerate(NAMES):
                    d, iou, hd = scores(pred[r], gt[r])
                    rows.append(dict(model=m, fold=k, patient=pid, grade=grade[pid], region=region, dice=d, iou=iou, hd95=hd,
                                     gt_voxels=int(gt[r].sum()), pred_voxels=int(pred[r].sum())))
        print(f'fold {k}: scored {", ".join(todo)} on {len(ids)} patients in {time.time() - t0:.0f}s', flush=True)
        del nets
    df = pd.concat([x for x in (old, pd.DataFrame(rows)) if x is not None and len(x)], ignore_index=True)
    if df.empty:
        raise SystemExit('no finished CV runs yet')
    df = df.sort_values(['model', 'fold', 'patient', 'region'], key=lambda c: c.map(
        {m: i for i, m in enumerate(MODELS)}) if c.name == 'model' else c).reset_index(drop=True)
    df.to_csv(f'{OUT}/per_patient.csv', index=False)
    models = [m for m in MODELS if m in set(df.model)]
    cov = df.groupby('model').fold.agg(lambda f: ' '.join(map(str, sorted(set(f)))))
    subsets = {'all': df, 'HGG': df[df.grade == 'HGG'], 'LGG': df[df.grade == 'LGG']}

    # summary: per model x subset x region, over patients (mean, std, median) + per-fold means and their std across folds
    summ = []
    for sub, d in subsets.items():
        for (m, region), g in d.groupby(['model', 'region'], sort=False):
            fm = g.groupby('fold')[['dice', 'hd95']].mean()
            summ.append(dict(model=m, subset=sub, region=region, n_patients=len(g), folds=cov[m],
                             dice_mean=g.dice.mean(), dice_std=g.dice.std(), dice_median=g.dice.median(), iou_mean=g.iou.mean(),
                             hd95_mean=g.hd95.mean(), hd95_std=g.hd95.std(), hd95_median=g.hd95.median(),
                             dice_fold_std=fm.dice.std(), hd95_fold_std=fm.hd95.std(),
                             **{f'dice_f{f}': v for f, v in fm.dice.items()}, **{f'hd95_f{f}': v for f, v in fm.hd95.items()}))
    summ = pd.DataFrame(summ)
    summ.to_csv(f'{OUT}/summary.csv', index=False, float_format='%.4f')

    # ET: the ET-absent patients (false ET = any predicted ET voxel), and ET presence as patient-level classification
    et = df[df.region == 'ET']
    fp = et[et.gt_voxels == 0].assign(false_et=lambda t: t.pred_voxels > 0)[['model', 'fold', 'patient', 'grade', 'pred_voxels', 'false_et']]
    fp.to_csv(f'{OUT}/et_false_positives.csv', index=False)
    det = []
    for m, g in et.groupby('model', sort=False):
        y, s = (g.gt_voxels > 0).to_numpy(), g.pred_voxels.to_numpy()
        pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
        point = detection(y, s)
        rng = np.random.default_rng(42)  # stratified bootstrap: resample ET-present and ET-absent patients separately
        bs = np.array([detection(y[i], s[i]) for i in (np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
                                                             for _ in range(NB))])
        lo, hi = np.percentile(bs, 2.5, axis=0), np.percentile(bs, 97.5, axis=0)
        det.append(dict(model=m, folds=cov[m], n_pos=len(pos), n_neg=len(neg), false_et=int((s[neg] > 0).sum()),
                        **{f'{k}{x}': v for j, k in enumerate(('auroc', 'sens_gt0', 'spec_gt0'))
                           for x, v in (('', point[j]), ('_lo', lo[j]), ('_hi', hi[j]))}))
    det = pd.DataFrame(det)
    det.to_csv(f'{OUT}/et_detection.csv', index=False, float_format='%.4f')

    # REF vs each other model: Wilcoxon (Holm within each subset family) + paired bootstrap CI of the mean difference REF - other
    wil = []
    for sub in ('all', 'LGG') if REF in models else ():
        tests = []
        for other in [m for m in models if m != REF]:
            for region in NAMES:
                for metric in ('dice', 'hd95'):
                    v = subsets[sub][subsets[sub].region == region].pivot(index='patient', columns='model', values=metric)[[REF, other]].dropna()
                    diff = (v[REF] - v[other]).to_numpy()
                    p = wilcoxon(v[REF], v[other]).pvalue if np.any(diff != 0) else 1.0
                    lo, hi = boot_ci(diff)
                    tests.append(dict(family=sub, a=REF, b=other, region=region, metric=metric, n=len(v), mean_a=v[REF].mean(),
                                      mean_b=v[other].mean(), mean_diff=diff.mean(), diff_ci_lo=lo, diff_ci_hi=hi,
                                      median_diff=np.median(diff), p_value=p))
        wil += [dict(t, p_holm=h) for t, h in zip(tests, holm([t['p_value'] for t in tests]))]
    wil = pd.DataFrame(wil)
    wil.to_csv(f'{OUT}/wilcoxon.csv', index=False, float_format='%.4g')

    pd.set_option('display.width', 250, 'display.max_columns', 40, 'display.max_rows', 500)
    print(f'\n== folds scored per model ==\n{cov.to_string()}')
    for sub in subsets:
        print(f'\n== summary.csv ({sub}) ==')
        print(summ[summ.subset == sub][['model', 'region', 'n_patients', 'dice_mean', 'dice_std', 'dice_median', 'dice_fold_std',
                                        'hd95_mean', 'hd95_std', 'hd95_median', 'hd95_fold_std']].to_string(index=False, float_format='%.4f'))
    print('\n== per-fold mean Dice ==')
    print(summ[summ.subset == 'all'][['model', 'region'] + [c for c in summ if c.startswith('dice_f') and c != 'dice_fold_std']]
          .to_string(index=False, float_format='%.4f'))
    print(f'\n== et_false_positives.csv: predicted ET voxels in the {fp.patient.nunique()} ET-absent patients ==')
    print(fp.pivot(index=['patient', 'fold', 'grade'], columns='model', values='pred_voxels')[models].to_string())
    print('\n== et_detection.csv (95% stratified bootstrap CIs) ==')
    print(det.to_string(index=False, float_format='%.3f'))
    if len(wil):
        print(f'\n== wilcoxon.csv ({REF} vs each model; Holm within each family; bootstrap 95% CI of the mean difference) ==')
        print(wil.to_string(index=False, float_format='%.4g'))
