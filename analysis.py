"""Tier-1 analyses of the existing seed-42 checkpoints (runs/<model>/best.pth) and results CSVs. No training; nothing is tuned or selected.
The test split is read for analysis only.

python analysis.py [all | attention | et | grade]
  attention: inference of dual_unet_cross and dual_unet_cacf (fp32) on every brain slice of the 56 test patients, with forward hooks on
             each CrossAttention block at levels 2-5 ->
             A. results/analysis/bg_dominance.csv    + figures/fig_bg_dominance   (where the channel-affinity mass comes from)
             B. results/analysis/attn_diversity.csv  (per patient) + attn_diversity_summary.csv + figures/fig_attn_diversity
             C. results/analysis/region_head.csv     (Dice of argmax P vs the nearest-downsampled 4-class GT)
  et:        D. results/analysis/et_detection.csv    + figures/fig_et_detection  (from results/{test,val}/per_patient.csv only)
  grade:     E. results/analysis/by_grade.csv, et_absent_by_grade.csv (ET-absent patients by grade over the whole dataset)
  figs:      redraw fig_bg_dominance and fig_attn_diversity from the saved CSVs (no inference)
"""
import argparse, itertools, json, os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve
import visualize as V  # shared figure style, model colours and labels, checkpoint loader
from data import target

OUT = 'results/analysis'
GT5 = ['outside', 'brain_bg', 'edema', 'necrosis', 'et']  # GT class per pixel: out-of-brain bg, in-brain bg, then BraTS labels 2, 1, 4
CATS = ['bg', 'edema', 'necrosis', 'et']  # CACF region-head categories, same order as train.py's aux target (0-3)
DIRS = ['FLAIR<-T1ce', 'T1ce<-FLAIR']  # f_from_t: Q from FLAIR, K/V from T1ce; t_from_f: the reverse
SUBSETS = ['tumour', 'brain']  # slices with GT WT > 0 / all slices with brain
CAT_COLORS = {'bg': V.MUTED, 'edema': V.REGIONS['WT'][1], 'necrosis': V.REGIONS['TC'][1], 'et': V.REGIONS['ET'][1]}
pd.set_option('display.width', 250, 'display.max_columns', 40, 'display.max_rows', 500, 'display.float_format', '{:.4f}'.format)


def show(name, df):
    print(f'\n=== {name} ===\n{df.to_string(index=False)}')


# ---------------- A, B, C: attention hooks ----------------
class Hooks:  # per-patient accumulators, filled by forward hooks on every CrossAttention block at levels 2-5
    def __init__(self):
        self.acc, self.ctx = {}, {}

    def add(self, key, x):  # x: [B, ...] per-slice values -> summed per slice subset
        for s, m in zip(SUBSETS, (self.ctx['tumour'], self.ctx['brain'])):
            v = x[m].sum(0).double().cpu()
            self.acc[key + (s,)] = self.acc.get(key + (s,), 0) + v

    def hook(self, model, level, d):
        def fn(mod, args, out):
            a, b, p = args
            B, C, H, W = a.shape
            h, c, N = mod.heads, C // mod.heads, H * W
            q = mod.q(mod.norm_a(a)).reshape(B, h, c, N)
            k = mod.kv(mod.norm_b(b)).chunk(2, 1)[0].reshape(B, h, c, N)
            w = q.norm(dim=2) * k.norm(dim=2)  # [B, h, N]: pixel n's weight in QK^T = sum_n q_n k_n^T
            cls = F.interpolate(self.ctx['cls'], size=(H, W), mode='nearest').flatten(1).long()  # [B, N] 0 bg 1 ed 2 nec 3 et
            brain = F.interpolate(self.ctx['brain_px'], size=(H, W), mode='nearest').flatten(1).bool()
            gt5 = torch.where(cls > 0, cls + 1, brain.long())  # 0 outside, 1 brain bg, 2 edema, 3 necrosis, 4 et
            onehot = F.one_hot(gt5, 5).float()  # [B, N, 5]
            wk = w[:, :, None] if p is None else torch.cat([w[:, :, None], w[:, :, None] * p.flatten(2)[:, None].square()], 2)
            self.add((model, level, d, 'w'), torch.einsum('bhkn,bnc->bhkc', wk, onehot))  # [B, h, 1 or 5, 5]
            self.add((model, level, d, 'px'), onehot.sum(1))  # [B, 5] pixel counts
            self.acc[model, level, d, 'dim', 'tumour'] = self.acc[model, level, d, 'dim', 'brain'] = c
            A = out[1].float()  # [B, K, h, c, c]
            ent = -(A * A.clamp_min(1e-12).log()).sum(-1).mean(-1)  # [B, K, h] mean row entropy (nats)
            if p is None:
                self.ctx['A_cross', level, d] = A[:, 0]
                self.add((model, level, d, 'ent'), ent[:, 0])
                return
            flat = A.flatten(3)  # [B, K, h, c*c]
            cos = lambda x, y: (x * y).sum(-1) / (x.norm(dim=-1) * y.norm(dim=-1)).clamp_min(1e-12)
            pairs = list(itertools.combinations(range(4), 2))
            self.add((model, level, d, 'ent'), ent.transpose(1, 2))  # [B, h, K]
            self.add((model, level, d, 'pair_frob'), torch.stack([(flat[:, i] - flat[:, j]).norm(dim=-1) for i, j in pairs], -1))
            self.add((model, level, d, 'pair_cos'), torch.stack([cos(flat[:, i], flat[:, j]) for i, j in pairs], -1))  # [B, h, 6]
            X = self.ctx['A_cross', level, d].flatten(2)[:, None]  # global cross model's A, same slice / level / direction
            self.add((model, level, d, 'x_frob'), (flat - X).norm(dim=-1).transpose(1, 2))  # [B, h, K]
            self.add((model, level, d, 'x_cos'), cos(flat, X).transpose(1, 2))
            if d == DIRS[0]:  # C: region head (P is shared by both directions)
                pred = F.one_hot(p.argmax(1).flatten(1), 4).bool()
                g = F.one_hot(cls, 4).bool()
                self.add((model, level, 'region'), torch.stack([(pred & g).sum(1), pred.sum(1), g.sum(1)], 1))  # [B, 3, 4]
        return fn


@torch.no_grad()
def attention():
    test = json.load(open('split.json'))['test']
    H = Hooks()
    names = ['dual_unet_cross', 'dual_unet_cacf']  # cross first: the cacf hooks compare against its A on the same batch
    models = {n: V.model(n) for n in names}
    for n, m in models.items():
        for i, fuse in enumerate(m.fuse[1:]):  # levels 2-5
            for mod, d in ((fuse.f_from_t, DIRS[0]), (fuse.t_from_f, DIRS[1])):
                mod.register_forward_hook(H.hook(n, i + 2, d))
    per = {}
    for pid in test:
        img = torch.from_numpy(np.load(f'cache/{pid}_img.npy').astype(np.float32))
        cls = target(np.load(f'cache/{pid}_seg.npy')).sum(1, keepdim=True)  # [155, 1, H, W] 0 bg 1 ed 2 nec 3 et
        brain = (img != 0).any(1, keepdim=True)
        keep = brain.flatten(1).any(1)
        img, cls, brain = img[keep], cls[keep], brain[keep]
        H.acc = {}
        for s in range(0, len(img), 16):
            x = img[s:s + 16].cuda()
            H.ctx.update(cls=cls[s:s + 16].cuda(), brain_px=brain[s:s + 16].float().cuda(),
                         tumour=(cls[s:s + 16] > 0).flatten(1).any(1).cuda(), brain=torch.ones(len(x), dtype=torch.bool, device='cuda'))
            for m in models.values():
                m(x)
        per[pid] = (H.acc, {s: int(v) for s, v in zip(SUBSETS, ((cls > 0).flatten(1).any(1).sum(), len(img)))})
        print(f'{pid}: {per[pid][1]["brain"]} brain slices, {per[pid][1]["tumour"]} tumour slices', flush=True)
    os.makedirs(OUT, exist_ok=True)
    bg_dominance(per)
    attn_diversity(per)
    region_head(per)


def bg_dominance(per):
    rows = []
    for (n, level, d, kind, s) in [k for k in next(iter(per.values()))[0] if k[3] == 'w']:
        for pid, (acc, _) in per.items():
            S, px = acc[n, level, d, 'w', s].numpy(), acc[n, level, d, 'px', s].numpy()  # [h, K', 5], [5]
            cats = [('all', 'w')] + [(c, 'w*P_k^2') for c in CATS] * (S.shape[1] > 1)
            for head in list(range(S.shape[0])) + ['all']:
                M = S.sum(0) if head == 'all' else S[head]
                for j, (cat, weighting) in enumerate(cats):
                    sh = M[j] / M[j].sum()
                    r = dict(model=n, slices=s, level=level, direction=d, head=head, weighting=weighting, category=cat, patient=pid,
                             **{f'share_{g}': v for g, v in zip(GT5, sh)}, share_bg=sh[:2].sum(), share_wt=sh[2:].sum(),
                             pixfrac_wt=px[2:].sum() / px.sum())
                    if cat != 'all':  # purity: share from pixels whose GT class is this category; NaN if the class is absent
                        own, base = (sh[:2].sum(), px[:2].sum()) if cat == 'bg' else (sh[CATS.index(cat) + 1], px[CATS.index(cat) + 1])
                        r.update(purity=own if base > 0 else np.nan, pixfrac_cat=base / px.sum())
                    rows.append(r)
    df = pd.DataFrame(rows)
    keys = ['model', 'slices', 'level', 'direction', 'head', 'weighting', 'category']
    vals = ['share_bg', 'share_outside', 'share_brain_bg', 'share_wt', 'share_edema', 'share_necrosis', 'share_et', 'pixfrac_wt',
            'purity', 'pixfrac_cat']
    g = df.groupby(keys, sort=False)
    out = g[vals].mean().join(g[['share_wt', 'purity']].std().add_suffix('_std')).join(
        g.purity.count().rename('n_purity')).join(g.patient.nunique().rename('n_patients')).reset_index()
    out.to_csv(f'{OUT}/bg_dominance.csv', index=False)
    a = out[out['head'].astype(str) == 'all']
    cols = ['model', 'slices', 'level', 'direction', 'share_bg', 'share_outside', 'share_wt', 'share_wt_std', 'pixfrac_wt']
    show('A1. Share of sum_n ||q_n|| ||k_n|| (all heads) from background vs WT pixels, mean over 56 test patients',
         a[a.category == 'all'][cols])
    show('A2. CACF purity: share of sum_n w_n P_k(n)^2 from pixels whose GT class is k (all heads; mean over patients with class k)',
         a[a.weighting == 'w*P_k^2'][['slices', 'level', 'direction', 'category', 'purity', 'purity_std', 'pixfrac_cat', 'n_purity',
                                      'share_bg', 'share_wt']])
    fig_bg_dominance(out)


def fig_bg_dominance(out):
    plt = V.plt
    a = out[(out['head'].astype(str) == 'all') & (out.slices == 'tumour')]
    levels = [2, 3, 4, 5]
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.4), sharey=True)
    for r, d in enumerate(DIRS):
        g = a[(a.model == 'dual_unet_cross') & (a.direction == d) & (a.category == 'all')].set_index('level')
        for j, (col, base, c, lab) in enumerate((('share_bg', None, V.MUTED, 'Background'), ('share_wt', 'pixfrac_wt', V.FN_C, 'Tumour (WT)'))):
            x = np.arange(4) + (j - 0.5) * 0.36
            ax[r, 0].bar(x, g.loc[levels, col], 0.34, color=c, label=lab)
            if base:
                ax[r, 0].scatter(x, g.loc[levels, base], marker='_', s=120, color=V.INK, zorder=3, linewidths=1.4,
                                 label='WT pixel fraction' if r == 0 else None)
        c = a[(a.model == 'dual_unet_cacf') & (a.direction == d) & (a.weighting == 'w*P_k^2')]
        for j, cat in enumerate(CATS):
            g = c[c.category == cat].set_index('level')
            x = np.arange(4) + (j - 1.5) * 0.2
            ax[r, 1].bar(x, g.loc[levels, 'purity'], 0.18, color=CAT_COLORS[cat], label={'et': 'ET', 'bg': 'Background'}.get(cat, cat.capitalize()))
            ax[r, 1].scatter(x, g.loc[levels, 'pixfrac_cat'], marker='_', s=50, color=V.INK, zorder=3, linewidths=1.2,
                             label='Pixel fraction of class' if (r == 0 and j == 0) else None)
        for k, t in enumerate(('Global cross: share of channel-affinity weight', 'CACF: purity of each category')):
            ax[r, k].set_xticks(range(4), [f'L{l}' for l in levels])
            ax[r, k].set_ylim(0, 1)
            ax[r, k].set_title(f'{t}\n{arrow(d)}' if r == 0 else arrow(d), fontsize=7.5)
        ax[r, 0].set_ylabel('Share of $\\sum_n \\|q_n\\|\\|k_n\\|$')
        ax[r, 1].set_ylabel('Purity')
    ax[0, 1].tick_params(labelleft=True)
    ax[1, 1].tick_params(labelleft=True)
    hl = {l: h for a in ax[0] for h, l in zip(*a.get_legend_handles_labels())}
    labels = ['Background', 'Tumour (WT)', 'Edema', 'Necrosis', 'ET', 'WT pixel fraction']
    fig.legend([hl[l] for l in labels], labels[:-1] + ['Pixel fraction (WT / class)'], loc='lower center', ncol=6, fontsize=6.5,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    V.save(fig, 'fig_bg_dominance')


def arrow(d):
    return d.replace('<-', ' ← ')


def attn_diversity(per):
    pairs = [f'{CATS[i]}-{CATS[j]}' for i, j in itertools.combinations(range(4), 2)]
    rows = []
    for pid, (acc, cnt) in per.items():
        for (n, level, d, kind, s) in [k for k in acc if k[0] == 'dual_unet_cacf' and k[3] == 'pair_cos']:
            m = lambda key, model='dual_unet_cacf': (acc[model, level, d, key, s] / cnt[s]).numpy()
            pc, pf, xc, xf, e, ex = m('pair_cos'), m('pair_frob'), m('x_cos'), m('x_frob'), m('ent'), m('ent', 'dual_unet_cross')
            for h in range(pc.shape[0]):
                rows.append(dict(patient=pid, slices=s, n_slices=cnt[s], level=level, direction=d, head=h,
                                 pair_cos_mean=pc[h].mean(), pair_frob_mean=pf[h].mean(),
                                 **{f'cos_{p}': v for p, v in zip(pairs, pc[h])}, **{f'frob_{p}': v for p, v in zip(pairs, pf[h])},
                                 **{f'cos_vs_cross_{c}': v for c, v in zip(CATS, xc[h])},
                                 **{f'frob_vs_cross_{c}': v for c, v in zip(CATS, xf[h])},
                                 **{f'entropy_{c}': v for c, v in zip(CATS, e[h])}, entropy_cross=ex[h],
                                 entropy_max=np.log(acc['dual_unet_cacf', level, d, 'dim', s])))  # log(C/h): uniform rows
    df = pd.DataFrame(rows)
    df.to_csv(f'{OUT}/attn_diversity.csv', index=False)
    num = [c for c in df.columns if c not in ('patient', 'slices', 'level', 'direction', 'head', 'n_slices')]
    summ = df.groupby(['slices', 'level', 'direction'])[num].mean().reset_index()  # mean over patients and heads
    summ.to_csv(f'{OUT}/attn_diversity_summary.csv', index=False)
    show('B1. CACF: pairwise similarity of A_1..A_4 (mean over 56 patients and heads)',
         summ[['slices', 'level', 'direction', 'pair_cos_mean', 'pair_frob_mean'] + [f'cos_{p}' for p in pairs]])
    show('B2. CACF A_k vs the global-cross model\'s A (same slice, level, direction, head) and row entropy (nats)',
         summ[['slices', 'level', 'direction'] + [f'cos_vs_cross_{c}' for c in CATS] + [f'frob_vs_cross_{c}' for c in CATS]
              + [f'entropy_{c}' for c in CATS] + ['entropy_cross', 'entropy_max']])
    fig_attn_diversity(summ)


def fig_attn_diversity(summ):
    pairs = [f'{CATS[i]}-{CATS[j]}' for i, j in itertools.combinations(range(4), 2)]
    plt = V.plt
    s = summ[summ.slices == 'tumour'].set_index(['direction', 'level'])
    fig, ax = plt.subplots(2, 4, figsize=(7.2, 3.9))
    lo = min(s.loc[:, [f'cos_{p}' for p in pairs]].min())
    for r, d in enumerate(DIRS):
        for c, level in enumerate([2, 3, 4, 5]):
            M = np.full((4, 4), np.nan)  # diagonal (= 1 by definition) left blank
            for (i, j), p in zip(itertools.combinations(range(4), 2), pairs):
                M[i, j] = M[j, i] = s.loc[(d, level), f'cos_{p}']
            im = ax[r, c].imshow(M, cmap=plt.get_cmap('Greens').with_extremes(bad='white'), vmin=lo, vmax=1)
            ax[r, c].tick_params(length=0)
            for i, j in itertools.product(range(4), range(4)):
                if i != j:
                    ax[r, c].text(j, i, f'{M[i, j]:.3f}', ha='center', va='center', fontsize=5.5,
                                  color='white' if M[i, j] > lo + 0.6 * (1 - lo) else V.INK)
            ax[r, c].set_xticks(range(4), ['Bg', 'Ed', 'Nec', 'ET'], fontsize=6)
            ax[r, c].set_yticks(range(4), ['Bg', 'Ed', 'Nec', 'ET'] if c == 0 else [], fontsize=6)
            ax[r, c].set_title(f'L{level}', fontsize=7.5)
            for sp in ax[r, c].spines.values():
                sp.set_visible(False)
        ax[r, 0].set_ylabel(arrow(d), fontsize=7.5)
    fig.colorbar(im, ax=ax, shrink=0.8, label='Cosine similarity of $A_i$, $A_j$')
    V.save(fig, 'fig_attn_diversity')


def region_head(per):
    rows = []
    for level in [2, 3, 4, 5]:
        stats = np.stack([acc['dual_unet_cacf', level, 'region', 'brain'].numpy() for acc, _ in per.values()])  # [P, 3, 4]
        inter, ps, gs = stats[:, 0], stats[:, 1], stats[:, 2]
        dice = np.where(ps + gs == 0, 1.0, 2 * inter / np.maximum(ps + gs, 1))  # per patient; both empty -> 1
        pooled = 2 * inter.sum(0) / (ps + gs).sum(0)
        for k, c in enumerate(CATS):
            rows.append(dict(level=level, size=192 >> (level - 1), category=c, dice_mean=dice[:, k].mean(), dice_std=dice[:, k].std(ddof=1),
                             dice_pooled=pooled[k], n_patients=len(dice), n_gt_present=int((gs[:, k] > 0).sum()),
                             n_pred_present=int((ps[:, k] > 0).sum())))
    df = pd.DataFrame(rows)
    df.to_csv(f'{OUT}/region_head.csv', index=False)
    show('C. CACF region head: Dice of argmax P vs nearest-downsampled 4-class GT, all brain slices, 56 test patients', df)


# ---------------- D: ET detection ----------------
def et_detection():
    d = {s: V.results(s) for s in ('test', 'val')}
    d = {s: x[x.region == 'ET'] for s, x in d.items()}
    sets = {'test': d['test'], 'val+test pooled (val used for model selection)': pd.concat([d['val'], d['test']])}
    rows, roc = [], {}
    for name, x in sets.items():
        for m in x.model.unique():
            e = x[x.model == m]
            y, sc = (e.gt_voxels > 0).to_numpy(), e.pred_voxels.to_numpy()
            tp, fn, tn, fp = (y & (sc > 0)).sum(), (y & (sc == 0)).sum(), (~y & (sc == 0)).sum(), (~y & (sc > 0)).sum()
            rows.append(dict(set=name, model=m, n_pos=int(y.sum()), n_neg=int((~y).sum()), auroc=roc_auc_score(y, sc),
                             sens_gt0=tp / (tp + fn), spec_gt0=tn / (tn + fp), tp=tp, fn=fn, tn=tn, fp=fp))
            roc[name, m] = roc_curve(y, sc)[:2]
    df = pd.DataFrame(rows)
    df.to_csv(f'{OUT}/et_detection.csv', index=False)
    show('D. ET presence as patient-level classification (score = predicted ET voxels; threshold > 0 voxels)', df)
    plt = V.plt
    fig, ax = plt.subplots(1, 2, figsize=(5.6, 2.8), sharey=True)
    for a, name in zip(ax, sets):
        a.plot([0, 1], [0, 1], color=V.MUTED, lw=0.8, ls=':')
        for m, lw, ls in (('unet', 3.0, '-'), ('dual_unet_cross', 1.8, '-'), ('dual_unet_cacf', 1.3, (0, (3, 1.5)))):  # overlaps stay visible
            fpr, tpr = roc[name, m]
            r = df[(df.set == name) & (df.model == m)].iloc[0]
            a.step(fpr, tpr, where='post', color=V.MODEL_COLORS[m], lw=lw, ls=ls, label=f'{V.LABEL[m]} (AUC {r.auroc:.3f})')
        r = df[df.set == name].iloc[0]
        a.set_title(f'{"Test" if name == "test" else "Val + test pooled (val used for selection)"}\n'
                    f'{r.n_pos} patients with ET, {r.n_neg} without', fontsize=7.5)
        a.set_xlabel('1 - specificity')
        a.set_aspect('equal')
        a.legend(fontsize=6, loc='lower right')
    ax[0].set_ylabel('Sensitivity')
    fig.tight_layout()
    V.save(fig, 'fig_et_detection')


# ---------------- E: grade ----------------
def by_grade():
    nm = pd.read_csv('archive/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/name_mapping.csv')
    grade = nm.set_index('BraTS_2020_subject_ID').Grade
    x = V.results('test')
    x = x[x.model.isin(V.MAIN)].assign(grade=lambda t: t.patient.map(grade))
    assert x.grade.notna().all()
    rows = []
    for (m, gr), e in x.groupby(['model', 'grade'], sort=False):
        et = e[e.region == 'ET']
        r = dict(model=m, grade=gr, n_patients=e.patient.nunique(), n_et_absent=int((et.gt_voxels == 0).sum()),
                 false_et=int(((et.gt_voxels == 0) & (et.pred_voxels > 0)).sum()))
        for reg in ('WT', 'TC', 'ET'):
            v = e[e.region == reg]
            r.update({f'{reg}_dice': v.dice.mean(), f'{reg}_hd95': v.hd95.mean()})
        rows.append(r)
    df = pd.DataFrame(rows).sort_values(['grade', 'model'], key=lambda c: c.map({m: i for i, m in enumerate(V.MAIN)}) if c.name == 'model' else c)
    df.to_csv(f'{OUT}/by_grade.csv', index=False)
    show('E1. Test results per tumour grade (6 main models, seed 42, no post-processing)', df)
    idx, split = json.load(open('cache/index.json')), json.load(open('split.json'))
    absent = pd.DataFrame([dict(split=s, patient=p, grade=grade[p]) for s, ids in split.items() for p in ids if idx[p]['vol_cc'][2] == 0])
    test_absent = set(x[(x.region == 'ET') & (x.gt_voxels == 0)].patient)
    assert test_absent == set(absent[absent.split == 'test'].patient)
    t = absent.groupby(['split', 'grade']).size().unstack(fill_value=0).reindex(columns=['HGG', 'LGG'], fill_value=0)
    t['patients_HGG'], t['patients_LGG'] = [[(grade[split[s]] == g).sum() for s in t.index] for g in ('HGG', 'LGG')]
    t.loc['all'] = t.sum()
    t = t.reset_index()
    t.to_csv(f'{OUT}/et_absent_by_grade.csv', index=False)
    all_grades = pd.Series({s: grade[pd.Index(ids)].value_counts().to_dict() for s, ids in split.items()})
    show(f'E2. ET-absent patients by grade ({len(absent)} in the whole dataset); all patients per split by grade: {all_grades.to_dict()}', t)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what', nargs='?', default='all', choices=['all', 'attention', 'et', 'grade', 'figs'])
    w = ap.parse_args().what
    os.makedirs(OUT, exist_ok=True)
    if w == 'figs':  # redraw the attention figures from the saved CSVs, no inference
        fig_bg_dominance(pd.read_csv(f'{OUT}/bg_dominance.csv'))
        fig_attn_diversity(pd.read_csv(f'{OUT}/attn_diversity_summary.csv'))
    if w in ('all', 'et'):
        et_detection()
    if w in ('all', 'grade'):
        by_grade()
    if w in ('all', 'attention'):
        attention()
