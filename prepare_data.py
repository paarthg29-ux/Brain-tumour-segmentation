"""Build split.json and the 2D slice cache from the raw BraTS 2020 volumes.

python prepare_data.py [--workers 4]
"""
import argparse, json, os, time
from concurrent.futures import ProcessPoolExecutor
import nibabel as nib
import numpy as np

RAW = 'archive/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData'
CACHE = 'cache'
C = slice(24, 216)  # centre crop 240 -> 192
REGIONS = {'WT': (1, 2, 4), 'TC': (1, 4), 'ET': (4,)}


def files(pid):
    names = os.listdir(os.path.join(RAW, pid))
    pick = lambda test: next((os.path.join(RAW, pid, n) for n in names if test(n.lower())), None)
    # 'seg' substring (not '_seg.nii') also catches Training_355's 'W39_1998.09.19_Segm.nii'
    return pick(lambda n: n.endswith('_flair.nii')), pick(lambda n: n.endswith('_t1ce.nii')), pick(lambda n: 'seg' in n)


def zscore(v):
    out, m = np.zeros_like(v), v > 0
    out[m] = (v[m] - v[m].mean()) / v[m].std()
    return out


def save(path, a):  # atomic, so an interrupted run never leaves a half-written file behind
    np.save(path + '.tmp.npy', a)
    os.replace(path + '.tmp.npy', path)


def process(pid):
    flair, t1ce, seg_f = files(pid)
    seg = np.asarray(nib.load(seg_f).dataobj)  # (x, y, z), LPS
    assert set(np.unique(seg).tolist()) <= {0, 1, 2, 4}, f'{pid}: unexpected labels {np.unique(seg)}'
    seg = seg.astype(np.uint8)
    out = seg > 0
    out[C, C] = False  # tumour voxels the crop removes
    in_brain = (np.asarray(nib.load(flair).dataobj) > 0) | (np.asarray(nib.load(t1ce).dataobj) > 0) if out.any() else out
    lost = (int(out.sum()), int(in_brain[out].sum()))
    vol = [float(np.isin(seg, l).sum()) / 1000 for l in REGIONS.values()]  # 1 mm^3 voxels -> cm^3
    seg = seg[C, C].transpose(2, 1, 0)  # (z, y, x): slice-first; imshow gives radiological view, anterior up
    ip, sp = f'{CACHE}/{pid}_img.npy', f'{CACHE}/{pid}_seg.npy'
    if os.path.exists(ip) and os.path.exists(sp):
        img = np.load(ip)
    else:
        img = np.stack([zscore(nib.load(f).get_fdata(dtype=np.float32)) for f in (flair, t1ce)])[:, C, C]
        img = img.transpose(3, 0, 2, 1).astype(np.float16)  # (c, x, y, z) -> (z, c, y, x)
        save(sp, seg)
        save(ip, img)
    return pid, lost, {'has_brain': (img != 0).any((1, 2, 3)).tolist(),
                       'wt_pixels': (seg > 0).sum((1, 2)).tolist(), 'vol_cc': vol}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    t0 = time.time()
    os.makedirs(CACHE, exist_ok=True)

    patients = sorted(p for p in os.listdir(RAW) if os.path.isdir(os.path.join(RAW, p)) and all(files(p)))
    perm = [patients[i] for i in np.random.default_rng(42).permutation(len(patients))]
    n_tr, n_va = int(0.7 * len(perm)), int(0.15 * len(perm))
    split = {'train': sorted(perm[:n_tr]), 'val': sorted(perm[n_tr:n_tr + n_va]), 'test': sorted(perm[n_tr + n_va:])}
    json.dump(split, open('split.json', 'w'), indent=1)
    print(f'{len(patients)} patients with flair + t1ce + seg -> split.json')

    index, lost = {}, {}
    with ProcessPoolExecutor(args.workers) as ex:
        for i, (pid, l, entry) in enumerate(ex.map(process, patients), 1):
            index[pid] = entry
            if l[0]:
                lost[pid] = l
            if i % 25 == 0 or i == len(patients):
                print(f'  {i}/{len(patients)}  {time.time() - t0:.0f}s', flush=True)
    for pid, (n, n_in) in lost.items():
        print(f'WARNING: crop removes {n - n_in} out-of-brain tumour voxels in {pid}')
    assert not any(n_in for _, n_in in lost.values()), f'centre crop removes in-brain tumour voxels: {lost}'
    print('Crop check: 0 in-brain tumour voxels lost')
    json.dump(index, open(f'{CACHE}/index.json', 'w'))

    print(f"\n{'split':6}{'pts':>5}{'brain sl':>10}{'tumour sl':>11}" + ''.join(f'{r + " cm3":>15}' for r in REGIONS) + f"{'no ET':>7}")
    for name, ids in split.items():
        e = [index[p] for p in ids]
        v = np.array([x['vol_cc'] for x in e])
        print(f'{name:6}{len(ids):5}{sum(sum(x["has_brain"]) for x in e):10}'
              f'{sum(sum(w >= 50 for w in x["wt_pixels"]) for x in e):11}'
              + ''.join(f'{m:8.1f} ± {s:4.1f}' for m, s in zip(v.mean(0), v.std(0, ddof=1)))
              + f'{int((v[:, 2] == 0).sum()):7}')
    print('(tumour slice = WT >= 50 px; volumes mean ± sample std over patients)')
    print(f'Total runtime {time.time() - t0:.0f}s')
