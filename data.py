"""Training slices + per-patient volumes from cache/. `python data.py` prints dataset stats and a loader benchmark."""
import json, time
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

REGIONS = ((1, 2, 4), (1, 4), (4,))  # WT, TC, ET


def target(seg):  # raw labels [..., H, W] -> float32 [..., 3, H, W]
    return torch.from_numpy(np.stack([np.isin(seg, l) for l in REGIONS], -3).astype(np.float32))


def augment(img, tgt):  # random H/V flips; per-channel intensity scale + shift on brain voxels only
    for dim in (-1, -2):
        if torch.rand(1) < 0.5:
            img, tgt = img.flip(dim), tgt.flip(dim)
    scale, shift = torch.empty(2, 1, 1).uniform_(0.9, 1.1), torch.empty(2, 1, 1).uniform_(-0.1, 0.1)
    return torch.where(img != 0, img * scale + shift, img), tgt


class TrainSlices(Dataset):
    def __init__(self, ids=None, augment=True):  # ids: train patients (default: all of split.json's train)
        index, ids = json.load(open('cache/index.json')), ids or json.load(open('split.json'))['train']
        tumour = [(p, z) for p in ids for z, w in enumerate(index[p]['wt_pixels']) if w > 0]
        empty = [(p, z) for p in ids for z, (w, b) in enumerate(zip(index[p]['wt_pixels'], index[p]['has_brain'])) if b and w == 0]
        keep = np.random.default_rng(42).choice(len(empty), round(0.2 * len(empty)), replace=False)
        self.samples = tumour + [empty[i] for i in sorted(keep)]
        self.n_tumour, self.augment, self.arrays = len(tumour), augment, {}

    def __getstate__(self):  # each worker starts with no open memmaps
        return {**self.__dict__, 'arrays': {}}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        p, z = self.samples[i]
        if p not in self.arrays:  # opened lazily, once per patient per worker
            self.arrays[p] = [np.load(f'cache/{p}_{k}.npy', mmap_mode='r') for k in ('img', 'seg')]
        img, seg = self.arrays[p]
        img, tgt = torch.from_numpy(img[z].astype(np.float32)), target(seg[z])
        return augment(img, tgt) if self.augment else (img, tgt)


def patient_volume(pid):  # -> img [155, 2, 192, 192], target [155, 3, 192, 192], both float32
    return torch.from_numpy(np.load(f'cache/{pid}_img.npy').astype(np.float32)), target(np.load(f'cache/{pid}_seg.npy'))


if __name__ == '__main__':
    torch.manual_seed(42)
    ds = TrainSlices()
    print(f'train samples {len(ds)}: tumour (WT > 0) {ds.n_tumour}, empty brain {len(ds) - ds.n_tumour}')
    x, y = next(iter(DataLoader(ds, batch_size=8, shuffle=True)))
    print(f'batch img {tuple(x.shape)} {x.dtype} range [{x.min():.2f}, {x.max():.2f}] | '
          f'target {tuple(y.shape)} {y.dtype} values {y.unique().tolist()} | positive fraction WT/TC/ET {y.mean((0, 2, 3)).tolist()}')
    v, t = patient_volume(json.load(open('split.json'))['val'][0])
    print(f'patient_volume img {tuple(v.shape)} {v.dtype} | target {tuple(t.shape)} {t.dtype}')

    times = {}
    for nw in (0, 2, 4):  # different shuffle seed per run so no run reads slices another run already cached
        it = iter(DataLoader(ds, batch_size=8, shuffle=True, num_workers=nw, generator=torch.Generator().manual_seed(42 + nw)))
        for _ in range(10):  # warm-up: worker start-up
            next(it)
        t0 = time.time()
        for _ in range(50):
            next(it)
        times[nw] = time.time() - t0
        print(f'num_workers={nw}: {times[nw]:.2f} s / 50 batches (bs 8)')
        del it
    print(f'fastest: num_workers={min(times, key=times.get)}')
