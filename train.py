"""Train one model; validates every epoch with per-patient 3D Dice on all val patients.

python train.py --model uxnet_cross [--epochs 50 --bs 16 --lr 3e-4 --workers 3] [--smoke] [--fold k]
Resumes automatically from runs/<model>/last.pth.
--fold k (0-4): 5-fold CV (cv_folds.json). Trains on the other 4 folds for the fixed number of epochs with NO validation and NO
epoch selection; saves last.pth (the model that is evaluated) to runs/cv/<model>_f<k>/. A finished run is skipped.
"""
import argparse, json, math, os, time
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from data import TrainSlices, patient_volume
from models import MODELS, get_model


def loss_fn(logits, y):  # BCE + soft Dice per channel over the whole batch, averaged over WT/TC/ET
    p = torch.sigmoid(logits)
    dice = (2 * (p * y).sum((0, 2, 3)) + 1) / (p.sum((0, 2, 3)) + y.sum((0, 2, 3)) + 1)
    return F.binary_cross_entropy_with_logits(logits, y) + 1 - dice.mean()


def aux_loss(regions, y):  # 0.2 * mean over stages of CE vs the 4-class target, nearest-downsampled to each stage
    cls = y.sum(1, keepdim=True)  # nested WT >= TC >= ET -> 0 bg, 1 edema, 2 necrotic/non-enhancing, 3 enhancing
    return 0.2 * sum(F.cross_entropy(r.float(), F.interpolate(cls, size=r.shape[-2:], mode='nearest')[:, 0].long())
                     for r in regions) / len(regions)


def train_epoch(model, dl, opt, sched):
    model.train()
    total, total_aux, n, t0 = 0.0, 0.0, 0, time.time()
    for i, (x, y) in enumerate(dl):
        if i == 5:  # steps/s measured after warm-up (workers, cuDNN autotuning)
            t0 = time.time()
        x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = model(x)
        logits, regions = out if isinstance(out, tuple) else (out, [])
        loss = loss_fn(logits.float(), y)
        aux = aux_loss(regions, y) if regions else torch.zeros((), device=y.device)
        opt.zero_grad(set_to_none=True)
        (loss + aux).backward()
        opt.step()
        sched.step()
        total, total_aux, n = total + loss.item(), total_aux + aux.item(), n + 1
    return total / n, total_aux / n, (n - 5) / (time.time() - t0)


@torch.no_grad()
def validate(model, ids):  # mean over patients of 3D Dice [WT, TC, ET], BraTS empty convention
    model.eval()
    dice = []
    for pid in ids:
        img, tgt = patient_volume(pid)
        img, tgt = img.cuda(), tgt.cuda().bool()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = torch.cat([model(img[i:i + 32]) for i in range(0, len(img), 32)])
        pred = (logits > 0) & (img != 0).flatten(1).any(1)[:, None, None, None]  # sigmoid > 0.5, brain slices only
        inter, s = (pred & tgt).sum((0, 2, 3)), pred.sum((0, 2, 3)) + tgt.sum((0, 2, 3))
        dice.append(torch.where(s == 0, 1.0, 2 * inter / s.clamp(min=1)))  # both empty -> 1, one empty -> 0
    return torch.stack(dice).mean(0).tolist()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=MODELS)
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--workers', type=int, default=3)  # each Windows worker commits ~2 GB host RAM
    ap.add_argument('--seed', type=int, default=42, help='init / shuffling / augmentation; != 42 -> runs/<model>_s<seed>/')
    ap.add_argument('--smoke', action='store_true', help='5 train / 2 val patients, 1 epoch, runs/smoke_<model>/')
    ap.add_argument('--fold', type=int, choices=range(5), help='CV: train on the other 4 folds of cv_folds.json, no validation')
    args = ap.parse_args()
    torch.manual_seed(args.seed)  # the 20% empty-slice subset stays fixed (seed 42, data convention)
    torch.backends.cudnn.benchmark = True

    split = json.load(open('split.json'))
    train_ids, val_ids = split['train'], split['val']
    cv = args.fold is not None
    if cv:
        folds = json.load(open('cv_folds.json'))
        train_ids, val_ids = [p for k, f in enumerate(folds) if k != args.fold for p in f], []
    full_ids = train_ids
    if args.smoke:
        train_ids, val_ids, args.epochs = train_ids[:5], val_ids[:2], 1
    out = (f"runs/{'smoke_' if args.smoke else ''}{'cv/' if cv else ''}{args.model}{f'_f{args.fold}' if cv else ''}"
           f"{'' if args.seed == 42 else f'_s{args.seed}'}")
    os.makedirs(out, exist_ok=True)

    dl = DataLoader(TrainSlices(train_ids), args.bs, shuffle=True, num_workers=args.workers, pin_memory=True,
                    drop_last=True, persistent_workers=args.workers > 0, generator=torch.Generator().manual_seed(args.seed))
    model = get_model(args.model).cuda()
    opt = torch.optim.AdamW(model.parameters(), args.lr, weight_decay=1e-4)
    warm, total = len(dl), args.epochs * len(dl)  # 1-epoch linear warm-up, then cosine to 0 (stepped per batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    start, best = 0, -1.0
    if os.path.exists(f'{out}/last.pth') and not args.smoke:
        ck = torch.load(f'{out}/last.pth')
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        sched.load_state_dict(ck['sched'])
        start, best = ck['epoch'], ck['best']
        print(f'resumed from {out}/last.pth at epoch {start}' + ('' if cv else f', best val mean Dice {best:.4f}'))
        if start >= args.epochs:
            print(f'{out}: finished ({start} epochs), skipping')
    if not os.path.exists(f'{out}/log.csv') or args.smoke:
        open(f'{out}/log.csv', 'w').write('epoch,train_loss,train_aux,lr,epoch_seconds\n' if cv else
                                          'epoch,train_loss,train_aux,val_dice_wt,val_dice_tc,val_dice_et,val_dice_mean,lr,epoch_seconds\n')

    for epoch in range(start, args.epochs):
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        loss, aux, rate = train_epoch(model, dl, opt, sched)
        t_train = time.time() - t0
        if cv:  # no validation, no selection: last.pth after the final epoch is the CV model
            torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),
                        'epoch': epoch + 1, 'best': best}, f'{out}/last.pth')
            lr = opt.param_groups[0]['lr']
            open(f'{out}/log.csv', 'a').write(f'{epoch + 1},{loss:.6f},{aux:.6f},{lr:.6e},{t_train:.1f}\n')
            print(f'epoch {epoch + 1}/{args.epochs}  loss {loss:.4f} aux {aux:.4f}  lr {lr:.2e}  {t_train:.0f}s  '
                  f'peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB', flush=True)
            continue
        if args.smoke:  # warm-up so the val timing excludes cuDNN autotuning for the val shapes
            validate(model, val_ids[:1])
        t1 = time.time()
        wt, tc, et = validate(model, val_ids)
        t_val, mean, lr = time.time() - t1, (wt + tc + et) / 3, opt.param_groups[0]['lr']
        if mean > best:
            best = mean
            torch.save(model.state_dict(), f'{out}/best.pth')
        torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),
                    'epoch': epoch + 1, 'best': best}, f'{out}/last.pth')
        sec = time.time() - t0
        open(f'{out}/log.csv', 'a').write(f'{epoch + 1},{loss:.6f},{aux:.6f},{wt:.6f},{tc:.6f},{et:.6f},{mean:.6f},{lr:.6e},{sec:.1f}\n')
        print(f'epoch {epoch + 1}/{args.epochs}  loss {loss:.4f} aux {aux:.4f}  val Dice WT {wt:.4f} TC {tc:.4f} ET {et:.4f} '
              f'mean {mean:.4f}{" *" if best == mean else ""}  lr {lr:.2e}  {sec:.0f}s (train {t_train:.0f}, val {t_val:.0f})  '
              f'peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB', flush=True)

    if args.smoke and cv:
        steps = len(TrainSlices(full_ids)) // args.bs
        print(f'SMOKE CV {args.model} fold {args.fold}: main loss {loss:.4f} finite {math.isfinite(loss)}, aux {aux:.4f} '
              f'finite {math.isfinite(aux)} | {rate:.2f} steps/s x {steps} steps ({len(full_ids)} train patients) -> '
              f'{steps / rate:.0f} s/epoch, no validation | peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB')
    elif args.smoke:
        steps = len(TrainSlices()) // args.bs
        print(f'SMOKE {args.model}: main loss {loss:.4f} finite {math.isfinite(loss)}, aux {aux:.4f} finite {math.isfinite(aux)} | {rate:.2f} steps/s x {steps} steps -> '
              f'train {steps / rate:.0f} s/epoch | val {t_val / len(val_ids):.2f} s/patient x {len(split["val"])} -> '
              f'{t_val / len(val_ids) * len(split["val"]):.0f} s/epoch | peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB')
