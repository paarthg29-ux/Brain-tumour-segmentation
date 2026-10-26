# Claude Code prompt sequence — Cross-Fusion UX-Net (BraTS 2020)

How to use: open Claude Code in `E:\Sem_5\CV\Project`, paste ONE prompt, let it finish,
then send the summary/output to your project partner (Claude in chat) before moving to the next.
Don't skip ahead: every step checks the one before it.

---

## PROMPT 0 — Setup, audit, project rules

```text
We're turning this folder into a research-grade brain tumour segmentation project (target: conference-paper-quality results) with the MINIMUM amount of code. Don't write any model or training code yet.

1. Report: GPU name + VRAM, torch version, torch.cuda.is_available(), Python version, free disk space on E:.
2. pip install only what's missing from: nibabel monai scipy pandas matplotlib.
3. Move the old files (model.py, attention_unet.py, train.py, dataset.py, evaluate_ablation.py, visualize.py, brats_unet_baseline.pth, __pycache__) into legacy/. Delete nothing.
4. git init with a .gitignore excluding: archive/, archive.zip, cache/, runs/, *.pth, __pycache__/, legacy/*.pth
5. Create CLAUDE.md with EXACTLY the content between the ==== lines below.
6. Stop and show me the step-1 report.

====
# Brain tumour segmentation — Cross-Fusion UX-Net on BraTS 2020

Goal: paper-quality, honest results with the MINIMUM code.

## Rules
- Fewest lines that do the job correctly. No unnecessary classes, no config frameworks, no registries, no logging libraries. argparse + plain PyTorch.
- Never invent, estimate or hardcode results. Every number comes from a script's output.
- Seed 42 everywhere.
- Never modify legacy/ or archive/.
- Every script runs from the project root: `python <script>.py ...`.
- All figures go to figures/ as 300-dpi PNG + PDF, one consistent style, fixed colour per model, colour-blind-safe.

## Data conventions
- Raw data: archive/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/ (369 patients; BraTS20_Training_355's seg file is misnamed — handle it).
- Inputs: FLAIR + T1ce only. 2D axial slices, centre-cropped 240 -> 192.
- Normalisation: per-volume z-score over brain voxels (>0); background stays 0.
- Labels (BraTS 2020 values 0,1,2,4) -> 3 overlapping binary channels: WT = {1,2,4}, TC = {1,4}, ET = {4}. Sigmoid outputs, threshold 0.5.
- split.json: patient-level 70/15/15 train/val/test, seed 42. Every script reads it. ONLY evaluate.py touches the test set.

## Files (final)
prepare_data.py, data.py, models.py, train.py, evaluate.py, visualize.py, figures/, results/, runs/<model>/

## Models (ablation ladder)
unet | attn_unet | uxnet_concat (dual UX-Net encoders, concat fusion) | uxnet_cross (dual UX-Net encoders + cross-fusion attention = proposed)

## Metrics
Per-patient 3D Dice, IoU, HD95 (mm; BraTS spacing is 1 mm isotropic) for WT/TC/ET.
BraTS convention: GT and prediction both empty -> Dice 1, HD95 0; exactly one empty -> Dice 0, HD95 373.13.
====
```

---

## PROMPT 1 — Data preparation (patient split + cache)

```text
Follow CLAUDE.md. Write prepare_data.py:

1. Find all patients with flair, t1ce and seg files. Make split.json (patient-level, seed 42, 70/15/15).
2. For each patient: load with nibabel, z-score FLAIR and T1ce per volume over brain voxels, centre-crop H,W to 192x192, transpose to slice-first and save:
   cache/<id>_img.npy  float16 [155, 2, 192, 192]
   cache/<id>_seg.npy  uint8   [155, 192, 192]  (keep raw labels 0/1/2/4)
   Skip patients already cached so it can resume.
3. Save cache/index.json: for each patient, per slice: has_brain (bool), wt_pixels (int).
4. ASSERT no tumour voxels are lost by the crop; print how many voxels would be lost if any.
5. Print: patients per split, brain slices per split, tumour slices (WT >= 50 px) per split, mean +- std of WT/TC/ET volume (cm^3) per split, number of patients with no ET.

Also create visualize.py with a minimal CLI `python visualize.py <figure>` and its first two figures:
 - data_sample: one train patient, the slice with the largest tumour: FLAIR | T1ce | GT overlay (WT/TC/ET in 3 distinct colours on FLAIR) -> figures/fig_data_sample
 - data_stats: histograms of per-patient WT, TC, ET volumes -> figures/fig_data_stats

Run prepare_data.py and both figures. Report the printed stats, disk used by cache/, and show me the two figures.
```

---

## PROMPT 2 — Dataset / loader

```text
Follow CLAUDE.md. Write data.py (keep it short):

- TrainSlices(Dataset): uses split.json + cache/index.json. Samples = all train slices with wt_pixels >= 50, plus a fixed random 20% (seed 42) of train brain slices with no tumour (so the model learns to predict empty). Load from cache with np.load(mmap_mode='r'). Returns img float32 [2,192,192] and target float32 [3,192,192] (WT, TC, ET). Augmentation: random horizontal + vertical flip, random intensity scale (0.9-1.1) and shift (+-0.1) per channel on brain voxels. Nothing more.
- patient_volume(pid): returns the full img [155,2,192,192] and target [155,3,192,192] for one patient (used for val/test volumetric metrics).
- `__main__`: print train sample count, tumour/empty ratio, one batch shape, and seconds per 50 batches with batch size 16 and num_workers=0 vs 4 (Windows: use if __name__ guard). Recommend the faster num_workers.

Run it and report the output.
```

---

## PROMPT 3 — Models (all four in one file)

```text
Follow CLAUDE.md. Write models.py with the 4 models and a get_model(name) function. Aim for well under 250 lines. All take input [B,2,192,192] and output logits [B,3,192,192].

1. unet: standard 2D U-Net, features [32,64,128,256], bottleneck 512, BN+ReLU double convs, transposed-conv upsampling. (Port from legacy/model.py, out_channels=3.)
2. attn_unet: same U-Net + Oktay attention gates on the skips (port from legacy/attention_unet.py).
3. uxnet_concat and 4. uxnet_cross: ONE class DualUXNet(fusion='concat'|'cross'), following Tang et al. 2025 (JBHI, cross-fusion PET/MR) adapted to 2D FLAIR + T1ce:
   - Two separate encoders (FLAIR branch, T1ce branch), no weight sharing. Each: stem conv 7x7 stride 2 -> 48 ch, then 4 stages with channels [48,96,192,384]; each stage = 2 UX blocks; a 2x2 stride-2 conv downsamples between stages.
   - UX block (ConvNeXt-style): x + PW2(GELU(PW1(LN(DWConv7x7(x))))) with 4x expansion. LayerNorm over channels.
   - Fusion at EVERY stage, producing skip e1..e4:
       concat: e = Conv1x1(cat(f_flair, f_t1ce)) -> C channels.
       cross:  CrossFusion block = MULTICHANNEL (channel-wise) cross-attention, NOT pixel-wise (pixel-wise is O((HW)^2) and won't fit).
               For direction A<-B: LN; Q from A, K and V from B via Conv1x1 + DWConv3x3; reshape to [B, heads, C/heads, HW]; L2-normalise Q,K over HW;
               attn = softmax(Q @ K^T * learnable temperature)  -> [C/heads x C/heads];  out = Proj(attn @ V) + A.
               Do both directions (FLAIR<-T1ce and T1ce<-FLAIR), concat, Conv1x1 -> C. Heads = [1,2,4,8] per stage.
               Store the attention matrices in self.last_attn only when self.keep_attn is True (for visualisation).
   - e0 = ResBlock(cat(flair, t1ce)) at full resolution (paper eq. 20).
   - Decoder: transposed-conv upsampling, d = ResBlock(cat(skip, up)), back to full resolution with e0; final Conv1x1 -> 3.
   - ResBlock = two 3x3 convs (InstanceNorm + LeakyReLU) with a 1x1 shortcut when channels change.
   - Only difference between uxnet_concat and uxnet_cross is the fusion block, so the ablation is clean.

`__main__`: for each model print params (M), GFLOPs for one 2x192x192 slice (use torch.utils.flop_counter.FlopCounterMode), output shape, and peak GPU memory for a forward+backward at batch 16 with AMP. Run it and show me the table.
```

---

## PROMPT 4 — Training script + smoke test

```text
Follow CLAUDE.md. Write train.py (minimal):

- args: --model, --epochs 50, --bs 16, --lr 3e-4, --workers, --smoke
- AdamW (weight_decay 1e-4), cosine LR schedule with 1-epoch linear warmup, AMP (fp16 + GradScaler), seed 42.
- Loss: BCEWithLogits + soft Dice, both averaged over the 3 channels (WT, TC, ET).
- Validation EVERY epoch on ALL val patients, volumetric: run every brain slice of each val patient, accumulate per-patient intersections/sums -> per-patient 3D Dice for WT/TC/ET -> mean over patients. Selection metric = mean of the 3.
- Save runs/<model>/best.pth (best val mean Dice), last.pth, and log.csv (epoch, train_loss, val_dice_wt, val_dice_tc, val_dice_et, val_dice_mean, lr, epoch_seconds). Resume from last.pth if it exists.
- --smoke: 5 train patients, 2 val patients, 1 epoch.

Run --smoke for all 4 models. Report: does each finish, seconds per epoch extrapolated to the full data, peak VRAM. Then pick ONE batch size that fits all 4 on my GPU and estimate total hours for 50 epochs x 4 models.
```

---

## PROMPT 5 — Full training (you run these yourself)

Set `--bs` and `--epochs` to whatever Prompt 4 recommended. Same settings for all four models, otherwise the comparison isn't fair.

```text
python train.py --model unet
python train.py --model attn_unet
python train.py --model uxnet_concat
python train.py --model uxnet_cross
```

When they're done, ask Claude Code:

```text
Read runs/*/log.csv. For each model report best epoch, best val Dice (WT/TC/ET/mean), and whether val Dice was still rising at the end (i.e. undertrained). Don't touch the test set.
```

---

## PROMPT 6 — Evaluation on the test set

```text
Follow CLAUDE.md. Write evaluate.py:

- For each model with runs/<model>/best.pth: predict every slice of every TEST patient (sigmoid > 0.5), build the 3D prediction per region.
- Per patient, per region (WT/TC/ET): Dice, IoU, HD95 (monai.metrics.compute_hausdorff_distance, percentile=95), with the BraTS empty-mask convention from CLAUDE.md.
- Efficiency per model: params (M), GFLOPs per slice, GPU latency in ms per slice (batch 1, 20 warm-up, mean of 100 runs, torch.cuda.synchronize).
- Statistics: Wilcoxon signed-rank test (scipy) of uxnet_cross vs each other model on per-patient Dice and HD95, per region.
- Outputs:
   results/per_patient.csv (model, patient, region, dice, iou, hd95)
   results/summary.csv (mean +- std per model x region, plus efficiency)
   results/wilcoxon.csv
   results/table_main.tex and results/table_efficiency.tex (booktabs; best value per column in bold)
Run it and print summary.csv and wilcoxon.csv.
```

---

## PROMPT 7 — Paper figures

```text
Follow CLAUDE.md. Add these figures to visualize.py (one short function each, shared style, `python visualize.py all` makes everything):

1. curves: train loss and val mean Dice vs epoch, all 4 models, from runs/*/log.csv.
2. qualitative: 4 test patients (pick from results/per_patient.csv: 2 near the median Dice of uxnet_cross, 1 small tumour, 1 hard case). Columns: FLAIR | T1ce | GT | UNet | Attn U-Net | UX-Net concat | UX-Net cross. WT/TC/ET overlaid in the same 3 colours as fig_data_sample.
3. boundary: 2 cases, zoomed to the tumour: GT contour vs predicted contour, plus an error map (false positives and false negatives in two colours) for UNet vs uxnet_cross. This is the "sharper boundaries" figure — make it clear.
4. boxplots: per-patient Dice (top row) and HD95 (bottom row) for WT/TC/ET, all 4 models, with Wilcoxon significance stars vs uxnet_cross.
5. efficiency: mean Dice vs GFLOPs, marker size = params, labelled points.
6. attention: for one test case, the cross-fusion attention matrices (FLAIR<-T1ce and T1ce<-FLAIR) at all 4 stages as heatmaps, plus channel-mean feature maps of FLAIR branch, T1ce branch and fused output at stages 1 and 2.
7. failures: the 3 worst test patients for uxnet_cross (by mean Dice), same layout as qualitative, with a one-line caption of the Dice per region.

Run `python visualize.py all` and list every file written to figures/.
```

---

## PROMPT 8 — Final audit (before writing the paper)

```text
Audit the project as a strict paper reviewer would. Check and report (don't fix silently — list issues first):
1. Test patients never used in train.py or for model selection.
2. All 4 models trained with identical data, epochs, batch size, LR, seed.
3. Every number in results/*.tex matches results/*.csv exactly.
4. Every figure in figures/ regenerates from `python visualize.py all`.
5. Line count per .py file, and anything that can be deleted without changing results.
Then write RESULTS.md: dataset/split stats, training setup, main table, efficiency table, Wilcoxon results, figure list with one-line captions. Numbers only from the CSVs.
```

---

## (Optional) PROMPT 9 — Multiple seeds, if time allows

```text
Add a --seed arg to train.py (runs/<model>_s<seed>/). Train unet and uxnet_cross with seeds 0 and 1 as well, extend evaluate.py to report mean +- std across the 3 seeds. Reviewers trust this a lot more than a single run.
```
