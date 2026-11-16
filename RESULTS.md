# Results: FLAIR + T1ce brain tumour segmentation on BraTS 2020

Every number in this file is read from `results/`, `runs/*/log.csv`, `cache/index.json` or `split.json` by a script; none is typed by hand.
Unless stated otherwise, results are on the **test split (56 patients), seed 42, without ET post-processing**.

## 1. Dataset and split

BraTS 2020 training data, 369 patients, FLAIR + T1ce only, 2D axial slices centre-cropped 240 → 192, per-volume z-score over brain voxels.
Patient-level split 70 / 15 / 15, seed 42 (`split.json`).

| Split | Patients | Brain slices | Tumour slices (WT > 0) | Patients without ET |
|---|---|---|---|---|
| train | 258 | 35591 | 17071 | 15 |
| val | 55 | 7559 | 3781 | 8 |
| test | 56 | 7746 | 3570 | 4 |

Training samples: 20775 slices = all 17071 train tumour slices + a fixed random 20% (3704) of train brain slices without tumour.
Labels are three overlapping binary regions: WT = {1, 2, 4}, TC = {1, 4}, ET = {4}.

## 2. Training and evaluation setup

- **Training (identical code path for all models, `train.py` defaults):** 50 epochs, batch size 16, AdamW (lr 3e-4, weight decay 1e-4),
  1-epoch linear warm-up then cosine decay per step, BCE + soft Dice (per channel over the batch), bf16 autocast, random H/V flips and
  per-channel intensity scale (0.9-1.1) / shift (±0.1). Region-head models add 0.2 × mean cross-entropy over stages.
- **Model selection:** best validation mean Dice (WT, TC, ET) over the 50 epochs; the test split is not read by `train.py`.
- **Metrics:** per-patient 3D Dice, IoU and HD95 (mm) against the original uncropped 240 × 240 × 155 labels; predictions are zero outside
  the crop and on slices without brain. BraTS convention: both empty → Dice 1, HD95 0; exactly one empty → Dice 0, HD95 373.13.
- **Statistics:** two-sided Wilcoxon signed-rank test, paired by patient, Dual U-Net CACF against each of the other 9 models,
  3 regions × 2 metrics = 54 tests, Holm-corrected.
- **Test protocol:** `evaluate.py --split test` was run once (commit `0f40c7d`).

## 3. Main results (test, no post-processing)

Mean ± std over 56 patients. Best mean per column in bold.

| Model | WT Dice | TC Dice | ET Dice | WT HD95 (mm) | TC HD95 (mm) | ET HD95 (mm) |
|---|---|---|---|---|---|---|
| U-Net | 0.890 ± 0.102 | 0.836 ± 0.163 | 0.753 ± 0.265 | 12.18 ± 18.93 | 9.68 ± 13.96 | 27.70 ± 84.90 |
| Attention U-Net | **0.895 ± 0.077** | 0.850 ± 0.128 | 0.766 ± 0.253 | 14.73 ± 19.93 | 8.85 ± 11.66 | 19.35 ± 69.76 |
| U-Net (wide) | 0.889 ± 0.096 | 0.839 ± 0.161 | **0.791 ± 0.225** | 18.63 ± 22.92 | 8.73 ± 13.71 | 13.15 ± 51.10 |
| Dual U-Net, concat | 0.895 ± 0.087 | 0.844 ± 0.139 | 0.768 ± 0.246 | 11.37 ± 17.35 | **7.36 ± 9.30** | 19.08 ± 69.84 |
| Dual U-Net, cross | 0.895 ± 0.087 | 0.837 ± 0.155 | 0.749 ± 0.274 | **11.28 ± 18.67** | 7.55 ± 8.53 | 25.64 ± 83.95 |
| Dual U-Net, CACF | 0.890 ± 0.101 | **0.851 ± 0.131** | 0.785 ± 0.224 | 12.90 ± 21.80 | 7.68 ± 11.45 | **11.72 ± 49.80** |

Selected checkpoints (best validation epoch): U-Net epoch 31, Attention U-Net epoch 21, U-Net (wide) epoch 19, Dual U-Net, concat epoch 37, Dual U-Net, cross epoch 17, Dual U-Net, CACF epoch 50.

## 4. UX-Net backbone ablation (test, no post-processing)

| Model | WT Dice | TC Dice | ET Dice | WT HD95 (mm) | TC HD95 (mm) | ET HD95 (mm) |
|---|---|---|---|---|---|---|
| UX-Net, concat | **0.896 ± 0.075** | 0.831 ± 0.176 | 0.742 ± 0.262 | 18.86 ± 24.18 | 9.92 ± 14.32 | 28.54 ± 84.29 |
| UX-Net, cross | 0.888 ± 0.095 | 0.832 ± 0.157 | 0.738 ± 0.275 | 20.81 ± 25.07 | 9.50 ± 13.04 | 26.73 ± 84.04 |
| UX-Net, cross + region aux loss | 0.886 ± 0.096 | **0.832 ± 0.170** | 0.730 ± 0.285 | 19.70 ± 23.97 | 11.60 ± 18.14 | 27.54 ± 83.98 |
| UX-Net, CACF | 0.888 ± 0.092 | 0.817 ± 0.196 | **0.777 ± 0.221** | **11.39 ± 19.05** | **8.79 ± 14.30** | **12.44 ± 50.07** |

## 5. Enhancing tumour (test, no post-processing)

56 test patients: 52 with ET, 4 without. A patient without ET scores ET Dice 1 if the model predicts no ET and 0 otherwise.

| Model | ET Dice (all) | ET Dice (ET present, n = 52) | False ET, any voxel (of 4) | False ET, ≥ 50 voxels | ET HD95 (mm) |
|---|---|---|---|---|---|
| U-Net | 0.753 | 0.792 | 3 | 1 | 27.70 |
| Attention U-Net | 0.766 | 0.787 | 2 | 2 | 19.35 |
| U-Net (wide) | 0.791 | 0.794 | 1 | 1 | 13.15 |
| Dual U-Net, concat | 0.768 | 0.789 | 2 | 2 | 19.08 |
| Dual U-Net, cross | 0.749 | 0.787 | 3 | 2 | 25.64 |
| Dual U-Net, CACF | 0.785 | 0.788 | 1 | 1 | 11.72 |
| UX-Net, concat | 0.742 | 0.780 | 3 | 3 | 28.54 |
| UX-Net, cross | 0.738 | 0.775 | 3 | 2 | 26.73 |
| UX-Net, cross + region aux loss | 0.730 | 0.767 | 3 | 2 | 27.54 |
| UX-Net, CACF | 0.777 | 0.779 | 1 | 1 | 12.44 |

## 6. Seeds (test, no post-processing)

Mean ± std over seeds 42 and 1 (std of 2 values). Seed changes initialisation, shuffling, augmentation and drop path; the data subset is fixed.

| Model | WT Dice | TC Dice | ET Dice | WT HD95 (mm) | TC HD95 (mm) | ET HD95 (mm) |
|---|---|---|---|---|---|---|
| U-Net | 0.891 ± 0.001 | 0.842 ± 0.010 | 0.770 ± 0.023 | 12.98 ± 1.14 | 9.25 ± 0.61 | 20.32 ± 10.44 |
| Dual U-Net, cross | 0.895 ± 0.000 | 0.841 ± 0.006 | 0.751 ± 0.004 | 11.87 ± 0.83 | 7.60 ± 0.06 | 25.87 ± 0.34 |
| Dual U-Net, CACF | 0.892 ± 0.002 | 0.851 ± 0.000 | 0.786 ± 0.002 | 10.40 ± 3.54 | 6.71 ± 1.38 | 11.53 ± 0.27 |

ET per seed:

| Model | ET Dice, seed 42 | ET Dice, seed 1 | ET HD95, seed 42 | ET HD95, seed 1 |
|---|---|---|---|---|
| U-Net | 0.753 | 0.786 | 27.70 | 12.94 |
| Dual U-Net, cross | 0.749 | 0.754 | 25.64 | 26.11 |
| Dual U-Net, CACF | 0.785 | 0.787 | 11.72 | 11.34 |

## 7. ET post-processing (thresholds chosen on validation)

A predicted ET smaller than T voxels is removed. T was chosen per model on the validation split from {0, 50, 100, 200, 300, 500} by mean ET Dice
(`results/val/et_threshold.json`) and applied unchanged to test.

| Model | T | ET Dice: none → post-processed | ET Dice (ET present): none → post-processed | ET HD95 (mm): none → post-processed | False ET (of 4): none → post-processed |
|---|---|---|---|---|---|
| U-Net | 50 | 0.753 → 0.781 | 0.792 → 0.783 | 27.70 → 21.00 | 3 → 1 |
| Attention U-Net | 300 | 0.766 → 0.793 | 0.787 → 0.778 | 19.35 → 24.38 | 2 → 0 |
| U-Net (wide) | 500 | 0.791 → 0.797 | 0.794 → 0.781 | 13.15 → 24.88 | 1 → 0 |
| Dual U-Net, concat | 500 | 0.768 → 0.795 | 0.789 → 0.779 | 19.08 → 23.72 | 2 → 0 |
| Dual U-Net, cross | 300 | 0.749 → 0.795 | 0.787 → 0.779 | 25.64 → 23.79 | 3 → 0 |
| Dual U-Net, CACF | 500 | 0.785 → 0.783 | 0.788 → 0.766 | 11.72 → 30.16 | 1 → 0 |
| UX-Net, concat | 500 | 0.742 → 0.763 | 0.780 → 0.764 | 28.54 → 32.66 | 3 → 1 |
| UX-Net, cross | 300 | 0.738 → 0.785 | 0.775 → 0.769 | 26.73 → 25.21 | 3 → 0 |
| UX-Net, cross + region aux loss | 500 | 0.730 → 0.779 | 0.767 → 0.762 | 27.54 → 25.47 | 3 → 0 |
| UX-Net, CACF | 500 | 0.777 → 0.782 | 0.779 → 0.765 | 12.44 → 24.95 | 1 → 0 |

Post-processing lowered ET Dice on ET-present patients for all 10 of 10 models and raised ET HD95 for 6 of 10.
The LaTeX tables in `results/test/table_*.tex` report the post-processed numbers.

## 8. Efficiency

Batch-1 latency and batch-32 throughput on an RTX 4050 Laptop GPU (6 GB), bf16, measured once during the test run.

| Model | Params (M) | GFLOPs / slice | Latency (ms / slice) | Throughput (slices / s) | Test mean Dice |
|---|---|---|---|---|---|
| U-Net | 7.76 | 13.56 | 4.94 | 537 | 0.826 |
| Attention U-Net | 7.85 | 13.87 | 5.76 | 462 | 0.837 |
| U-Net (wide) | 16.04 | 28.00 | 3.83 | 280 | 0.840 |
| Dual U-Net, concat | 15.98 | 22.09 | 7.33 | 250 | 0.836 |
| Dual U-Net, cross | 16.04 | 22.79 | 16.34 | 165 | 0.827 |
| Dual U-Net, CACF | 16.05 | 24.53 | 16.94 | 129 | 0.842 |
| UX-Net, concat | 11.02 | 15.04 | 12.82 | 215 | 0.823 |
| UX-Net, cross | 11.07 | 15.46 | 24.70 | 159 | 0.819 |
| UX-Net, cross + region aux loss | 11.07 | 15.47 | 21.80 | 158 | 0.816 |
| UX-Net, CACF | 11.07 | 16.45 | 21.46 | 136 | 0.827 |

GFLOPs count convolutions and matrix multiplies only (1 FLOP = half a multiply-add).

## 9. Wilcoxon / Holm summary (Dual U-Net CACF vs each model, test, no post-processing)

- 54 tests; 9 have uncorrected p < 0.05 and 1 remain significant after Holm correction.
- Holm-significant: WT HD95 vs U-Net (wide): 12.90 vs 18.63, p = 0.00053, Holm p = 0.029.
- Against U-Net: Dice p = 0.48 (WT), 0.05 (TC), 0.57 (ET); all Holm p = 1.
- Against Dual U-Net cross: Dice p = 0.33 (WT), 0.49 (TC), 0.25 (ET); all Holm p = 1.

Uncorrected p < 0.05:

| vs | Region | Metric | CACF mean | Other mean | p | Holm p |
|---|---|---|---|---|---|---|
| U-Net | TC | hd95 | 7.682 | 9.680 | 0.0316 | 1.000 |
| UX-Net, cross | WT | hd95 | 12.900 | 20.810 | 0.0034 | 0.177 |
| UX-Net, cross | TC | dice | 0.851 | 0.832 | 0.0161 | 0.789 |
| UX-Net, cross + region aux loss | WT | dice | 0.890 | 0.886 | 0.0071 | 0.362 |
| UX-Net, cross + region aux loss | WT | hd95 | 12.900 | 19.700 | 0.0011 | 0.060 |
| UX-Net, cross + region aux loss | TC | dice | 0.851 | 0.832 | 0.0138 | 0.688 |
| UX-Net, cross + region aux loss | ET | dice | 0.785 | 0.730 | 0.0392 | 1.000 |
| UX-Net, CACF | WT | dice | 0.890 | 0.888 | 0.0484 | 1.000 |
| U-Net (wide) | WT | hd95 | 12.900 | 18.630 | 0.0005 | 0.029 |

Full table: `results/test/wilcoxon.csv`.

## 10. Conclusion

The proposed category-aware cross-fusion (Dual U-Net CACF) **matches the plain U-Net and is not significantly better**: test Dice is
0.890 / 0.851 / 0.785 (WT / TC / ET) against
0.890 / 0.836 / 0.753 for U-Net, no Dice difference survives Holm correction, and the only
Holm-significant result among 54 tests is a lower WT HD95 than the capacity-matched wide U-Net.
CACF gives a higher mean ET Dice and lower ET HD95 than global cross-fusion in both seeds
(ET Dice 0.785 vs 0.749 for seed 42 and 0.787 vs 0.754 for seed 1),
but this gain is not a better delineation of enhancing tumour: on the 52 patients with ET the two are equal
(0.788 vs 0.787), and the paired test gives p = 0.25.
The difference comes from the 4 test patients without ET, where CACF predicts false ET in 1 and cross-fusion in 3;
each such patient moves the mean ET Dice by 0.018 and the mean ET HD95 by 6.7 mm, so these 4 patients dominate the ET variance.
ET post-processing tuned on validation did not transfer: for CACF it changed test ET Dice from 0.785 to 0.783 and ET HD95 from
11.72 to 30.16 mm, because it removed small true ET more often than false ET.
CACF is also the slowest model in its family (129 slices/s against 537 for U-Net).
With 56 test patients, 2 seeds for three models and 1 seed for the rest, these results support "comparable accuracy with fewer false ET predictions", not a claim of improved segmentation.

## 11. Audit notes

Checked on the final repository state:

1. **Test split and tuning.** `train.py` reads only the train and validation splits. ET thresholds were chosen on validation and
   `evaluate.py` refuses `--tune-et` on test. `results/test/` was written by a single commit (`0f40c7d`).
2. **Post-hoc reporting choice.** The pre-specified protocol reported post-processed results; the decision to present results without
   post-processing as primary (this file and all figures) was taken after the test results were seen. Both variants are reported in section 7.
3. **`visualize.py` reads the test split.** It runs inference on test patients and selects figure cases from `results/test/`, after the
   final evaluation. CLAUDE.md states that only `evaluate.py` touches the test set.
4. **Hyperparameters are not recorded per run.** `log.csv` confirms 50 epochs and an identical learning-rate schedule for all 13 runs;
   batch size, workers and code version are not stored in the logs or checkpoints, so they rest on the `train.py` defaults.
5. **Software environments differ between runs.** U-Net (seed 42) and Attention U-Net were trained with torch 2.14.1+cu132 (Python 3.13 and 3.12);
   the Dual U-Net family, the wide U-Net and the seed-1 runs were trained after the project moved to the conda env `ml` (torch 2.14.1+cu130, Python 3.11);
   the environment of the four UX-Net runs is not recorded and UX-Net concat was resumed in `ml`. All evaluation ran in `ml`.
6. **Interrupted runs.** 8 of 13 runs have a wall-clock duration well above their logged epoch time, so they were interrupted and resumed from `last.pth`; the random-number state is not restored on resume.
7. **Seeds.** Only U-Net, Dual U-Net cross and Dual U-Net CACF have a second seed; the standard deviations in section 6 come from 2 values.
8. **LaTeX tables.** All 819 cells of `results/test/table_*.tex` match values recomputed from the CSVs; they report post-processed results (see 2).
9. **Figures.** `python visualize.py all` regenerates all 12 figures; the PNGs are byte-identical between runs.

## 12. Figures

All in `figures/` as 300-dpi PNG and PDF. Result figures use test results without post-processing.

| File | Caption |
|---|---|
| `fig_data_sample` | One training patient, slice with the largest tumour: FLAIR, T1ce and ground truth (WT, TC, ET) on FLAIR. |
| `fig_data_stats` | Per-patient WT, TC and ET volumes over all 369 patients. |
| `fig_augment` | One training slice and four augmented versions (FLAIR with WT contour). |
| `fig_curves` | Validation mean Dice per epoch for U-Net, wide U-Net and the Dual U-Net family; seed 42 solid, seed 1 dashed. |
| `fig_qualitative` | Four test patients (two at the median Dice of Dual U-Net CACF, the smallest tumour, the hardest case): FLAIR, T1ce, ground truth and four models, with per-patient 3D Dice (WT / TC / ET). |
| `fig_boundary` | The two median test cases zoomed to the tumour: ground-truth and predicted contours, and WT false-positive / false-negative maps, for U-Net and Dual U-Net CACF. |
| `fig_false_et` | The 4 test patients without ET: for U-Net, Dual U-Net cross and Dual U-Net CACF, the slice with the most predicted ET. |
| `fig_cacf_maps` | Dual U-Net CACF on one median test case: region probability maps (background, edema, necrosis, enhancing) at levels 2-5 and per-category FLAIR ← T1ce channel attention at level 2. |
| `fig_boxplots` | Per-patient test Dice and HD95 per region for the six main models; stars mark Holm-corrected Wilcoxon p < 0.05 against Dual U-Net CACF. |
| `fig_efficiency` | Test mean Dice against batch-32 throughput; marker area proportional to parameters. |
| `fig_failures` | The three test patients with the lowest mean Dice for Dual U-Net CACF. |
| `fig_seeds` | Test Dice and HD95 per region, mean ± std over seeds 42 and 1, for U-Net, Dual U-Net cross and Dual U-Net CACF. |
