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
- **Test protocol:** `evaluate.py --split test` was run once (commit `0f40c7d`). The LaTeX tables were later rebuilt from the saved
  per-patient CSV with `evaluate.py --split test --tex` (no inference).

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
LaTeX: `results/test/table_postproc.tex`. All other tables and all figures use the outputs without post-processing.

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
0.890 / 0.836 / 0.753, and the only Holm-significant result among 54 tests is a lower
WT HD95 than the capacity-matched wide U-Net (12.90 vs 18.63 mm, Holm p = 0.029).
**CACF consistently improves ET over global cross-fusion across both seeds**: mean ET Dice 0.786 vs 0.751
(0.785 vs 0.749 for seed 42, 0.787 vs 0.754 for seed 1) and ET HD95 11.53 vs 25.87 mm.
For seed 42, where per-patient results are available, this gain comes from fewer false ET predictions and not from better delineation:
on the 52 patients with ET the two are equal (0.788 vs 0.787), CACF predicts false ET in 1 of the 4 patients without ET
and cross-fusion in 3, and the paired test on ET Dice gives p = 0.25.
**U-Net's ET varies strongly between seeds** (ET Dice 0.753 and 0.786, ET HD95 27.70 and 12.94 mm), so its
seed-1 run equals CACF on ET Dice. The **4 ET-absent test patients dominate the ET variance**: each one moves the mean ET Dice by
0.018 and the mean ET HD95 by 6.7 mm.
**ET post-processing tuned on validation did not transfer to test** (CACF: ET Dice 0.785 → 0.783, ET HD95 11.72 → 30.16 mm;
ET-present Dice fell for all 10 models), so the raw outputs are reported as primary.
**Limitations:** 2D slices without through-plane context, 2 seeds for three models and 1 for the rest, 56 test patients, and a single dataset.

## 11. Audit

Checked on the final repository state. "Fixed" marks what was changed; everything else is reported as found.

**a. Test split**

1. `train.py` reads only the train and validation splits; checkpoints are selected on validation mean Dice.
2. ET thresholds were chosen on validation; `evaluate.py` asserts that `--tune-et` is never used with `--split test`.
3. `results/test/*.csv` were written by one commit (`0f40c7d`). Rebuilding the tables with `--tex` reproduced every CSV byte for byte.
4. **Post-hoc reporting choice.** The pre-specified protocol reported post-processed results. Presenting the raw outputs as primary was
   decided after the test results were seen. Both are reported (sections 5 and 7).
5. **`visualize.py` reads the test split** (inference on test patients, case selection from `results/test/`), after the final evaluation
   and without tuning anything. **Fixed:** CLAUDE.md now states that the test split is read by `evaluate.py` and `visualize.py` (figures only).

**b. Same setup for all models**

6. All 13 runs have 50 logged epochs and an identical per-epoch learning-rate column (checked from `log.csv`). Data, split, loss and
   augmentation are fixed in code with no command-line switch.
7. **Batch size, workers, code version and environment are not recorded** in any log or checkpoint; batch size 16 rests on the `train.py` default.
8. **Software environments differ.** torch 2.14.1 throughout; CUDA build and Python differ. Sources: log creation times, the install time of
   torch in `ml` (29 Oct 01:45), and the console log of the final UX-Net training session.

| Run | Environment | Basis |
|---|---|---|
| unet (seed 42) | .venv, cu132, Python 3.13 | trained 27 Oct, before the venv rebuild |
| attn_unet | .venv, cu132, Python 3.12 | trained 27 Oct, after the venv rebuild |
| uxnet_cacf | epochs 1-4 .venv cu132; epochs 5-50 `ml` cu130 | started 28 Oct 23:18; at most 4 epochs fit before the next run started at 00:12; `ml` did not exist until 01:45. Inferred. |
| uxnet_cross | epoch 1 .venv cu132; epochs 2-50 `ml` cu130 | started 29 Oct 00:12; 1 epoch fits before the next run started at 00:27. Inferred. |
| uxnet_concat | epochs 1-6 .venv cu132; epochs 7-50 `ml` cu130 | started 29 Oct 00:27; console log: "resumed ... at epoch 6" in `ml`. Recorded. |
| uxnet_cross_ds | `ml`, cu130, Python 3.11 | console log: all 50 epochs in `ml` |
| dual_unet_concat / cross / cacf, unet_wide | `ml`, cu130, Python 3.11 | trained 31 Oct - 2 Nov, after the move to `ml` |
| unet_s1, dual_unet_cross_s1, dual_unet_cacf_s1 | `ml`, cu130, Python 3.11 | trained 4 - 7 Nov |
| all evaluation and figures | `ml`, cu130, Python 3.11 | |

9. **Interrupted runs.** 8 of 13 runs were resumed from `last.pth` (dual_unet_cacf, dual_unet_cacf_s1, dual_unet_cross, dual_unet_cross_s1, unet, uxnet_cacf, uxnet_concat, uxnet_cross): wall-clock time from log creation to
   the last checkpoint exceeds the logged epoch time by more than 10 minutes. Model, optimiser and schedule are restored; the random-number
   state is not, so a resumed run is not bit-identical to an uninterrupted one.
10. **Seeds.** Only U-Net, Dual U-Net cross and Dual U-Net CACF have a second seed; each std in section 6 comes from 2 values. Per-patient
    results of the seed-1 runs were not saved, so the seed table is computed from per-seed means stored with 4 decimals.

**c. LaTeX tables**

11. **Fixed:** the tables reported post-processed numbers while the figures and this file used raw outputs. `evaluate.py` now writes the six
    primary tables without post-processing and `table_postproc.tex` with it.
12. All 535 cells of the 7 tables in `results/test/` match values recomputed from the CSVs, including which cell is bold; Holm p-values
    were recomputed from the raw p-values and agree.

**d. Figures**

13. `python visualize.py all` regenerates all 12 result figures (PNG + PDF); the PNGs are byte-identical to the committed ones.
    `python tools/make_architecture.py` regenerates `fig_architecture`.
14. **Fixed:** `fig_cacf_maps` no longer shows the attention-matrix row (region maps only).

## 12. Figures

All in `figures/` as 300-dpi PNG and PDF. Result figures use test results without post-processing.

| File | Caption |
|---|---|
| `fig_architecture` | System overview: (a) pipeline, (b) Dual-U-Net with CACF at L2–L5, (c) CACF block. |
| `fig_data_sample` | One training patient, slice with the largest tumour: FLAIR, T1ce and ground truth (WT, TC, ET) on FLAIR. |
| `fig_data_stats` | Per-patient WT, TC and ET volumes over all 369 patients. |
| `fig_augment` | One training slice and four augmented versions (FLAIR with WT contour). |
| `fig_curves` | Validation mean Dice per epoch for U-Net, wide U-Net and the Dual U-Net family; seed 42 solid, seed 1 dashed. |
| `fig_qualitative` | Four test patients (two at the median Dice of Dual U-Net CACF, the smallest tumour, the hardest case): FLAIR, T1ce, ground truth and four models, with per-patient 3D Dice (WT / TC / ET). |
| `fig_boundary` | The two median test cases zoomed to the tumour: ground-truth and predicted contours, and WT false-positive / false-negative maps, for U-Net and Dual U-Net CACF. |
| `fig_false_et` | The 4 test patients without ET: for U-Net, Dual U-Net cross and Dual U-Net CACF, the slice with the most predicted ET. |
| `fig_cacf_maps` | Dual U-Net CACF on one median test case: FLAIR with ground truth, T1ce, and the region probability maps P (background, edema, necrosis, enhancing) at levels 2-5. |
| `fig_boxplots` | Per-patient test Dice and HD95 per region for the six main models; stars mark Holm-corrected Wilcoxon p < 0.05 against Dual U-Net CACF. |
| `fig_efficiency` | Test mean Dice against batch-32 throughput; marker area proportional to parameters. |
| `fig_failures` | The three test patients with the lowest mean Dice for Dual U-Net CACF. |
| `fig_seeds` | Test Dice and HD95 per region, mean ± std over seeds 42 and 1, for U-Net, Dual U-Net cross and Dual U-Net CACF. |
