# Brain tumour segmentation — Cross-Fusion UX-Net on BraTS 2020

Goal: paper-quality, honest results with the MINIMUM code.

## Rules
- Fewest lines that do the job correctly. No unnecessary classes, no config frameworks, no registries, no logging libraries. argparse + plain PyTorch.
- Never invent, estimate or hardcode results. Every number comes from a script's output.
- Seed 42 everywhere.
- Never modify legacy/ or archive/.
- Every script runs from the project root: `python <script>.py ...`.
- Always run Python via the conda env `ml` (`conda activate ml` first; C:\Users\Admin\miniconda3\envs\ml\python.exe, Python 3.11, torch 2.14.1+cu130). .venv is no longer used.
- All figures go to figures/ as 300-dpi PNG + PDF, one consistent style, fixed colour per model, colour-blind-safe.

## Data conventions
- Raw data: archive/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/ (369 patients; BraTS20_Training_355's seg file is misnamed — handle it).
- Inputs: FLAIR + T1ce only. 2D axial slices, centre-cropped 240 -> 192.
- Normalisation: per-volume z-score over brain voxels (>0); background stays 0.
- Labels (BraTS 2020 values 0,1,2,4) -> 3 overlapping binary channels: WT = {1,2,4}, TC = {1,4}, ET = {4}. Sigmoid outputs, threshold 0.5.
- Training samples: all train slices with tumour (WT > 0) + a fixed random 20% (seed 42) of train brain slices with no tumour.
- split.json: patient-level 70/15/15 train/val/test, seed 42. Every script reads it. The test split is read only by evaluate.py, visualize.py (figures only) and analysis.py (analysis of the existing seed-42 checkpoints and results CSVs only); nothing is tuned or selected on test.
- 5-fold CV (separate experiment; the split.json results stay as the "fixed split" experiment): cv_folds.json from cv_split.py, all 369 patients, stratified jointly by grade (HGG/LGG, name_mapping.csv) and ET presence, seed 42; every patient is held out exactly once.

## CV rules
- `train.py --fold k` trains on the other 4 folds (same 20% empty-slice rule, lr, schedule, batch 16, bf16, aux loss) for the fixed 50 epochs: NO validation, NO epoch/checkpoint selection; the LAST epoch (runs/cv/<model>_f<k>/last.pth) is the model.
- cv_eval.py scores each held-out fold exactly like evaluate.py, with NO ET post-processing and nothing tuned; it runs on whatever folds have finished.
- CV models: dual_unet_cacf, dual_unet_cross, unet, unet_wide, dual_unet_noattn; run_cv.ps1 trains them fold-major (each finished fold is a complete comparison).

## Files (final)
prepare_data.py, data.py, models.py, train.py, evaluate.py, visualize.py, cv_split.py (cv_folds.json), cv_eval.py (results/cv/), run_cv.ps1, analysis.py (Tier-1 analyses: attention background dominance, CACF attention diversity, region-head Dice, ET detection ROC, results by grade -> results/analysis/, figures/fig_{bg_dominance,attn_diversity,et_detection}), figures/, results/, runs/<model>/, runs/cv/<model>_f<k>/
tools/: make_architecture.py (fig_architecture), make_results_md.py (writes RESULTS.md from the CSVs), check_tex.py (checks results/test/*.tex against the CSVs), pixel_stats.py (results/train_pixel_stats.csv), make_paper.py (paper/numbers.tex, paper/tables/, paper/number_sources.csv, copies figures), check_paper.py (paper numbers and tables vs CSVs / RESULTS.md)
paper/: main.tex (IEEEtran; every result number is \V{key} from numbers.tex), refs.bib (verified entries only), main.pdf. Build: pdflatex, bibtex, pdflatex x2 in paper/. Architecture figures are TikZ (paper/figures/fig_arch_network.tex, fig_arch_cacf.tex; pdflatex each in paper/figures/, final size, fonts >= 7 pt); figures/fig_architecture.png is for slides only.

## Models (ablation ladder)
unet | attn_unet | uxnet_concat | uxnet_cross | uxnet_cross_ds (control: cross + region-head aux loss, unused in attention) | uxnet_cacf (proposed: category-aware cross-fusion)
- All uxnet_* = dual UX-Net encoders (FLAIR, T1ce) with LayerScale (init 1e-6) + drop path (0 -> 0.1 over each encoder's 8 UX blocks); they differ ONLY in the fusion block and are parameter-matched (< 3%).
- uxnet_concat = parameter-matched concat fusion (no attention).
- Region heads (uxnet_cross_ds, uxnet_cacf): per-stage Conv1x1 -> 4 exclusive classes (bg, edema, necrotic/non-enhancing, enhancing); aux loss 0.2 x mean CE over stages.
- uxnet_cacf uses gradient checkpointing in fusion blocks (memory only; numerically identical).
- dual_unet_concat | dual_unet_cross | dual_unet_cacf = fusion ablation on a U-Net backbone: two U-Net DoubleConv encoders (FLAIR, T1ce; features 32-512, levels 1-5 at 192-12), standard U-Net decoder. Level 1 fused by concatenation, as in Tang et al. eq. 20 (full-resolution input skip); cross-modal fusion at levels 2-5: the model's own concat / cross / cacf block (heads 1,2,4,8; cacf region heads + aux loss + checkpointing at levels 2-5 only). Differ ONLY in the fusion block; parameter-matched (< 3%).
- dual_unet_noattn = attention ablation: dual_unet_cross with the attention matrix replaced by the identity at levels 2-5, both directions (out = Proj(V) + A; no Q, K, temperature or LN on A, since they have no path to the output). NOT parameter-matched (-9% vs dual_unet_cross); identical outside fuse.*. Isolates whether the cross-modal attention matters at all.
- unet_wide = capacity control: the plain U-Net with widths (46, 92, 184, 368) + bottleneck 736, params within 5% of dual_unet_*.
- Archived v1 runs (no LayerScale/drop path): runs/_v1_uxnet_concat, runs/_v1_uxnet_cross.

## Metrics
Per-patient 3D Dice, IoU, HD95 (mm; BraTS spacing is 1 mm isotropic) for WT/TC/ET.
BraTS convention: GT and prediction both empty -> Dice 1, HD95 0; exactly one empty -> Dice 0, HD95 373.13.
evaluate.py pads predictions back to 240x240 and scores against the ORIGINAL uncropped seg from archive/ (18 out-of-brain voxels in BraTS20_Training_344 are lost by the crop and must count as misses).
