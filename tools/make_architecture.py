import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import sys

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42})

# palette (colour-blind safe-ish, consistent with project figures)
C_FL = "#2B7BD6"   # FLAIR blue
C_T1 = "#E8692E"   # T1ce orange
C_CACF = "#1AA37A" # CACF green
C_CAT = "#8C8C8C"  # concat grey
C_DEC = "#7A5CC7"  # decoder purple
C_DATA = "#4A5568"
INK = "#1F2328"
SOFT = "#5B6470"

def box(ax, x, y, w, h, text, fc, ec=None, tc="white", fs=8.5, bold=False, alpha=1.0, r=0.08, lw=1.2, ls="-"):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                       fc=fc, ec=ec or fc, lw=lw, alpha=alpha, ls=ls)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc, fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.25)
    return p

def arrow(ax, x1, y1, x2, y2, c=INK, lw=1.2, ls="-", ms=9, cs="arc3,rad=0"):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=ms,
                        color=c, lw=lw, ls=ls, connectionstyle=cs, shrinkA=0, shrinkB=0)
    ax.add_patch(a)

def line(ax, xs, ys, c=INK, lw=1.2, ls="-"):
    ax.plot(xs, ys, color=c, lw=lw, ls=ls, solid_capstyle="round")

def panel_label(ax, x, y, s):
    ax.text(x, y, s, fontsize=12, fontweight="bold", color=INK, ha="left", va="top")

fig = plt.figure(figsize=(13, 15.5))

# ============ (a) pipeline ============
axA = fig.add_axes([0.02, 0.84, 0.96, 0.15]); axA.set_xlim(0, 26); axA.set_ylim(0, 4); axA.axis("off")
panel_label(axA, 0.0, 4.0, "(a)  End-to-end pipeline")
steps = [
    ("BraTS 2020\n369 patients\nFLAIR · T1ce · seg", C_DATA),
    ("Patient-level split\n258 / 55 / 56\n(seed 42)", C_DATA),
    ("Per-volume z-score\n(brain voxels)\ncrop 240→192", C_DATA),
    ("2D axial slices\nall tumour + 20% empty\nflips + intensity jitter", C_DATA),
    ("Dual-U-Net\n+ CACF\n(panel b)", C_CACF),
    ("3 sigmoid maps\nWT ⊃ TC ⊃ ET", C_DEC),
    ("3D per-patient eval\nDice · IoU · HD95\nWilcoxon + Holm", C_DATA),
]
w, h, gap, x0, y0 = 3.15, 2.3, 0.53, 0.2, 0.55
for i, (t, c) in enumerate(steps):
    x = x0 + i * (w + gap)
    box(axA, x, y0, w, h, t, c, fs=8.3, bold=(i == 4))
    if i < len(steps) - 1:
        arrow(axA, x + w + 0.04, y0 + h / 2, x + w + gap - 0.04, y0 + h / 2)
axA.text(x0 + 1 * (w + gap) + w / 2, 0.22, "test: final evaluation and figures only", ha="center",
         fontsize=7.5, color=SOFT, style="italic")
axA.text(x0 + 4 * (w + gap) + w / 2, 0.22, "BCE + Dice (+0.2·aux CE), AdamW, cosine, 50 ep",
         ha="center", fontsize=7.5, color=SOFT, style="italic")

# ============ (b) network ============
axB = fig.add_axes([0.02, 0.38, 0.96, 0.45]); axB.set_xlim(0, 26); axB.set_ylim(0, 14); axB.axis("off")
panel_label(axB, 0.0, 14.0, "(b)  Dual-U-Net with Category-Aware Cross-Fusion")

cols = [5.0, 9.0, 13.0, 17.0, 21.0]
bw, bh = 2.4, 1.15
res = ["192²", "96²", "48²", "24²", "12²"]
ch = [32, 64, 128, 256, 512]
yDEC, yFL, yFU, yT1 = 11.4, 8.6, 5.6, 2.6

# row labels
for y, t, c in [(yDEC, "Decoder", C_DEC), (yFL, "FLAIR\nencoder", C_FL), (yFU, "Fusion", C_CACF), (yT1, "T1ce\nencoder", C_T1)]:
    axB.text(0.15, y + bh / 2, t, ha="left", va="center", fontsize=9.5, fontweight="bold", color=c)

# inputs
box(axB, 2.0, yFL + 0.05, 1.5, 1.05, "FLAIR\n1×192²", "white", ec=C_FL, tc=C_FL, fs=8)
box(axB, 2.0, yT1 + 0.05, 1.5, 1.05, "T1ce\n1×192²", "white", ec=C_T1, tc=C_T1, fs=8)
arrow(axB, 3.5, yFL + bh / 2, cols[0] - bw / 2 - 0.02, yFL + bh / 2)
arrow(axB, 3.5, yT1 + bh / 2, cols[0] - bw / 2 - 0.02, yT1 + bh / 2)

for i, cx in enumerate(cols):
    lx = cx - bw / 2
    lab = f"L{i+1}  DoubleConv\n{ch[i]} ch · {res[i]}"
    box(axB, lx, yFL, bw, bh, lab, C_FL, fs=7.8)
    box(axB, lx, yT1, bw, bh, lab, C_T1, fs=7.8)
    if i == 0:
        box(axB, lx, yFU, bw, bh, "Concat + 1×1\n+ pointwise MLP", C_CAT, fs=7.8)
    else:
        box(axB, lx, yFU, bw, bh, f"CACF\nheads={[1,2,4,8][i-1]}", C_CACF, fs=8.3, bold=True)
        # region head / aux loss tag
        axB.text(cx + bw / 2 + 0.08, yFU + 0.08, "P", fontsize=8, color=C_CACF, fontweight="bold", ha="left", va="bottom")
    # encoder -> fusion
    arrow(axB, cx - 0.35, yFL - 0.02, cx - 0.35, yFU + bh + 0.02, c=C_FL, lw=1.3)
    arrow(axB, cx + 0.35, yT1 + bh + 0.02, cx + 0.35, yFU - 0.02, c=C_T1, lw=1.3)
    # encoder chain
    if i < 4:
        nx = cols[i + 1] - bw / 2
        arrow(axB, cx + bw / 2 + 0.02, yFL + bh / 2, nx - 0.02, yFL + bh / 2, c=C_FL)
        arrow(axB, cx + bw / 2 + 0.02, yT1 + bh / 2, nx - 0.02, yT1 + bh / 2, c=C_T1)
        mx = (cx + bw / 2 + nx) / 2
        axB.text(mx, yFL + bh / 2 + 0.18, "pool", fontsize=6.5, color=SOFT, ha="center")
        axB.text(mx, yT1 + bh / 2 + 0.18, "pool", fontsize=6.5, color=SOFT, ha="center")

# decoder blocks D4..D1 at cols 3..0, bottleneck = fused L5
for i in range(4):
    cx = cols[i]
    box(axB, cx - bw / 2, yDEC, bw, bh, f"D{i+1} · up + DoubleConv\n{ch[i]} ch · {res[i]}", C_DEC, fs=7.3)
for i in range(4, 0, -1):
    # D(i+1) or fused L5 -> D(i)
    arrow(axB, cols[i] - bw / 2 - 0.02 if i < 4 else cols[3] + bw / 2 + 1.25, yDEC + bh / 2,
          cols[i - 1] + bw / 2 + 0.02, yDEC + bh / 2, c=C_DEC, lw=1.4) if i < 4 else None
# fused L5 (bottleneck) -> D4 : route up along right side
gx = cols[4]
line(axB, [gx, gx], [yFU + bh + 0.02, yFU + bh + 0.35], c=C_DEC, lw=1.4)
line(axB, [gx, gx + 1.55], [yFU + bh + 0.35, yFU + bh + 0.35], c=C_DEC, lw=1.4)
line(axB, [gx + 1.55, gx + 1.55], [yFU + bh + 0.35, yDEC + bh / 2], c=C_DEC, lw=1.4)
arrow(axB, gx + 1.55, yDEC + bh / 2, cols[3] + bw / 2 + 0.02, yDEC + bh / 2, c=C_DEC, lw=1.4)
axB.text(gx + 1.7, (yFL + yDEC) / 2 + 0.6, "fused\nbottleneck", fontsize=7, color=C_DEC, ha="left", va="center")

# skip connections: fused Li -> Di, routed through gaps (dashed)
for i in range(4):
    cx = cols[i]
    sx = cx + bw / 2 + 0.55  # in the gap right of column i
    ys = yFU + bh * 0.8
    line(axB, [cx + bw / 2, sx], [ys, ys], c=C_CACF if i else C_CAT, lw=1.1, ls=(0, (4, 2)))
    line(axB, [sx, sx], [ys, yDEC - 0.35], c=C_CACF if i else C_CAT, lw=1.1, ls=(0, (4, 2)))
    line(axB, [sx, cx + 0.5], [yDEC - 0.35, yDEC - 0.35], c=C_CACF if i else C_CAT, lw=1.1, ls=(0, (4, 2)))
    arrow(axB, cx + 0.5, yDEC - 0.35, cx + 0.5, yDEC - 0.02, c=C_CACF if i else C_CAT, lw=1.1)

# output head
box(axB, 1.75, yDEC + 0.0, 1.85, bh, "1×1 conv\n→ 3 sigmoid", C_DEC, fs=7.6)
arrow(axB, cols[0] - bw / 2 - 0.02, yDEC + bh / 2, 3.62, yDEC + bh / 2, c=C_DEC, lw=1.4)
for k, (t, c) in enumerate([("WT", "#2B7BD6"), ("TC", "#E8692E"), ("ET", "#1AA37A")]):
    box(axB, 1.75 + k * 0.63, yDEC + bh + 0.35, 0.58, 0.48, t, c, fs=7.5, bold=True)
arrow(axB, 2.67, yDEC + bh + 0.02, 2.67, yDEC + bh + 0.33, c=C_DEC)

# aux loss annotation
axB.add_patch(FancyBboxPatch((cols[1] - bw / 2, 0.45), cols[4] - cols[1] + bw, 0.95,
              boxstyle="round,pad=0,rounding_size=0.08", fc="#E9F7F2", ec=C_CACF, lw=1, ls=(0, (3, 2))))
axB.text((cols[1] + cols[4]) / 2, 0.92,
         "Region heads P (L2–L5): 4-class soft maps  {background, edema, necrosis, enhancing}  →  aux CE loss (×0.2) vs. downsampled ground truth",
         ha="center", va="center", fontsize=7.8, color="#116B50")

# legend
lx, ly = 9.5, 13.55
for k, (t, c, ls) in enumerate([("encoder → fusion", INK, "-"), ("fused skip connection", C_CACF, (0, (4, 2)))]):
    line(axB, [lx, lx + 0.8], [ly - k * 0.45, ly - k * 0.45], c=c, ls=ls, lw=1.3)
    axB.text(lx + 1.0, ly - k * 0.45, t, fontsize=7.5, va="center", color=INK)
axB.text(lx + 6.2, ly, "L1: concatenation (as Tang et al., eq. 20)", fontsize=7.5, va="center", color=SOFT)
axB.text(lx + 6.2, ly - 0.45, "L2–L5: CACF  ·  P = region head", fontsize=7.5, va="center", color=SOFT)

# ============ (c) CACF block ============
axC = fig.add_axes([0.02, 0.01, 0.96, 0.36]); axC.set_xlim(0, 26); axC.set_ylim(0, 11); axC.axis("off")
panel_label(axC, 0.0, 11.0, "(c)  Category-Aware Cross-Fusion (CACF) block — direction FLAIR ← T1ce")

# inputs
box(axC, 0.3, 7.2, 2.2, 1.1, "F_FLAIR\nC×H×W", C_FL, fs=8.3)
box(axC, 0.3, 2.4, 2.2, 1.1, "F_T1ce\nC×H×W", C_T1, fs=8.3)

# region head
box(axC, 3.6, 4.7, 2.6, 1.3, "concat → 1×1 conv\n→ softmax", C_CACF, fs=8)
arrow(axC, 2.5, 7.5, 3.6, 5.6, c=C_FL); arrow(axC, 2.5, 3.2, 3.6, 5.1, c=C_T1)
# P maps
cat_cols = ["#B9C2CC", "#8FB8E6", "#F2A97C", "#3CC79B"]
cat_names = ["bg", "edema", "necr.", "ET"]
for k in range(4):
    box(axC, 6.8 + k * 0.78, 4.85, 0.68, 1.0, cat_names[k], cat_cols[k], tc=INK, fs=6.8)
axC.text(6.8 + 1.53, 6.15, "region maps  P₁…P₄  (Σₖ Pₖ = 1)", ha="center", fontsize=7.8, color="#116B50")
arrow(axC, 6.2, 5.35, 6.78, 5.35, c=C_CACF)
axC.text(4.9, 4.35, "→ aux CE loss", ha="center", fontsize=7.5, color="#116B50", style="italic")

# Q path
box(axC, 3.6, 7.2, 2.6, 1.1, "LN · 1×1 + DW3×3\nQuery  Q", C_FL, fs=8)
arrow(axC, 2.5, 7.75, 3.6, 7.75, c=C_FL)
# K V path
box(axC, 3.6, 2.4, 2.6, 1.1, "LN · 1×1 + DW3×3\nKey K,  Value V", C_T1, fs=8)
arrow(axC, 2.5, 2.95, 3.6, 2.95, c=C_T1)

# masked K and V
box(axC, 10.4, 2.0, 3.0, 0.85, "K ⊙ Pₖ²", "white", ec=C_T1, tc=INK, fs=8.5)
box(axC, 10.4, 0.85, 3.0, 0.85, "V ⊙ Pₖ", "white", ec=C_T1, tc=INK, fs=8.5)
line(axC, [6.2, 9.6], [2.95, 2.95], c=C_T1); line(axC, [9.6, 9.6], [2.95, 1.27], c=C_T1)
arrow(axC, 9.6, 2.43, 10.38, 2.43, c=C_T1); arrow(axC, 9.6, 1.27, 10.38, 1.27, c=C_T1)
# P feeds masks
line(axC, [9.53, 9.9], [4.85, 4.85], c=C_CACF, ls=(0, (3, 2)))
line(axC, [9.9, 9.9], [4.85, 2.85], c=C_CACF, ls=(0, (3, 2)))
arrow(axC, 9.9, 2.85, 10.6, 2.86, c=C_CACF, ls=(0, (3, 2)))

# per-category attention
box(axC, 14.4, 6.4, 4.4, 1.9,
    "per-category channel attention\nAₖ = softmax(τₖ ν(Q⊙Pₖ) ν(K⊙Pₖ)ᵀ)\n4 matrices, C/h × C/h", C_CACF, fs=7.9)
line(axC, [6.2, 13.9], [7.75, 7.75], c=C_FL); arrow(axC, 13.9, 7.75, 14.38, 7.75, c=C_FL)
line(axC, [13.4, 13.95], [2.43, 2.43], c=C_T1); line(axC, [13.95, 13.95], [2.43, 6.9], c=C_T1)
arrow(axC, 13.95, 6.9, 14.38, 6.9, c=C_T1)

# aggregation
box(axC, 14.4, 2.0, 4.4, 1.9, "category-wise mixing\nO = Σₖ Aₖ (V ⊙ Pₖ)\n(one batched matmul)", C_CACF, fs=8.3)
arrow(axC, 16.6, 6.38, 16.6, 3.92, c=C_CACF, lw=1.4)
line(axC, [13.4, 14.15], [1.27, 1.27], c=C_T1); line(axC, [14.15, 14.15], [1.27, 2.2], c=C_T1)
arrow(axC, 14.15, 2.2, 14.38, 2.2, c=C_T1)

# proj + residual
box(axC, 19.8, 2.4, 2.4, 1.1, "1×1 Proj\n+ F_FLAIR", C_FL, fs=8.3)
arrow(axC, 18.8, 2.95, 19.8, 2.95, c=C_CACF)
line(axC, [1.4, 1.4], [8.3, 9.4], c=C_FL, ls=(0, (3, 2)))
line(axC, [1.4, 21.0], [9.4, 9.4], c=C_FL, ls=(0, (3, 2)))
arrow(axC, 21.0, 9.4, 21.0, 3.52, c=C_FL, ls=(0, (3, 2)))
axC.text(11.0, 9.6, "residual", fontsize=7.5, color=C_FL, ha="center")

# symmetric direction + output
box(axC, 19.8, 5.2, 2.4, 1.1, "T1ce ← FLAIR\n(symmetric)", C_T1, fs=8)
box(axC, 23.0, 3.6, 2.6, 1.4, "concat\n→ 1×1 conv\nfused skip  C ch", C_CACF, fs=8.2, bold=True)
arrow(axC, 22.2, 2.95, 23.0, 3.95, c=C_CACF); arrow(axC, 22.2, 5.75, 23.0, 4.7, c=C_CACF)

axC.text(13.0, 0.18,
         "Cost: linear in pixels (C×C attention, not HW×HW)  ·  +0.049% params vs. global cross-fusion  ·  ν = L2 norm over pixels  ·  identities avoid 4 copies of Q:  "
         "(Q⊙P)(K⊙P)ᵀ = Q(K⊙P²)ᵀ,   Σₖ Pₖ⊙(AₖV) = Σₖ Aₖ(V⊙Pₖ)",
         ha="center", fontsize=7.4, color=SOFT)

out = sys.argv[1] if len(sys.argv) > 1 else "figures/fig_architecture"
fig.savefig(out + ".png", dpi=300, facecolor="white")
fig.savefig(out + ".pdf", facecolor="white")
print("ok")
