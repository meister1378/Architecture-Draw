"""Paper-style architecture figure for PAFuNet (model.py / phase_align.py).

Faithful to the code:
  * raw, unaligned LR burst (N = 9), no classical pre-alignment
  * PhaseAlign (no learned weights): per neighbour, overlapping T x T tiles (stride S), Hann window,
    normalized cross-power spectrum F_i F_c^* / |.| with a Gaussian low-pass, irfft2 -> correlation
    surface; argmax + 3-point Gaussian fit -> sub-pixel shift, peak height -> confidence;
    confidence-weighted 3x3 smoothing; coarse-to-fine T/S = 64/16 -> 32/8 -> 16/4, flows accumulate,
    one bilinear grid_sample warp per level
  * shared stem on [W_i, C_i] (2 -> 48 ch, Conv-LReLU x2), batched over all N frames
  * concat N x 48 -> Conv 1x1 -> 96 ch, LReLU = F0
  * 24 ResBlocks (Conv-LReLU-Conv + identity) + Conv 3x3, global residual
  * head: Conv -> PixelShuffle x2 -> LReLU -> Conv -> PixelShuffle x2 -> LReLU -> Conv (16 -> 1) = R
  * output = clamp(R + Bicubic x4(I_c))
  * training only: PatchGAN + face-crop / vehicle-crop discriminators (RoIAlign), VGG19 perceptual, L1
Thumbnails in img/ are real tensors of the trained model (make_arch_inputs.py).
"""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from paperfig import *  # noqa: E402,F401,F403

IMG = os.path.join(HERE, "img")


def load(name, cmap=None):
    a = cv2.imread(os.path.join(IMG, name), cv2.IMREAD_GRAYSCALE)
    if cmap is not None:
        return cv2.cvtColor(cv2.applyColorMap(a, cmap), cv2.COLOR_BGR2RGB)
    return np.repeat(a[..., None], 3, axis=2)


LRS = [load(f"lr_{k}.png") for k in range(9)]
WARP, CONF = load("warped.png"), load("conf.png")
CORR = load("corr.png", cv2.COLORMAP_INFERNO)
TREF, TNBR = load("tile_ref.png"), load("tile_nbr.png")
# README result image (img/result_comparison.png, 3x2 tiles of 1024x768): tile 0 = LR input, tile 4 = PAFuNet
comp = cv2.cvtColor(cv2.imread(os.path.join(IMG, "result_comparison.png")), cv2.COLOR_BGR2RGB)
TW_, TH_, G_ = 1024, 768, 6


def tile(i):
    c, r = i % 3, i // 3
    return comp[r * (TH_ + G_):r * (TH_ + G_) + TH_, c * (TW_ + G_):c * (TW_ + G_) + TW_]


OUT = tile(4)[112:712, 112:912]          # 4:3 crop below the burnt-in label


def crop(a):
    """LR-scale zoom window (48x64) -> same 4:3 region as OUT (x16 scale)."""
    return cv2.resize(a[7:45, 7:57], (400, 300), interpolation=cv2.INTER_NEAREST)


fig, ax = canvas(22.0, 8.8, 220, 88)
Y = 24.0  # main data-flow row

# ---------------------------------------------------------------- input
TW, TH, OFF = 15.0, 11.25, 0.55
text(ax, 12.6, 37.0, "LR burst", fs=19)
for k in range(9):
    img(ax, crop(LRS[k]), 2.5 + k * OFF, Y - 5.6 + (8 - k) * OFF, TW, TH, z=4 + k * 0.2)
text(ax, 12.6, 13.0, r"$I_{c-4},\,\ldots,\,I_{c+4}$", fs=17)
text(ax, 12.6, 8.8, r"$N=9$, raw (unaligned)", fs=15)
text(ax, 12.6, 5.0, "no pre-alignment", fs=13, style="italic")

# ---------------------------------------------------------------- main panel
shadow_box(ax, 26.0, 2.0, 170.0, 80.0, GREY, r=1.0, lw=1.6, z=1)
text(ax, 193.0, 78.4, "PAFuNet", fs=20, ha="right")
arrow(ax, (21.0, Y), (33.4, Y))
ax.plot([29.0], [Y], "o", ms=5, color=INK, zorder=8)

LANE = 74.0
polyline(ax, [(29.0, Y), (29.0, LANE)])
arrow(ax, (29.0, LANE), (40.0, LANE))
text(ax, 34.6, 76.4, r"$I_c$", fs=15)
shadow_box(ax, 40.0, 69.5, 19.0, 9.0, GREY, r=1.2)
text(ax, 49.5, LANE, r"Bicubic $\uparrow\!4$", fs=16)
polyline(ax, [(59.0, LANE), (192.5, LANE)])
text(ax, 128.0, 77.0, r"long residual:  $\hat{I}_c=\mathrm{clamp}(R+\mathrm{Bic}_{\uparrow 4}(I_c))$", fs=16)

# ---------------------------------------------------------------- PhaseAlign
PX, PY, PW, PH = 33.5, 6.0, 63.0, 58.0
shadow_box(ax, PX, PY, PW, PH, ORG, r=1.6)
text(ax, PX + PW / 2, PY + PH - 3.6, "PhaseAlign", fs=18)
text(ax, PX + PW / 2, PY + PH - 7.4, "FFT phase correlation  ·  no learned weights", fs=13, style="italic")
text(ax, PX + PW - 1.6, PY + 2.6, r"$\times(N\!-\!1)$, batched", fs=15, ha="right")

# tiles of centre and neighbour
RY = 44.0
img(ax, TREF, 36.0, RY + 0.6, 6.0, 6.0)
img(ax, TNBR, 36.0, RY - 7.4, 6.0, 6.0)
text(ax, 39.0, RY + 8.6, r"$I_c$ tile", fs=13)
text(ax, 39.0, RY - 9.6, r"$I_i$ tile", fs=13)
arrow(ax, (42.4, RY + 3.6), (45.6, RY + 0.8))
arrow(ax, (42.4, RY - 4.4), (45.6, RY - 1.6))
shadow_box(ax, 45.8, RY - 5.0, 21.5, 10.0, WHITE, r=0.8, z=3)
text(ax, 56.55, RY + 2.0, r"Hann, $\mathcal{F}$", fs=14)
text(ax, 56.55, RY - 2.0, r"$\frac{F_i F_c^{*}}{|F_i F_c^{*}|}\cdot G_{\rm lp}$", fs=15)
arrow(ax, (67.3, RY), (70.4, RY))
text(ax, 68.9, RY + 2.6, r"$\mathcal{F}^{-1}$", fs=13)
img(ax, CORR, 70.6, RY - 5.0, 10.0, 10.0)
text(ax, 75.6, RY - 7.2, "correlation", fs=12)
arrow(ax, (81.0, RY), (84.0, RY))
shadow_box(ax, 84.2, RY - 5.0, 10.8, 10.0, WHITE, r=0.8, z=3)
text(ax, 89.6, RY + 2.2, r"peak$\to\Delta p$", fs=13)
text(ax, 89.6, RY - 1.0, "height", fs=12)
text(ax, 89.6, RY - 3.4, r"$\to C_i$", fs=13)

# coarse-to-fine levels
LY = 22.0
text(ax, 36.0, LY + 7.6, "coarse-to-fine", fs=13, ha="left", style="italic")
lv = [("64", "16"), ("32", "8"), ("16", "4")]
for j, (T, S) in enumerate(lv):
    bx = 36.0 + j * 14.0
    shadow_box(ax, bx, LY - 4.0, 11.0, 8.0, WHITE, r=0.8, z=3)
    text(ax, bx + 5.5, LY + 1.4, r"$T{=}%s$" % T, fs=13)
    text(ax, bx + 5.5, LY - 1.8, r"$S{=}%s$" % S, fs=13)
    if j < 2:
        arrow(ax, (bx + 11.0, LY), (bx + 14.0, LY))
text(ax, 50.5, LY - 7.0, r"$\Delta p\leftarrow\Delta p+\delta_\ell$,  re-warp $I_i$ per level", fs=13)
polyline(ax, [(89.6, RY - 5.0), (89.6, 33.0), (41.5, 33.0)], c="#8a6d3b", lw=1.3, ls=DASHED)
arrow(ax, (41.5, 33.0), (41.5, LY + 4.05), c="#8a6d3b", lw=1.3, ms=12)
text(ax, 66.0, 34.8, "per tile, all levels", fs=12, color="#8a6d3b")
arrow(ax, (75.0, LY), (82.0, LY))
shadow_box(ax, 82.2, LY - 4.0, 12.6, 8.0, WHITE, r=0.8, z=3)
text(ax, 88.5, LY + 1.4, "bilinear", fs=13)
text(ax, 88.5, LY - 1.8, "warp", fs=13)

# outputs of PhaseAlign
arrow(ax, (94.8, LY + 1.0), (98.6, 30.0))
img(ax, crop(WARP), 98.8, 27.0, 11.0, 8.25)
img(ax, crop(CONF), 98.8, 9.0, 11.0, 8.25)
text(ax, 104.3, 38.0, r"$W_i$", fs=16)
text(ax, 104.3, 20.0, r"$C_i$", fs=16)
polyline(ax, [(69.5, LY - 4.0), (69.5, 11.6), (98.6, 11.6)], c=INK, lw=1.4)
text(ax, 84.0, 13.7, r"$C_i$ of finest level", fs=12, style="italic")

# ---------------------------------------------------------------- stem / fusion
arrow(ax, (109.8, 31.1), (113.4, Y + 1.0))
arrow(ax, (109.8, 13.1), (113.4, Y - 1.0))
shadow_box(ax, 113.6, 13.0, 10.5, 22.0, BLUE, r=1.2)
text(ax, 118.85, 29.6, "Stem", fs=15)
text(ax, 118.85, 25.0, r"Conv", fs=13)
text(ax, 118.85, 21.8, r"LReLU", fs=13)
text(ax, 118.85, 18.0, r"$\times 2$", fs=14)
text(ax, 118.85, 9.6, r"$[W_i,C_i]$: 2$\to$48", fs=12)
text(ax, 118.85, 6.4, "shared, all N", fs=12, style="italic")
CC, TS = 128.0, 2.2
ys = [Y + 8.8 - k * 2.2 for k in range(9)]
for k, yy in enumerate(ys):
    token(ax, CC - TS / 2, yy - TS / 2, TS, ORG if k == 4 else BLUE)
text(ax, CC, 36.4, "concat", fs=13)
arrow(ax, (124.1, Y), (CC - TS / 2, Y))
shadow_box(ax, 131.0, 15.0, 9.0, 18.0, YEL, r=1.2)
text(ax, 135.5, 28.0, "Fusion", fs=14)
text(ax, 135.5, 23.6, r"Conv", fs=13)
text(ax, 135.5, 20.4, r"$1{\times}1$", fs=13)
text(ax, 135.5, 11.4, r"$9{\cdot}48\!\to\!96$", fs=13)
arrow(ax, (CC + TS / 2, Y), (131.0, Y))

# ---------------------------------------------------------------- body with global residual
arrow(ax, (140.0, Y), (145.6, Y))
ax.plot([142.4], [Y], "o", ms=5, color=INK, zorder=8)
text(ax, 142.4, 26.4, r"$F_0$", fs=14)
shadow_box(ax, 145.6, 13.0, 15.0, 22.0, BLUE, r=1.4)
text(ax, 153.1, 29.4, "ResBlock", fs=16)
text(ax, 153.1, 24.4, r"$\times 24$", fs=16)
text(ax, 153.1, 18.0, r"Conv $3{\times}3$", fs=13)
SK = 9.0
polyline(ax, [(142.4, Y), (142.4, SK), (164.0, SK)])
arrow(ax, (164.0, SK), (164.0, Y - 1.4))
arrow(ax, (160.6, Y), (162.6, Y))
plus(ax, 164.0, Y, r=1.4)
text(ax, 153.1, 6.6, r"96 ch at LR $H{\times}W$", fs=12, style="italic")

# ResBlock zoom-in
IX, IY, IW, IH = 113.0, 44.0, 44.0, 20.0
shadow_box(ax, IX, IY, IW, IH, WHITE, r=1.2, z=2)
for xx in (145.6, 160.6):
    polyline(ax, [(xx, 35.0), (IX + (xx - 145.6) / 15.0 * IW, IY)], c="#888888", lw=1.1, ls=DASHED, z=1.5)
text(ax, IX + 2.0, IY + IH - 2.6, "ResBlock", fs=15, ha="left", style="italic")
QY = IY + 9.0
text(ax, IX + 3.0, QY, r"$x$", fs=16)
arrow(ax, (IX + 4.6, QY), (IX + 7.6, QY))
shadow_box(ax, IX + 7.6, QY - 2.8, 8.0, 5.6, BLUE, r=0.7, z=3)
text(ax, IX + 11.6, QY, "Conv", fs=13)
arrow(ax, (IX + 15.6, QY), (IX + 18.0, QY))
shadow_box(ax, IX + 18.0, QY - 2.8, 9.0, 5.6, WHITE, r=0.7, z=3)
text(ax, IX + 22.5, QY, "LReLU", fs=13)
arrow(ax, (IX + 27.0, QY), (IX + 29.4, QY))
shadow_box(ax, IX + 29.4, QY - 2.8, 8.0, 5.6, BLUE, r=0.7, z=3)
text(ax, IX + 33.4, QY, "Conv", fs=13)
arrow(ax, (IX + 37.4, QY), (IX + 38.6, QY))
plus(ax, IX + 40.0, QY, r=1.3)
polyline(ax, [(IX + 6.0, QY), (IX + 6.0, QY - 5.4), (IX + 40.0, QY - 5.4)])
ax.plot([IX + 6.0], [QY], "o", ms=5, color=INK, zorder=8)
arrow(ax, (IX + 40.0, QY - 5.4), (IX + 40.0, QY - 1.3))
text(ax, IX + 40.0, QY + 4.0, r"$y$", fs=15)

# training-only box
GX, GY, GW, GH = 159.0, 44.0, 31.0, 24.0
shadow_box(ax, GX, GY, GW, GH, PINK, r=1.2, ls=DASHED, z=2, shadow=False)
text(ax, GX + GW / 2, GY + GH - 3.0, "training only", fs=15, style="italic")
text(ax, GX + GW / 2, GY + GH - 7.6, r"$\mathcal{L}_1+\mathcal{L}_{\rm VGG}+0.1\,\mathcal{L}_{\rm GAN}$", fs=14)
text(ax, GX + GW / 2, GY + GH - 12.0, "PatchGAN on full patch", fs=13)
text(ax, GX + GW / 2, GY + GH - 15.6, "+ face-crop / vehicle-crop D", fs=13)
text(ax, GX + GW / 2, GY + GH - 19.2, "(RoIAlign on detected boxes)", fs=12, style="italic")
text(ax, GX + GW / 2, GY - 2.6, "inference = plain network", fs=12, style="italic")

# ---------------------------------------------------------------- head
arrow(ax, (165.4, Y), (168.0, Y))
trapezoid(ax, 168.0, 13.0, 12.0, 22.0, GRN, narrow_right=False)
text(ax, 174.3, 28.0, "Pixel", fs=14)
text(ax, 174.3, 24.6, "Shuffle", fs=14)
text(ax, 174.3, 19.8, r"$\uparrow\!2\ \times 2$", fs=15)
arrow(ax, (180.0, Y), (182.4, Y))
shadow_box(ax, 182.4, 18.5, 6.6, 11.0, GRN, r=1.0)
text(ax, 185.7, 25.6, "Conv", fs=12)
text(ax, 185.7, 22.2, r"$\!\to\!1$", fs=12)
arrow(ax, (189.0, Y), (191.1, Y))
text(ax, 190.0, 26.2, r"$R$", fs=15)
arrow(ax, (192.5, LANE), (192.5, Y + 1.4))
plus(ax, 192.5, Y, r=1.4)

# ---------------------------------------------------------------- output
arrow(ax, (193.9, Y), (200.0, Y))
img(ax, OUT, 200.5, Y - 6.75, 18.0, 13.5)
text(ax, 209.5, 34.0, "HR output", fs=18)
text(ax, 209.5, 12.6, r"$\hat{I}_c\in\mathbb{R}^{4H\times 4W}$", fs=16)

save(fig, os.path.join(HERE, "architecture.png"))
