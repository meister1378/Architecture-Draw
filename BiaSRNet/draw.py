"""Paper-style architecture figure for BIASRNet (model.py / align.py)."""
import os
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from paperfig import *  # noqa: E402,F401,F403

REPO = HERE  # inputs live next to this script (img/, prompts/)
comp = cv2.cvtColor(cv2.imread(os.path.join(REPO, "img", "result_comparison.png")), cv2.COLOR_BGR2RGB)
LR, SR = comp[:, :640], comp[:, 640:]
X0, Y0, CW, CH = 110, 120, 400, 300  # 4:3 crop that avoids the burnt-in labels


def crop(a, dx=0, dy=0):
    return a[Y0 + dy:Y0 + dy + CH, X0 + dx:X0 + dx + CW]


fig, ax = canvas(22.0, 8.8, 220, 88)
Y = 24.0  # main data-flow row

# ---------------------------------------------------------------- left column: input, pre-alignment
TW, TH, OFF = 15.0, 11.25, 0.8
jit = [(-14, 6), (-7, -5), (0, 0), (8, 4), (15, -6)]
text(ax, 13.0, 85.6, "LR burst", fs=19)
for k, (dx, dy) in enumerate(jit):
    img(ax, crop(LR, dx, dy), 2.5 + k * OFF, 71.25 - k * OFF, TW, TH, z=4 + k * 0.2)
text(ax, 13.0, 64.6, r"$I_{c-2},\,\ldots,\,I_{c+2}$", fs=17)
arrow(ax, (13.0, 62.4), (13.0, 57.4))

shadow_box(ax, 3.0, 45.0, 20.0, 12.0, GREY, r=1.2)
# (no snowflake: parameter-free op, not a frozen network)
text(ax, 13.6, 52.6, "Farneback", fs=16)
text(ax, 13.0, 48.6, r"flow warp $\to c$", fs=15)
arrow(ax, (13.0, 45.0), (13.0, 37.4))

for k in range(5):
    img(ax, crop(LR), 2.5 + k * OFF, 21.85 + (4 - k) * OFF - 0.0, TW, TH, z=4 + k * 0.2)
text(ax, 13.0, 14.6, "aligned burst", fs=16)
text(ax, 13.0, 10.4, r"$\tilde{I}\in\mathbb{R}^{N\times H\times W}$", fs=16)
text(ax, 13.0, 6.4, r"$N=5$", fs=15)

# ---------------------------------------------------------------- main panel
shadow_box(ax, 26.0, 2.0, 170.0, 80.0, GREY, r=1.0, lw=1.6, z=1)
text(ax, 193.0, 78.4, "BIASRNet", fs=20, ha="right")

arrow(ax, (21.6, Y), (32.0, Y))
ax.plot([29.0], [Y], "o", ms=5, color=INK, zorder=8)

# long residual lane: center frame -> bicubic x4 -> final sum
LANE = 72.0
polyline(ax, [(29.0, Y), (29.0, LANE)])
arrow(ax, (29.0, LANE), (70.0, LANE))
text(ax, 47.0, 74.6, r"center frame $\tilde{I}_c$", fs=15)
shadow_box(ax, 70.0, 67.5, 19.0, 9.0, GREY, r=1.2)
# (no snowflake: parameter-free op)
text(ax, 80.4, LANE, r"Bicubic $\uparrow\!4$", fs=16)
polyline(ax, [(89.0, LANE), (192.5, LANE)])
text(ax, 151.0, 75.0, r"long residual:  $\hat{I}_c=\mathrm{clamp}(R+\mathrm{Bic}_{\uparrow 4}(\tilde{I}_c))$", fs=16)

# feature extractor (shared over frames)
shadow_box(ax, 32.0, 14.0, 12.0, 20.0, BLUE, r=1.2)
text(ax, 38.0, 29.6, r"Conv", fs=14)
text(ax, 38.0, 24.6, "RRDB", fs=16)
text(ax, 38.0, 19.8, r"$\times 2$", fs=16)
text(ax, 38.0, 10.6, "shared over", fs=13, style="italic")
text(ax, 38.0, 7.4, r"all $N$ frames", fs=13, style="italic")
arrow(ax, (44.0, Y), (48.4, Y))

# feature pyramids: neighbour (blue) / reference (orange)
LV = {1: (Y, 4.0), 2: (36.0, 3.2), 3: (48.0, 2.4)}
CN, CR = 50.5, 56.5
for l, (yy, s) in LV.items():
    token(ax, CN - s / 2, yy - s / 2, s, BLUE)
    token(ax, CR - s / 2, yy - s / 2, s, ORG)
text(ax, CN, 52.6, r"$F_i^{\ell}$", fs=17)
text(ax, CR, 52.6, r"$F_c^{\ell}$", fs=17)
text(ax, 47.0, 30.0, r"$\downarrow\!2$", fs=14)
text(ax, 47.0, 42.0, r"$\downarrow\!2$", fs=14)

# ---------------------------------------------------------------- PCD alignment
shadow_box(ax, 63.0, 11.0, 47.0, 49.0, PURP, r=1.6)
text(ax, 86.5, 56.2, "PCD Alignment", fs=18)
text(ax, 104.8, 13.6, r"$\times(N\!-\!1)$", fs=16)
BX, BW, BH = 70.0, 15.0, 7.0
for l, (yy, s) in LV.items():
    arrow(ax, (CR + s / 2, yy), (BX, yy))
    text(ax, 66.6, yy + 2.0, r"$L_{%d}$" % l, fs=14)
    shadow_box(ax, BX, yy - BH / 2, BW, BH, WHITE, r=0.8, z=3)
    text(ax, BX + BW / 2, yy + 1.3, "offset + DConv", fs=13)
    text(ax, BX + BW / 2, yy - 1.7, r"$\Delta p^{(%d)}$" % l, fs=13)
for ya, yb in [(48.0, 36.0), (36.0, Y)]:
    arrow(ax, (BX + 9.5, ya - BH / 2), (BX + 9.5, yb + BH / 2))
    text(ax, BX + 12.0, (ya + yb) / 2, r"$\uparrow\!2$", fs=13)
CX = 90.0
arrow(ax, (BX + BW, Y), (CX, Y))
shadow_box(ax, CX, Y - BH / 2, BW, BH, WHITE, r=0.8, z=3)
text(ax, CX + BW / 2, Y + 1.3, "cascade", fs=13)
text(ax, CX + BW / 2, Y - 1.7, r"DConv", fs=13)
# reference L1 -> cascade, and centre-frame identity bypass
JY, BYP = 15.5, 6.5
polyline(ax, [(CR, Y - 2.0), (CR, BYP)])
ax.plot([CR], [JY], "o", ms=5, color=INK, zorder=8)
polyline(ax, [(CR, JY), (CX + 9.5, JY)])
arrow(ax, (CX + 9.5, JY), (CX + 9.5, Y - BH / 2))
text(ax, CX + 5.0, JY + 2.0, r"$F_c^{1}$", fs=14)

# ---------------------------------------------------------------- fusion
CC, TS = 115.0, 3.0
ys = [Y + 6.6 - k * 3.6 for k in range(5)]
for k, yy in enumerate(ys):
    token(ax, CC - TS / 2, yy - TS / 2, TS, ORG if k == 4 else PURP)
text(ax, CC, 35.4, "concat", fs=13)
arrow(ax, (CX + BW, Y), (CC - TS / 2, Y))
text(ax, 107.6, 26.2, r"$\bar{F}_i$", fs=15)
polyline(ax, [(CR, BYP), (CC, BYP)])
arrow(ax, (CC, BYP), (CC, ys[4] - TS / 2))
text(ax, 86.5, 8.6, r"center frame ($i=c$): identity", fs=13, style="italic")

shadow_box(ax, 119.5, 16.0, 10.5, 16.0, YEL, r=1.2)
text(ax, 124.75, 27.0, "Fusion", fs=15)
text(ax, 124.75, 22.6, r"Conv", fs=13)
text(ax, 124.75, 19.4, r"$1{\times}1$", fs=13)
text(ax, 124.75, 12.6, r"$NC\!\to\!C$", fs=13)
arrow(ax, (CC + TS / 2, Y), (119.5, Y))

# ---------------------------------------------------------------- RRDB body with residual
arrow(ax, (130.0, Y), (136.0, Y))
ax.plot([132.8], [Y], "o", ms=5, color=INK, zorder=8)
text(ax, 132.8, 26.4, r"$F_0$", fs=14)
shadow_box(ax, 136.0, 13.0, 19.0, 22.0, BLUE, r=1.4)
text(ax, 145.5, 29.4, "RRDB", fs=17)
text(ax, 145.5, 24.4, r"$\times 10$", fs=16)
text(ax, 145.5, 18.0, r"Conv $3{\times}3$", fs=14)
SK = 9.0
polyline(ax, [(132.8, Y), (132.8, SK), (159.0, SK)])
arrow(ax, (159.0, SK), (159.0, Y - 1.4))
arrow(ax, (155.0, Y), (157.6, Y))
plus(ax, 159.0, Y, r=1.4)

# RRDB zoom-in
IX, IY, IW, IH = 118.0, 43.0, 74.0, 22.5
shadow_box(ax, IX, IY, IW, IH, WHITE, r=1.2, z=2)
for xx in (136.0, 155.0):
    polyline(ax, [(xx, 35.0), (IX + (xx - 136.0) / 19.0 * IW, IY)], c="#888888", lw=1.1, ls=DASHED, z=1.5)
text(ax, IX + 2.0, IY + IH - 2.6, "RRDB", fs=15, ha="left", style="italic")
RY = IY + 13.0
text(ax, IX + 4.0, RY, r"$x$", fs=16)
xs = [IX + 7.5, IX + 21.0, IX + 34.5]
arrow(ax, (IX + 5.4, RY), (xs[0], RY))
for k, xx in enumerate(xs):
    shadow_box(ax, xx, RY - 3.0, 10.0, 6.0, BLUE, r=0.8, z=3)
    text(ax, xx + 5.0, RY, "RDB", fs=14)
    if k < 2:
        arrow(ax, (xx + 10.0, RY), (xs[k + 1], RY))
text(ax, IX + 51.0, RY + 1.8, r"$\times 0.2$", fs=14)
arrow(ax, (xs[2] + 10.0, RY), (IX + 57.6, RY))
plus(ax, IX + 59.0, RY, r=1.4)
arrow(ax, (IX + 60.4, RY), (IX + 65.0, RY))
text(ax, IX + 67.5, RY, r"$y$", fs=16)
polyline(ax, [(IX + 6.2, RY), (IX + 6.2, RY - 5.2), (IX + 59.0, RY - 5.2)])
ax.plot([IX + 6.2], [RY], "o", ms=5, color=INK, zorder=8)
arrow(ax, (IX + 59.0, RY - 5.2), (IX + 59.0, RY - 1.4))
text(ax, IX + IW / 2, IY + 3.0,
     r"RDB: 5 densely connected $3{\times}3$ convs (growth 32),  $h_0+0.2\,h_5$", fs=14)

# ---------------------------------------------------------------- upsampler + head
arrow(ax, (160.4, Y), (164.0, Y))
trapezoid(ax, 164.0, 13.0, 12.0, 22.0, GRN, narrow_right=False)
text(ax, 170.3, 28.0, "Pixel", fs=14)
text(ax, 170.3, 24.6, "Shuffle", fs=14)
text(ax, 170.3, 19.8, r"$\uparrow\!2\ \times 2$", fs=15)
arrow(ax, (176.0, Y), (179.4, Y))
shadow_box(ax, 179.4, 16.5, 8.4, 15.0, GRN, r=1.0)
text(ax, 183.6, 28.4, "Conv", fs=13)
text(ax, 183.6, 24.0, "LReLU", fs=13)
text(ax, 183.6, 19.6, "Conv", fs=13)
arrow(ax, (187.8, Y), (191.1, Y))
text(ax, 189.4, 26.0, r"$R$", fs=15)
arrow(ax, (192.5, LANE), (192.5, Y + 1.4))
plus(ax, 192.5, Y, r=1.4)

# ---------------------------------------------------------------- output
arrow(ax, (193.9, Y), (200.0, Y))
img(ax, crop(SR), 200.5, Y - 6.75, 18.0, 13.5)
text(ax, 209.5, 34.0, "HR output", fs=18)
text(ax, 209.5, 12.6, r"$\hat{I}_c\in\mathbb{R}^{4H\times 4W}$", fs=16)

save(fig, os.path.join(HERE, "architecture.png"))
