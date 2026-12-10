"""NePFNet-RT architecture figure (paper style), same layout as draw.py. Network = model/model_rt.py (NePFNetRT):
pixel-unshuffle 2 -> 3x3 conv -> 4-level UNet of residual blocks (2x2 stride-2 conv down, 1x1 conv + pixel-shuffle up,
additive skips, global-pool channel gate at levels 3-4) -> 3x3 conv -> pixel-shuffle 2 -> + input."""
import os
import sys

import cv2
import numpy as np
from matplotlib.patches import Circle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from paperfig import (BLUE, DASHED, GREY, GRN, INK, ORG, PURP, WHITE, arrow, canvas, img,  # noqa: E402
                      plus, polyline, save, shadow_box, text)

# ---------------- data -----------------
rc = cv2.imread(os.path.join(HERE, "img", "result_rt_comparison.png"))[:, :, ::-1]
inp = rc[66:538, 68:588]          # real raw input (2x2 grid, top-left tile)
out = rc[646:1118, 68:588]        # NePFNet-RT-M restored (2x2 grid, bottom-left tile)

X0 = -2.5
fig, ax = canvas(18.0 * (180 - X0) / 180, 7.5, 180, 75)
ax.set_xlim(X0, 180)

L = {1: 42.0, 2: 31.5, 3: 21.0, 4: 10.5}
BH = 7.0


def stage(x, w, lvl, title, sub, col=PURP):
    shadow_box(ax, x, L[lvl] - BH / 2, w, BH, col, r=1.1)
    text(ax, x + w / 2, L[lvl] + 1.45, title, fs=15)
    text(ax, x + w / 2, L[lvl] - 1.75, sub, fs=13)
    return x, x + w


def times(x, y, r=1.4, z=7):
    ax.add_patch(Circle((x, y), r, fc="white", ec=INK, lw=1.5, zorder=z))
    text(ax, x, y - 0.05, r"$\times$", fs=14, zorder=z + 1)


# main grey panel
shadow_box(ax, 20, 4.0, 136.5, 45.5, GREY, r=1.4, z=1)
text(ax, 22.5, 22.3, "NePFNet-RT", fs=19, ha="left")

# ---------------- encoder -----------------
un = stage(21.5, 9.5, 1, "Unshuffle", r"$\downarrow\!2,\ 4$ ch", ORG)
hd = stage(32.0, 6.5, 1, "Conv", r"$3{\times}3$", BLUE)
e1 = stage(40.5, 14, 1, "Encoder 1", r"$\mathcal{R}{\times}n_1,\ C_1$")
e2 = stage(47.0, 14, 2, "Encoder 2", r"$\mathcal{R}{\times}n_2,\ C_2$")
e3 = stage(53.5, 14, 3, "Encoder 3", r"$\mathcal{R}_g{\times}n_3,\ C_3$")
md = stage(60.0, 16, 4, "Middle", r"$\mathcal{R}_g{\times}4,\ C_4$")
arrow(ax, (un[1], L[1]), (hd[0], L[1]))
arrow(ax, (hd[1], L[1]), (e1[0], L[1]))
for xa, la, lb in [(51.0, 1, 2), (57.5, 2, 3), (64.0, 3, 4)]:
    arrow(ax, (xa, L[la] - BH / 2), (xa, L[lb] + BH / 2))
    text(ax, xa + 0.6, (L[la] + L[lb]) / 2, r"$\downarrow\!2$", fs=13, ha="left")

# ---------------- decoder (skip = add) -----------------
# up path: the deeper stage rises (x2) into a sum node that also takes the encoder skip
P3, P2, P1 = 72.0, 84.0, 96.0
d3 = stage(76.0, 14, 3, "Decoder 3", r"$\mathcal{R}_g{\times}n_3,\ C_3$")
d2 = stage(88.0, 14, 2, "Decoder 2", r"$\mathcal{R}{\times}n_2,\ C_2$")
d1 = stage(100.0, 14, 1, "Decoder 1", r"$\mathcal{R}{\times}n_1,\ C_1$")
for px, lvl, enc, dec, below in [(P3, 3, e3, d3, L[4] + BH / 2), (P2, 2, e2, d2, L[3] + BH / 2),
                                 (P1, 1, e1, d1, L[2] + BH / 2)]:
    plus(ax, px, L[lvl], r=1.4)
    arrow(ax, (enc[1], L[lvl]), (px - 1.4, L[lvl]))
    arrow(ax, (px + 1.4, L[lvl]), (dec[0], L[lvl]))
    arrow(ax, (px, below), (px, L[lvl] - 1.4))
    text(ax, px + 0.6, (below + L[lvl] - 1.4) / 2, r"$\uparrow\!2$", fs=13, ha="left")
text(ax, 72.0, L[1] + 1.5, "skip (add)", fs=13, style="italic", color="#444444")

# ---------------- output -----------------
tl = stage(117.0, 9.0, 1, "Conv", r"$3{\times}3,\ 4$ ch", BLUE)
sh = stage(129.0, 9.0, 1, "Shuffle", r"$\uparrow\!2,\ 1$ ch", ORG)
arrow(ax, (d1[1], L[1]), (tl[0], L[1]))
arrow(ax, (tl[1], L[1]), (sh[0], L[1]))
plus(ax, 150.0, L[1], r=1.5)
arrow(ax, (sh[1], L[1]), (148.5, L[1]))

# legend (bottom-right, below decoder 1)
leg = [r"$\downarrow\!2$: $2{\times}2$ conv, stride 2",
       r"$\uparrow\!2$: $1{\times}1$ conv + pixel-shuffle",
       r"$\mathcal{R}$: residual block, $\mathcal{R}_g$: + channel gate",
       r"RT-M: $C=(48,96,192,384)$, $n=(2,2,2)$",
       r"RT-S: $C=(32,64,128,256)$, $n=(1,2,2)$"]
for i, s in enumerate(leg):
    text(ax, 106.0, 30.6 - 3.05 * i, s, fs=13, ha="left")

# ---------------- residual block inset -----------------
shadow_box(ax, 20, 51.5, 136.5, 22.5, WHITE, r=1.4, z=1)
TDX = 12.73                                  # centres the inset contents in the box
YC, YG, YR = 65.0, 56.6, 71.6
text(ax, 31.0 + TDX, 66.2, "Residual", fs=16)
text(ax, 31.0 + TDX, 62.4, r"Block $\mathcal{R}$ / $\mathcal{R}_g$", fs=16)
xh = 44.0 + TDX
c1, rl, c2 = (48.0 + TDX, 9.0), (60.0 + TDX, 7.0), (70.0 + TDX, 9.0)
tx, px_ = 113.0 + TDX, 120.0 + TDX
text(ax, xh, YC, r"$h$", fs=16)
arrow(ax, (xh + 1.2, YC), (c1[0], YC))
shadow_box(ax, c1[0], YC - 2.5, c1[1], 5.0, BLUE, r=0.7, z=3)
text(ax, c1[0] + c1[1] / 2, YC, r"Conv $3{\times}3$", fs=13)
arrow(ax, (c1[0] + c1[1], YC), (rl[0], YC))
shadow_box(ax, rl[0], YC - 2.5, rl[1], 5.0, GRN, r=0.7, z=3)
text(ax, rl[0] + rl[1] / 2, YC, "ReLU", fs=13)
arrow(ax, (rl[0] + rl[1], YC), (c2[0], YC))
shadow_box(ax, c2[0], YC - 2.5, c2[1], 5.0, BLUE, r=0.7, z=3)
text(ax, c2[0] + c2[1] / 2, YC, r"Conv $3{\times}3$", fs=13)
# channel gate (R_g only), dashed frame
bx = c2[0] + c2[1] + 3.0
shadow_box(ax, bx - 1.5, 52.6, tx + 3.2 - (bx - 1.5), 9.0, ORG, r=0.8, lw=1.3, ls=DASHED, z=2, shadow=False)
text(ax, bx + 1.2, 60.0, r"channel gate ($\mathcal{R}_g$ only)", fs=12, style="italic", color="#8a6100", ha="left")
arrow(ax, (c2[0] + c2[1], YC), (tx - 1.4, YC))
polyline(ax, [(bx, YC), (bx, YG)])
arrow(ax, (bx, YG), (bx + 2.0, YG))
g1, g2, g3 = (bx + 2.0, 6.5), (bx + 11.0, 9.0), (bx + 22.5, 6.0)
for (gx, gw), lab, col in [(g1, "GAP", WHITE), (g2, r"Conv $1{\times}1$", BLUE), (g3, r"$\sigma$", WHITE)]:
    shadow_box(ax, gx, YG - 2.0, gw, 4.0, col, r=0.6, z=3)
    text(ax, gx + gw / 2, YG, lab, fs=13)
arrow(ax, (g1[0] + g1[1], YG), (g2[0], YG))
arrow(ax, (g2[0] + g2[1], YG), (g3[0], YG))
polyline(ax, [(g3[0] + g3[1], YG), (tx, YG)])
arrow(ax, (tx, YG), (tx, YC - 1.4))
times(tx, YC)
plus(ax, px_, YC, r=1.4)
arrow(ax, (tx + 1.4, YC), (px_ - 1.4, YC))
arrow(ax, (px_ + 1.4, YC), (px_ + 3.8, YC))
text(ax, px_ + 5.4, YC, r"$h'$", fs=16)
polyline(ax, [(xh + 2.0, YC), (xh + 2.0, YR), (px_, YR)])
arrow(ax, (px_, YR), (px_, YC + 1.4))

# ---------------- input / output images -----------------
IW, IH = 17.0, 15.4
IX = -1.0
img(ax, inp, IX, L[1] - IH / 2, IW, IH)
text(ax, IX + IW / 2, 56.6, "Raw frame", fs=16)
text(ax, IX + IW / 2, 52.6, r"$x\in[0,1]^{H\times W}$", fs=14)
arrow(ax, (IX + IW, L[1]), (un[0], L[1]))
OX = 161.5
img(ax, out, OX, L[1] - IH / 2, IW, IH)
arrow(ax, (151.5, L[1]), (OX, L[1]))
text(ax, OX + IW / 2, 56.6, "Restored", fs=16)
text(ax, OX + IW / 2, 52.6, r"$\hat{y}\in[0,1]^{H\times W}$", fs=14)
polyline(ax, [(IX + IW / 2, L[1] - IH / 2), (IX + IW / 2, 1.6), (150.0, 1.6), (150.0, L[1] - 6.0)], c="#4d7a3a")
arrow(ax, (150.0, L[1] - 6.0), (150.0, L[1] - 1.5), c="#4d7a3a")
text(ax, 152.6, 20.5, r"global residual $+\,x$", fs=13, rotation=90, style="italic", color="#4d7a3a")

save(fig, os.path.join(HERE, "architecture_rt.png"))
print("ok")
