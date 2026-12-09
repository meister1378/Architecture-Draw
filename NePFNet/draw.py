"""NePFNet architecture figure (paper style). Same network as UPFN (model/model.py, Restormer_PPFN) + infer/infer.py:
dim C=24, num_blocks=[2,3,3,4], num_refinement_blocks=2, 4 prompt extractors, 6 FiLM points, global residual."""
import os
import sys

import cv2
import numpy as np
from matplotlib.patches import Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from paperfig import (BLUE, DASHED, GREY, GRN, ORG, PINK, PURP, WHITE, YEL, arrow, canvas, img,  # noqa: E402
                      plus, polyline, save, shadow_box, snow, text, token, trapezoid)

REPO = HERE  # inputs live next to this script (img/, prompts/)
FILM_C = "#d79b00"

# ---------------- data -----------------
rc = cv2.imread(os.path.join(REPO, "img", "result_comparison.png"))[:, :, ::-1]
inp = rc[66:538, 68:588]          # real raw input (2x2 grid, top-left tile)
out = rc[646:1118, 68:588]        # NePFNet restored (2x2 grid, bottom-left tile)
tp = np.load(os.path.join(REPO, "prompts", "type7.npy"))[2]  # type prompt used by infer.py ('noise')

X0 = -2.5                                   # extra left margin: input frame sits further from the panel
fig, ax = canvas(18.0 * (180 - X0) / 180, 7.5, 180, 75)
ax.set_xlim(X0, 180)

# ---------------- geometry -----------------
L = {1: 42.0, 2: 31.5, 3: 21.0, 4: 10.5}   # level centre lines
BH = 7.0                                    # stage box height


def stage(x, w, lvl, title, sub, col=PURP):
    y = L[lvl] - BH / 2
    shadow_box(ax, x, y, w, BH, col, r=1.1)
    text(ax, x + w / 2, L[lvl] + 1.45, title, fs=15)
    text(ax, x + w / 2, L[lvl] - 1.75, sub, fs=13)
    return x, x + w


def film(cx, lvl, k):
    w, h = 5.0, 4.0
    shadow_box(ax, cx - w / 2, L[lvl] - h / 2, w, h, ORG, r=0.8, z=4)
    text(ax, cx, L[lvl], r"$F_{%d}$" % k, fs=14, zorder=8)
    return cx - w / 2, cx + w / 2


# main grey panel (whole network)
shadow_box(ax, 20, 4.0, 136.5, 45.5, GREY, r=1.4, z=1)
text(ax, 22.5, 22.3, "NePFNet", fs=19, ha="left")

# ---------------- encoder -----------------
e0 = stage(22.0, 6.5, 1, "Conv", r"$3{\times}3$", BLUE)
e1 = stage(30.5, 14, 1, "Encoder 1", r"$\mathcal{B}{\times}2,\ C$")
e2 = stage(37.0, 14, 2, "Encoder 2", r"$\mathcal{B}{\times}3,\ 2C$")
e3 = stage(43.5, 14, 3, "Encoder 3", r"$\mathcal{B}{\times}3,\ 4C$")
lat = stage(50.0, 16, 4, "Latent", r"$\mathcal{B}{\times}4,\ 8C$")
arrow(ax, (e0[1], L[1]), (e1[0], L[1]))
for xa, la, lb in [(41.0, 1, 2), (47.5, 2, 3), (54.0, 3, 4)]:
    arrow(ax, (xa, L[la] - BH / 2), (xa, L[lb] + BH / 2))
    text(ax, xa + 0.6, (L[la] + L[lb]) / 2, r"$\downarrow\!2$", fs=13, ha="left")

# ---------------- decoder -----------------
f1 = film(70.0, 4, 1)
d3 = stage(64.0, 14, 3, "Decoder 3", r"$\mathcal{B}{\times}3,\ 4C$")
f2 = film(82.0, 3, 2)
d2 = stage(76.0, 14, 2, "Decoder 2", r"$\mathcal{B}{\times}3,\ 2C$")
f3 = film(94.0, 2, 3)
d1 = stage(88.0, 14, 1, "Decoder 1", r"$\mathcal{B}{\times}2,\ 2C$")
f4 = film(106.5, 1, 4)
ref = stage(111.0, 14, 1, "Refinement", r"$\mathcal{B}{\times}2,\ 2C$")
f5 = film(129.5, 1, 5)
co = stage(134.0, 6, 1, "Conv", r"$3{\times}3$", BLUE)
f6 = film(144.5, 1, 6)

arrow(ax, (lat[1], L[4]), (f1[0], L[4]))
arrow(ax, (d3[1], L[3]), (f2[0], L[3]))
arrow(ax, (d2[1], L[2]), (f3[0], L[2]))
arrow(ax, (d1[1], L[1]), (f4[0], L[1]))
arrow(ax, (f4[1], L[1]), (ref[0], L[1]))
arrow(ax, (ref[1], L[1]), (f5[0], L[1]))
arrow(ax, (f5[1], L[1]), (co[0], L[1]))
arrow(ax, (co[1], L[1]), (f6[0], L[1]))
for xa, la, lb in [(70.0, 4, 3), (82.0, 3, 2), (94.0, 2, 1)]:
    arrow(ax, (xa, L[la] + 2.0), (xa, L[lb] - BH / 2))
    text(ax, xa + 0.6, (L[la] + 2.0 + L[lb] - BH / 2) / 2, r"$\uparrow\!2$", fs=13, ha="left")

# skip connections (concat)
arrow(ax, (e1[1], L[1]), (d1[0], L[1]))
arrow(ax, (e2[1], L[2]), (d2[0], L[2]))
arrow(ax, (e3[1], L[3]), (d3[0], L[3]))
text(ax, 66.0, L[1] + 1.5, "concat", fs=13, style="italic", color="#444444")

# legend (bottom-left empty corner of the U)
leg = [r"$\downarrow\!2\,/\uparrow\!2$: conv + pixel-(un)shuffle",
       r"skip: concat ($+1{\times}1$ conv, $\ell{=}2,3$)",
       r"$F_k$:  $h \leftarrow (1+\gamma_k)\odot h + \beta_k$",
       r"$C = 24$,   $\pi =(1,2,3,3,3,4)$"]
for i, s in enumerate(leg):
    text(ax, 22.5, 15.6 - 3.05 * i, s, fs=13, ha="left")

# ---------------- prompt fusion (inside panel, bottom-right) -----------------
shadow_box(ax, 101.0, 5.0, 46.5, 32.0, GRN, r=1.2, z=2)
# L-shaped FiLM head strip: top bar feeds F4-F6 upward, left bar feeds F1-F3 leftward
Lpts = [(102.0, 6.0), (105.0, 6.0), (105.0, 32.0), (146.5, 32.0), (146.5, 36.0), (102.0, 36.0)]
ax.add_patch(Polygon([(px + 0.4, py - 0.4) for px, py in Lpts], closed=True, fc="#000000", ec="none",
                     alpha=0.13, zorder=3.5))
ax.add_patch(Polygon(Lpts, closed=True, fc=ORG[0], ec=ORG[1], lw=1.5, zorder=4))
text(ax, 126.5, 34.0, r"FiLM heads  $(\gamma_k,\beta_k) = W_k\,z_{\pi(k)}$", fs=13.5, zorder=8)
# dashed feeds
for cx in (106.5, 129.5, 144.5):
    arrow(ax, (cx, 36.0), (cx, L[1] - 2.0), c=FILM_C, ls=DASHED, lw=1.6)
for f, lvl in ((f1, 4), (f2, 3), (f3, 2)):
    arrow(ax, (102.0, L[lvl]), (f[1], L[lvl]), c=FILM_C, ls=DASHED, lw=1.6)

# prompt extractor E_k (x4) : conv on p_t + MLP on p_s
trapezoid(ax, 117.0, 10.0, 12.5, 19.0, BLUE, narrow_right=False, z=4)
text(ax, 123.6, 21.6, r"$E_k$", fs=17)
text(ax, 123.6, 18.2, r"$k{=}1..4$", fs=13)
# z tokens
shadow_box(ax, 107.6, 11.9, 5.4, 16.8, WHITE, r=0.6, lw=1.1, z=3, shadow=False)
for i, col in enumerate([GRN, BLUE, PURP, ORG]):
    token(ax, 108.8, 24.8 - 3.9 * i, 3.0, col, txt=r"$z_{%d}$" % (i + 1), fs=13)
arrow(ax, (117.0, 20.3), (113.0, 20.3))
arrow(ax, (107.6, 20.3), (105.0, 20.3))
# prompts
img(ax, np.dstack([tp] * 3), 135.5, 19.5, 8.5, 8.5)
text(ax, 139.75, 29.6, r"$p_t\in\mathbb{R}^{128^2}$", fs=13)
for i in range(3):
    token(ax, 134.8 + i * 3.4, 11.6, 2.6, YEL)
text(ax, 139.75, 8.6, r"$p_s\in\mathbb{R}^{64}$", fs=13)
snow(ax, 133.4, 29.6, fs=15)
snow(ax, 134.4, 8.6, fs=15)
arrow(ax, (135.5, 23.75), (129.5, 23.75))
arrow(ax, (134.8, 12.9), (129.5, 12.9))

# ---------------- transformer block inset -----------------
shadow_box(ax, 20, 51.5, 136.5, 22.5, WHITE, r=1.4, z=1)   # same x/width as the NePFNet panel
TDX = -3.85                                   # horizontal shift centring the inset contents
text(ax, 34.5 + TDX, 64.2, "Transformer", fs=16)
text(ax, 34.5 + TDX, 60.4, r"Block $\mathcal{B}$", fs=16)
YC, YR = 60.5, 70.6
x_h, ln1, mdta, p1, ln2, gdfn, p2 = (50.0 + TDX, (53.5 + TDX, 6.0), (62.5 + TDX, 35.0), 101.0 + TDX, (106.0 + TDX, 6.0),
                                     (115.0 + TDX, 31.0), 149.0 + TDX)
text(ax, x_h, YC, r"$h$", fs=16)
arrow(ax, (x_h + 1.2, YC), (ln1[0], YC))
shadow_box(ax, ln1[0], YC - 2.5, ln1[1], 5.0, BLUE, r=0.7, z=3)
text(ax, ln1[0] + ln1[1] / 2, YC, "LN", fs=14)
arrow(ax, (ln1[0] + ln1[1], YC), (mdta[0], YC))
shadow_box(ax, mdta[0], 53.6, mdta[1], 14.0, PURP, r=1.2, z=3)
mc = mdta[0] + mdta[1] / 2
text(ax, mc, 65.0, "MDTA", fs=15)
for i, (lab, col) in enumerate([(r"$\hat{Q}$", BLUE), (r"$\hat{K}$", PINK), (r"$V$", ORG)]):
    token(ax, mdta[0] + 2.2 + 3.8 * i, 58.8, 3.0, col, txt=lab, fs=13)
text(ax, mdta[0] + 24.0, 60.3, r"$\mathrm{softmax}(\tau\,\hat{Q}\hat{K}^{\top})\,V$", fs=14)
text(ax, mc, 55.6, r"channel attention, $C{\times}C$", fs=13)
plus(ax, p1, YC, r=1.4)
arrow(ax, (mdta[0] + mdta[1], YC), (p1 - 1.4, YC))
shadow_box(ax, ln2[0], YC - 2.5, ln2[1], 5.0, BLUE, r=0.7, z=3)
text(ax, ln2[0] + ln2[1] / 2, YC, "LN", fs=14)
arrow(ax, (p1 + 1.4, YC), (ln2[0], YC))
shadow_box(ax, gdfn[0], 53.6, gdfn[1], 14.0, PURP, r=1.2, z=3)
gc = gdfn[0] + gdfn[1] / 2
text(ax, gc, 65.0, "GDFN", fs=15)
text(ax, gc, 60.5, r"$W_o\,[\,\mathrm{GELU}(x_1)\odot x_2\,]$", fs=14)
text(ax, gc, 55.8, r"$1{\times}1$ + dw $3{\times}3$, $\times 2.66$", fs=13)
arrow(ax, (ln2[0] + ln2[1], YC), (gdfn[0], YC))
plus(ax, p2, YC, r=1.4)
arrow(ax, (gdfn[0] + gdfn[1], YC), (p2 - 1.4, YC))
arrow(ax, (p2 + 1.4, YC), (p2 + 3.8, YC))
text(ax, p2 + 5.4, YC, r"$h'$", fs=16)
# residual bypasses
bx1, bx2 = x_h + 2.0, p1 + 2.8
polyline(ax, [(bx1, YC), (bx1, YR), (p1, YR)])
arrow(ax, (p1, YR), (p1, YC + 1.4))
polyline(ax, [(bx2, YC), (bx2, YR), (p2, YR)])
arrow(ax, (p2, YR), (p2, YC + 1.4))

# ---------------- input / output -----------------
IW, IH = 17.0, 15.4
IX = -1.0
img(ax, inp, IX, L[1] - IH / 2, IW, IH)
text(ax, IX + IW / 2, 56.6, "Raw frame", fs=16)
text(ax, IX + IW / 2, 52.6, r"$x\in[0,1]^{H\times W}$", fs=14)
arrow(ax, (IX + IW, L[1]), (e0[0], L[1]))

plus(ax, 153.0, L[1], r=1.5)
arrow(ax, (f6[1], L[1]), (151.5, L[1]))
OX = 161.5
img(ax, out, OX, L[1] - IH / 2, IW, IH)
arrow(ax, (154.5, L[1]), (OX, L[1]))
text(ax, OX + IW / 2, 56.6, "Restored", fs=16)
text(ax, OX + IW / 2, 52.6, r"$\hat{y}\in[0,1]^{H\times W}$", fs=14)

# global residual: x added after the output conv + F6
polyline(ax, [(IX + IW / 2, L[1] - IH / 2), (IX + IW / 2, 1.6), (153.0, 1.6), (153.0, L[1] - 6.0)], c="#4d7a3a")
arrow(ax, (153.0, L[1] - 6.0), (153.0, L[1] - 1.5), c="#4d7a3a")
text(ax, 151.2, 20.5, r"global residual $+\,x$", fs=13, rotation=90, style="italic", color="#4d7a3a")

save(fig, os.path.join(HERE, "architecture.png"))
print("ok")
