"""Paper-style architecture figure for BiadSRNet (frozen BiaSRNet + partial-start DDPM refinement).

Faithful to model.py / biasrnet_model.py / infer.py / align.py:
  * LR burst (n=5) -> Farneback warp onto centre frame (align.py, classical, no weights)
  * frozen BiaSRNet (PCD align, RRDB body, x4 PixelShuffle) -> x_hat, cond c = 2 x_hat - 1
  * x_{t_s} = q_sample(c, t_s=200)  (sqrt(abar) c + sqrt(1-abar) eps), linear-beta DDPM, T = 1000
  * for t = 200..0 (201 passes): eps_hat = UNet([x_t, c], t); DDPM posterior step -> x_{t-1}
  * UNet: Conv_in, 3 x (2 ResBlock + down), mid ResBlock/Self-Attn/ResBlock, 3 x (up + 2 ResBlock, concat
    skips), Conv_out; sinusoidal t-embedding + MLP, FiLM scale/shift in every ResBlock.
"""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from paperfig import (BLUE, DASHED, GREY, GRN, INK, ORG, PINK, PURP, WHITE, arrow, canvas, img, plus,  # noqa
                      polyline, save, shadow_box, snow, text, token, trapezoid)
from matplotlib.patches import FancyBboxPatch, Circle  # noqa: E402

REPO = HERE  # inputs live next to this script (img/, prompts/)
RES = os.path.join(REPO, "img", "result_comparison.png")

# ---------------------------------------------------------------- thumbnails
comp = cv2.cvtColor(cv2.imread(RES), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
X0, Y0, S = 250, 150, 310  # square crop around the right-hand person (inside each 640x480 panel)


def crop(panel, dx=0, dy=0):
    x = panel * 640 + X0 + dx
    return comp[Y0 + dy:Y0 + dy + S, x:x + S]


lr, bb, out = crop(0), crop(1), crop(2)
abar = np.cumprod(1 - np.linspace(1e-4, 0.02, 1000))[200]      # linear schedule, t_s = 200
rng = np.random.RandomState(0)
c = cv2.resize(bb[..., 0], (128, 128), interpolation=cv2.INTER_AREA) * 2 - 1
xts = np.sqrt(abar) * c + np.sqrt(1 - abar) * rng.randn(*c.shape)
xts = np.repeat(((xts + 1) / 2).clip(0, 1)[..., None], 3, axis=2)

fig, ax = canvas(17.8, 7.4, 178, 74)
FS_T, FS, FS_S = 17, 15, 13          # title / body / small (pt)

# ================================================================ top row
TY = 71.3                             # column titles
CAP = 49.6                            # captions under the top row

# LR burst (5 frames, stacked)
text(ax, 9.5, TY, "LR burst", FS_T)
for k in range(5):
    o = (4 - k) * 0.9
    img(ax, crop(0, dx=6 * (k - 2), dy=4 * (k - 2)), 2 + o, 52.5 + o, 12.5, 12.5, z=4 + k * 0.2)
text(ax, 9.5, CAP, r"$n=5$ frames", FS_S)
arrow(ax, (19.4, 59), (22.6, 59))

# Farneback pre-alignment (classical, no weights)
shadow_box(ax, 22.8, 53.5, 14.4, 11, WHITE, r=1.2)
text(ax, 30, 60.6, "Farneback", FS)
text(ax, 30, 56.8, "warp", FS)
text(ax, 30, CAP, "to centre frame", FS_S)
arrow(ax, (37.4, 59), (40.6, 59))

# frozen BiaSRNet (x4 up -> widening trapezoid)
trapezoid(ax, 40.8, 50.6, 22, 17, GREY, narrow_right=False, taper=0.2)
snow(ax, 44.8, 62.6, fs=20)
text(ax, 52.8, 60.2, "BiaSRNet", 18)
text(ax, 52.8, 55.8, r"$\times 4$", FS)
text(ax, 52.2, CAP, "PCD align · RRDB body", FS_S)
arrow(ax, (63.2, 59), (66.6, 59))

# backbone output
text(ax, 74, TY, "Backbone output", FS_T)
img(ax, bb, 67, 52, 14, 14)
text(ax, 74, CAP, r"$c=2\hat{x}-1$", FS)
text(ax, 69.0, 64.0, r"$\hat{x}$", 17, color="white", zorder=9, bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.85))
arrow(ax, (81.4, 59), (85.6, 59))

# forward noising q(x_{t_s} | c)
text(ax, 98, TY, "Forward noising", FS_T)
shadow_box(ax, 85.8, 53.5, 24.4, 11, ORG, r=1.2)
text(ax, 98, 61.4, r"$q(x_{t_s}\mid c)$", FS)
text(ax, 98, 56.6, r"$\sqrt{\bar\alpha_{t_s}}\,c+\sqrt{1-\bar\alpha_{t_s}}\,\epsilon$", FS)
text(ax, 98, CAP, r"$\epsilon\sim\mathcal{N}(0,I)$", FS)
arrow(ax, (110.4, 59), (114.6, 59))

# noisy start
text(ax, 122, TY, "Noisy start", FS_T)
img(ax, xts, 115, 52, 14, 14)
text(ax, 117.6, 64.0, r"$x_{t_s}$", 17, color="white", zorder=9, bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.85))

# DDPM schedule timeline (top right)
text(ax, 156, TY, "Partial reverse process", FS_T)
LX0, LX1, LY = 137.0, 172.0, 58.5
tx = lambda t: LX0 + (LX1 - LX0) * t / 1000.0  # noqa: E731
polyline(ax, [(tx(200), LY), (LX1, LY)], c="#999999", lw=1.6, ls=(0, (2, 2)))
polyline(ax, [(LX0, LY), (tx(200), LY)], c=PURP[1], lw=4.0)
arrow(ax, (tx(200) + 0.6, LY + 2.4), (LX0 - 0.6, LY + 2.4), c=PURP[1], lw=1.6, ms=12)
for t, lab in [(0, r"$0$"), (200, r"$t_s{=}200$"), (1000, r"$T{=}1000$")]:
    polyline(ax, [(tx(t), LY - 0.9), (tx(t), LY + 0.9)], lw=1.5)
    text(ax, tx(t), LY - 3.0, lab, FS)
text(ax, (tx(200) + LX1) / 2, LY + 2.4, r"skipped", FS_S, color="#777777")
text(ax, LX0 - 0.6, LY + 5.4, r"201 reverse steps", FS_S, color=PURP[1], ha="left")
text(ax, 156, CAP, r"linear $\beta_t\in[10^{-4},\,0.02]$", FS_S)

# ================================================================ denoising panel
PX0, PX1, PY0, PY1 = 3.5, 157.5, 1.5, 43.0
shadow_box(ax, PX0, PY0, PX1 - PX0, PY1 - PY0, GREY, r=0.8, z=1)
text(ax, PX1 - 1.4, 38.6, r"Denoiser $\epsilon_\theta$", FS_T, ha="right")
text(ax, PX1 - 1.4, 4.4, r"$\times\,201$", 18, ha="right")

YC = 24.0
TS = 5.0
# input tokens [c, x_t] (channel concat)
token(ax, 6.5, YC - TS / 2, TS, ORG, r"$c$")
token(ax, 13.0, YC - TS / 2, TS, BLUE, r"$x_t$")
text(ax, 12.3, YC - 5.0, "concat", FS_S)

# feeds from the top row (planar: c left, x_{t_s} right)
polyline(ax, [(74, CAP - 1.4), (74, 46.6), (9.0, 46.6), (9.0, 31.5)])
arrow(ax, (9.0, 31.6), (9.0, YC + TS / 2 + 0.1))
polyline(ax, [(122, 51.8), (122, 44.9), (15.5, 44.9), (15.5, 31.5)])
arrow(ax, (15.5, 31.6), (15.5, YC + TS / 2 + 0.1))

blocks = []   # (x0, w, h)


def block(x0, w, h, col, lines, fs=FS_S, rot=0):
    shadow_box(ax, x0, YC - h / 2, w, h, col, r=1.0)
    n = len(lines)
    for i, s in enumerate(lines):
        text(ax, x0 + w / 2, YC + (n - 1) * 1.55 - i * 3.1, s, fs, rotation=rot)
    blocks.append((x0, w, h))


arrow(ax, (18.3, YC), (21.3, YC))
shadow_box(ax, 21.5, YC - 6.5, 4.2, 13, PURP, r=0.8)
text(ax, 23.6, YC, r"Conv$_{\rm in}$", FS_S, rotation=90)

W, G = 9.0, 3.0
xs = {}
x = 25.7 + G
for name, h in [("E1", 20), ("E2", 16), ("E3", 12)]:
    xs[name] = x
    block(x, W, h, PURP, ["ResBlock", r"$\times 2$", r"$\downarrow 2$"])
    arrow(ax, (x - G + 0.1, YC), (x - 0.1, YC))
    x += W + G
# middle: ResBlock / Self-Attn / ResBlock
xs["M"] = x
MW, MH = 13.0, 15.0
shadow_box(ax, x, YC - MH / 2, MW, MH, PURP, r=1.0)
arrow(ax, (x - G + 0.1, YC), (x - 0.1, YC))
text(ax, x + MW / 2, YC + 5.0, "ResBlock", FS_S)
shadow_box(ax, x + 1.2, YC - 2.3, MW - 2.4, 4.6, PINK, r=0.6, z=3, shadow=False)
text(ax, x + MW / 2, YC, "Self-Attn", FS_S)
text(ax, x + MW / 2, YC - 5.0, "ResBlock", FS_S)
x += MW + G
for name, h in [("D3", 12), ("D2", 16), ("D1", 20)]:
    xs[name] = x
    block(x, W, h, PURP, [r"$\uparrow 2$", "ResBlock", r"$\times 2$"])
    arrow(ax, (x - G + 0.1, YC), (x - 0.1, YC))
    x += W + G
arrow(ax, (x - G + 0.1, YC), (x - 0.1, YC))
shadow_box(ax, x, YC - 6.5, 4.2, 13, PURP, r=0.8)
text(ax, x + 2.1, YC, r"Conv$_{\rm out}$", FS_S, rotation=90)
x += 4.2
arrow(ax, (x + 0.1, YC), (x + 2.9, YC))
x += 3.0
token(ax, x, YC - TS / 2, TS, PINK, r"$\hat{\epsilon}$")
EPS_X1 = x + TS
print("eps token ends at", EPS_X1)

# concat skips (nested U)
for e, d, hgt, yl in [("E1", "D1", 20, 38.0), ("E2", "D2", 16, 35.8), ("E3", "D3", 12, 33.4)]:
    xe, xd = xs[e] + W / 2, xs[d] + W / 2
    top = YC + hgt / 2
    polyline(ax, [(xe, top + 0.05), (xe, yl), (xd, yl), (xd, top + 1.6)], c="#555555", lw=1.4, ls=DASHED)
    arrow(ax, (xd, top + 1.8), (xd, top + 0.05), c="#555555", lw=1.4, ms=12)
text(ax, (xs["E1"] + xs["D1"] + W) / 2, 39.6, "skip concat", FS_S, color="#555555")

# time embedding + FiLM bus
token(ax, 6.5, 6.0, TS, WHITE, r"$t$")
arrow(ax, (11.7, 8.5), (14.4, 8.5))
shadow_box(ax, 14.6, 6.0, 15.4, 5.0, BLUE, r=0.8)
text(ax, 22.3, 8.5, "sinusoid + MLP", FS_S)
BUS = 8.5
bus_end = xs["D1"] + W / 2
polyline(ax, [(30.0, BUS), (bus_end, BUS)])
for name in ["E1", "E2", "E3", "M", "D3", "D2", "D1"]:
    w = MW if name == "M" else W
    h = {"E1": 20, "E2": 16, "E3": 12, "M": MH, "D3": 12, "D2": 16, "D1": 20}[name]
    cx = xs[name] + w / 2
    if name == "E1":
        cx = xs[name] + w * 0.72
    arrow(ax, (cx, BUS), (cx, YC - h / 2 - 0.05), ms=12, lw=1.4)
    ax.add_patch(Circle((cx, BUS), 0.32, fc=INK, ec="none", zorder=7))
text(ax, 62, 5.2, r"FiLM in every ResBlock:  $h\,(1+\gamma_t)+\beta_t$", FS_S)

# DDPM posterior step
DX0 = EPS_X1 + 3.0
DX1 = PX1 - 1.8
arrow(ax, (EPS_X1 + 0.1, YC), (DX0 - 0.1, YC))
shadow_box(ax, DX0, YC - 8.0, DX1 - DX0, 16.0, GRN, r=1.2)
text(ax, (DX0 + DX1) / 2, YC + 5.3, "DDPM step", FS)
text(ax, (DX0 + DX1) / 2, YC + 0.4,
     r"$\hat{x}_0=(x_t-\sqrt{1-\bar\alpha_t}\,\hat{\epsilon})\,/\sqrt{\bar\alpha_t}$", FS_S)
text(ax, (DX0 + DX1) / 2, YC - 4.6, r"$x_{t-1}=\tilde{\mu}_t(\hat{x}_0,x_t)+\sigma_t z$", FS_S)

# loop x_{t-1} -> x_t (t <- t-1)
LR_X = DX0 + 2.5
LOOPY = 41.0
polyline(ax, [(LR_X, YC + 8.0), (LR_X, LOOPY), (15.5, LOOPY)], lw=1.6)
ax.add_patch(Circle((15.5, LOOPY), 0.42, fc=INK, ec="none", zorder=7))
text(ax, (xs["D1"] + W + LR_X) / 2 + 1, 39.4, r"$x_{t-1}\!\rightarrow x_t,\;t\leftarrow t-1$", FS_S)
arrow(ax, (LR_X - 4, LOOPY), (LR_X - 4.6, LOOPY), ms=13)

# output at t = 0
arrow(ax, (DX1 + 0.1, YC), (161.0, YC))
text(ax, 159.2, YC + 1.6, r"$x_0$", FS)
img(ax, out, 161.2, YC - 7.4, 14.8, 14.8)
text(ax, 168.6, YC - 10.4, "BiadSRNet", FS_T)
text(ax, 168.6, YC - 13.6, "output", FS_T)

save(fig, os.path.join(HERE, "architecture.png"))
