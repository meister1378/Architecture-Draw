"""Paper-style architecture figure for TurbIR (model/model.py).  python3 draw.py -> architecture.png/.pdf"""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from paperfig import *  # noqa: E402,F401,F403
from matplotlib.patches import Rectangle, Polygon  # noqa: E402

REPO = HERE  # inputs live next to this script (img/, prompts/)

# ------------------------------------------------------------------------------------------ thumbnails
# img/result_comparison.png: four 512-px panels (x = 0 / 518 / 1036 / 1554), top-row images at y 62..383.
src = cv2.cvtColor(cv2.imread(os.path.join(REPO, "img", "result_comparison.png")), cv2.COLOR_BGR2RGB)
Y0, X0, CH, CW = 62 + 62, 160, 240, 320


def crop(panel_x):
    return src[Y0:Y0 + CH, panel_x + X0:panel_x + X0 + CW]


def turbulent(a, seed, amp=5.0):
    """Illustrative only: re-tilt the input crop with a smooth random displacement field so the three
    observation thumbnails differ the way turbulent frames do."""
    rng = np.random.RandomState(seed)
    h, w = a.shape[:2]
    d = [cv2.GaussianBlur(rng.randn(h, w).astype(np.float32), (0, 0), 18) for _ in range(2)]
    d = [x / (np.abs(x).max() + 1e-6) * amp for x in d]
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    return cv2.remap(a, gx + d[0], gy + d[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


lr_in, sr_out = crop(0), crop(1036)
frames = [turbulent(lr_in, s) for s in (3, 0, 11)]
frames[1] = lr_in

# ------------------------------------------------------------------------------------------ canvas
W, H = 176, 72
fig, ax = canvas(W / 10, H / 10, W, H)

# ---------------------------------------------------------------- observations (vertical timeline)
text(ax, 13.5, 69.2, "Observations", fs=17)
TW, TH = 15.2, 11.4
TX = 7.2
ty = [52.0, 30.5, 9.0]                                   # t-k, t, t+k
labels = [r"$t\!-\!k$", r"$t$", r"$t\!+\!k$"]
names = [r"$I_{t-k}$", r"$I_{t}$", r"$I_{t+k}$"]
arrow(ax, (5.0, 66.0), (5.0, 3.0), lw=1.5, ms=12)
text(ax, 2.6, 4.2, r"$\tau$", fs=15)
for i, y in enumerate(ty):
    img(ax, frames[i], TX, y, TW, TH)
    ax.text(TX + 0.8, y + TH - 0.6, names[i], fontsize=15, color="white", ha="left", va="top", zorder=9)
    cy = y + TH / 2
    polyline(ax, [(4.2, cy), (5.8, cy)], lw=1.5)
    text(ax, 2.2, cy, labels[i], fs=14, rotation=90)
for y in (46.2, 24.7):
    text(ax, TX + TW / 2, y, r"$\vdots$", fs=18)
text(ax, TX + TW / 2 + 0.6, 4.0, r"$N=2k\!+\!1$", fs=14)

# brace to the right of the stack -> split to RAFT and encoder
bx = TX + TW + 1.0
yt, yb, ym = 63.4, 9.0, 36.2
bp = [(bx, yt), (bx + 0.9, yt - 0.9), (bx + 0.9, ym + 0.9), (bx + 1.8, ym), (bx + 0.9, ym - 0.9), (bx + 0.9, yb + 0.9),
      (bx, yb)]
polyline(ax, bp, lw=1.5)
SX = bx + 3.6                                            # split x
polyline(ax, [(bx + 1.8, ym), (SX, ym)])
polyline(ax, [(SX, ym), (SX, 57.0)])
polyline(ax, [(SX, ym), (SX, 9.5)])

# ---------------------------------------------------------------- TurbIR panel
PX0, PX1, PY0, PY1 = 27.0, 147.0, 1.5, 71.0
shadow_box(ax, PX0, PY0, PX1 - PX0, PY1 - PY0, GREY, r=1.2, lw=1.6, z=1)
text(ax, PX1 - 2.0, PY1 - 3.2, "TurbIR", fs=19, ha="right")

# --- flow estimator (pretrained init, fine-tuned end-to-end -> no snowflake)
RX, RY, RW, RH = 31.0, 47.0, 14.0, 20.0
trapezoid(ax, RX, RY, RW, RH, GREY, taper=0.2)
text(ax, RX + RW / 2 - 0.4, RY + RH / 2 + 2.2, "RAFT", fs=17)
text(ax, RX + RW / 2 - 0.4, RY + RH / 2 - 1.6, "small", fs=14)
arrow(ax, (SX, 57.0), (RX, 57.0))
text(ax, RX + RW / 2, RY - 2.4, r"$t \rightarrow \tau$", fs=14)

# --- flow / error tokens
s = 4.0
fx = [49.0, 53.6, 60.4]
arrow(ax, (RX + RW, 57.0), (fx[0] - 0.6, 57.0))
for j, x in enumerate(fx):
    token(ax, x, 57.6, s, BLUE, r"$F$" if j == 0 else None)
    token(ax, x, 53.0, s, PINK, r"$e$" if j == 0 else None)
text(ax, 59.0, 57.0, r"$\cdots$", fs=16)
text(ax, (fx[0] + fx[-1] + s) / 2, 49.6, r"$(F_\tau,\ e_\tau)$", fs=15)

# --- SMD
SMX, SMY, SMW, SMH = 70.0, 44.0, 64.0, 24.8
shadow_box(ax, SMX, SMY, SMW, SMH, ORG)
arrow(ax, (fx[-1] + s + 0.4, 57.0), (SMX, 57.0))
text(ax, SMX + SMW / 2, SMY + SMH - 3.0, "Spectral Motion Decomposition", fs=17)
# inset: temporal DCT magnitudes + learned per-pixel gate g_k
IX, IY, IW, IH = SMX + 2.5, SMY + 2.2, 20.0, 15.5
ax.add_patch(Rectangle((IX, IY), IW, IH, fc="white", ec=ORG[1], lw=1.4, zorder=4))
mags = [1.0, 0.62, 0.42, 0.22, 0.26, 0.18, 0.24, 0.15, 0.2, 0.14]
g = 1.0 / (1.0 + np.exp(1.6 * (np.arange(len(mags)) - 2.6)))
g[0] = 1.0
bw = (IW - 3.0) / len(mags)
base = IY + 3.4
for k, m in enumerate(mags):
    xk = IX + 1.5 + k * bw
    col = "#b46504" if g[k] > 0.5 else "#bdbdbd"
    ax.add_patch(Rectangle((xk + 0.15, base), bw - 0.3, m * (IH - 6.2), fc=col, ec="none", zorder=5))
gx_ = IX + 1.5 + (np.arange(len(mags)) + 0.5) * bw
ax.plot(gx_, base + g * (IH - 6.2), color=INK, lw=1.3, ls=(0, (3, 2)), zorder=6)
polyline(ax, [(IX + 1.2, base), (IX + IW - 1.2, base)], lw=1.0)
text(ax, IX + IW / 2, IY + 1.6, r"$k$  (temporal DCT)", fs=12.5)
text(ax, IX + IW - 1.2, base + g[0] * (IH - 6.2) + 0.2, r"$g_k$", fs=14, ha="right", va="bottom")
# equations
EX = IX + IW + 3.0
text(ax, EX, SMY + 16.4, r"$g=\sigma\left(\mathrm{CNN}\,[\,|\mathcal{D}F|,\ \bar e\,]\right)$", fs=16, ha="left")
text(ax, EX, SMY + 11.9, r"$L=\mathcal{D}^{\top}\!\left(g\odot\mathcal{D}F\right)$", fs=16, ha="left")
text(ax, EX, SMY + 7.4, r"$W_\tau=F_\tau-L_t$", fs=16, ha="left")
text(ax, EX, SMY + 2.9, r"$T_\tau=F_\tau-L_\tau$", fs=16, ha="left")
text(ax, EX + 17.0, SMY + 7.4, "de-tilt warp", fs=13, ha="left", style="italic", color="#555555")
text(ax, EX + 17.0, SMY + 2.9, "turbulence tilt", fs=13, ha="left", style="italic", color="#555555")

# ---------------------------------------------------------------- bottom row
CY = 22.0                                                # main data line
# feature encoder (shared over frames)
EX0, EW, EH = 31.0, 13.0, 20.0
trapezoid(ax, EX0, CY - EH / 2, EW, EH, BLUE, taper=0.2)
text(ax, EX0 + EW / 2 - 0.3, CY + 2.6, "Enc.", fs=17)
text(ax, EX0 + EW / 2 - 0.3, CY - 1.4, "ResBlock", fs=12.5)
text(ax, EX0 + EW / 2 - 0.3, CY - 4.4, r"$\times 5$", fs=14)
arrow(ax, (SX, CY), (EX0, CY))
# I_tau bypass under the encoder -> warp
WX = 51.0
polyline(ax, [(SX, 9.5), (WX, 9.5)])
arrow(ax, (WX, 9.5), (WX, CY - 1.7))
text(ax, (EX0 + WX) / 2 + 1.5, 7.6, r"$I_\tau$", fs=15)
# warp node
from matplotlib.patches import Circle  # noqa: E402
ax.add_patch(Circle((WX, CY), 1.7, fc="white", ec=INK, lw=1.5, zorder=7))
text(ax, WX, CY - 0.1, r"$\mathcal{W}$", fs=14, zorder=8)
arrow(ax, (EX0 + EW, CY), (WX - 1.7, CY))
text(ax, (EX0 + EW + WX) / 2 - 0.5, CY + 1.6, r"$f_\tau$", fs=15)
# W_tau from SMD down to the warp node
WSX = SMX + 7.0
polyline(ax, [(WSX, SMY), (WSX, 41.0), (WX, 41.0)])
arrow(ax, (WX, 41.0), (WX, CY + 1.7))
text(ax, WX + 1.0, 36.5, r"$W_\tau$", fs=15, ha="left")

# aligned tokens
ax_ = [56.0, 60.4]
arrow(ax, (WX + 1.7, CY), (ax_[0] - 0.4, CY))
for x in ax_:
    token(ax, x, CY + 0.3, 3.6, PURP)
    token(ax, x, CY - 3.9, 3.6, GREY)
text(ax, (ax_[0] + ax_[-1] + 3.6) / 2, CY + 6.3, r"$\tilde{f}\!_\tau$", fs=15)
text(ax, (ax_[0] + ax_[-1] + 3.6) / 2, CY - 6.6, r"${\tilde I}_\tau$", fs=15)

# LPCF
LX, LY, LW, LH = 67.5, 9.5, 34.0, 27.5
arrow(ax, (ax_[-1] + 3.6 + 0.4, CY), (LX, CY))
shadow_box(ax, LX, LY, LW, LH, ORG)
text(ax, LX + LW / 2, LY + LH - 3.0, "Lucky-Patch Fusion", fs=17)
# inset: per-frame confidence w_tau (softmax over time)
JX, JY, JW, JH = LX + 2.2, LY + 2.2, 11.5, 15.0
ax.add_patch(Rectangle((JX, JY), JW, JH, fc="white", ec=ORG[1], lw=1.4, zorder=4))
wts = [0.18, 0.3, 0.9, 0.35, 0.22, 0.7, 0.25]
bw2 = (JW - 2.0) / len(wts)
for k, m in enumerate(wts):
    ax.add_patch(Rectangle((JX + 1.0 + k * bw2 + 0.12, JY + 2.6), bw2 - 0.24, m * (JH - 4.2),
                           fc="#b46504" if m > 0.5 else "#e7c49a", ec="none", zorder=5))
polyline(ax, [(JX + 0.8, JY + 2.6), (JX + JW - 0.8, JY + 2.6)], lw=1.0)
text(ax, JX + JW / 2, JY + 1.2, r"$\tau$", fs=13)
text(ax, LX + LW / 2, LY + LH - 6.6, r"$s_\tau$ : $\tilde{f}\!_\tau,\ \tilde{f}\!_\tau-\mathrm{med}_\tau,\ \nabla^2\!{\tilde I}_\tau,\ |T_\tau|$", fs=13.5, color="#444444")
KX = JX + JW + 1.5
text(ax, KX, LY + 14.4, r"$w_\tau=\mathrm{softmax}_\tau(s_\tau)$", fs=15, ha="left")
text(ax, KX, LY + 8.9, r"$\bar f=\sum_\tau w_\tau\,\tilde{f}\!_\tau$", fs=15, ha="left")
text(ax, KX, LY + 3.4, r"$\bar I=\sum_\tau w_\tau\,{\tilde I}_\tau$", fs=15, ha="left")
# tilt magnitude from SMD into LPCF
TSX = SMX + 21.0
arrow(ax, (TSX, SMY), (TSX, LY + LH))
text(ax, TSX + 1.0, 40.6, r"$|T_\tau|$", fs=15, ha="left")

# reconstruction trunk (residual over 20 ResBlocks + conv)
RBX, RBW, RBH = 108.5, 15.0, 15.0
arrow(ax, (LX + LW, CY), (RBX, CY))
text(ax, LX + LW + 1.6, CY + 1.8, r"$\bar f$", fs=15)
shadow_box(ax, RBX, CY - RBH / 2, RBW, RBH, PURP)
text(ax, RBX + RBW / 2, CY + 2.6, "ResBlock", fs=15)
text(ax, RBX + RBW / 2, CY - 1.4, "+ Conv", fs=13)
text(ax, RBX + RBW - 0.6, CY - RBH / 2 + 1.6, r"$\times 20$", fs=14, ha="right")
P1 = RBX + RBW + 3.2
arrow(ax, (RBX + RBW, CY), (P1 - 1.3, CY))
plus(ax, P1, CY, r=1.3)
skx = RBX - 2.4
polyline(ax, [(skx, CY), (skx, CY + RBH / 2 + 2.6), (P1, CY + RBH / 2 + 2.6)])
arrow(ax, (P1, CY + RBH / 2 + 2.6), (P1, CY + 1.3))

# upsampler: (Conv, PixelShuffle x2, LReLU) x 2, Conv -> 1 channel
UX, UW, UH = P1 + 3.2, 10.5, 17.0
arrow(ax, (P1 + 1.3, CY), (UX, CY))
trapezoid(ax, UX, CY - UH / 2, UW, UH, BLUE, narrow_right=False, taper=0.2)
text(ax, UX + UW / 2 + 0.3, CY + 0.1, r"$\uparrow\!4$", fs=17)
text(ax, UX + UW / 2, CY - UH / 2 - 2.6, r"PixelShuffle $\times2\times2$", fs=13)
P2 = UX + UW + 3.6
arrow(ax, (UX + UW, CY), (P2 - 1.6, CY))
plus(ax, P2, CY, r=1.6)

# global residual: bicubic x4 of the confidence-fused LR frame
BY = 5.0
polyline(ax, [(LX + LW - 6.0, LY), (LX + LW - 6.0, BY), (P2, BY)])
arrow(ax, (P2, BY), (P2, CY - 1.6))
bxx, bww = 113.0, 17.0
shadow_box(ax, bxx, BY - 2.3, bww, 4.6, WHITE, r=0.8, lw=1.4, z=7)
text(ax, bxx + bww / 2, BY, r"bicubic $\uparrow\!4$", fs=14, zorder=8)
text(ax, LX + LW - 4.8, BY + 1.7, r"$\bar I$", fs=15, ha="left")

# ---------------------------------------------------------------- output
OX, OW, OH = 151.5, 23.0, 17.25
arrow(ax, (P2 + 1.6, CY), (OX, CY))
img(ax, sr_out, OX, CY - OH / 2, OW, OH)
ax.text(OX + 0.8, CY + OH / 2 - 0.6, r"$\hat I_t$", fontsize=16, color="white", ha="left", va="top", zorder=9)
text(ax, OX + OW / 2, CY + OH / 2 + 3.2, r"Restored $\times4$", fs=17)
text(ax, OX + OW / 2, CY - OH / 2 - 3.0, r"$4H\times4W$", fs=15)

save(fig, os.path.join(HERE, "architecture.png"))
