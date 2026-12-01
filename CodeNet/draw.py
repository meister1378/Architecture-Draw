"""CoDE-Net (CodeNet) architecture figure: serif type, draw.io pastel palette, soft shadows, frozen teachers.

usage: python draw.py [inputs_dir] [out.png]   (defaults: ./inputs, ./architecture.png; also writes .pdf)
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "inputs")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "architecture.png")
plt.rcParams.update({"font.family": "Liberation Serif", "mathtext.fontset": "stix"})

# draw.io palette
BLUE = ("#dae8fc", "#6c8ebf")
PURP = ("#e1d5e7", "#9673a6")
GRN = ("#d5e8d4", "#82b366")
ORG = ("#ffe6cc", "#d79b00")
PINK = ("#f8cecc", "#b85450")
GREY = ("#f5f5f5", "#666666")
YEL = ("#fff2cc", "#d6b656")
INK = "#1a1a1a"

fig = plt.figure(figsize=(17.5, 7.6), dpi=110)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 175)
ax.set_ylim(0, 76)
ax.axis("off")


def shadow_box(x, y, w, h, col, r=1.6, lw=1.6, ls="-", z=2, shadow=True):
    if shadow:
        ax.add_patch(FancyBboxPatch((x + 0.55, y - 0.55), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                    fc="#000000", ec="none", alpha=0.13, zorder=z - 0.5))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=col[0], ec=col[1],
                                lw=lw, ls=ls, zorder=z))


def trapezoid(x, y, w, h, col, narrow_right=True, z=3):
    s = h * 0.22
    pts = [(x, y), (x + w, y + s), (x + w, y + h - s), (x, y + h)] if narrow_right else \
        [(x, y + s), (x + w, y), (x + w, y + h), (x, y + h - s)]
    sh = [(px + 0.55, py - 0.55) for px, py in pts]
    ax.add_patch(Polygon(sh, closed=True, fc="#000000", ec="none", alpha=0.13, zorder=z - 0.5))
    ax.add_patch(Polygon(pts, closed=True, fc=col[0], ec=col[1], lw=1.6, zorder=z))


def token(x, y, s, col, txt=None, z=4):
    ax.add_patch(Rectangle((x + 0.35, y - 0.35), s, s, fc="#000000", ec="none", alpha=0.13, zorder=z - 0.5))
    ax.add_patch(Rectangle((x, y), s, s, fc=col[0], ec=col[1], lw=1.5, zorder=z))
    if txt:
        ax.text(x + s / 2, y + s / 2, txt, ha="center", va="center", fontsize=15, zorder=z + 1)


def arrow(p0, p1, lw=1.7, c=INK, ls="-", style="-|>", rad=0.0, z=6, ms=15):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, color=c, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=0, shrinkB=0))


def elbow(pts, c=INK, lw=1.7, ls="-", z=6):
    xs, ys = zip(*pts)
    ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=c, lw=lw, ls=ls, zorder=z, solid_capstyle="round")


def img(path, x, y, w, h, z=4):
    ax.add_patch(Rectangle((x + 0.5, y - 0.5), w, h, fc="#000000", ec="none", alpha=0.15, zorder=z - 0.5))
    ax.imshow(plt.imread(path), extent=(x, x + w, y, y + h), zorder=z, aspect="auto")
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=INK, lw=1.4, zorder=z + 0.1))


def snow(x, y):
    ax.text(x, y, "❄", fontsize=17, family="DejaVu Sans", ha="center", va="center", zorder=8)


T = dict(fontsize=17, color=INK)

# ------------------------------------------------------------------ top: input + offline teachers (training only)
ax.text(12, 73.2, "Input frame", ha="center", **T)
img(f"{R}/t2_in.jpg", 2, 56.5, 20, 11.25)

shadow_box(28, 51.5, 116, 23.5, ("#ffffff", "#9e9e9e"), r=1.6, lw=1.3, ls=(0, (4, 3)), z=1, shadow=False)
ax.text(30, 72.0, "Offline teachers (training only)", ha="left", fontsize=14, style="italic", color="#555555")

trapezoid(33, 55, 14, 13.5, GREY)
snow(36.2, 65.5)
ax.text(41.2, 61.6, "DINOv2", ha="center", va="center", fontsize=15, zorder=5)
for k, col in enumerate([BLUE, PINK, ORG]):
    token(50 + 4.6 * k, 61.5, 3.9, col)
ax.text(57, 58.6, r"$F^{*}$", ha="center", va="top", fontsize=15)

trapezoid(70, 55, 14, 13.5, GREY)
snow(73.2, 65.5)
ax.text(77.2, 61.6, "PET +\nSTEERER", ha="center", va="center", fontsize=13.5, zorder=5, linespacing=1.0)
token(86.5, 61.5, 3.9, PINK, r"$p^{*}$")
token(91.1, 61.5, 3.9, PINK)
ax.text(91, 58.6, "head points", ha="center", va="top", fontsize=13)

trapezoid(105, 55, 14, 13.5, GREY)
snow(108.2, 65.5)
ax.text(113.2, 61.6, "MoGe-2", ha="center", va="center", fontsize=15, zorder=5)
for k, (col, t) in enumerate([(YEL, r"$d^{*}$"), (GRN, r"$\mathbf{n}^{*}$"), (BLUE, r"$h^{*}$")]):
    token(122.5 + 4.6 * k, 61.5, 3.9, col, t)
ax.text(129.4, 58.6, "depth, floor, camera", ha="center", va="top", fontsize=13)

# ------------------------------------------------------------------ main network panel
shadow_box(28, 4, 116, 41.5, GREY, r=1.2, lw=1.4, z=1)
ax.text(30.2, 42.3, "CoDE-Net", ha="left", va="center", fontsize=18)

# input -> backbone
elbow([(12, 56), (12, 26.5)])
arrow((12, 26.5), (31.5, 26.5))

trapezoid(31.5, 14.5, 15, 24, BLUE)
ax.text(39, 30.5, "Backbone", ha="center", va="center", fontsize=16, zorder=5)
ax.text(39, 25.3, "RepConv\nCSP-ELAN", ha="center", va="center", fontsize=12.5, zorder=5, linespacing=1.05)
ax.text(39, 19.6, "+ linear attn", ha="center", va="center", fontsize=12, zorder=5, color="#333333")

# distillation (dashed, training only)
arrow((57, 61.2), (42, 38.7), ls=(0, (4, 2.5)), c="#82b366", lw=1.7, rad=0.25)
ax.text(52.3, 47.5, "distill", fontsize=13, color="#4e7a3c", style="italic", ha="left")

# multi-scale features
for k, (lab, col) in enumerate([(r"$P_2$", BLUE), (r"$P_3$", BLUE), (r"$P_4$", BLUE), (r"$P_5$", BLUE)]):
    token(49.2, 33 - 5.2 * k, 4.2, col, lab)
arrow((46.8, 26.5), (49.0, 26.5), ms=11)

shadow_box(56.5, 14.5, 11, 24, BLUE, z=3)
ax.text(62, 29, "Neck", ha="center", va="center", fontsize=16, zorder=5)
ax.text(62, 22.2, "top-down\nscale-select", ha="center", va="center", fontsize=12, zorder=5, linespacing=1.1)
arrow((53.6, 26.5), (56.5, 26.5), ms=11)

# heads
HX, HW, HH = 73, 25, 8.4
heads = [(31.2, "Point Head", r"$(s,\ \mathbf{u},\ \mathrm{size},\ n)$"),
         (21.5, "Distance Head", r"$(\log\,d_n,\ b)$"),
         (11.8, "Camera Head", r"$(f,\ \theta,\ \phi,\ h)$")]
for y, t, m in heads:
    shadow_box(HX, y, HW, HH, PURP, z=3)
    ax.text(HX + HW / 2, y + HH * 0.66, t, ha="center", va="center", fontsize=15, zorder=5)
    ax.text(HX + HW / 2, y + HH * 0.27, m, ha="center", va="center", fontsize=14, zorder=5)
for y, _, _ in heads:
    arrow((67.5, 26.5), (HX, y + HH / 2), rad=0.0)

# loss arrows from teachers (vertical)
arrow((89.5, 55.3), (89.5, 39.8), style="<|-|>", c="#b85450", lw=1.5)
ax.text(90.6, 47.3, "Loss", fontsize=14.5, color="#b85450", style="italic")
arrow((129.4, 55.3), (129.4, 42.2), style="<|-|>", c="#b85450", lw=1.5)
ax.text(130.5, 47.3, "Loss", fontsize=14.5, color="#b85450", style="italic")

# metric lift
LX = 104
shadow_box(LX, 10.5, 36.5, 31.5, GRN, z=3)
ax.text(LX + 18.25, 38.6, "Metric Lift", ha="center", va="center", fontsize=16, zorder=5)
for y, _, _ in heads:
    arrow((HX + HW, y + HH / 2), (LX, y + HH / 2 + (26.25 - (y + HH / 2)) * 0.55))
# ray / plane icon
ix, iy = LX + 2.5, 20.5
ax.add_patch(Rectangle((ix, iy), 13, 13, fc="white", ec="#82b366", lw=1.2, zorder=5))
ax.plot([ix + 0.8, ix + 12.2], [iy + 2.2, iy + 2.2], color="#666666", lw=1.3, zorder=6)                  # ground
ax.plot([ix + 1.5], [iy + 11.3], marker=(3, 0, -90), ms=8, color=INK, zorder=7)                            # camera
ax.plot([ix + 1.5, ix + 11.5], [iy + 11.3, iy + 2.2], color="#6c8ebf", lw=1.2, ls=(0, (3, 2)), zorder=6)   # ray
ax.plot([ix + 1.5, ix + 1.5], [iy + 11.3, iy + 2.2], color="#999999", lw=0.9, zorder=6)                    # height
ax.plot([ix + 8.6], [iy + 4.85], "o", ms=5.5, color="#b85450", zorder=7)                                    # head
ax.text(ix + 0.4, iy + 6.3, r"$h$", fontsize=12, zorder=7)
ax.text(ix + 6.3, iy + 8.6, r"$d_p$", fontsize=12, zorder=7, color="#36578a")
ax.text(ix + 6.5, iy - 1.3, r"ray $\cap$ head plane", fontsize=11, ha="center", va="top", zorder=7)
ax.text(LX + 26.6, 30.5, r"$\log\,\hat d=\dfrac{w_p\,\log d_p+w_n\,\log d_n}{w_p+w_n}$", ha="center",
        va="center", fontsize=12.5, zorder=7)
ax.text(LX + 26.6, 25.0, r"$w_\ast = 1/\mathrm{Var}_\ast$", ha="center", va="center", fontsize=13, zorder=7)
ax.text(LX + 26.6, 18.0, r"$\rightarrow\ (X,\ Z,\ \sigma)$", ha="center", va="center", fontsize=14, zorder=7)
ax.text(LX + 26.6, 14.3, "per person, metres", ha="center", va="center", fontsize=12, zorder=7, color="#333333")

# ------------------------------------------------------------------ outputs
ax.text(160.5, 73.2, "Top view (BEV)", ha="center", **T)
img(f"{R}/t2_bevpts_navy.jpg", 148, 50.5, 25, 20.5)
arrow((160.5, 49.5), (160.5, 44.8))
shadow_box(147.8, 35.2, 25.4, 9.3, GRN, ls=(0, (4, 2.5)), lw=1.8, z=3)
ax.text(160.5, 41.2, "Density Zones", ha="center", va="center", fontsize=15, zorder=5)
ax.text(160.5, 37.4, "people / m$^2$ field", ha="center", va="center", fontsize=12, zorder=5, color="#333333")
# lift output goes up to the BEV image
elbow([(140.5, 26.25), (145.3, 26.25), (145.3, 60.75)])
arrow((145.3, 60.75), (148, 60.75), ms=12)
arrow((160.5, 35.0), (160.5, 30.3))
img(f"{R}/t2_ov.jpg", 147.8, 13.6, 25.4, 14.3)
ax.text(160.5, 10.8, "Crowd Zones", ha="center", va="center", **T)
ax.text(160.5, 6.6, "area, density, risk", ha="center", va="center", fontsize=13, color="#444444")

fig.savefig(OUT, dpi=110, facecolor="white")
fig.savefig(OUT.replace(".png", ".pdf"), facecolor="white")
print(OUT)
