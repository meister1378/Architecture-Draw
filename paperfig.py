"""Shared paper-figure style (draw.io pastel palette, serif type, soft shadows) for the repo architecture figures.

Usage:
    import sys; sys.path.insert(0, "<this folder>"); from paperfig import *
    fig, ax = canvas(17.5, 7.6, 175, 76)      # inches, data-units
    shadow_box(ax, x, y, w, h, PURP); trapezoid(ax, ...); token(ax, ...); arrow(ax, p0, p1); ...
    save(fig, "out.png")                      # also writes out.pdf
Coordinates are data units (x right, y up). Text sizes ~13-18 pt at figure width 17.5 in.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

plt.rcParams.update({"font.family": "Liberation Serif", "mathtext.fontset": "stix"})

BLUE = ("#dae8fc", "#6c8ebf")
PURP = ("#e1d5e7", "#9673a6")
GRN = ("#d5e8d4", "#82b366")
ORG = ("#ffe6cc", "#d79b00")
PINK = ("#f8cecc", "#b85450")
GREY = ("#f5f5f5", "#666666")
YEL = ("#fff2cc", "#d6b656")
WHITE = ("#ffffff", "#666666")
INK = "#1a1a1a"
LOSS = "#b85450"
DASHED = (0, (4, 2.5))


def canvas(w_in, h_in, xmax, ymax, dpi=110):
    fig = plt.figure(figsize=(w_in, h_in), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    return fig, ax


def shadow_box(ax, x, y, w, h, col, r=1.6, lw=1.6, ls="-", z=2, shadow=True):
    if shadow:
        ax.add_patch(FancyBboxPatch((x + 0.55, y - 0.55), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                    fc="#000000", ec="none", alpha=0.13, zorder=z - 0.5))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=col[0], ec=col[1],
                                lw=lw, ls=ls, zorder=z))


def trapezoid(ax, x, y, w, h, col, narrow_right=True, z=3, taper=0.22):
    """Encoder (narrow_right=True) or decoder (False) shape."""
    s = h * taper
    pts = [(x, y), (x + w, y + s), (x + w, y + h - s), (x, y + h)] if narrow_right else \
        [(x, y + s), (x + w, y), (x + w, y + h), (x, y + h - s)]
    ax.add_patch(Polygon([(px + 0.55, py - 0.55) for px, py in pts], closed=True, fc="#000000", ec="none",
                         alpha=0.13, zorder=z - 0.5))
    ax.add_patch(Polygon(pts, closed=True, fc=col[0], ec=col[1], lw=1.6, zorder=z))


def token(ax, x, y, s, col, txt=None, z=4, fs=15):
    ax.add_patch(Rectangle((x + 0.35, y - 0.35), s, s, fc="#000000", ec="none", alpha=0.13, zorder=z - 0.5))
    ax.add_patch(Rectangle((x, y), s, s, fc=col[0], ec=col[1], lw=1.5, zorder=z))
    if txt:
        ax.text(x + s / 2, y + s / 2, txt, ha="center", va="center", fontsize=fs, zorder=z + 1)


def arrow(ax, p0, p1, lw=1.7, c=INK, ls="-", style="-|>", rad=0.0, z=6, ms=15):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, color=c, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=0, shrinkB=0))


def polyline(ax, pts, c=INK, lw=1.7, ls="-", z=6):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=c, lw=lw, ls=ls, zorder=z, solid_capstyle="round")


def img(ax, path_or_array, x, y, w, h, z=4, cmap=None):
    a = plt.imread(path_or_array) if isinstance(path_or_array, str) else path_or_array
    ax.add_patch(Rectangle((x + 0.5, y - 0.5), w, h, fc="#000000", ec="none", alpha=0.15, zorder=z - 0.5))
    ax.imshow(a, extent=(x, x + w, y, y + h), zorder=z, aspect="auto", cmap=cmap)
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=INK, lw=1.4, zorder=z + 0.1))


def snow(ax, x, y, fs=17):
    """Frozen-module marker."""
    ax.text(x, y, "❄", fontsize=fs, family="DejaVu Sans", ha="center", va="center", zorder=8)


def plus(ax, x, y, r=1.6, z=7):
    """Circled sum node."""
    from matplotlib.patches import Circle
    ax.add_patch(Circle((x, y), r, fc="white", ec=INK, lw=1.5, zorder=z))
    ax.text(x, y - 0.1, "+", ha="center", va="center", fontsize=15, zorder=z + 1)


def text(ax, x, y, s, fs=16, **kw):
    kw.setdefault("ha", "center")
    kw.setdefault("va", "center")
    kw.setdefault("color", INK)
    kw.setdefault("zorder", 7)
    ax.text(x, y, s, fontsize=fs, **kw)


def save(fig, path, dpi=110):
    fig.savefig(path, dpi=dpi, facecolor="white")
    fig.savefig(path.rsplit(".", 1)[0] + ".pdf", facecolor="white")
