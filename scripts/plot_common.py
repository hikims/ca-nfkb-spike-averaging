"""Shared figure style (as in the author's other projects): Computer Modern math, light grid, PNG + PDF (+ EPS with --eps)."""
import argparse
import os
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figure")


def parser(desc):
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--width", type=float, default=3.4)
    ap.add_argument("--height", type=float, default=2.6)
    ap.add_argument("--font", type=float, default=9)
    ap.add_argument("--eps", action="store_true", help="also write EPS (Overleaf)")
    return ap


def style(font=9):
    usetex = all(shutil.which(t) for t in ("latex", "dvipng", "gs"))
    matplotlib.rcParams.update({
        "text.usetex": usetex,
        "text.latex.preamble": r"\usepackage{amsmath,amssymb}",
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "CMU Serif", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "font.size": font, "axes.labelsize": font, "legend.fontsize": font - 1,
        "xtick.labelsize": font - 1, "ytick.labelsize": font - 1,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
        "lines.linewidth": 1.2, "lines.markersize": 4,
        "savefig.dpi": 300, "savefig.bbox": "tight",
    })


def _blend(rgba):
    """Opaque colour that a partly transparent colour shows on a white page."""
    r, g, b, a = rgba
    return (1 + (r - 1) * a, 1 + (g - 1) * a, 1 + (b - 1) * a, 1.0)


def _composite_fills(ax, fills, dpi=600):  # dpi: that of save_eps (EPS_DPI)
    """Replace the transparent fills of one axes, together with its grid lines, by an opaque image of what they look
    like on white. The image covers the axes box at the z-order of the fills, so nothing else may be drawn at or below
    that z-order (checked); the lines, markers and text of the axes stay vector graphics on top of it."""
    from matplotlib import colors as mc
    from matplotlib.image import BboxImage
    fig = ax.figure
    if ax.name != "rectilinear" or mc.to_rgba(ax.get_facecolor()) != (1.0, 1.0, 1.0, 1.0):
        raise NotImplementedError("flatten_alpha: transparent fills are handled only in rectangular axes on white")
    if any(not a.get_clip_on() for a in fills):
        raise NotImplementedError("flatten_alpha: a transparent fill is not clipped to its axes")
    keep = set(fills)
    zmax = max(a.get_zorder() for a in fills)
    axes_parts = {ax.patch, ax.xaxis, ax.yaxis, ax.title, ax._left_title, ax._right_title} | set(ax.spines.values())
    low = [a for a in ax.get_children()
           if a not in keep and a not in axes_parts and a.get_visible() and a.get_zorder() <= zmax]
    if low:
        raise NotImplementedError(f"flatten_alpha: other artists at or below the transparent fills: {low}")
    hidden = []

    def hide(a):
        if a.get_visible():
            a.set_visible(False); hidden.append(a)

    for a in fig.get_children():  # other axes, figure legends, figure texts
        if a is not ax and a is not fig.patch:
            hide(a)
    for a in ax.get_children():
        if a not in keep and a not in (ax.xaxis, ax.yaxis):
            hide(a)
    for axis in (ax.xaxis, ax.yaxis):  # of the axis objects only the grid lines stay
        hide(axis.label); hide(axis.offsetText)
        for t in axis.get_major_ticks() + axis.get_minor_ticks():
            for a in (t.tick1line, t.tick2line, t.label1, t.label2):
                hide(a)
    face, dpi0 = fig.get_facecolor(), fig.get_dpi()
    try:
        fig.set_facecolor("white"); fig.set_dpi(dpi)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba()).copy()
        x0, y0, x1, y1 = [int(round(v)) for v in ax.get_window_extent().extents]
        crop = buf[buf.shape[0] - y1:buf.shape[0] - y0, x0:x1, :3]
    finally:
        fig.set_dpi(dpi0); fig.set_facecolor(face)
        for a in hidden:
            a.set_visible(True)
    for a in fills:
        a.set_visible(False)
    ax.xaxis.grid(False); ax.yaxis.grid(False)  # the grid is in the image now
    im = BboxImage(ax.bbox, origin="upper", interpolation="nearest", zorder=min(a.get_zorder() for a in fills))
    im.set_data(crop)
    ax.add_artist(im)


def flatten_alpha(fig):
    """PostScript has no transparency (matplotlib would draw such artists fully opaque in the nominal colour).
    Replace every partly transparent colour by its blend with white, so that the EPS looks like the PDF wherever a
    transparent artist lies on white. Transparent fills of an axes are replaced, with its grid, by an image of their
    blend (600 dpi); for other artists that overlap (lines, markers), the upper one hides the lower one.
    Returns the number of artists changed. Call after the PDF and PNG are written: the figure is modified."""
    from matplotlib import collections as mcoll, colors as mc, lines as mlines, patches as mpatch, text as mtext
    n = 0

    def part(c):  # partly transparent
        return 0.0 < c[3] < 1.0

    # transparent fills (bands, which may overlap each other and lie under the grid): an opaque image, see _composite_fills
    for ax in fig.axes:
        fills = [a for a in list(ax.collections) + list(ax.patches)
                 if a.get_visible() and not (isinstance(a, mcoll.Collection) and a.get_array() is not None)
                 and any(part(c) for c in np.atleast_2d(a.get_facecolor()))]
        if fills:
            _composite_fills(ax, fills, dpi=EPS_DPI)
            n += len(fills)

    for art in fig.findobj():
        if not art.get_visible():
            continue
        if isinstance(art, mlines.Line2D):
            al = art.get_alpha()
            c = mc.to_rgba(art.get_color(), al)
            mfc, mec = art._markerfacecolor, art._markeredgecolor
            cols = {"mfc": None, "mec": None}
            for key, v in (("mfc", mfc), ("mec", mec)):
                if not (isinstance(v, str) and v in ("auto", "none")):
                    cols[key] = mc.to_rgba(v, al)
            if part(c) or any(v is not None and part(v) for v in cols.values()):
                art.set_alpha(None)
                art.set_color(_blend(c) if part(c) else c)
                if cols["mfc"] is not None:
                    art.set_markerfacecolor(_blend(cols["mfc"]) if part(cols["mfc"]) else cols["mfc"])
                if cols["mec"] is not None:
                    art.set_markeredgecolor(_blend(cols["mec"]) if part(cols["mec"]) else cols["mec"])
                n += 1
        elif isinstance(art, mcoll.Collection):
            if art.get_array() is not None:  # colours come from a colour map at draw time
                if art.get_alpha() is not None and np.ndim(art.get_alpha()) == 0 and 0 < art.get_alpha() < 1:
                    raise ValueError("flatten_alpha: colour-mapped collection with alpha is not supported")
                continue
            fc, ec = np.array(art.get_facecolor()), np.array(art.get_edgecolor())
            if any(part(c) for c in fc) or any(part(c) for c in ec):
                art.set_alpha(None)
                if len(fc):
                    art.set_facecolor([_blend(c) if part(c) else tuple(c) for c in fc])
                if len(ec):
                    art.set_edgecolor([_blend(c) if part(c) else tuple(c) for c in ec])
                n += 1
        elif isinstance(art, mpatch.Patch):
            fc, ec = art.get_facecolor(), art.get_edgecolor()
            if part(fc) or part(ec):
                art.set_alpha(None)
                art.set_facecolor(_blend(fc) if part(fc) else fc)
                art.set_edgecolor(_blend(ec) if part(ec) else ec)
                n += 1
        elif isinstance(art, mtext.Text):
            al = art.get_alpha()
            if al is not None and 0 < al < 1:
                c = mc.to_rgba(art.get_color(), al)
                art.set_alpha(None)
                art.set_color(_blend(c))
                n += 1
    return n


def _assert_opaque(fig):
    """Stop if a visible artist is still partly transparent (a case flatten_alpha does not cover)."""
    from matplotlib import collections as mcoll, colors as mc, image as mimage, lines as mlines, patches as mpatch, text as mtext

    def part(c):
        return 0.0 < c[3] < 1.0

    for art in fig.findobj():
        if not art.get_visible():
            continue
        al = art.get_alpha()
        bad = al is not None and np.any((np.asarray(al, dtype=float) > 0) & (np.asarray(al, dtype=float) < 1))
        if isinstance(art, (mcoll.Collection, mimage._ImageBase)) and art.get_array() is not None:
            bad = bad or bool(np.any(art.get_cmap()(np.linspace(0, 1, 16))[:, 3] < 1))
        elif isinstance(art, mcoll.Collection):
            bad = bad or any(part(c) for c in art.get_facecolor()) or any(part(c) for c in art.get_edgecolor())
        elif isinstance(art, mpatch.Patch):
            bad = bad or part(art.get_facecolor()) or part(art.get_edgecolor())
        elif isinstance(art, mlines.Line2D):
            cols = [art.get_color()] + [c for c in (art.get_markerfacecolor(), art.get_markeredgecolor())
                                        if not (isinstance(c, str) and c in ("auto", "none"))]
            bad = bad or any(part(mc.to_rgba(c)) for c in cols)
        elif isinstance(art, mtext.Text):
            bad = bad or part(mc.to_rgba(art.get_color()))
        if bad:
            raise ValueError(f"EPS: {art!r} is still partly transparent; extend flatten_alpha or make it opaque")


EPS_DPI = 600  # resolution of the raster parts of an EPS (images, composited bands); AIP asks 600 dpi for combination art


def save_eps(fig, path, **kw):
    """EPS without transparency (see flatten_alpha). Modifies the figure: write the other formats first."""
    flatten_alpha(fig)
    _assert_opaque(fig)
    fig.savefig(path, dpi=EPS_DPI, **kw)


def save(fig, name, eps=False):
    os.makedirs(FIG, exist_ok=True)
    for ext in ["png", "pdf"]:
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"))
    if eps:
        save_eps(fig, os.path.join(FIG, f"{name}.eps"))
    plt.close(fig)
    print("wrote", os.path.join(FIG, name) + ".{png,pdf" + (",eps" if eps else "") + "}")


FAMILY_STYLE = {"gamma": dict(color="C0", marker="o"), "invgauss": dict(color="C1", marker="s"),
                "lognormal": dict(color="C2", marker="^"), "periodic": dict(color="k", marker="x")}
FAMILY_LABEL = {"gamma": "gamma", "invgauss": "inverse Gaussian", "lognormal": "log-normal", "periodic": "periodic"}


# ---- paper figures (2026-12-01): one axes per figure, drawn at print size and included unscaled ---------------------
# Text is 10 pt (ticks 9 pt, smallest annotation 8 pt). Colour by job: one hue light -> dark for a magnitude (SEQ), two
# hues around a neutral grey for a signed quantity or a ratio to a reference (DIV), a fixed order of hues for
# categories (CAT). Numbers printed in a cell are black or white, whichever reads on the fill.
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

PAPER_FONT = 10
INK, INK2 = "#0b0b0b", "#52514e"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fd", "#c6dcf5", "#7fb0e8", "#2a78d6", "#17509a", "#0c2f61"])
DIV = LinearSegmentedColormap.from_list("div_blue_orange", ["#0c2f61", "#2a78d6", "#a9c9ee", "#ecebe8", "#f5b89c",
                                                             "#eb6834", "#8f3712"])
SEQ2 = LinearSegmentedColormap.from_list("seq_violet", ["#f7f6fd", "#d6d1f5", "#a79df0", "#6250d6", "#40329e", "#251b63"])
SEQ.set_bad("#ecebe8"); DIV.set_bad("#ecebe8"); SEQ2.set_bad("#ecebe8")


def paper_parser(desc, width=4.6, height=3.3):
    ap = parser(desc)
    ap.set_defaults(width=width, height=height, font=PAPER_FONT)
    return ap


def pct():
    return "\\%" if matplotlib.rcParams["text.usetex"] else "%"


def num(v, nd=2):
    """a number for a label: math mode gives a true minus sign"""
    return f"${v:.{nd}f}$"


def ink_on(rgba):
    r, g, b = rgba[:3]
    return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.45 else INK


def heat(ax, M, cmap, norm, texts=None, nd=2, x0=0.0, y0=0.0, fs=None, gap=1.6):
    """matrix M as cells with a white gap; row i is drawn at y = y0 + i, column j at x = x0 + j; every finite cell
    carries its number (or texts[i][j]). Call ax.invert_yaxis() to put row 0 on top."""
    M = np.asarray(M, float)
    ny, nx = M.shape
    qm = ax.pcolormesh(np.arange(nx + 1) + x0 - 0.5, np.arange(ny + 1) + y0 - 0.5, np.ma.masked_invalid(M), cmap=cmap,
                       norm=norm, edgecolors="white", linewidth=gap)
    fs = fs or matplotlib.rcParams["font.size"] - 1
    for i in range(ny):
        for j in range(nx):
            if np.isfinite(M[i, j]):
                s = texts[i][j] if texts is not None else num(M[i, j], nd)
                ax.text(x0 + j, y0 + i, s, ha="center", va="center", fontsize=fs, color=ink_on(cmap(norm(M[i, j]))),
                        linespacing=1.15)
    ax.grid(False)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    return qm
