"""Schematics of the input, the decoder tree and its reaction-diffusion version (line art; no result file is read).
The drawing is saved as two single images, to be included at scale 1.25 (text 10 pt):
  main_schematic     input train and cascade (parts a, b below);
  supp_rd_schematic  reaction-diffusion version (part c).
--all also writes the three-part drawing fig_00_schematic with panel letters.
(a) renewal square pulses C(t) of width w and cycle length T (gamma off-intervals, fixed seed), the saturated input
    u = S(C/(1+C)) on the same time axis, its mean ubar (dashed) and the two numbers that summarize the train;
(b) the tree of src/cascade.hpp (PARENT and NODE_NAME are read from the header) with the node rule, eq. (1) of main.tex;
(c) the cell z in (0,1) with K release sites (K = 5 drawn) and one independent train per site; CaS (node 0) is local,
    nodes i >= 1 diffuse with d (src/rd_cascade.hpp). The two profiles are an illustration (block-constant x_0 and a
    smoothed curve with zero slope at the ends), not model output.
--nucleus marks the read-out interval |z - zN| <= wN of r01/r02 (zN = 0.52, wN = 0.1); main.tex does not define it (off)."""
import os
import re

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import plot_common as pc

ap = pc.parser(__doc__)
ap.set_defaults(width=6.8, height=2.8)
ap.add_argument("--seed", type=int, default=4, help="seed of the drawn spike trains")
ap.add_argument("--nucleus", action="store_true", help="mark the read-out interval used in r01/r02")
ap.add_argument("--all", action="store_true", help="write the three-part drawing with panel letters instead")
args = ap.parse_args()
pc.style(args.font)
tex = plt.rcParams["text.usetex"]
FS, FT = args.font - 1, args.font      # all text at the tick-label size; panel headings at the axis-label size
W, H = 6.8, 2.8                        # drawing coordinates = inches at the default size
C_IN, C_CAS, C_DOWN, GREY = "C0", "C1", "C2", "0.45"
DASH = "--" if tex else "–"

fig = plt.figure(figsize=(args.width, args.height))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
rend = fig.canvas.get_renderer()


def tint(c, f=0.8):
    """flat light version of a colour (no transparency)"""
    return tuple(1 - (1 - np.array(to_rgb(c))) * (1 - f))


def text(x, y, s, ha="left", va="baseline", size=FS, **kw):
    return ax.text(x, y, s, ha=ha, va=va, fontsize=size, **kw)


def width_of(t):
    return t.get_window_extent(rend).width / fig.dpi * W / args.width


def arrow(p, q, style="-|>", color="k", lw=0.7, ms=6):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, shrinkA=0, shrinkB=0,
                                 zorder=3))


def line(x, y, **kw):
    kw.setdefault("lw", 0.7); kw.setdefault("color", "k"); kw.setdefault("solid_capstyle", "butt")
    ax.plot(x, y, **kw)


def renewal(rng, n, w, mu, cv, gap=0.0):
    """onsets of n square pulses of width w, i.i.d. gamma off-intervals with mean mu and CV cv (as in src/inputs.hpp);
    for legibility the train is redrawn until no off-interval is shorter than gap"""
    while True:
        off = rng.gamma(1 / cv**2, mu * cv**2, n)
        if off[1:].min() >= gap:
            return np.cumsum(off + w) - w


def pulses(on, w, t0, t1, lo, hi):
    t, y = [t0], [lo]
    for a in on:
        t += [a, a, a + w, a + w]; y += [lo, hi, hi, lo]
    return np.array(t + [t1]), np.array(y + [lo])


# ---- (a) input ---------------------------------------------------------------------------------------------------
XA0, XA1 = 0.44, 1.95                  # time axis
YC, HC, YU, HU = 2.00, 0.34, 1.20, 0.27   # baselines and pulse heights of C and u
text(0.04, 2.64, (r"(a) input: Ca$^{2+}$ spike train" if args.all else r"Input: Ca$^{2+}$ spike train"), size=FT)
rng = np.random.default_rng(args.seed)
NP, PW, MU, CV = 8, 1.0, 2.3, 0.6      # pulses, width, mean and CV of the off-interval (schematic values)
on = renewal(rng, NP, PW, MU, CV, gap=0.8 * PW)
on += 0.5 * MU - on[0]
tend = on[-1] + PW + 0.4 * MU
sx = (XA1 - XA0) / tend
on, pw = XA0 + sx * on, sx * PW
for y0, h, col in [(YC, HC, "k"), (YU, HU, C_IN)]:
    t, y = pulses(on, pw, XA0, XA1, y0, y0 + h)
    line(t, y, color=col, lw=0.9, solid_joinstyle="miter")
text(0.04, YC + 0.5 * HC, r"$C(t)$", va="center")
text(0.04, YU + 0.5 * HU, r"$u(t)$", va="center")
# pulse width w (inward arrows) on the pulse that ends the longest cycle, cycle length T (double arrow) on that cycle
jT = int(np.argmax(np.diff(on)))
jw = jT + 1
yw = YC + HC + 0.07
for xe, sgn in [(on[jw], -1), (on[jw] + pw, 1)]:
    line([xe, xe], [YC + HC + 0.02, yw + 0.04], lw=0.5)
    arrow((xe + sgn * 0.13, yw), (xe, yw), ms=5, lw=0.6)
text(on[jw] - 0.16, yw, r"$w$", ha="right", va="center")
yT = YC - 0.08
for xe in (on[jT], on[jT + 1]):
    line([xe, xe], [YC - 0.02, yT - 0.04], lw=0.5)
arrow((on[jT], yT), (on[jT + 1], yT), style="<|-|>", ms=5, lw=0.6)
text(0.5 * (on[jT] + on[jT + 1]), yT - 0.15, r"$T$", ha="center")
# saturation map, mean level, time axis
xm, ym0, ym1 = XA0 + 0.10, YC - 0.31, YU + HU + 0.09
arrow((xm, ym0), (xm, ym1), color=C_IN)
text(xm + 0.07, 0.5 * (ym0 + ym1), r"$u=S\bigl(C/(1+C)\bigr)$" if tex else r"$u=S(C/(1+C))$", va="center")
ub = YU + HU * PW / (PW + MU)          # ubar = u_off + q/m with u_off = 0, q = u_on w, m = w + mean off-interval
line([XA0, XA1 + 0.04], [ub, ub], color="k", lw=0.7, ls=(0, (4, 2.5)))
text(XA1 + 0.07, ub, r"$\bar u$", va="center")
arrow((XA0 - 0.03, YU - 0.07), (XA1 + 0.20, YU - 0.07), ms=5, lw=0.6)
text(XA1 + 0.17, YU - 0.21, r"$t$", ha="center")
line([0.06, 0.30], [0.80, 0.80], color="k", lw=0.7, ls=(0, (4, 2.5)))
text(0.36, 0.80, r"mean input $\bar u$", va="center")
text(0.06, 0.55, "integrated variability")
text(0.06, 0.25, r"$\displaystyle D_u=\int_{-\infty}^{\infty}\mathrm{Cov}\,(u(0),u(t))\,\mathrm{d}t$" if tex
     else r"$D_u=\int_{-\infty}^{\infty}\mathrm{Cov}\,(u(0),u(t))\,\mathrm{d}t$", va="center")

# ---- (b) cascade (well mixed) ---------------------------------------------------------------------------------------
XB0, XB1 = 2.22, 4.50
xc = 0.5 * (XB0 + XB1) + 0.12
text(XB0, 2.64, "(b) cascade (well mixed)" if args.all else "Cascade (well mixed)", size=FT)
src = open(os.path.join(pc.ROOT, "src", "cascade.hpp")).read()
PARENT = [int(v) for v in re.search(r"PARENT\s*=\s*\{([^}]*)\}", src).group(1).split(",")]
NAME = re.findall(r'"([^"]*)"', re.search(r"NODE_NAME\[NN\]\s*=\s*\{([^}]*)\}", src).group(1))
LABEL = {"CaS": "CaS", "TAK1_TAB": "TAK1/TAB", "NEMO_IKK": "NEMO/IKK", "IkBa_release": r"I$\kappa$B$\alpha$ release",
         "p50_p65": "p50/p65", "TNFa": r"TNF$\alpha$", "p100": "p100", "Phenotype_can": "phenotype"}
NN = len(PARENT)
depth = [0] * NN
for i in range(NN):
    j = i
    while PARENT[j] >= 0:
        depth[i] += 1; j = PARENT[j]
levels = [[i for i in range(NN) if depth[i] == l] for l in range(max(depth) + 1)]
BH, PAD, GAP = 0.19, 0.16, 0.10        # box height, horizontal padding of a label, gap between sibling boxes
lab = [text(0, 0, LABEL.get(NAME[i], NAME[i].replace("_", " ")), ha="center", zorder=4) for i in range(NN)]
bw = [width_of(t) + PAD for t in lab]
wchain = max(bw[l[0]] for l in levels if len(l) == 1)
pos = {}
y = 2.38
for l in levels:
    if len(l) == 1:
        bw[l[0]] = wchain
    else:
        y -= 0.08                      # more room for the branching arrows
    x = xc - 0.5 * (sum(bw[i] for i in l) + GAP * (len(l) - 1))
    if len(l) % 2:                     # the middle node of an odd level sits on the axis of the tree
        m = l[len(l) // 2]
        x = xc - 0.5 * bw[m] - sum(bw[i] + GAP for i in l[:len(l) // 2])
    for i in l:
        pos[i] = (x + 0.5 * bw[i], y); x += bw[i] + GAP
    y -= 0.285
for i in range(NN):
    x, y = pos[i]
    col = C_CAS if PARENT[i] < 0 else C_DOWN
    ax.add_patch(FancyBboxPatch((x - 0.5 * bw[i], y - 0.5 * BH), bw[i], BH, boxstyle="round,pad=0,rounding_size=0.045",
                                fc=tint(col), ec=col, lw=0.8, zorder=2))
    lab[i].set_position((x, y - 0.037))
    if len(levels[depth[i]]) == 1:     # node index: beside a chain node, below a sibling
        text(x + 0.5 * bw[i] + 0.06, y - 0.037, rf"$x_{i}$", color=GREY)
    else:
        text(x, y - 0.5 * BH - 0.115, rf"$x_{i}$", ha="center", color=GREY)
    p = PARENT[i]
    if p >= 0:
        xp, yp = pos[p]
        arrow((xp + 0.45 * (x - xp), yp - 0.5 * BH), (x, y + 0.5 * BH))
x0, y0 = pos[PARENT.index(-1)]
arrow((x0 - 0.5 * wchain - 0.36, y0), (x0 - 0.5 * wchain, y0), color=C_IN)
text(x0 - 0.5 * wchain - 0.40, y0, r"$u(t)$", ha="right", va="center")
text(XB0, 0.48, r"$\tau\,\dot x_0=(1-x_0)\,u(t)-s_0\,x_0$")
text(XB0, 0.30, r"$\tau\,\dot x_i=(1-x_i)\,S(b\,x_{p(i)})-x_i\,S(D_i)\ \ (i\geq 1)$")
text(XB0, 0.12, r"$S(z)=z/(1+z)$;\ \ slow: $\tau\gg$ spike interval" if tex
     else r"$S(z)=z/(1+z)$;  slow: $\tau\gg$ spike interval")

# ---- (c) reaction-diffusion version ------------------------------------------------------------------------------------
XC0, XC1 = 4.72, 6.74                  # the cell z in (0,1)
K = 5
zx = lambda z: XC0 + (XC1 - XC0) * np.asarray(z)
text(XC0 - 0.04, 2.64, rf"(c) reaction{DASH}diffusion cascade" if args.all else rf"Reaction{DASH}diffusion cascade", size=FT)
text(XC0, 2.42, r"$K$ sites, independent trains $u(z,t)$")
YB0, YB1 = 1.80, 1.94                  # the bar
ws = (XC1 - XC0) / K
TW = 9.0                               # time window of a site
for k in range(K):
    r = np.random.default_rng(100 * args.seed + k)
    a, b = XC0 + k * ws + 0.05, XC0 + (k + 1) * ws - 0.05
    o = renewal(r, 8, 0.8, 2.2, 0.7, gap=1.0)
    o = o - o[0] + r.uniform(0.4, 2.4)
    o = a + (b - a) / TW * o[o + 0.8 < TW - 0.3]
    t, y = pulses(o, 0.8 * (b - a) / TW, a, b, 2.10, 2.30)
    line(t, y, color=C_IN, lw=0.8, solid_joinstyle="miter")
    arrow((0.5 * (a + b), 2.07), (0.5 * (a + b), YB1 + 0.015), color=C_IN, ms=5, lw=0.6)
ax.add_patch(Rectangle((XC0, YB0), XC1 - XC0, YB1 - YB0, fc="0.93", ec="k", lw=0.8, zorder=2))
for k in range(1, K):
    line([XC0 + k * ws] * 2, [YB0, YB1], lw=0.6, zorder=3)
    line([XC0 + k * ws] * 2, [0.93, YB0], lw=0.5, color="0.7", ls=(0, (1, 2)), zorder=1)
text(XC0, YB0 - 0.15, r"$z=0$")
text(XC1, YB0 - 0.15, r"$z=1$", ha="right")
if args.nucleus:
    zN, wN = 0.52, 0.1                 # defaults of r01_rd_counting / r02_rd_first_order
    line(zx([zN - wN, zN - wN, zN + wN, zN + wN]), [YB0 - 0.03, YB0 - 0.06, YB0 - 0.06, YB0 - 0.03], lw=0.8)
    text(float(zx(zN)), YB0 - 0.18, "nucleus", ha="center", bbox=dict(fc="w", ec="none", pad=0.8))
# snapshot profiles (illustration): block-constant x_0, and a curve smoothed with zero slope at the ends
z = np.linspace(0, 1, 401)
lev = np.random.default_rng(args.seed + 7).permutation(np.linspace(0.2, 1.0, K))
x0p = lev[np.minimum(K - 1, (z * K).astype(int))]
rr = (0.09 / (z[1] - z[0])) ** 2
A = np.diag(np.full(z.size, 1 + 2 * rr)) - rr * (np.eye(z.size, k=1) + np.eye(z.size, k=-1))
A[0, 1] = A[-1, -2] = -2 * rr
xsp = np.linalg.solve(A, x0p)
YP, HP = 0.93, 0.62
line(zx([0, 1]), [YP, YP], lw=0.6)
line(zx(np.repeat(np.arange(K + 1) / K, 2)[1:-1]), YP + HP * np.repeat(lev, 2), color=C_CAS, lw=1.0,
     solid_joinstyle="miter")
line(zx(z), YP + HP * xsp, color=C_DOWN, lw=1.2)
line([XC0, XC0 + 0.22], [0.70, 0.70], color=C_CAS, lw=1.0)
text(XC0 + 0.28, 0.70, r"CaS $x_0$: local, no diffusion", va="center")
line([XC0, XC0 + 0.22], [0.51, 0.51], color=C_DOWN, lw=1.2)
text(XC0 + 0.28, 0.51, r"$x_i$ $(i\geq 1)$: diffusion $d$", va="center")
text(XC0, 0.30, r"$\tau\,\partial_t x_0=(1-x_0)\,u(z,t)-s_0\,x_0$")
text(XC0, 0.12, r"$\tau\,\partial_t x_i=d\,\partial_{zz}x_i+F_i$, no-flux ends")

if args.all:
    pc.save(fig, "fig_00_schematic", args.eps)
else:
    from matplotlib.transforms import Bbox
    sc = args.width / W
    parts = [("main_schematic", 0.0, 4.62), ("supp_rd_schematic", 4.62, W)]
    box = {name: Bbox([[x0 * sc, 0], [x1 * sc, H * args.height / H]]) for name, x0, x1 in parts}
    os.makedirs(pc.FIG, exist_ok=True)
    for name in box:
        for ext in ["png", "pdf"]:
            fig.savefig(os.path.join(pc.FIG, f"{name}.{ext}"), bbox_inches=box[name])
    if args.eps:  # after the other formats: the EPS writer replaces transparent colours in the figure
        for name in box:
            pc.save_eps(fig, os.path.join(pc.FIG, f"{name}.eps"), bbox_inches=box[name])
    for name in box:
        print("wrote", os.path.join(pc.FIG, name) + ".{png,pdf" + (",eps" if args.eps else "") + "}")
    plt.close(fig)
