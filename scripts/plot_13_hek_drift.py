"""What carries the pooled serial correlation of the HEK293 interspike intervals (results/c13_hek_drift_pooled.csv and
c13_hek_drift_fit.csv), one axes per figure.
main_hek_corr        data: pooled, bias-corrected correlation rho_k of the residuals of a polynomial trend of degree p
                     (rows: none, linear as in the data papers, quadratic, cubic) at lags k = 1..5 (columns); every cell
                     carries the estimate and its 95 % segment-bootstrap interval; the last column is R_5 = 1 + 2 sum rho_k.
supp_hek_rho1_degree lag-1 correlation against the degree: data (all, short = at most 22 spikes, long segments) and three
                     synthetic families (mean and 2.5-97.5 % range over the realisations, all segments).
main_hek_dstat       lag-1 correlation of the first differences minus its permutation mean: data (band = 95 % bootstrap)
                     and synthetic families.
supp_hek_short_long  rho_1 after linear detrending in the short and the long segments: data and what the same estimator
                     returns for three synthetic families.
supp_hek_fit         z-scores of the data against every synthetic setting (rows) for the twelve statistics of the two
                     goodness-of-fit comparisons (columns), with the two empirical p-values."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import plot_common as pc

ap = pc.paper_parser(__doc__)
args = ap.parse_args()
pc.style(args.font)
d = pd.read_csv(f"{pc.RES}/c13_hek_drift_pooled.csv")
fit = pd.read_csv(f"{pc.RES}/c13_hek_drift_fit.csv")


def get(src, sub, q, order=None, lag=None):
    m = (d.source == src) & (d.subset == sub) & (d.quantity == q)
    if order is not None:
        m &= d.order == order
    if lag is not None:
        m &= d.lag == lag
    return d[m]


DEG = ["none", "linear", "quadratic", "cubic"]

# ---- main: heat map of rho_k by degree and lag ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.5, 3.3))
M = np.array([[get("data", "all", "rho", p, k).estimate.iloc[0] for k in range(1, 6)] for p in range(4)])
T = [[pc.num(get("data", "all", "rho", p, k).estimate.iloc[0]) + "\n"
      + r"{\footnotesize $%.2f$ to $%.2f$}" % (round(get("data", "all", "rho", p, k).lo.iloc[0], 2) + 0.0,
                                                 round(get("data", "all", "rho", p, k).hi.iloc[0], 2) + 0.0)
      for k in range(1, 6)] for p in range(4)]
if not plt.rcParams["text.usetex"]:
    T = [[s.replace(r"{\footnotesize ", "").replace("}", "") for s in row] for row in T]
norm = Normalize(0, 0.4)
qm = pc.heat(ax, M, pc.SEQ, norm, texts=T, fs=args.font)
for p in range(4):
    r = get("data", "all", "R5", p).iloc[0]
    ax.text(5.05, p, pc.num(r.estimate, 1) + "\n" + (r"{\footnotesize $%.1f$ to $%.1f$}" if plt.rcParams["text.usetex"] else "%.1f to %.1f")
            % (r.lo, r.hi), ha="center", va="center", fontsize=args.font, linespacing=1.15)
ax.set_xticks(list(range(5)) + [5.05])
ax.set_xticklabels([str(k) for k in range(1, 6)] + [r"$R_5$"])
ax.set_xlim(-0.5, 5.62)
ax.set_yticks(range(4))
ax.set_yticklabels(DEG)
ax.invert_yaxis()
ax.set_xlabel(r"lag $k$ (intervals)" + " " * 24)
ax.set_ylabel("trend removed")
cb = fig.colorbar(qm, ax=ax, pad=0.02, ticks=[0, 0.1, 0.2, 0.3, 0.4])
cb.set_label(r"pooled correlation $\rho_k$")
cb.outline.set_visible(False)
fig.tight_layout()
pc.save(fig, "main_hek_corr", args.eps)

# ---- supplement: lag-1 correlation against the degree ----------------------------------------------------------------------
P = [1, 2, 3]
FAM = [("fast:0.2", pc.CAT[2], "short memory"), ("slow:0.5:0.95", pc.CAT[0], "slow modulation"), ("sin:0.8:1", pc.CAT[1], "drift, one cycle")]
fig, ax = plt.subplots(figsize=(args.width, args.height + 0.4))
for tag, col, lab in FAM:
    g = pd.concat([get(tag, "all", "rho", order=p, lag=1) for p in P])
    if len(g) == len(P):
        ax.fill_between(P, g.lo, g.hi, color=col, alpha=0.18, lw=0)
        ax.plot(P, g.estimate, color=col, lw=1.3, ls="--", label=lab)
for sub, mk, col, lab in [("all", "o", pc.INK, "data, all"), ("short", "v", "0.5", "data, short"), ("long", "^", pc.CAT[7], "data, long")]:
    g = pd.concat([get("data", sub, "rho", order=p, lag=1) for p in P])
    off = {"all": 0.0, "short": -0.06, "long": 0.06}[sub]
    ax.errorbar(np.array(P) + off, g.estimate, yerr=[g.estimate - g.lo, g.hi - g.estimate], color=col, marker=mk, ms=5.5,
                lw=1.2, capsize=2, label=lab)
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(P)
ax.set_xticklabels(DEG[1:])
ax.set_xlabel("trend removed")
ax.set_ylabel(r"lag-1 correlation $\rho_1$")
ax.set_ylim(-0.05, 0.52)
ax.legend(frameon=False, fontsize=args.font - 2, ncol=2, loc="upper center", columnspacing=1.2)
fig.tight_layout()
pc.save(fig, "supp_hek_rho1_degree", args.eps)

# ---- supplement: difference statistic ---------------------------------------------------------------------------------------
tags = [("ren", "renewal"), ("fast:0.1", r"short memory, $0.1^k$"), ("fast:0.2", r"short memory, $0.2^k$"),
        ("fast:0.3", r"short memory, $0.3^k$"), ("slow:0.5:0.8", r"slow modulation, $0.8^k$"),
        ("slow:0.5:0.95", r"slow modulation, $0.95^k$"), ("sin:0.6:2", "drift, two cycles"), ("sin:0.8:1", "drift, one cycle")]
fig, ax = plt.subplots(figsize=(5.2, 3.3))
g0 = get("data", "all", "dstat").iloc[0]
ax.axvspan(g0.lo, g0.hi, color="0.6", alpha=0.3, lw=0)
ax.axvline(g0.estimate, color=pc.INK, lw=1.2)
ys, names = [], []
for i, (tag, lab) in enumerate(tags):
    g = get(tag, "all", "dstat")
    if g.empty:
        continue
    g = g.iloc[0]
    col = pc.CAT[2] if tag.startswith("fast") else (pc.CAT[0] if tag.startswith("slow") else (pc.CAT[1] if tag.startswith("sin") else "0.4"))
    ax.errorbar([g.estimate], [i], xerr=[[g.estimate - g.lo], [g.hi - g.estimate]], color=col, marker="s", ms=5.5, capsize=2.5)
    ys.append(i); names.append(lab)
ax.axvline(0, color="k", lw=0.6, ls=":")
ax.set_yticks(ys)
ax.set_yticklabels(names)
ax.invert_yaxis()
ax.grid(axis="y", visible=False)
ax.set_xlabel("difference statistic")
ax.legend(handles=[Line2D([], [], color=pc.INK, lw=1.2, label="data (band: 95\\% interval)" if plt.rcParams["text.usetex"] else "data (band: 95% interval)")],
          frameon=False, fontsize=args.font - 2, loc="lower right")
fig.tight_layout()
pc.save(fig, "main_hek_dstat", args.eps)

# ---- supplement: short against long segments ----------------------------------------------------------------------------------
grp = [("data", pc.INK, "data"), ("fast:0.2", pc.CAT[2], "short\nmemory"), ("slow:0.5:0.95", pc.CAT[0], "slow\nmodulation"),
       ("sin:0.6:2", pc.CAT[1], "drift,\ntwo cycles")]
fig, ax = plt.subplots(figsize=(args.width, args.height))
for i, (tag, col, lab) in enumerate(grp):
    for j, (sub, mk) in enumerate([("short", "v"), ("long", "^")]):
        g = get(tag, sub, "rho", order=1, lag=1)
        if g.empty:
            continue
        g = g.iloc[0]
        ax.errorbar([i + (j - 0.5) * 0.3], [g.estimate], yerr=[[g.estimate - g.lo], [g.hi - g.estimate]], color=col, marker=mk,
                    ms=6.5, capsize=2.5, mfc=col if j else "white")
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(range(len(grp)))
ax.set_xticklabels([g[2] for g in grp])
ax.grid(axis="x", visible=False)
ax.set_ylabel(r"$\rho_1$ (linear trend removed)")
ax.set_ylim(-0.01, 0.36)
ax.legend(handles=[Line2D([], [], color="0.3", marker="v", ms=6.5, mfc="white", ls="", label="short segments (at most 22 spikes)"),
                   Line2D([], [], color="0.3", marker="^", ms=6.5, ls="", label="long segments")],
          frameon=False, fontsize=args.font - 2, loc="upper left")
fig.tight_layout()
pc.save(fig, "supp_hek_short_long", args.eps)

# ---- supplement: z-scores of the data against every synthetic setting ------------------------------------------------------------
ZC = [c for c in fit.columns if c.startswith("z_")]
ZL = {"z_rho1_p1": "$\\rho_1$\n$p{=}1$\nall", "z_rho3_p1": "$\\rho_3$\n$p{=}1$\nall", "z_rho5_p1": "$\\rho_5$\n$p{=}1$\nall",
      "z_rho1_p2": "$\\rho_1$\n$p{=}2$\nall", "z_rho3_p2": "$\\rho_3$\n$p{=}2$\nall", "z_rho1_p3": "$\\rho_1$\n$p{=}3$\nall",
      "z_rho3_p3": "$\\rho_3$\n$p{=}3$\nall", "z_dstat": "diff.\nstat.\nall", "z_rho1_p1_short": "$\\rho_1$\n$p{=}1$\nshort",
      "z_rho1_p1_long": "$\\rho_1$\n$p{=}1$\nlong", "z_rho1_p3_short": "$\\rho_1$\n$p{=}3$\nshort",
      "z_rho1_p3_long": "$\\rho_1$\n$p{=}3$\nlong"}


def famlab(r):
    dash = "--" if plt.rcParams["text.usetex"] else "-"
    if r.kind == "ren":
        return "renewal"
    if r.kind == "fast":
        return rf"short memory, ${r.par1:g}^k$"
    if r.kind == "slow":
        return rf"slow modulation, ${r.par1:g}\times{r.par2:g}^k$"
    if r.kind == "sin":
        return rf"drift, $\leq{r.par2:g}$ cycle{'s' if r.par2 > 1 else ''}, $\kappa={r.par1:g}$"
    if r.kind == "exp":
        return rf"relaxation, $\kappa={r.par1:g}$"
    if r.kind == "per":
        return rf"sinusoid, period {r.par2:g}{dash}{r.par3:g}, $\kappa={r.par1:g}$"
    return r.family


Zm = fit[ZC].to_numpy()
fig, ax = plt.subplots(figsize=(6.5, 7.2))
norm = Normalize(-6, 6)
qm = pc.heat(ax, np.clip(Zm, -6, 6), pc.DIV, norm, texts=[[pc.num(v, 0 if abs(v) >= 9.95 else 1) for v in row] for row in Zm],
             fs=args.font - 2, gap=1.0)
for i, r in enumerate(fit.itertuples()):
    for j, v in enumerate((r.p_emp, r.p2_emp)):
        ax.text(len(ZC) + 0.4 + 1.3 * j, i, pc.num(v, 4 if v < 0.01 else 3), ha="center", va="center", fontsize=args.font - 2)
ax.set_xticks(list(range(len(ZC))) + [len(ZC) + 0.4, len(ZC) + 1.7])
ax.set_xticklabels([ZL.get(c, c) for c in ZC] + ["$p$\nfirst\ntest", "$p$\nsecond\ntest"], fontsize=args.font - 2, linespacing=1.1)
ax.xaxis.tick_top()
ax.tick_params(length=0)
ax.set_xlim(-0.5, len(ZC) + 2.4)
ax.set_yticks(range(len(fit)))
ax.set_yticklabels([famlab(r) for r in fit.itertuples()], fontsize=args.font - 1.5)
ax.invert_yaxis()
ax.axvline(7.5, color="white", lw=4)
cb = fig.colorbar(qm, ax=ax, orientation="horizontal", pad=0.03, fraction=0.035, aspect=40, ticks=[-6, -3, 0, 3, 6])
cb.set_label("data minus synthetic mean, in synthetic standard deviations")
cb.outline.set_visible(False)
fig.tight_layout()
pc.save(fig, "supp_hek_fit", args.eps)
