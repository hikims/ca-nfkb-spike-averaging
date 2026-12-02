"""How far the HEK293 Ca2+ spike trains are from a renewal process (results/c09_hek_renewal_pooled.csv, 196 segments), one
axes per figure. (The pooled correlations themselves are in main_hek_corr of plot_13_hek_drift.py.)
supp_hek_RK               R_K = 1 + 2 sum_{k<=K} rho_k against the largest lag K, raw and linearly detrended intervals, with
                          95 percent bootstrap intervals over segments (unbiased for a renewal train, too small for a
                          positively correlated one; see the calibration mode of c09).
supp_hek_window_variance  window variance of the square-pulse input, data over shuffled surrogate, against the window
                          length L in mean intervals: filled = fixed-time windows (pooled ratio estimator), open =
                          cycle-aligned windows (every segment normalised by its own renewal prediction).
Prints the plotted numbers and R_5 of the detrended intervals for the short and the long segments."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import plot_common as pc

ap = pc.paper_parser(__doc__)
args = ap.parse_args()
pc.style(args.font)
d = pd.read_csv(f"{pc.RES}/c09_hek_renewal_pooled.csv")
COL = {"raw": pc.CAT[1], "detrended": pc.CAT[0]}
MK = {"raw": "o", "detrended": "s"}
OFF = {"raw": -1, "detrended": 1}
LAB = {"raw": "no trend removed", "detrended": "linear trend removed"}


def sel(q, variant, subset="all"):
    return d[(d.quantity == q) & (d.variant == variant) & (d.subset == subset)].sort_values("k_or_L")


def bars(ax, g, x, **kw):
    ax.errorbar(x, g.estimate, yerr=[g.estimate - g.ci_lo, g.ci_hi - g.estimate], capsize=2.5, elinewidth=0.9, ms=5.5, **kw)


fig, ax = plt.subplots(figsize=(args.width, args.height))
for v in ("raw", "detrended"):
    g = sel("R", v)
    bars(ax, g, g.k_or_L + 0.06 * OFF[v], color=COL[v], marker=MK[v], label=LAB[v])
ax.axhline(1, color="0.4", lw=0.7, ls=":")
ax.text(5.25, 1.07, "renewal", fontsize=args.font - 2, color="0.3", ha="right", va="bottom")
ax.set_xticks(range(1, 6))
ax.set_xlabel(r"largest lag $K$")
ax.set_ylabel(r"$R_K=1+2\sum_{k\le K}\rho_k$")
ax.set_ylim(0.75, 5.3)
ax.legend(frameon=False, fontsize=args.font - 2, loc="upper left")
fig.tight_layout()
pc.save(fig, "supp_hek_RK", args.eps)

fig, ax = plt.subplots(figsize=(args.width, args.height))
for v in ("raw", "detrended"):
    g = sel("D_over_surr", v)
    bars(ax, g, g.k_or_L * 1.07 ** (OFF[v] * 0.6), color=COL[v], marker="o", ls="-")
    g = sel("Dcn_over_surr", v)
    bars(ax, g, g.k_or_L * 1.07 ** (OFF[v] * 2.2), color=COL[v], marker="s", mfc="white", ls="--")
ax.axhline(1, color="0.4", lw=0.7, ls=":")
ax.set_xscale("log", base=2)
Ls = sorted(sel("D_over_surr", "raw").k_or_L.unique())
ax.set_xticks(Ls)
ax.set_xticklabels([f"{x:g}" for x in Ls])
ax.set_xlim(Ls[0] / 1.35, Ls[-1] * 1.35)
ax.minorticks_off()
ax.set_xlabel(r"window length in mean intervals, $L/m$")
ax.set_ylabel("window variance, data / shuffled")
ax.set_ylim(0.75, 4.3)
h = [Line2D([], [], color=COL[v], lw=1.5, label=LAB[v]) for v in ("raw", "detrended")]
h += [Line2D([], [], color="0.3", marker="o", ms=5.5, ls="-", label="time windows"),
      Line2D([], [], color="0.3", marker="s", ms=5.5, mfc="white", ls="--", label="cycle windows")]
ax.legend(handles=h, frameon=False, fontsize=args.font - 2, loc="upper left", ncol=2, columnspacing=1.2)
fig.tight_layout()
pc.save(fig, "supp_hek_window_variance", args.eps)

for q in ("rho", "R", "D_over_surr", "Dcn_over_surr"):
    for v in ("raw", "detrended"):
        g = sel(q, v)
        print(f"{q:14s} {v:9s} " + "  ".join(f"{r.k_or_L:g}: {r.estimate:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]" for r in g.itertuples()))
for s in sorted(x for x in d.subset.unique() if x.startswith("n<=") or x.startswith("n>")):
    g = sel("R", "detrended", s)
    r = g.iloc[-1]
    print(f"R_{r.k_or_L:g} detrended, {s} ({int(r.n_segments)} segments): {r.estimate:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]")
if not np.isfinite(d.estimate).all():
    print("warning: non-finite estimates in the pooled table")
