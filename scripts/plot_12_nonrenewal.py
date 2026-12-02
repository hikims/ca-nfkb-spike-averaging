"""First-order correction for non-renewal inputs (results/c12_nonrenewal.csv, c12_hek_slow*.csv; sigma = 0), one axes per
figure. Square pulses whose off-intervals follow a hidden two-state Markov chain (a, c_w, lambda); lambda = 0 is renewal.
main_nonrenewal_approach  p50/p65: simulated shift divided by the asymptotic first-order prediction with the correlated Du
                      against tau, one curve per train (six trains, labelled by R = 1 + 2 sum rho_k at the left end). The
                      ring on a curve marks tau = correlation time of the train, (w + mu)/(1 - |lambda|). The train R = 20
                      is the slowly modulated one of c12_hek_slow (tau = 60, 300, 1200 s) completed by c12_hek_slow_fill
                      (tau = 120, 600, 2400 s; independent trains, seed 2).
                      (The values are Table tab:nrmap of the supplement, scripts/make_supp_tables.py.)
supp_nonrenewal_shift p50/p65: -tau x (<x>/x* - 1) against tau for the five trains of c12_nonrenewal.csv. Solid horizontal
                      lines: prediction with the correlated Du; dashed: renewal-only prediction.
supp_nonrenewal_ratio simulation / prediction of all 8 nodes against tau / correlation time (filled: p50/p65)."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import plot_common as pc

ap = pc.paper_parser(__doc__)
args = ap.parse_args()
pc.style(args.font)
tex = plt.rcParams["text.usetex"]
d = pd.read_csv(f"{pc.RES}/c12_nonrenewal.csv")
slow = pd.concat([pd.read_csv(f"{pc.RES}/c12_hek_slow.csv"), pd.read_csv(f"{pc.RES}/c12_hek_slow_fill.csv")])
slow = slow[slow.lam > 0]

# ---- main: heat map of simulation / asymptotic prediction, node 4 ------------------------------------------------------
taus = np.sort(d.tau.unique())
x = pd.concat([d, slow[slow.tau.isin(taus)]])
x = x[x.node == 4].copy()
x["ratio"] = x.abs_cv / x.pred
x["key"] = list(zip(x.a, x.cvw, x.lam))
info = x.groupby("key").agg(R=("R", "first"), tc=("corr_time_s", "first")).sort_values("R")
M = np.array([[x[(x.key == k) & (x.tau == t)].ratio.mean() for t in taus] for k in info.index])
rlab = [("1 (renewal)" if abs(R - 1) < 1e-9 else (f"{R:.1f}" if R < 8.5 else f"{R:.0f}")) for R in info.R]
se = np.array([[(x[(x.key == k) & (x.tau == t)].abs_cv_se / x[(x.key == k) & (x.tau == t)].pred.abs()).mean() for t in taus] for k in info.index])

# ---- main: line chart, one curve per train ------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(5.4, 3.7))
cols = pc.SEQ(np.linspace(0.38, 1.0, len(info)))
ax.axhline(1.0, color=pc.INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
ylab = M[:, 0].copy()                        # label positions at the left end, pushed apart where curves start close
order = np.argsort(ylab)
for a_, b_ in zip(order[:-1], order[1:]):
    if ylab[b_] - ylab[a_] < 0.075:
        ylab[b_] = ylab[a_] + 0.075
for i, k in enumerate(info.index):
    ax.errorbar(taus, M[i], yerr=2 * se[i], color=cols[i], lw=1.6, marker="o", ms=4.5, capsize=0, zorder=3)
    j = np.where(np.isclose(taus, info.tc[k]))[0]
    if len(j):
        ax.plot([taus[j[0]]], [M[i, j[0]]], ls="none", marker="o", ms=10.5, mfc="none", mec=pc.INK, mew=1.1, zorder=4)
    ax.text(taus[0] / 1.16, ylab[i], rf"$R={rlab[i].split()[0]}$", ha="right", va="center", fontsize=args.font - 1, color=pc.INK)
ax.set_xscale("log")
ax.set_xticks(taus)
ax.set_xticklabels([f"{t:g}" for t in taus])
ax.minorticks_off()
ax.set_xlim(taus[0] / 2.15, taus[-1] * 1.15)
ax.set_ylim(0.15, 1.27)
ax.set_xlabel(r"cascade time scale $\tau$ (s)")
ax.set_ylabel("simulated shift / first-order prediction")
ax.grid(axis="x", visible=False)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.legend(handles=[Line2D([], [], ls="none", marker="o", ms=10.5, mfc="none", mec=pc.INK, mew=1.1,
                          label=r"$\tau$ = correlation time of the train"),
                   Line2D([], [], color=pc.INK2, lw=0.9, ls=(0, (4, 3)), label="first-order prediction")],
          frameon=False, loc="lower right", fontsize=args.font - 1)
fig.tight_layout()
pc.save(fig, "main_nonrenewal_approach", args.eps)

print("rows (a, cvw, lam), R, correlation time:")
for k in info.index:
    print(f"  {k}  R = {info.R[k]:.3f}  t_corr = {info.tc[k]:g} s   " + "  ".join(f"{v:.3f}" for v in M[list(info.index).index(k)]))

# ---- styles of the two supplementary figures ---------------------------------------------------------------------------
cases = list(d.groupby(["a", "cvw", "lam"], sort=False).groups.keys())
fam_key = max(set((a, cw) for a, cw, _ in cases), key=lambda k: sum((a, cw) == k for a, cw, _ in cases))
fam = sorted([c for c in cases if c[:2] == fam_key], key=lambda c: c[2])
other = [c for c in cases if c[:2] != fam_key]
blues = pc.SEQ(np.linspace(0.38, 1.0, len(fam)))
MK_F, MK_O = ["v", "o", "^", "s", "D", "<", ">"], ["P", "X", "*"]
STY = {c: dict(color=blues[k], marker=MK_F[k % len(MK_F)]) for k, c in enumerate(fam)}
STY.update({c: dict(color=pc.CAT[1], marker=MK_O[k % 3]) for k, c in enumerate(other)})


def label(c):
    a, cw, lam = c
    R = d[(d.a == a) & (d.cvw == cw) & (d.lam == lam)].R.iloc[0]
    return rf"$\lambda={lam:g}$ ($R={R:.1f}$)" if c in fam else rf"$a={a:g}$, $\lambda={lam:g}$ ($R={R:.1f}$)"


handles = [Line2D([], [], ls="none", ms=5.5, mec="k", mew=0.5, label=label(c), **STY[c]) for c in fam + other]

# ---- supplement: -tau x relative correction against tau, node 4 ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(5.0, 3.6))
xl = (taus.min() / 1.25, taus.max() * 1.25)
for c in fam + other:
    g = d[(d.a == c[0]) & (d.cvw == c[1]) & (d.lam == c[2]) & (d.node == 4)].sort_values("tau")
    st = STY[c]
    ax.plot(xl, [-100 * (g.tau * g.pred).iloc[0]] * 2, color=st["color"], lw=1.3, zorder=2)
    ax.errorbar(g.tau, -100 * g.tau * g.abs_cv, yerr=200 * g.tau * g.abs_cv_se, ls="-", lw=0.6, ms=5.5, mec="k", mew=0.5,
                capsize=2, elinewidth=0.8, zorder=4, **st)
gf = d[(d.a == fam[0][0]) & (d.cvw == fam[0][1]) & (d.node == 4)]
ax.plot(xl, [-100 * (gf.tau * gf.pred_ren).iloc[0]] * 2, color="k", ls=(0, (4, 3)), lw=1.0, zorder=3)
for c in other:
    g = d[(d.a == c[0]) & (d.cvw == c[1]) & (d.lam == c[2]) & (d.node == 4)]
    ax.plot(xl, [-100 * (g.tau * g.pred_ren).iloc[0]] * 2, color=STY[c]["color"], ls=(0, (4, 3)), lw=1.0, zorder=3)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(*xl)
ax.set_xticks(taus); ax.set_xticklabels([f"{t:g}" for t in taus]); ax.minorticks_off()
ax.set_yticks([30, 50, 100, 200, 500, 1000]); ax.set_yticklabels(["30", "50", "100", "200", "500", "1000"])
ax.set_ylim(27, 6000)
ax.set_xlabel(r"$\tau$ (s)")
ax.set_ylabel(r"$-\tau\,(\langle x_4\rangle/x_4^*-1)$ " + ("(\\%\\,s)" if tex else "(% s)"))
ax.legend(handles=handles + [Line2D([], [], color="0.3", lw=1.3, label=r"prediction with $R$"),
                             Line2D([], [], color="0.3", lw=1.0, ls=(0, (4, 3)), label="renewal value")],
          frameon=False, fontsize=args.font - 2, loc="upper left", ncol=2, columnspacing=1.0, labelspacing=0.3, handlelength=1.8)
fig.tight_layout()
pc.save(fig, "supp_nonrenewal_shift", args.eps)

# ---- supplement: simulation / prediction of every node against tau / correlation time ------------------------------------
fig, ax = plt.subplots(figsize=(5.0, 3.6))
ax.axhline(1.0, color="0.4", lw=0.8, zorder=1)
for c in fam + other:
    g = d[(d.a == c[0]) & (d.cvw == c[1]) & (d.lam == c[2])]
    st = STY[c]
    for node, h in g.groupby("node"):
        h = h.sort_values("tau")
        main = node == 4
        ax.errorbar(h.tau / h.corr_time_s, h.abs_cv / h.pred, yerr=2 * h.abs_cv_se / h.pred.abs(), ls="-", lw=0.5,
                    ms=5.5 if main else 3.5, mfc=st["color"] if main else "none", mec="k" if main else st["color"],
                    mew=0.5 if main else 0.6, elinewidth=0.6, zorder=4 if main else 3, **st)
ax.set_xscale("log")
ax.set_xlabel(r"$\tau$ / correlation time of the train")
ax.set_ylabel("simulation / prediction")
ax.legend(handles=handles, frameon=False, fontsize=args.font - 2, loc="lower right", labelspacing=0.3)
fig.tight_layout()
pc.save(fig, "supp_nonrenewal_ratio", args.eps)
