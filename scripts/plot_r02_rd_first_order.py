"""Spatial first-order correction of the reaction-diffusion decoder, controlled test (results/rd/r02_*.csv): K = 20
independent renewal inputs (blocks), decoder diffusion d; one axes per figure.
main_rd_test      tau x relative correction of the domain-averaged mean against d: theory (lines, rd_theory.hpp) and
                  simulation (control-variate estimates, +-2 bootstrap SE; one marker per tau); d = 0 is drawn at 3e-7.
supp_rd_variance  tau x temporal variance (domain average) of p50/p65 against d: theory and simulation (dashed: K = 1).
supp_rd_profile   profile of the p50/p65 correction across the domain at the smallest tau for two values of d
                  (line: prediction, band: simulation +-2 SE)."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import plot_common as pc

ap = pc.paper_parser(__doc__)
args = ap.parse_args()
pc.style(args.font)
tex = plt.rcParams["text.usetex"]
r = pd.read_csv(f"{pc.RES}/rd/r02_first_order.csv")
th = pd.read_csv(f"{pc.RES}/rd/r02_theory_curve.csv")
pr = pd.read_csv(f"{pc.RES}/rd/r02_profile.csv")
K = int(r.K.iloc[0])
D0 = 3e-7                       # position of d = 0 on the log axis
xd = lambda d: np.where(d > 0, d, D0)
NODES = [(1, "TAK1", pc.CAT[0]), (4, "p50/p65", pc.CAT[1]), (7, "phenotype", pc.CAT[2])]
MK = {60: "o", 120: "s", 300: "^"}
XT = [D0, 1e-5, 1e-3, 1e-1, 1e1]
XL = ["0", r"$10^{-5}$", r"$10^{-3}$", r"$10^{-1}$", r"$10^{1}$"]
hm = [Line2D([], [], color="0.3", marker=MK.get(t, "o"), mfc="white", ms=5.5, ls="none", label=rf"$\tau={t:g}$ s") for t in sorted(r.tau.unique())]

fig, ax = plt.subplots(figsize=(args.width, args.height + 0.2))
for node, lab, col in NODES:
    t = th[(th.K == K) & (th.node == node)]
    ax.plot(xd(t.d), 100 * t.crel_dom, color=col, lw=1.3, label=lab)
    for tau, g in r[r.node == node].groupby("tau"):
        ax.errorbar(xd(g.d), 100 * tau * g.dom_cv, yerr=200 * tau * g.dom_cv_se, ls="none", color=col, marker=MK.get(tau, "o"),
                    mfc="white", ms=5.5)
ax.set_xscale("log"); ax.set_xticks(XT); ax.set_xticklabels(XL); ax.minorticks_off()
ax.set_xlabel(r"diffusion coefficient $d$ of the downstream species")
ax.set_ylabel(r"$\tau\times$ correction of the mean " + ("(\\%\\,s)" if tex else "(% s)"))
h, l = ax.get_legend_handles_labels()
ax.legend(handles=h + hm, frameon=False, fontsize=args.font - 2, loc="center left", bbox_to_anchor=(0.03, 0.55),
          labelspacing=0.3)
fig.tight_layout()
pc.save(fig, "main_rd_test", args.eps)

fig, ax = plt.subplots(figsize=(args.width, args.height + 0.2))
t = th[(th.K == K) & (th.node == 4)]
ax.plot(xd(t.d), t.tauvar_dom, color=pc.CAT[1], lw=1.3, label=rf"theory, $K={K}$")
t1 = th[(th.K == 1) & (th.node == 4)]
ax.plot(xd(t1.d), t1.tauvar_dom, color="0.5", lw=1.3, ls="--", label=r"theory, $K=1$")
for tau, g in r[r.node == 4].groupby("tau"):
    ax.errorbar(xd(g.d), g.tauvar_sim, yerr=2 * g.tauvar_se, ls="none", color=pc.CAT[1], marker=MK.get(tau, "o"), mfc="white", ms=5.5)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(XT); ax.set_xticklabels(XL); ax.minorticks_off()
ax.set_xlabel(r"diffusion coefficient $d$ of the downstream species")
ax.set_ylabel(r"$\tau\,\mathrm{Var}\,x_4$ (s)")
h, l = ax.get_legend_handles_labels()
ax.legend(handles=h + hm, frameon=False, fontsize=args.font - 2, loc="lower left")
fig.tight_layout()
pc.save(fig, "supp_rd_variance", args.eps)

fig, ax = plt.subplots(figsize=(args.width, args.height))
tau0 = pr.tau.min()
for d, col in zip(sorted(pr.d.unique())[1:4:2], [pc.CAT[1], pc.CAT[0]]):
    g = pr[(pr.tau == tau0) & (pr.d == d) & (pr.node == 4)]
    ax.fill_between(g.z, 100 * (g.sim - 2 * g.se), 100 * (g.sim + 2 * g.se), color=col, alpha=0.3, lw=0)
    ax.plot(g.z, 100 * g.pred, color=col, lw=1.3, label=rf"$d={d:g}$")
ax.set_xlabel(r"position $z$")
ax.set_ylabel(rf"correction of p50/p65 at $\tau={tau0:g}$ s ({pc.pct()})")
ax.legend(frameon=False, fontsize=args.font - 1, loc="center right")
fig.tight_layout()
pc.save(fig, "supp_rd_profile", args.eps)

x = r[r.node > 0].copy()
x["ratio"] = x.dom_cv / x.pred_dom
print("domain-mean correction, simulation/prediction (nodes 1-7):")
print(x.groupby(["tau", "d"]).ratio.agg(["min", "max"]).round(3).to_string())
print("variance, simulation/prediction (nodes 1-7):")
x["vr"] = x.tauvar_sim / x.pred_tauvar
print(x.groupby(["tau", "d"]).vr.agg(["min", "max"]).round(3).to_string())
