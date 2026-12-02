"""O(1/tau) correction of every cascade node (results/c03_downstream.csv, sigma = 0), one axes per figure.
supp_downstream_nodes      node profile at the smallest tau, cv = 1: simulation (<x_i>/x*_i - 1, cross-fitted control
                           variate, +-2 bootstrap SE) and the first-order prediction c_i/(tau x*_i) (horizontal ticks).
                           Node 0's control-variate estimate equals the exact mean by construction (reference only).
supp_downstream_remainder  tau^2 x (simulation - prediction) for p50/p65 and the phenotype against tau: a constant
                           means an O(tau^-2) remainder."""
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import plot_common as pc

ap = pc.paper_parser(__doc__)
args = ap.parse_args()
pc.style(args.font)
d = pd.read_csv(f"{pc.RES}/c03_downstream.csv")
FAM = {"gamma": dict(color=pc.CAT[0], marker="o"), "invgauss": dict(color=pc.CAT[1], marker="s"), "lognormal": dict(color=pc.CAT[2], marker="^")}

fig, ax = plt.subplots(figsize=(5.0, 3.5))
t0 = d.tau.min()
for fam, g in d[(d.tau == t0) & (d.cv == 1.0)].groupby("family"):
    st = FAM[fam]
    off = {"gamma": -0.18, "invgauss": 0.0, "lognormal": 0.18}[fam]
    ax.errorbar(g.node + off, 100 * g.abs_cv, yerr=200 * g.abs_cv_se, ls="none", ms=5.5, label=pc.FAMILY_LABEL[fam], **st)
    ax.plot(g.node + off, 100 * g.pred, ls="none", marker="_", ms=11, mew=1.3, color=pc.INK)
ax.set_xticks(range(8))
ax.set_xticklabels(["CaS", "TAK1", "IKK", r"I$\kappa$B$\alpha$", "p50/p65", r"TNF$\alpha$", "p100", "phenotype"], rotation=40,
                   ha="right", rotation_mode="anchor")
ax.set_ylabel(rf"$\langle x_i\rangle/x_i^*-1$ ({pc.pct()})")
ax.grid(axis="x", visible=False)
h, l = ax.get_legend_handles_labels()
ax.legend(h + [Line2D([], [], ls="none", marker="_", ms=11, mew=1.3, color=pc.INK)], l + ["first-order prediction"],
          frameon=False, fontsize=args.font - 2, loc="upper left")
fig.tight_layout()
pc.save(fig, "supp_downstream_nodes", args.eps)

fig, ax = plt.subplots(figsize=(5.0, 3.5))
x = d[d.node > 0].copy()
x["t2res"] = (x.abs_cv - x.pred) * x.tau ** 2
x["t2se"] = 2 * x.abs_cv_se * x.tau ** 2
for (fam, cv), g in x[x.name.isin(["p50_p65", "Phenotype_can"])].groupby(["family", "cv"]):
    for nm, mk in [("p50_p65", "o"), ("Phenotype_can", "s")]:
        h = g[g.name == nm]
        ax.errorbar(h.tau, h.t2res, yerr=h.t2se, ls="-" if cv == 1.0 else "--", mfc="white" if cv < 1 else None, ms=5.5,
                    color=FAM[fam]["color"], marker=mk)
ax.axhline(0, color="0.5", lw=0.7)
ax.set_xscale("log")
taus = sorted(d.tau.unique())
ax.set_xticks(taus); ax.set_xticklabels([f"{t:g}" for t in taus]); ax.minorticks_off()
ax.set_xlabel(r"$\tau$ (s)")
ax.set_ylabel(r"$\tau^2\,[(\langle x_i\rangle/x_i^*-1)-c_i/(\tau x_i^*)]$ (s$^2$)")
ax.set_ylim(-6.2, 4.8)
hh = [Line2D([], [], color=FAM[f]["color"], lw=1.5, label=pc.FAMILY_LABEL[f]) for f in FAM]
hh += [Line2D([], [], color="0.3", marker="o", ms=5.5, ls="none", label="p50/p65"),
       Line2D([], [], color="0.3", marker="s", ms=5.5, ls="none", label="phenotype"),
       Line2D([], [], color="0.3", ls="-", label=r"$c_v=1$"), Line2D([], [], color="0.3", ls="--", label=r"$c_v=0.5$")]
ax.legend(handles=hh, frameon=False, fontsize=args.font - 2, loc="lower left", ncol=3, columnspacing=1.0, labelspacing=0.3)
fig.tight_layout()
pc.save(fig, "supp_downstream_remainder", args.eps)
