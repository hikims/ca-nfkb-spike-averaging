"""supp_pathwise_rate: rate of the averaging theorem (Theorem 1) -- E sup_s |y - ybar| against tau
(results/c05_pathwise.csv); guides tau^{-1/2} (renewal) and tau^{-1} (periodic)."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plot_common as pc

ap = pc.paper_parser(__doc__)
args = ap.parse_args()
pc.style(args.font)
d = pd.read_csv(f"{pc.RES}/c05_pathwise.csv")
FAM = {"gamma": dict(color=pc.CAT[0], marker="o"), "invgauss": dict(color=pc.CAT[1], marker="s"), "periodic": dict(color=pc.INK, marker="x")}
fig, ax = plt.subplots(figsize=(args.width, args.height + 0.2))
for (fam, cv), g in d.groupby(["family", "cv"]):
    lab = pc.FAMILY_LABEL[fam] + ("" if fam == "periodic" else rf", $c_v={cv:g}$")
    ax.errorbar(g.tau, g.err_sup_mean, yerr=2 * g.err_sup_se, ls="-" if cv != 0.5 else "--", ms=5.5,
                mfc="white" if cv == 0.5 else None, label=lab, **FAM[fam])
t = np.array([30, 1920.0])
ax.plot(t, 0.5 * (t / 30) ** -0.5 * 0.2, color="0.5", lw=0.8, ls=":")
ax.plot(t, 0.5 * (t / 30) ** -1.0 * 0.1, color="0.5", lw=0.8, ls=":")
ax.text(900, 0.024, r"$\tau^{-1/2}$", color="0.3")
ax.text(900, 0.0009, r"$\tau^{-1}$", color="0.3")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_ylim(5e-4, 0.14)
ax.set_xlabel(r"$\tau$ (s)")
ax.set_ylabel(r"$\mathbb{E}\sup_{s\le5}|y-\bar y|_\infty$")
ax.legend(frameon=False, fontsize=args.font - 2, loc="lower left")
fig.tight_layout()
pc.save(fig, "supp_pathwise_rate", args.eps)
for (fam, cv), g in d.groupby(["family", "cv"]):
    s = np.polyfit(np.log(g.tau[g.tau >= 240]), np.log(g.err_sup_mean[g.tau >= 240]), 1)[0]
    print(f"{fam:9s} cv={cv:g}: slope (tau>=240) {s:.3f}")
