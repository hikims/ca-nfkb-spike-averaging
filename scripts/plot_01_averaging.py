"""Fig: Theorem 2 (counting) -- relative error of the averaged cascade vs tau for the author's Ca2+ model traces and the
square-pulse protocols, sigma = 0 and 0.01 (results/c01_averaging.csv), node p50_p65."""
import pandas as pd
import matplotlib.pyplot as plt
import plot_common as pc

ap = pc.parser(__doc__)
ap.set_defaults(width=6.8, height=2.6)
args = ap.parse_args()
pc.style(args.font)
d = pd.read_csv(f"{pc.RES}/c01_averaging.csv")
d = d[d.node == "p50_p65"]
LAB = {"Ca_model_sigH0": r"Ca model, $c_v\approx0$", "Ca_model_sigH0.05": r"Ca model, $c_v\approx0.36$",
       "Ca_model_sigH0.09": r"Ca model, $c_v\approx0.54$", "pulse_regular60": "pulses, regular 60 s",
       "pulse_random60": "pulses, random 60 s", "pulse_gamma460": r"pulses, $\Gamma(4)$ 60 s",
       "pulse_regular120": "pulses, regular 120 s"}
fig, axs = plt.subplots(1, 2, figsize=(args.width, args.height), sharey=True)
for ax, sig in zip(axs, sorted(d.sigma.unique())):
    for name, g in d[d.sigma == sig].groupby("input", sort=False):
        if name not in LAB:
            continue
        ax.errorbar(g.tau, 100 * g.rel_mean, yerr=200 * g.rel_se.fillna(0), marker="o", label=LAB[name])
    ax.axhline(0, color="0.4", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel(r"$\tau$ (s)")
    ax.set_title(rf"$\sigma={sig:g}$", fontsize=args.font)
axs[0].set_ylabel("p65: simulation / x*(ubar) $-1$ (%)" if not plt.rcParams["text.usetex"] else r"p65: simulation / x*(ubar) $-1$ (\%)")
axs[1].legend(frameon=True, fontsize=args.font - 2)
fig.tight_layout()
pc.save(fig, "fig_01_averaging", args.eps)
