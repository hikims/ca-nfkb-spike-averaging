"""Fig: sign rule of the regularity effect for a fast single-stage Hill decoder (results/c04_sign_rule.csv):
Hill readout relative to the periodic train vs interval CV, threshold K = Kmult x periodic mean."""
import pandas as pd
import matplotlib.pyplot as plt
import plot_common as pc

ap = pc.parser(__doc__)
ap.set_defaults(width=6.8, height=2.4)
args = ap.parse_args()
pc.style(args.font)
d = pd.read_csv(f"{pc.RES}/c04_sign_rule.csv")
d = d[(d.gmu == 1.0) & (d.family == "gamma")]
fig, axs = plt.subplots(1, 3, figsize=(args.width, args.height), sharey=True)
for ax, km in zip(axs, [1.0, 1.5, 2.0]):
    for nH, g in d[d.Kmult == km].groupby("nH"):
        ax.plot(g.cv, g.hill_rel, marker="o", label=rf"$n_H={nH:g}$")
    ax.axhline(1, color="0.4", lw=0.8)
    ax.set_title(rf"$K={km:g}\,\langle X\rangle_{{\rm per}}$", fontsize=args.font)
    ax.set_xlabel(r"interval $c_v$")
axs[0].set_ylabel("Hill output / periodic")
axs[0].legend(frameon=True)
fig.tight_layout()
pc.save(fig, "fig_04_sign_rule", args.eps)
