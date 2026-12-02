"""Fig: Theorem 3 at the input node -- exact Lemma 1 / first-order prediction vs tau (results/c02_node0_grid.csv)."""
import pandas as pd
import matplotlib.pyplot as plt
import plot_common as pc

ap = pc.parser(__doc__)
args = ap.parse_args()
pc.style(args.font)
d = pd.read_csv(f"{pc.RES}/c02_node0_grid.csv")
fig, ax = plt.subplots(figsize=(args.width, args.height))
for fam, g in d[d.cv == 1.0].groupby("family"):
    ax.plot(g.tau, g.ratio, label=pc.FAMILY_LABEL[fam], **pc.FAMILY_STYLE[fam])
for fam, g in d[d.cv == 0.5].groupby("family"):
    ax.plot(g.tau, g.ratio, ls="--", mfc="none", **pc.FAMILY_STYLE[fam])
ax.axhline(1, color="0.4", lw=0.8)
ax.set_xscale("log")
ax.set_xlabel(r"cascade time unit $\tau$ (s)")
ax.set_ylabel(r"exact / first-order correction")
ax.legend(title=r"$c_v=1$ (solid), $0.5$ (dashed)", frameon=True)
pc.save(fig, "fig_02_node0_theorem3", args.eps)
