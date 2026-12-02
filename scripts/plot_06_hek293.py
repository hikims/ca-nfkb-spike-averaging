"""Fig: counting theorem applied to the HEK293 Ca2+ spike trains (results/c06_hek293.csv, load=width).
(a) predicted p50/p65 against the input mean ubar = u_p W/Tav for every segment, coloured by dose;
(b) size of the first-order irregularity correction |c_4/tau| (tau = 60 s and 300 s) against the ISI CV.
Prints the variance decomposition of log p65 across segments (counting part vs irregularity part)."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plot_common as pc

ap = pc.parser(__doc__)
ap.set_defaults(width=6.8, height=2.6)
args = ap.parse_args()
pc.style(args.font)
d = pd.read_csv(f"{pc.RES}/c06_hek293.csv")
x = d[(d.name == "p50_p65") & (d.load == "width")]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(args.width, args.height))
g = x[x.tau == 60]
sc = a1.scatter(g.ubar, g.xstar, c=np.log(g.dose), cmap="viridis", s=10)
cb = fig.colorbar(sc, ax=a1, ticks=np.log([3, 5, 10, 15, 30]))
cb.ax.set_yticklabels(["3", "5", "10", "15", "30"]); cb.set_label(r"carbachol ($\mu$M)")
a1.set_xscale("log")
a1.set_xlabel(r"$\bar u=u_pW/T_{\rm av}$"); a1.set_ylabel(r"predicted p50/p65 $x_4^*$")
a1.set_title("(a) one curve for every cell", fontsize=args.font)
for tau, mk in [(60, "o"), (300, "s")]:
    gg = x[x.tau == tau]
    a2.scatter(gg.CV, 100 * gg.rel_first.abs(), s=8, marker=mk, label=rf"$\tau={tau}$ s")
a2.set_xscale("log"); a2.set_yscale("log")
a2.axvline(1.0, color="0.5", lw=0.7, ls=":")
a2.set_xlabel("ISI CV of the segment")
a2.set_ylabel(r"$|c_4/\tau|$ (%)" if not plt.rcParams["text.usetex"] else r"$|c_4/\tau|$ (\%)")
a2.set_title("(b) irregularity correction", fontsize=args.font)
a2.legend(frameon=True)
fig.tight_layout()
pc.save(fig, "fig_06_hek293", args.eps)

for tau in [60, 300]:
    gg = x[(x.tau == tau)]
    lc = np.log(gg.xstar); li = np.log1p(gg.rel_first)
    print(f"tau={tau}: var(log x*) {lc.var():.4f}, var(log(1+c/tau)) {li.var():.6f}, "
          f"share of irregularity {li.var()/(lc+li).var()*100:.2f}%  (segments with CV>1: {(gg.CV>1).sum()})")
print("median predicted p65 by dose:", x[x.tau == 60].groupby("dose").xstar.median().round(4).to_dict())
