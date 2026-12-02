"""supp_ca_autocov: normalized autocovariance of the transformed input u of the well-mixed Ca2+ model against the lag, for four
amplitudes of the receptor noise (results/c15_ca_autocov.csv, c15_ca_autocov_summary.csv). The value 1 at lag zero is cut off;
the gray band is a representative scale of the sampling error at long lags (twice the largest of the four median
standard errors at lags of 300 s and more); it is not a confidence band."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plot_common as pc

ap = pc.paper_parser(__doc__)
args = ap.parse_args()
pc.style(args.font)
d = pd.read_csv(f"{pc.RES}/c15_ca_autocov.csv")
s = pd.read_csv(f"{pc.RES}/c15_ca_autocov_summary.csv").set_index("sigH")
fig, ax = plt.subplots(figsize=(args.width, args.height))
floor = 2 * s.tail_se.max()
ax.axhspan(-floor, floor, color="0.88", lw=0)
ax.axhline(0, color=pc.INK, lw=0.6)
levels = sorted(d.sigH.unique())
shade = np.linspace(0.45, 1.0, len(levels))             # one hue, light to dark with the noise amplitude
dash = ["-", (0, (5, 1.5)), (0, (3, 1.2, 1, 1.2)), (0, (1.2, 1.2))]
for k, lv in enumerate(levels):
    g = d[(d.sigH == lv) & (d.lag_s <= 200)]
    ax.plot(g.lag_s, g.acf, color=pc.SEQ(shade[k]), lw=1.5, ls=dash[k % len(dash)],
            label=rf"interval CV {s.cv[lv]:.2f} (mean interval {s.mean_isi_s[lv]:.0f} s)")
ax.set_xlim(0, 200)
ax.set_ylim(-0.16, 0.16)
ax.set_xlabel("lag (s)")
ax.set_ylabel(r"autocovariance of $u$, normalized")
ax.legend(frameon=False, fontsize=args.font - 1.5, loc="upper right")
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
fig.tight_layout()
pc.save(fig, "supp_ca_autocov", args.eps)
print(s[["mean_isi_s", "cv", "last_005_s", "last_002_s", "tail_max", "tail_se", "decay_time_s", "fit_points", "Du_lagmax", "Du_lagmax_se"]].to_string())
