"""Main figure: effect of irregular timing on p50/p65 on the plane (mean interval m, interval CV) at tau = 60 s.
Colour and contour lines: first-order prediction of Theorem 2, -c_4/(tau x*_4) in percent (results/c14_correction_map.csv;
square pulses of fixed load, zero baseline; the prediction depends on the interval law only through m and CV; it is zero
for a periodic train).
Circles: simulated timing effect for gamma intervals, 1 - <x_4>_irregular/<x_4>_periodic at the same rate and load
(results/c14_sim_m*.csv, runs of c03_downstream, column exc_cv), filled on the same colour scale: a circle that cannot be
told from its surroundings agrees with the prediction.
The periodic train itself lies below the averaged equilibrium x*_4(ubar) by an O(tau^-2) amount P; with A = abs_cv
(irregular against x*) and E = exc_cv (irregular against periodic), 1 + A = (1 + E)(1 + P), so P = (1 + A)/(1 + E) - 1.
It is printed with the ratios simulation/prediction."""
import glob
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.lines import Line2D
import plot_common as pc

ap = pc.paper_parser(__doc__, width=5.5, height=3.8)
args = ap.parse_args()
pc.style(args.font)
W_PULSE = 5.0
t = pd.read_csv(f"{pc.RES}/c14_correction_map.csv")
ms, cvs = np.sort(t.m.unique()), np.sort(t.cv.unique())
Z = -100 * t.pivot(index="cv", columns="m", values="rel4").loc[cvs, ms].to_numpy()
tau = t.tau.iloc[0]

sim = []
for f in sorted(glob.glob(f"{pc.RES}/c14_sim_m*.csv")):
    if f.endswith("_replicates.csv") or os.path.getsize(f) == 0:
        continue
    m = float(f.split("_m")[-1][:-4])
    g = pd.read_csv(f)
    g = g[g.node == 4]
    for r in g.itertuples():
        sim.append(dict(m=m, cv=r.cv * (m - W_PULSE) / m, sim=-100 * r.exc_cv, se=100 * r.exc_cv_se, pred=-100 * r.pred,
                        offset=-100 * ((1 + r.abs_cv) / (1 + r.exc_cv) - 1)))
sim = pd.DataFrame(sim).sort_values(["m", "cv"])

fig, ax = plt.subplots(figsize=(args.width, args.height))
vmax = float(np.ceil(Z.max()))
norm = PowerNorm(0.5, vmin=0, vmax=vmax)      # the correction grows as CV^2: the square root makes the ramp even
qm = ax.pcolormesh(ms, cvs, Z, cmap=pc.SEQ2, norm=norm, shading="gouraud", rasterized=True)
lev = [v for v in [0.25, 0.5, 1, 2, 4, 8] if v < Z.max()]
cs = ax.contour(ms, cvs, Z, levels=lev, colors=[pc.INK2 if v < 1.5 else "white" for v in lev], linewidths=0.8)
where = []                                    # one label per line, between two columns of circles
for L in lev:
    for mstar in (74, 104, 147, 208):
        col = Z[:, np.argmin(np.abs(ms - mstar))]
        if col.max() > L:
            c = np.interp(L, col, cvs)
            if 0.1 < c < 0.97 and min(abs(c - v) for v in (0.25, 0.5, 0.75, 1.0)) > 0.045:
                where.append((mstar, c))
                break
ax.clabel(cs, fmt=lambda v: f"{v:g}", fontsize=args.font - 2, inline_spacing=3, manual=where)
ax.scatter(sim.m, sim.cv, c=sim.sim, cmap=pc.SEQ2, norm=norm, s=50, edgecolors="white", linewidths=1.3, zorder=4)
ax.scatter(sim.m, sim.cv, s=80, facecolors="none", edgecolors=pc.INK2, linewidths=0.45, zorder=5)
ax.set_xscale("log")
ax.set_xticks([30, 45, 60, 90, 120, 180, 240])
ax.set_xticklabels(["30", "45", "60", "90", "120", "180", "240"])
ax.minorticks_off()
ax.set_xlim(ms[0], ms[-1])
ax.set_ylim(0, cvs[-1])
ax.set_xlabel(r"mean interval $m$ (s)")
ax.set_ylabel(r"CV of the intervals, $\sigma_T/m$")
ax.grid(False)
ticks = [v for v in [0, 0.25, 1, 2, 4, 6, 8] if v <= vmax]
cb = fig.colorbar(qm, ax=ax, pad=0.03, ticks=ticks)
cb.ax.set_yticklabels([f"{v:g}" for v in ticks])
cb.set_label(rf"reduction of p50/p65 by irregular timing ({pc.pct()})")
cb.outline.set_visible(False)
ax.legend(handles=[Line2D([], [], ls="none", marker="o", ms=7.5, mfc=pc.SEQ2(0.55), mec="white", mew=1.3, label="simulation"),
                   Line2D([], [], color=pc.INK2, lw=0.8, label=rf"first-order prediction, $\tau={tau:g}$ s")],
          loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, frameon=False, handletextpad=0.5, columnspacing=1.5)
fig.tight_layout()
pc.save(fig, "main_correction_map", args.eps)

sim["ratio"] = sim.sim / sim.pred
print(sim.round(4).to_string(index=False))
print(f"timing effect, simulation/prediction: {sim.ratio.min():.3f} to {sim.ratio.max():.3f}; "
      f"m <= {tau:g} s: {sim[sim.m <= tau].ratio.min():.3f} to {sim[sim.m <= tau].ratio.max():.3f}; "
      f"periodic train below x*(ubar): {sim.offset.min():.3f} to {sim.offset.max():.3f} per cent")
