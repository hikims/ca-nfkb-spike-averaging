"""Receptor noise and the inhibitor fingerprint (results/c07_noise_to_rate.csv, c07_fingerprint.csv), one axes per figure.
main_noise_parts            predicted change of p50/p65 (tau = 60 s) along a sweep of the receptor-recovery noise of the
                            Ca2+ model against the interval CV of the simulated train: stacked areas for the rate part
                            (fewer spikes) and the irregularity (timing) term c_4/tau, a line for the small part due to
                            the load per spike and the baseline (it changes sign), and the total (dashed).
supp_inhibitor_fingerprint  p50/p65 against the measured input mean ubar for Ca-side inhibition (stimulus S) and NF-kB-side
                            inhibition (IKK deactivation)."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import plot_common as pc

ap = pc.paper_parser(__doc__)
args = ap.parse_args()
pc.style(args.font)
d = pd.read_csv(f"{pc.RES}/c07_noise_to_rate.csv")
x = d[(d.name == "p50_p65") & (d.tau == 60)].reset_index(drop=True)
b = x.iloc[0]
parts = [("rate (fewer spikes)", 100 * (x.x_rate / b.x_rate - 1), pc.CAT[0]),
         ("irregular timing (first-order term)", 100 * x.rel_first * x.x_avg / b.x_avg, pc.CAT[1]),
         ("load per spike and baseline", 100 * (x.x_avg - x.x_rate) / b.x_avg, pc.CAT[2])]
total = 100 * (x.x_total / b.x_total - 1)

# ---- main: stacked areas against the interval CV ----------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(5.4, 3.6))
cv = x.cv.to_numpy()
rate, timing, load = (v.to_numpy() for _, v, _ in parts)
ax.fill_between(cv, 0, rate, color=parts[0][2], lw=0, label=parts[0][0])
ax.fill_between(cv, rate, rate + timing, color=parts[1][2], lw=0, label=parts[1][0])
ax.plot(cv, rate, color="white", lw=1.2)                       # gap between the two areas
ax.plot(cv, load, color=parts[2][2], lw=1.6, marker="o", ms=3.5, label=parts[2][0])
ax.plot(cv, total, color=pc.INK, lw=1.3, ls=(0, (4, 2)), label="total")
ax.axhline(0, color=pc.INK, lw=0.8)
k = len(cv) - 1                                                # direct labels at the right end
ax.text(cv[k] + 0.012, 0.5 * rate[k], pc.num(rate[k]), va="center", fontsize=args.font - 1)
ax.text(cv[k] + 0.012, rate[k] + 0.5 * timing[k], pc.num(timing[k]), va="center", fontsize=args.font - 1)
ax.set_xlim(0, cv[k] + 0.085)
ax.set_xlabel(r"CV of the interspike intervals of the Ca$^{2+}$ model")
ax.set_ylabel(rf"change of p50/p65 ({pc.pct()})")
ax.set_ylim(1.08 * min((rate + timing).min(), total.min()), 0.4)
ax.grid(axis="x", visible=False)
ax.legend(frameon=False, loc="lower left", fontsize=args.font - 1)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
fig.tight_layout()
pc.save(fig, "main_noise_parts", args.eps)
print(pd.DataFrame({"cv": x.cv, **{lab[:12]: v.round(3) for lab, v, _ in parts}, "total": total.round(3)}).to_string(index=False))

# ---- supplement: inhibitor fingerprint -----------------------------------------------------------------------------------
f = pd.read_csv(f"{pc.RES}/c07_fingerprint.csv")
f = f[(f.tau == 60) & (f.name == "p50_p65")]
fig, ax = plt.subplots(figsize=(args.width, args.height + 0.2))
for side, lab, st in [("Ca_stimulus", r"Ca$^{2+}$ side (stimulus varied)", dict(marker="o", color=pc.CAT[0])),
                      ("NFkB_IKK", r"NF-$\kappa$B side (IKK only)", dict(marker="s", mfc="white", color=pc.CAT[1]))]:
    g = f[f.side == side]
    ax.plot(g.ubar, g.x, ms=5.5, label=lab, **st)
ax.set_xlabel(r"measured mean input $\bar u$")
ax.set_xticks([0.056, 0.060, 0.064, 0.068, 0.072, 0.076])
ax.set_ylabel("p50/p65")
ax.set_ylim(top=f.x.max() + 0.42 * (f.x.max() - f.x.min()))
ax.legend(frameon=False, fontsize=args.font - 2, loc="upper left")
fig.tight_layout()
pc.save(fig, "supp_inhibitor_fingerprint", args.eps)
