"""Matched-load test of the first-order theory (results/c10_matched_load.csv, sigma = 0), one axes per figure.
main_matched_load         p50/p65 at the smallest tau: simulated reduction -(<x_4>/x*_4 - 1) (bars; +-2 SE over replicates
                          is narrower than the line of the bar end) and the prediction from (ubar, Du) (black ticks) for
                          waveforms and interval laws at the same (ubar, Du), a smaller interval variance, a baseline that
                          carries half of ubar, and half the rate with double or equal load.
supp_waveform_difference  condition A, sigma_T = 55 s: tau^2 x paired difference (waveform - square, same trains; +-2 SE)
                          against tau for CaS and p50/p65; a constant means an O(tau^-2) waveform effect. Crosses:
                          periodic train."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import plot_common as pc

ap = pc.paper_parser(__doc__)
args = ap.parse_args()
pc.style(args.font)
d = pd.read_csv(f"{pc.RES}/c10_matched_load.csv")
t0 = d.tau.min()
g = d[(d.tau == t0) & (d.node == 4)]


def row(cond, waveform, family, sigT):
    r = g[(g.cond == cond) & (g.waveform == waveform) & (g.family == family) & (g.sigT == sigT)]
    assert len(r) == 1, (cond, waveform, family, sigT, len(r))
    return r.iloc[0]


sT = g[g.cond == "A"].sigT.max()
GROUPS = [
    (rf"same $(\bar u,D_u)$: $m=60$ s, $\sigma_T={sT:g}$ s",
     [("square pulse", row("A", "square", "gamma", sT)), ("wide pulse", row("A", "wide", "gamma", sT)),
      ("triangular pulse", row("A", "triangle", "gamma", sT)), ("exponential decay", row("A", "expdecay", "gamma", sT)),
      ("inverse Gaussian intervals", row("B", "square", "invgauss", sT)),
      ("log-normal intervals", row("B", "square", "lognormal", sT))]),
    (rf"$\sigma_T={sT / 2:g}$ s: $D_u$ four times smaller", [("square pulse", row("A", "square", "gamma", sT / 2))]),
    (r"baseline carries half of $\bar u$",
     [(rf"$\sigma_T={sT:g}$ s", row("C", "square", "gamma", sT)), (rf"$\sigma_T={sT / 2:g}$ s", row("C", "square", "gamma", sT / 2))]),
    (r"half the rate ($m=120$ s)",
     [(r"double load: same $\bar u$, $2D_u$", g[g.cond == "D1"].iloc[0]), (r"same load: $\bar u/2$, $D_u/2$", g[g.cond == "D2"].iloc[0])]),
]

# ---- main: bars ---------------------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(5.9, 4.3))
y, yt, yl = 0.0, [], []
xmax = 100 * max(-g.abs_mean.min(), -g.pred.min())
for k, (title, rows) in enumerate(GROUPS):
    ax.text(0.0, y - 0.05, title, ha="left", va="center", fontsize=args.font - 1, color=pc.INK2)
    y += 0.95
    for lab, r in rows:
        v, p = -100 * r.abs_mean, -100 * r.pred
        ax.barh(y, v, height=0.56, color=pc.CAT[0], lw=0)
        ax.plot([p, p], [y - 0.42, y + 0.42], color=pc.INK, lw=1.6, solid_capstyle="butt", zorder=4)
        ax.text(max(v, p) + 0.02 * xmax, y, pc.num(v), ha="left", va="center", fontsize=args.font - 1)
        yt.append(y); yl.append(lab)
        y += 1.0
    y += 0.35
ax.set_yticks(yt)
ax.set_yticklabels(yl)
ax.set_ylim(y - 0.9, -0.75)
ax.set_xlim(0, 1.16 * xmax)
ax.set_xlabel(rf"reduction of p50/p65 below $x_4^*(\bar u)$ at $\tau={t0:g}$ s ({pc.pct()})")
ax.grid(False)
ax.tick_params(axis="y", length=0)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=pc.CAT[0], label="simulation"),
                   Line2D([], [], color=pc.INK, lw=1.6, label=r"prediction from $(\bar u,D_u)$")],
          loc="center right", bbox_to_anchor=(1.0, 0.42), frameon=False, handlelength=1.4)
fig.tight_layout()
pc.save(fig, "main_matched_load", args.eps)

# ---- supplement: tau^2 x paired waveform difference, condition A ------------------------------------------------------
WAVE = {"wide": ("s", "wide", pc.CAT[0]), "triangle": ("^", "triangular", pc.CAT[1]), "expdecay": ("D", "exponential decay", pc.CAT[2])}
fig, ax = plt.subplots(figsize=(args.width, args.height))
for wf, (mk, nm, col) in WAVE.items():
    for node, ls, mfc in [(0, "-", None), (4, "--", "white")]:
        h = d[(d.cond == "A") & (d.sigT == sT) & (d.waveform == wf) & (d.node == node)].sort_values("tau")
        ax.errorbar(h.tau, h.tau ** 2 * h.dsq_mean, yerr=2 * h.tau ** 2 * h.dsq_se, ls=ls, marker=mk, ms=5.5, mfc=mfc,
                    color=col, capsize=2, label=nm if node == 0 else None)
        hp = d[(d.cond == "A") & (d.sigT == 0) & (d.waveform == wf) & (d.node == node)].sort_values("tau")
        ax.plot(hp.tau, hp.tau ** 2 * hp.dsq_mean, ls="none", marker="x", ms=4, mew=0.9, color=pc.INK, zorder=4)
ax.set_xscale("log")
taus = sorted(d.tau.unique())
ax.set_xticks(taus)
ax.set_xticklabels([f"{t:g}" for t in taus])
ax.minorticks_off()
ax.set_ylim(0, 1.55 * (d[(d.cond == "A") & d.node.isin([0, 4])].eval("tau ** 2 * dsq_mean")).max())
ax.set_xlabel(r"$\tau$ (s)")
ax.set_ylabel(r"$\tau^2\,(\mathrm{waveform}-\mathrm{square})$ (s$^2$)")
h1 = [Line2D([], [], color=c, marker=m, ms=5.5, label=n) for m, n, c in WAVE.values()]
h2 = [Line2D([], [], color="0.3", ls="-", label="CaS"), Line2D([], [], color="0.3", ls="--", label="p50/p65"),
      Line2D([], [], color=pc.INK, ls="none", marker="x", ms=4, mew=0.9, label="periodic train")]
ax.legend(handles=h1 + h2, frameon=False, fontsize=args.font - 2, loc="upper center", ncol=2, columnspacing=1.2, labelspacing=0.3)
fig.tight_layout()
pc.save(fig, "supp_waveform_difference", args.eps)

# ---- numbers ------------------------------------------------------------------------------------------------------
for title, rows in GROUPS:
    for lab, r in rows:
        print(f"{title[:38]:38s} | {lab[:30]:30s} sim {100 * r.abs_mean:+.3f}  pred {100 * r.pred:+.3f}")
for node in (0, 4):
    for wf in WAVE:
        h = d[(d.cond == "A") & (d.sigT == sT) & (d.waveform == wf) & (d.node == node)].sort_values("tau")
        s = np.polyfit(np.log(h.tau), np.log(np.abs(h.dsq_mean)), 1)[0]
        print(f"node {node} {wf:9s}: log-log slope of |dsq| vs tau = {s:.3f}; tau^2*dsq = "
              + ", ".join(f"{v:.4f}" for v in h.tau ** 2 * h.dsq_mean))
