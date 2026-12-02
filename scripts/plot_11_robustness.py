"""Robustness of the counting statement (results/c11_robustness.csv), node p50/p65, one axes per figure.
main_robustness  strip plot: magnitude of the change of p50/p65 (log axis) for the 13 variants, in four groups: irregular
                 timing at tau = 300 s and 60 s (simulation), periodic train against the all-slow averaged equilibrium
                 at tau = 60 s, and half the spike rate at tau = 60 s. Variants with a fast input kinase (and the
                 mixed variant, whose input kinase is three times faster) are joined by lines and labelled.
                 (All values with signs and first-order predictions are Table tab:robust of the supplement.)"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plot_common as pc

ap = pc.paper_parser(__doc__)
args = ap.parse_args()
pc.style(args.font)
d = pd.read_csv(f"{pc.RES}/c11_robustness.csv")
x = d[d.name == "p50_p65"]
var = list(dict.fromkeys(x.variant))
LAB = {"base": "all stages slow", "fastCaS_0.3": r"input kinase $\times0.3$", "fastCaS_0.1": r"input kinase $\times0.1$",
       "fastCaS_0.03": r"input kinase $\times0.03$", "fastCaS_0.01": r"input kinase $\times0.01$",
       "fastIKK_0.1": r"IKK $\times0.1$", "slowOut_10": r"outputs $\times10$", "mixed": "mixed time scales",
       "fb_0.5": "feedback, gain 0.5", "fb_2": "feedback, gain 2", "fb_5": "feedback, gain 5",
       "fbloop_5": "three-stage loop, gain 5", "fbloop_20": "three-stage loop, gain 20"}
g60 = x[x.tau == 60].set_index("variant").loc[var]
g300 = x[x.tau == 300].set_index("variant").loc[var]
# ---- main: strip plot -----------------------------------------------------------------------------------------------------
GRP = [("irregular timing\n" + r"$\tau=300$ s", 100 * g300.excess.abs()), ("irregular timing\n" + r"$\tau=60$ s", 100 * g60.excess.abs()),
       ("periodic train\nvs slow average", 100 * g60.per_abs.abs()), ("half the\nspike rate", 100 * g60.half_rel.abs())]
fast = [v for v in var if v.startswith("fastCaS")]
slow = [v for v in var if v not in fast and v != "mixed"]
FLAB = {"fastCaS_0.3": r"$\times0.3$ (and mixed)", "fastCaS_0.1": r"$\times0.1$", "fastCaS_0.03": r"$\times0.03$",
        "fastCaS_0.01": r"$\times0.01$"}
MKF = ["D", "s", "^", "v"]
fig, ax = plt.subplots(figsize=(6.3, 3.7))
oranges = [pc.DIV(v) for v in np.linspace(0.72, 1.0, len(fast))]
hf = []
for v, col, mk in zip(fast, oranges, MKF):
    hf += ax.plot(range(len(GRP)), [g[v] for _, g in GRP], color=col, lw=1.3, marker=mk, ms=6, mec="white", mew=0.7, zorder=4,
                  label=FLAB[v])
for j, (_, g) in enumerate(GRP):                 # the slow variants: a jittered cloud
    vals = np.array([g[v] for v in slow])
    off = (np.argsort(np.argsort(vals)) - (len(slow) - 1) / 2) * 0.05
    hs, = ax.plot(j + off, vals, ls="none", marker="o", ms=5.5, color=pc.CAT[0], mec="white", mew=0.7, zorder=3)
mx = np.array([g["mixed"] for _, g in GRP])       # the mixed variant lies on the x0.3 line
print("mixed against fastCaS_0.3, largest relative difference: %.3f" % np.abs(mx / np.array([g["fastCaS_0.3"] for _, g in GRP]) - 1).max())
ax.set_yscale("log")
ax.set_ylim(0.03, 80)
ax.set_yticks([0.1, 1, 10])
ax.set_yticklabels(["0.1", "1", "10"])
ax.set_xticks(range(len(GRP)))
ax.set_xticklabels([n for n, _ in GRP])
ax.set_xlim(-0.45, len(GRP) - 0.55)
ax.set_ylabel(rf"magnitude of the change of p50/p65 ({pc.pct()})")
ax.grid(axis="x", visible=False)
ax.tick_params(axis="x", length=0)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
l1 = ax.legend(handles=hf, title="input kinase time scale", frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0),
               fontsize=args.font - 2, title_fontsize=args.font - 2, alignment="left")
ax.add_artist(l1)
ax.legend(handles=[hs], labels=["slow input kinase:\nother time scales and\nfeedback (8 variants)"], frameon=False, loc="lower left",
          bbox_to_anchor=(1.0, 0.02), fontsize=args.font - 2)
fig.tight_layout()
pc.save(fig, "main_robustness", args.eps)
t = x.pivot_table(index="variant", columns="tau", values=["excess", "pred", "per_abs", "half_rel", "alpha"], sort=False)
print((100 * t[["excess", "pred", "per_abs", "half_rel"]]).round(3).to_string())
