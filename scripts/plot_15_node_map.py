"""Main figure: first-order correction of every node, drawn on the cascade tree (results/c03_downstream.csv, sigma = 0).
Every box is a node of the tree of src/cascade.hpp (PARENT and NODE_NAME are read from the header). Its colour and the upper
number give the simulated relative change of the stationary mean, <x_i>/x*_i - 1 in percent, for gamma off-intervals with
c_v = 1 at the smallest tau (cross-fitted control variate); the lower number in brackets is the first-order prediction
c_i/(tau x*_i). For the input node the upper number is the exact mean (it is the control variate), not a simulation.
The three interval laws are compared in supp_downstream_nodes (plot_03_downstream.py)."""
import os
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import plot_common as pc

ap = pc.paper_parser(__doc__, width=6.3, height=3.25)
args = ap.parse_args()
pc.style(args.font)
src = open(os.path.join(pc.ROOT, "src", "cascade.hpp")).read()
PARENT = [int(v) for v in re.search(r"PARENT\s*=\s*\{([^}]*)\}", src).group(1).split(",")]
NAME = re.findall(r'"([^"]*)"', re.search(r"NODE_NAME\[NN\]\s*=\s*\{([^}]*)\}", src).group(1))
LABEL = {"CaS": "CaS", "TAK1_TAB": "TAK1", "NEMO_IKK": "IKK", "IkBa_release": r"I$\kappa$B$\alpha$", "p50_p65": "p50/p65",
         "TNFa": r"TNF$\alpha$", "p100": "p100", "Phenotype_can": "phenotype"}
d = pd.read_csv(f"{pc.RES}/c03_downstream.csv")
t0 = d.tau.min()
g = d[(d.tau == t0) & (d.family == "gamma") & (d.cv == 1.0)].set_index("node")
sim = 100 * g.abs_cv
sim[0] = 100 * g.lemma1_abs[0]                     # exact mean of the input node
pred = 100 * g.pred

NN = len(PARENT)
nchild = [sum(p == i for p in PARENT) for i in range(NN)]
leaves = [i for i in range(NN) if nchild[i] == 0]                 # output nodes, drawn as a column at the right
order = [i for i in range(NN) if nchild[i] > 0]                   # the chain from the root to the branching node (tree order)
W, H = args.width, args.height
BW, BH, GAP = 0.86, 0.74, 0.17
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
norm = Normalize(0, 3.0)
cmap = pc.SEQ2
yc = 0.5 * (H - 0.62) + 0.62                        # centre line of the chain (room for the colour bar below)
pos = {}
x = 0.08 + 0.5 * BW
for i in order:
    pos[i] = (x, yc)
    x += BW + GAP
x += 0.12
ys = yc + (BH + 0.12) * (np.arange(len(leaves)) - (len(leaves) - 1) / 2)[::-1]
for i, y in zip(leaves, ys):
    pos[i] = (x, y)
for i in range(NN):
    xi, yi = pos[i]
    col = cmap(norm(-sim[i]))
    ink = pc.ink_on(col)
    ax.add_patch(FancyBboxPatch((xi - 0.5 * BW, yi - 0.5 * BH), BW, BH, boxstyle="round,pad=0,rounding_size=0.07", fc=col,
                                ec=pc.INK2, lw=0.6, zorder=2))
    ax.text(xi, yi + 0.21, LABEL.get(NAME[i], NAME[i]), ha="center", va="center", fontsize=args.font - 0.5, color=ink, zorder=3)
    ax.text(xi, yi - 0.02, pc.num(sim[i]), ha="center", va="center", fontsize=args.font + 1, color=ink, zorder=3)
    ax.text(xi, yi - 0.235, "(" + pc.num(pred[i]) + ")", ha="center", va="center", fontsize=args.font - 1.5, color=ink, zorder=3)
    p = PARENT[i]
    if p >= 0:
        xp, yp = pos[p]
        if abs(yi - yp) < 1e-9:
            a, b = (xp + 0.5 * BW, yp), (xi - 0.5 * BW, yi)
        else:
            a, b = (xp + 0.5 * BW, yp + 0.25 * np.sign(yi - yp) * BH), (xi - 0.5 * BW, yi)
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, color=pc.INK, lw=0.9, shrinkA=1, shrinkB=1, zorder=1))
x0 = pos[order[0]][0]
ax.add_patch(FancyArrowPatch((x0, yc + 0.5 * BH + 0.42), (x0, yc + 0.5 * BH), arrowstyle="-|>", mutation_scale=9, color=pc.CAT[0],
                             lw=1.0, shrinkA=0, shrinkB=1))
ax.text(x0, yc + 0.5 * BH + 0.50, r"spike train $u(t)$", ha="center", va="bottom", fontsize=args.font - 1, color=pc.INK)
cax = fig.add_axes([0.08 / W, 0.40 / H, 2.9 / W, 0.11 / H])
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal", ticks=[0, 1, 2, 3])
cax.grid(False)  # no grid lines across the colour bar (axes.grid is on by default in this style)
cb.set_label(rf"reduction of the stationary mean ({pc.pct()})", fontsize=args.font - 1)
cb.ax.tick_params(labelsize=args.font - 1)
cb.outline.set_visible(False)
ax.text(3.35, 0.40, "upper number: simulation (CaS: exact mean)\n(lower number): first-order prediction", ha="left", va="center",
        fontsize=args.font - 1, color=pc.INK, linespacing=1.3)
pc.save(fig, "main_node_map", args.eps)
print(pd.DataFrame({"node": [NAME[i] for i in range(NN)], "sim_or_exact": sim.round(3).values, "pred": pred.round(3).values}).to_string(index=False))
