"""Reaction-diffusion decoder driven by the spatial CSF model (results/rd/r01_csf_*.csv, ca_csf_*_isi.csv), one axes per
figure.
main_rd_kymograph       space-time image of p50/p65 for independent release sites when diffusion of the downstream species
                        is switched on at t = 0 (results/rd/r03_kymo_csf_K20indep.csv, r03_rd_kymograph; illustration).
                        (The variance ratios over long records are Table tab:rdfilter of the supplement.)
supp_rd_coherence       coherence of the Ca2+ input: correlation of u(z,t) with u(0.5,t) across the domain.
supp_rd_counting_error  averaging theorem: sup_z |<x_4>/xbar_4 - 1| against d (filled tau = 60 s, open tau = 300 s; the
                        leftmost point is d = 0, drawn at 3e-5)."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import plot_common as pc

ap = pc.paper_parser(__doc__)
args = ap.parse_args()
pc.style(args.font)
REG = [("K1", r"uniform ($K=1$)", pc.CAT[7], "o"), ("K20wave", r"waves ($K=20$, $\delta_C=0.02$)", pc.CAT[0], "s"),
       ("K20mid", r"weak coupling ($\delta_C=10^{-4}$)", pc.CAT[2], "^"), ("K20indep", r"independent sites ($\delta_C=0$)", pc.CAT[1], "D")]
R = {tag: pd.read_csv(f"{pc.RES}/rd/r01_csf_{tag}.csv").query("name == 'p50_p65'") for tag, *_ in REG}
taus = sorted(R["K1"].tau.unique())
ds = sorted(x for x in R["K1"].d.unique() if x > 0)

# ---- main: space-time image (diffusion switched on at t = 0) ------------------------------------------------------------------
KT = "csf_K20indep"
ky = pd.read_csv(f"{pc.RES}/rd/r03_kymo_{KT}.csv")
meta = dict(l.strip().split("=", 1) for l in open(f"{pc.RES}/rd/r03_kymo_{KT}.meta") if "=" in l and " " not in l.split("=", 1)[0])
sett = dict(kv.split("=") for kv in open(f"{pc.RES}/rd/r03_kymo_{KT}.meta").read().split("settings: ")[1].split(";")[0].split())
tk = ky.t.to_numpy()
zk = np.array([float(c) for c in ky.columns[1:]])
dev = 100 * (ky.iloc[:, 1:].to_numpy().T / float(meta["ref_x4"]) - 1.0)
fig, ax = plt.subplots(figsize=(5.8, 3.5))
vm = 3.0
im = ax.imshow(dev, extent=[tk[0] / 60, tk[-1] / 60, zk[0], zk[-1]], origin="lower", aspect="auto", cmap=pc.DIV, vmin=-vm, vmax=vm,
               interpolation="nearest", rasterized=True)
ax.axvline(0, color=pc.INK, lw=1.0)
ax.text(0.5 * tk[0] / 60, 1.03, r"no diffusion ($d=0$)", ha="center", va="bottom", transform=ax.get_xaxis_transform(), fontsize=args.font - 1)
ax.text(0.5 * tk[-1] / 60, 1.03, rf"diffusion of the downstream species ($d={float(sett['d1']):g}$)", ha="center", va="bottom",
        transform=ax.get_xaxis_transform(), fontsize=args.font - 1)
ax.set_xlabel("time since diffusion is switched on (min)")
ax.set_ylabel(r"position $z$")
ax.grid(False)
cb = fig.colorbar(im, ax=ax, pad=0.03, extend="both", ticks=[-3, -1.5, 0, 1.5, 3])
cb.set_label(rf"deviation of p50/p65 from its mean ({pc.pct()})")
cb.outline.set_visible(False)
fig.tight_layout()
pc.save(fig, "main_rd_kymograph", args.eps)
print("kymograph:", {k: meta[k] for k in ("ref_x4", "var_ratio", "sd_space_before", "sd_space_after")}, "| max |dev| %.2f %%" % np.abs(dev).max())

# ---- supplement: input coherence ---------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(args.width, args.height))
for tag, lab, col, mk in REG:
    isi = pd.read_csv(f"{pc.RES}/rd/ca_csf_{tag}_isi.csv")
    ax.plot(isi.z, isi.corr_center, color=col, lw=1.4, label=lab)
ax.set_xlabel(r"position $z$")
ax.set_ylabel(r"correlation of $u(z,t)$ with $u(0.5,t)$")
ax.set_ylim(-0.08, 1.6)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.legend(frameon=False, fontsize=args.font - 2, loc="upper center", ncol=2, columnspacing=1.0)
fig.tight_layout()
pc.save(fig, "supp_rd_coherence", args.eps)

# ---- supplement: averaging error --------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(args.width, args.height + 0.3))
for tag, lab, col, mk in REG:
    for tau, fill in [(60, True), (300, False)]:
        g = R[tag][R[tag].tau == tau].sort_values("d")
        xd = np.where(g.d > 0, g.d, 3e-5)
        ax.plot(xd, 100 * g.sup_rel_err, color=col, marker=mk, ms=5.5, mfc=col if fill else "white", ls="-" if fill else "--")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xticks([3e-5, 1e-4, 1e-3, 1e-2, 1e-1])
ax.set_xticklabels(["0", r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$"])
ax.minorticks_off()
ax.set_ylim(1e-3, 30)
ax.set_xlabel(r"diffusion coefficient $d$ of the downstream species")
ax.set_ylabel(rf"$\sup_z|\langle x_4\rangle/\bar x_4-1|$ ({pc.pct()})")
h = [Line2D([], [], color=col, marker=mk, ms=5.5, label=lab) for _, lab, col, mk in REG]
h += [Line2D([], [], color="0.3", marker="o", ms=5, ls="-", label=r"$\tau=60$ s"),
      Line2D([], [], color="0.3", marker="o", ms=5, mfc="white", ls="--", label=r"$\tau=300$ s")]
ax.legend(handles=h, frameon=False, fontsize=args.font - 2, loc="upper center", ncol=2, columnspacing=1.0, labelspacing=0.3)
fig.tight_layout()
pc.save(fig, "supp_rd_counting_error", args.eps)
