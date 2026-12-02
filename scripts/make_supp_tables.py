"""Tables of the paper, written as LaTeX from the result files (formatting only; no calculation beyond ratios that the
figures also show). Every table spans the text width (tabular* with \\extracolsep{\\fill}). Output: ../paper/main_tables.tex (tab:rdfilter, Table 1 of the main text) and ../paper/supp_tables.tex with
  tab:nrmap     simulated shift of p50/p65 / first-order prediction, trains x tau        (c12_nonrenewal, c12_hek_slow*)
  tab:rdfilter  variance of p50/p65 at a point relative to d = 0, input fields x d       (rd/r01_csf_*)
  tab:robust    change of p50/p65 in percent, variants x effects                        (c11_robustness)
Run after the calculations; paper/build.sh then picks the table numbers up for main.tex."""
import os

import numpy as np
import pandas as pd
import plot_common as pc

R = pc.RES
out = []


def num(v, nd=2):
    return f"${v:.{nd}f}$"


# ---- non-renewal trains ---------------------------------------------------------------------------------------------------
d = pd.read_csv(f"{R}/c12_nonrenewal.csv")
slow = pd.concat([pd.read_csv(f"{R}/c12_hek_slow.csv"), pd.read_csv(f"{R}/c12_hek_slow_fill.csv")])
slow = slow[slow.lam > 0]
taus = np.sort(d.tau.unique())
x = pd.concat([d, slow[slow.tau.isin(taus)]])
x = x[x.node == 4].copy()
x["ratio"] = x.abs_cv / x.pred
x["key"] = list(zip(x.a, x.cvw, x.lam))
info = x.groupby("key").agg(R=("R", "first"), tc=("corr_time_s", "first"), rho1=("lam", "first")).sort_values("R")
rows = []
for k in info.index:
    a_, cw, lam = k
    cells = []
    for t in taus:
        v = x[(x.key == k) & (x.tau == t)].ratio.mean()
        cells.append((r"\underline{%s}" % num(v)) if np.isclose(t, info.tc[k]) else num(v))
    Rtxt = "1" if abs(info.R[k] - 1) < 1e-9 else (f"{info.R[k]:.1f}" if info.R[k] < 8.5 else f"{info.R[k]:.0f}")
    rows.append(f"${Rtxt}$ & ${a_:g}$ & ${cw:g}$ & ${lam:g}$ & ${info.tc[k]:g}$ & " + " & ".join(cells) + r" \\")
out.append(r"""\begin{table}[p]\centering
\caption{Non-renewal trains: simulated shift of p50/p65 divided by the first-order prediction with the correlated $D_u$ (the
values of the corresponding figure of the main text). $a$, $c_w$ and $\lambda$ are the parameters of the hidden two-state
Markov chain of the off-intervals, $R$ the resulting factor on $D_u$. Underlined: $\tau$ equal to the correlation time of the
train. The row $R=20$ combines two runs with independent trains ($\tau=60$, $300$, $1200$\,s and $\tau=120$, $600$, $2400$\,s).}\label{tab:nrmap}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}rrrrr""" + "r" * len(taus) + r"""@{}}
\toprule
 & & & & correlation & \multicolumn{""" + str(len(taus)) + r"""}{c}{cascade time scale $\tau$ (s)}\\
$R$ & $a$ & $c_w$ & $\lambda$ & time (s) & """ + " & ".join(f"${t:g}$" for t in taus) + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular*}
\end{table}
""")

# ---- filtering by diffusion ----------------------------------------------------------------------------------------------------
REG = [("K1", r"uniform ($K=1$)"), ("K20wave", r"waves ($K=20$, $\delta_C=0.02$)"), ("K20mid", r"weak coupling ($K=20$, $\delta_C=10^{-4}$)"),
       ("K20indep", r"independent sites ($K=20$, $\delta_C=0$)")]
RR = {tag: pd.read_csv(f"{R}/rd/r01_csf_{tag}.csv").query("name == 'p50_p65'") for tag, _ in REG}
ds = sorted(v for v in RR["K1"].d.unique() if v > 0)
rows = []
for tau in sorted(RR["K1"].tau.unique()):
    rows.append(r"\multicolumn{%d}{l}{$\tau=%g$\,s}\\" % (len(ds) + 1, tau))
    for tag, lab in REG:
        g = RR[tag][RR[tag].tau == tau]
        v0 = g[g.d == 0].tauvar_pt.iloc[0]
        vals = [g[g.d == dd].tauvar_pt.iloc[0] / v0 for dd in ds]
        rows.append(r"\quad " + lab + " & " + " & ".join(num(v, 2) if v >= 0.095 else num(v, 3) for v in vals) + r" \\")
out.append(r"""\begin{table}[p]\centering
\caption{Spatial \Ca\ model: temporal variance of p50/p65 at a point with diffusion of the downstream species, relative to its
value without diffusion ($d=0$), for four input fields. Uniform: one release site. Waves: 20 noisy sites coupled by \Ca\
diffusion ($\delta_C$ is its coefficient). Weak coupling and independent sites: the same sites with little or no \Ca\
diffusion. A value of one means no filtering.}\label{tab:rdfilter}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l""" + "r" * len(ds) + r"""@{}}
\toprule
 & \multicolumn{""" + str(len(ds)) + r"""}{c}{diffusion coefficient $d$}\\
input field & """ + " & ".join(r"$10^{%d}$" % int(np.round(np.log10(v))) for v in ds) + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular*}
\end{table}
""")

# ---- robustness -------------------------------------------------------------------------------------------------------------------
c = pd.read_csv(f"{R}/c11_robustness.csv")
c = c[c.name == "p50_p65"]
var = list(dict.fromkeys(c.variant))
LAB = {"base": "all stages slow", "fastCaS_0.3": r"input kinase $\times0.3$", "fastCaS_0.1": r"input kinase $\times0.1$",
       "fastCaS_0.03": r"input kinase $\times0.03$", "fastCaS_0.01": r"input kinase $\times0.01$",
       "fastIKK_0.1": r"IKK $\times0.1$", "slowOut_10": r"outputs $\times10$", "mixed": "mixed time scales",
       "fb_0.5": "feedback, gain 0.5", "fb_2": "feedback, gain 2", "fb_5": "feedback, gain 5",
       "fbloop_5": "three-stage loop, gain 5", "fbloop_20": "three-stage loop, gain 20"}
g60 = c[c.tau == 60].set_index("variant").loc[var]
g300 = c[c.tau == 300].set_index("variant").loc[var]


def cell(v):
    a = abs(v)
    return num(v, 0 if a >= 9.95 else (1 if a >= 0.995 else 2))


rows = [LAB.get(v, v) + " & " + " & ".join(cell(100 * q) for q in (g60.excess[v], g60.pred[v], g300.excess[v], g300.pred[v], g60.per_abs[v], g60.half_rel[v])) + r" \\"
        for v in var]
out.append(r"""\begin{table}[p]\centering
\caption{Robustness: change of p50/p65 in percent for variants of the cascade. Variants: the time scale of one stage, or of
the output stages, multiplied by the factor shown; mixed time scales; negative feedback of p50/p65 on the release signal
(gain) or through a three-stage loop. Timing: gamma intervals with $c_v=1$ against a periodic train of the same rate and load,
in simulation and from the first-order formula for a general Jacobian. Periodic vs average: deviation of the periodic train
from the equilibrium of the all-slow averaged cascade at $\tau=60$\,s (a fast stage changes the load functional). Half rate:
effect of halving the spike rate at $\tau=60$\,s.}\label{tab:robust}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrr@{}}
\toprule
 & \multicolumn{2}{c}{timing, $\tau=60$\,s} & \multicolumn{2}{c}{timing, $\tau=300$\,s} & periodic & half \\
variant & simulation & first order & simulation & first order & vs average & rate \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular*}
\end{table}
""")

# out = [non-renewal, reaction-diffusion, robustness]; the reaction-diffusion table is Table 1 of the main text
for name, parts in (("supp_tables.tex", [out[0], out[2]]), ("main_tables.tex", [out[1].replace("[p]", "[tb]")])):
    # next to the manuscript when this folder is part of the project tree, otherwise into tables/
    tdir = os.path.join(pc.ROOT, "..", "paper")
    if not os.path.isdir(tdir):
        tdir = os.path.join(pc.ROOT, "tables")
        os.makedirs(tdir, exist_ok=True)
    fn = os.path.join(tdir, name)
    with open(fn, "w") as f:
        f.write("% written by code/scripts/make_supp_tables.py -- do not edit by hand\n" + "\n".join(parts))
    print("wrote", os.path.normpath(fn))
