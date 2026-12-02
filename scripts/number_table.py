"""Every number quoted in the paper, recomputed from results/*.csv with explicit filters.
Writes results/number_table.csv (key, value, definition) and prints it. Re-run after any calculation."""
import os
import numpy as np
import pandas as pd
import plot_common as pc

R = pc.RES
rows = []


def add(key, value, definition):
    rows.append(dict(key=key, value=value, definition=definition))


# c02: Lemma 1 / Theorem 3 at node 0
g = pd.read_csv(f"{R}/c02_node0_grid.csv")
for tau in [30, 60, 300, 1800]:
    x = g[(g.family == "gamma") & (g.tau == tau)]
    add(f"c02_gamma_ratio_tau{tau}", f"{x.ratio.min():.3f}-{x.ratio.max():.3f}",
        "exact/first-order, excess vs periodic, gamma, cv 0.2-1")
m = pd.read_csv(f"{R}/c02_node0_mc.csv")
add("c02_mc_max_replicate_err_pct", f"{100*m.rel_err.abs().max():.3f}", "largest single-replicate |MC/Lemma1-1| (%)")
s = pd.read_csv(f"{R}/c02_node0_mc_summary.csv")
add("c02_mc_max_abs_z", f"{(s.mean_rel_err/s.se).abs().max():.2f}", "max |mean/SE| over MC groups")
add("c02_mc_reps", f"{int(s.reps.iloc[0])}", "replicates per MC group")

# c03: downstream first order
d = pd.read_csv(f"{R}/c03_downstream.csv")
x = d[d.node > 0].copy()
for est in ["abs_cv", "exc_cv"]:
    x["r"] = x[est] / x.pred
    for tau, gg in x.groupby("tau"):
        add(f"c03_{est}_ratio_tau{tau:g}", f"{gg.r.min():.3f}-{gg.r.max():.3f}", f"{est}/pred, nodes 1-7, all families, cv 0.5/1")
p = x[x.name == "p50_p65"]
for tau, gg in p.groupby("tau"):
    add(f"c03_p65_abs_ratio_tau{tau:g}", f"{(gg.abs_cv/gg.pred).min():.3f}-{(gg.abs_cv/gg.pred).max():.3f}", "p65 abs_cv/pred")
x["t2res"] = (x.abs_cv - x.pred) * x.tau ** 2
q = x[x.tau <= 300].groupby(["family", "cv", "name"]).t2res.agg(["min", "max"])
spread = (q["max"] - q["min"]) / q[["min", "max"]].abs().max(axis=1)
add("c03_t2res_spread_median", f"{spread.median():.3f}", "relative spread of tau^2*(abs_cv-pred) over tau=60..300")
add("c03_t2res_spread_p90", f"{spread.quantile(0.9):.3f}", "90th percentile of that spread")
add("c03_se_reduction_median", f"{(x.abs_raw_se/x.abs_cv_se).median():.1f}", "abs_raw_se/abs_cv_se, nodes 1-7")
prof = d[(d.tau == d.tau.min()) & (d.family == "gamma") & (d.cv == 1)].set_index("name")
for nm in ["CaS", "TAK1_TAB", "NEMO_IKK", "p50_p65", "Phenotype_can"]:
    add(f"c03_profile_{nm}", f"pred {100*prof.loc[nm,'pred']:.2f} / sim {100*prof.loc[nm,'abs_cv']:.2f}",
        f"% at tau={d.tau.min():g}, gamma cv=1")
meta = open(f"{R}/c03_downstream.meta").read().strip().splitlines()[-1]
add("c03_run", meta, "settings of the c03 run")

# c01: averaging
a = pd.read_csv(f"{R}/c01_averaging.csv")
z = a[(a.sigma == 0) & (a.tau == a.tau.max())]
add("c01_sigma0_maxabs_pct_tau_max", f"{100*z.rel_mean.abs().max():.3f}", f"max |rel| all nodes/inputs, sigma=0, tau={a.tau.max():g}")
z = a[(a.sigma > 0) & (a.tau == a.tau.max())]
add("c01_sigma_noise_range_pct", f"{100*z.rel_mean.min():.3f} to {100*z.rel_mean.max():.3f}", "sigma=0.01, tau max, all nodes")
add("c01_sigma_noise_max_z", f"{(z.rel_mean/z.rel_se).abs().max():.2f}", "max |rel/SE|, sigma=0.01, tau max")
for s_ in ["0", "0.05", "0.09"]:
    r = a[(a.input == f"Ca_model_sigH{s_}") & (a.node == "p50_p65") & (a.sigma == 0) & (a.tau == 60)]
    add(f"c01_rate_sigH{s_}", f"{r.rate_per_h.iloc[0]:.1f}", "spikes per hour (upward crossings of C=1, whole trace)")

# c05: pathwise rate
c5 = pd.read_csv(f"{R}/c05_pathwise.csv")
for (fam, cv), gg in c5.groupby(["family", "cv"]):
    gg = gg[gg.tau >= 240]
    add(f"c05_slope_{fam}_cv{cv:g}", f"{np.polyfit(np.log(gg.tau), np.log(gg.err_sup_mean), 1)[0]:.3f}", "log-log slope, tau>=240")
c5r = c5.err_sup_mean / c5.U_sup_mean
add("c05_err_over_U", f"{c5r.min():.2f}-{c5r.max():.2f}", "E sup|y-ybar| / E sup|U|, all cases")

# c06 / c07
h = pd.read_csv(f"{R}/c06_hek293.csv")
h = h[(h.name == "p50_p65") & (h.load == "width") & (h.CV <= 1)]
def var3(lc, li):
    tot = (lc + li).var()
    return f"Var(A) {100*lc.var()/tot:.2f}, Var(B) {100*li.var()/tot:.2f}, 2Cov(A,B) {100*2*np.cov(lc, li)[0, 1]/tot:.2f} (% of Var(A+B))"


for tau, gg in h.groupby("tau"):
    lc, li = np.log(gg.xstar), np.log1p(gg.rel_first)
    add(f"c06_var_components_tau{tau:g}", var3(lc, li), "A = log x*(ubar), B = log(1 + c/tau); renewal zero-baseline surrogate, CV<=1 segments")
    add(f"c06_median_abs_first_pct_tau{tau:g}", f"{100*gg.rel_first.abs().median():.3f}", "median |c_4/tau| (%)")
n7 = pd.read_csv(f"{R}/c07_noise_to_rate.csv")
n7 = n7[(n7.name == "p50_p65") & (n7.tau == 60)].reset_index(drop=True)
b = n7.iloc[0]
for i in [3, len(n7) - 1]:
    r = n7.iloc[i]
    add(f"c07_split_cv{r.cv:.2f}", f"rate {100*(r.x_rate/b.x_rate-1):.2f}, load {100*(r.x_avg-r.x_rate)/b.x_avg:.2f}, "
        f"irreg {100*r.rel_first*r.x_avg/b.x_avg:.2f}, total {100*(r.x_total/b.x_total-1):.2f}", "% change of p65, tau=60, measured ubar and Du")
cs = pd.read_csv(f"{R}/c07_ca_stats.csv")
s0 = cs[(cs.sweep == "sigH") & (cs.value == 0)].iloc[0]
add("c07_det_ubar_base_q", f"ubar {s0.ubar:.4f}, u_base {s0.u_base:.4f}, q {s0.q:.3f} s, {s0.rate_per_h:.1f} spikes/h", "deterministic CSF train")
s5 = cs[(cs.sweep == "sigH") & (cs.value == 0.05)].iloc[0]
add("c07_Du_sigH0.05", f"measured {s5.Du:.4f}, zero-baseline formula {s5.Du_renewal0:.4f}", "fluctuation intensity, CV %.2f" % s5.cv)

# c09: renewal assumption in the HEK293 data (pooled, bias-corrected by within-segment permutation; segment bootstrap)
if os.path.exists(f"{R}/c09_hek_renewal_pooled.csv"):
    c9 = pd.read_csv(f"{R}/c09_hek_renewal_pooled.csv")
    for var in ["detrended", "raw"]:
        q = c9[(c9.subset == "all") & (c9.variant == var)]
        rr = q[q.quantity == "rho"].sort_values("k_or_L")
        add(f"c09_rho_{var}", ", ".join(f"{e:.2f}" for e in rr.estimate), "pooled ISI serial correlation, lags 1-5")
        r5 = q[(q.quantity == "R") & (q.k_or_L == 5)].iloc[0]
        add(f"c09_R5_{var}", f"{r5.estimate:.2f} [{r5.ci_lo:.2f}, {r5.ci_hi:.2f}]", "R_5 = 1 + 2 sum_{k<=5} rho_k")
    for tau, gg in h.groupby("tau"):
        lc = np.log(gg.xstar)
        for Rf in (2.2, 4.0):
            li = np.log1p(Rf * gg.rel_first)
            add(f"c06_var_components_tau{tau:g}_R{Rf:g}", var3(lc, li) + f"; median |corr| {100*(Rf*gg.rel_first).abs().median():.2f}%",
                "sensitivity scenario: Du multiplied by a uniform factor R")

# c10: matched-load test (waveform, baseline, rate at fixed (ubar, Du))
if os.path.exists(f"{R}/c10_matched_load.csv"):
    c10 = pd.read_csv(f"{R}/c10_matched_load.csv")
    aa = c10[(c10.cond == "A") & (c10.sigT == 55) & (c10.waveform != "square") & (c10.node.isin([0, 4]))]
    sl = [np.polyfit(np.log(g.tau), np.log(g.dsq_mean.abs()), 1)[0] for _, g in aa.groupby(["waveform", "node"])]
    add("c10_waveform_slope", f"{min(sl):.3f} to {max(sl):.3f}", "log-log slope of |waveform - square| vs tau, nodes 0 and 4")
    w60 = aa[aa.tau == 60]
    add("c10_waveform_frac_tau60", f"{100*(w60.dsq_mean/w60.pred).abs().max():.2f}%", "max |waveform difference| / |first-order term| at tau=60")
    p60 = c10[(c10.node == 4) & (c10.tau == 60) & (c10.sigT > 0)]
    for cnd in ["C", "D1", "D2"]:
        for _, r in p60[p60.cond == cnd].iterrows():
            add(f"c10_{cnd}_sigT{r.sigT:g}", f"sim {100*r.abs_mean:.3f} +- {100*r.abs_se:.3f}, pred {100*r.pred:.3f} (%), Du {r.Du:.4f}", "p65, tau=60")
    b = p60[p60.cond == "B"]
    add("c10_skew_p65_tau60", ", ".join(f"{f}: {100*v:.3f}" for f, v in zip(b.family, b.abs_mean)) + f"; pred {100*b.pred.iloc[0]:.3f} (%)", "families at equal (ubar, Du)")

# c08: covariance
c8 = pd.read_csv(f"{R}/c08_covariance.csv")
key = c8[[(i, j) in [(0, 0), (1, 1), (4, 4), (7, 7), (2, 1), (4, 3)] for i, j in zip(c8.i, c8.j)]]
for tau, gg in key.groupby("tau"):
    zz = ((c8[c8.tau == tau].tauCov_sim - c8[c8.tau == tau].tauCov_lyap) / c8[c8.tau == tau].se).abs().max()
    add(f"c08_key_ratio_tau{tau:g}", f"{gg.ratio.min():.3f}-{gg.ratio.max():.3f} (max|z| all entries {zz:.1f})",
        "tau*Cov sim / Lyapunov, entries 00,11,44,77,21,43")

# reaction-diffusion decoder (r01) on the spatial CSF model records
for tag in ["det", "K1", "K20wave", "K20mid", "K20indep"]:
    fn = f"{R}/rd/r01_csf_{tag}.csv"
    if not os.path.exists(fn):
        continue
    r1 = pd.read_csv(fn)
    isi = pd.read_csv(f"{R}/rd/ca_csf_{tag}_isi.csv")
    add(f"rd_{tag}_input", f"ISI {isi.mean_isi_s.min():.1f}-{isi.mean_isi_s.max():.1f} s, CV {isi.cv.min():.2f}-{isi.cv.max():.2f}, "
        f"corr with centre: median {isi.corr_center.median():.2f}", "spatial CSF model record")
    p65 = r1[r1.name == "p50_p65"]
    for tau, gg in p65.groupby("tau"):
        add(f"rd_{tag}_p65_tau{tau:g}", f"sup err {100*gg.sup_rel_err.max():.3f}%, nucleus err {100*gg.nuc_rel_err.min():+.3f} to {100*gg.nuc_rel_err.max():+.3f}%, "
            f"tau*Var(point) d=0: {1e4*gg[gg.d==0].tauvar_pt.iloc[0]:.2f}e-4, d=0.1: {1e4*gg[gg.d==gg.d.max()].tauvar_pt.iloc[0]:.2f}e-4",
            "counting error over d and variance filtering")

# r02: controlled test of the spatial first-order correction
if os.path.exists(f"{R}/rd/r02_first_order.csv"):
    r2 = pd.read_csv(f"{R}/rd/r02_first_order.csv")
    x2 = r2[r2.node > 0]
    for tau, gg in x2.groupby("tau"):
        add(f"r02_mean_ratio_tau{tau:g}", f"{(gg.dom_cv/gg.pred_dom).min():.3f}-{(gg.dom_cv/gg.pred_dom).max():.3f}", "domain-mean correction sim/pred, nodes 1-7, all d")
        add(f"r02_var_ratio_tau{tau:g}", f"{(gg.tauvar_sim/gg.pred_tauvar).min():.3f}-{(gg.tauvar_sim/gg.pred_tauvar).max():.3f}", "tau*Var sim/pred, nodes 1-7, all d")
    p6 = r2[(r2.node == 4) & (r2.tau == r2.tau.min())].sort_values("d")
    add("r02_p65_vs_d", "; ".join(f"d={d:g}: pred {100*a:.2f} / sim {100*b:.2f}" for d, a, b in zip(p6.d, p6.pred_dom, p6.dom_cv)),
        f"p65 correction (%), tau={r2.tau.min():g}, K={int(r2.K.iloc[0])}; well-mixed {100*p6.ode.iloc[0]:.2f}")
    add("r02_run", open(f"{R}/rd/r02_first_order.meta").read().strip().splitlines()[-1], "settings")

# c11: robustness (time scales, feedback)
if os.path.exists(f"{R}/c11_robustness.csv"):
    c11 = pd.read_csv(f"{R}/c11_robustness.csv")
    q = c11[c11.name == "p50_p65"]
    for v in ["base", "fastCaS_0.3", "fastCaS_0.1", "fastCaS_0.03", "fastCaS_0.01", "fastIKK_0.1", "slowOut_10", "fb_5", "fbloop_20"]:
        g = q[q.variant == v].sort_values("tau")
        add(f"c11_{v}", "; ".join(f"tau={t:g}: timing {100*e:.2f} (pred {100*pr:.2f}), periodic vs all-slow {100*pa:.2f}, half rate {100*hr:.1f}"
                                   for t, e, pr, pa, hr in zip(g.tau, g.excess, g.pred, g.per_abs, g.half_rel)), "p65 (%), gamma cv=1")
    add("c11_max_timing_p65", f"{100*q.excess.abs().max():.2f}% ({q.loc[q.excess.abs().idxmax(), 'variant']})", "largest |timing effect| over variants and tau")
    add("c11_alpha_range", f"{q.alpha.max():.4f} to {q.alpha.min():.4f}", "spectral abscissa estimates (all negative = stable)")

# c12: non-renewal (hidden Markov) input against the first-order prediction with the long-run variance sigma_inf^2
if os.path.exists(f"{R}/c12_nonrenewal.csv"):
    c12 = pd.read_csv(f"{R}/c12_nonrenewal.csv")
    for (a_, cw, lam), g in c12.groupby(["a", "cvw", "lam"], sort=False):
        tag = f"c12_a{a_:g}_cvw{cw:g}_lam{lam:g}"
        add(f"{tag}_R", f"{g.R.iloc[0]:.3f}", "R = sigma_inf^2/Var(T), hidden Markov off-intervals a:cvw:lam")
        for tau in [60, 600, 2400]:
            for r in g[(g.tau == tau) & (g.node == 4)].itertuples():
                add(f"{tag}_p65_tau{tau}", f"sim {100*r.abs_cv:.4f} +- {100*r.abs_cv_se:.4f}, pred {100*r.pred:.4f}, renewal-only {100*r.pred_ren:.4f} (%)",
                    "p65: abs_cv +- bootstrap SE, pred (sigma_inf^2), pred_ren (Var(T))")
        for tau in [600, 2400]:
            q = g[g.tau == tau]
            if len(q):
                add(f"{tag}_ratio_tau{tau}", f"{(q.abs_cv/q.pred).min():.3f}-{(q.abs_cv/q.pred).max():.3f}", "abs_cv/pred, range over nodes 0-7")

# --- entries added on 2026-12-01: numbers quoted in the main text that had no table row ---
# c07: first-order prediction for the noisy calcium-model trace (sigma_H = 0.05), same trace as c07_Du_sigH0.05
n7a = pd.read_csv(f"{R}/c07_noise_to_rate.csv")
r7 = n7a[(n7a.name == "p50_p65") & (n7a.tau == 60) & (np.isclose(n7a.sigH, 0.05))].iloc[0]
add("c07_first_order_sigH0.05_tau60", f"{100*r7.rel_first:.4f} % (ubar {s5.ubar:.4f}, Du {s5.Du:.4f})",
    "p65, Theorem 2 with (ubar, Du) measured on the c07 trace; the simulated -0.102 % (rd_K1_p65_tau60) is a different record")
add("c07_baseline_share_det", f"{100*s0.u_base/s0.ubar:.1f} %", "u_base/ubar, deterministic train; u_base = mean of u while C < 0.5 (reference baseline)")
# c06 / c09: segment counts
h6 = pd.read_csv(f"{R}/c06_hek293.csv")
q6 = h6[(h6.node == 4) & (h6.load == "width") & (h6.tau == 60)]
add("c06_segments", f"{len(q6)} total, {int((q6.CV <= 1).sum())} with CV <= 1", "HEK293 segments in the surrogate calculation")
if os.path.exists(f"{R}/c09_hek_renewal_segments.csv"):
    sg = pd.read_csv(f"{R}/c09_hek_renewal_segments.csv")
    add("c09_segments", f"{len(sg)} segments, median {int(sg.n.median())} spikes", "HEK293 segments (>= 10 spikes)")
# c09 calibration on synthetic trains (same segment lengths; log-normal intervals with log-sd 0.3; the latent Gaussian has
# the serial correlation a*phi^k, the intervals have (exp(0.09 a phi^k) - 1)/(exp(0.09) - 1): "true R" refers to the intervals)
def r_lognormal(a_, phi_, sg2, kmax):
    return 1 + 2*sum((np.exp(sg2*a_*phi_**k) - 1)/(np.exp(sg2) - 1) for k in range(1, kmax + 1))


for tag_, a_, phi_ in [("a0", 0.0, 0.3), ("a02", 0.2, 0.8), ("a03", 0.3, 0.85)]:
    fn = f"{R}/c09_synth_{tag_}_pooled.csv"
    if os.path.exists(fn):
        cc = pd.read_csv(fn)
        vals = []
        for var in ["detrended", "raw"]:
            r5 = cc[(cc.subset == "all") & (cc.variant == var) & (cc.quantity == "R") & (cc.k_or_L == 5)].iloc[0]
            vals.append(f"{var} {r5.estimate:.2f} [{r5.ci_lo:.2f}, {r5.ci_hi:.2f}]")
        add(f"c09_synth_{tag_}", f"true R {r_lognormal(a_, phi_, 0.09, 2000):.2f} (R_5 {r_lognormal(a_, phi_, 0.09, 5):.2f}): estimated R_5 " + "; ".join(vals),
            "calibration of the pooled estimator on synthetic trains (synth=1 syn_cv=0.3)")
# c12: simulation over the renewal-only prediction at the largest tau, and sensitivity checks
if os.path.exists(f"{R}/c12_nonrenewal.csv"):
    c12 = pd.read_csv(f"{R}/c12_nonrenewal.csv")
    q12 = c12[(c12.node == 4) & (c12.tau == c12.tau.max())]
    add("c12_sim_over_renewal_tau_max", ", ".join(f"{a_:g}:{l_:g} -> {v:.2f} (R {r_:.3f})" for a_, l_, v, r_ in zip(q12.a, q12.lam, q12.abs_cv/q12.pred_ren, q12.R)),
        f"p65 abs_cv/pred_ren at tau={c12.tau.max():g} s, cases a:lam")
    for nm, lab in [("c12_check_h025", "hmax=0.25"), ("c12_check_ncyc", "ncyc=8e5")]:
        fn = f"{R}/{nm}.csv"
        if os.path.exists(fn):
            ck = pd.read_csv(fn)
            mm = ck.merge(c12, on=["tau", "a", "cvw", "lam", "node"], suffixes=("", "_def"))
            dr = (mm.abs_cv/mm.pred - mm.abs_cv_def/mm.pred_def).abs().max()
            zz = ((mm.abs_cv - mm.abs_cv_def)/np.sqrt(mm.abs_cv_se**2 + mm.abs_cv_se_def**2)).abs().max()
            add(nm, f"max |change of abs_cv/pred| {dr:.4f}, max |z| {zz:.2f} ({len(ck)//8} cells, all nodes)", f"c12 sensitivity check, {lab} against the default run")

# c13: what carries the pooled serial correlation of the HEK293 intervals (trend degree, difference statistic, families)
if os.path.exists(f"{R}/c13_hek_drift_pooled.csv"):
    c13 = pd.read_csv(f"{R}/c13_hek_drift_pooled.csv")

    def g13(src, sub, q, order=None, lag=None):
        m = (c13.source == src) & (c13.subset == sub) & (c13.quantity == q)
        if order is not None:
            m &= c13.order == order
        if lag is not None:
            m &= c13.lag == lag
        return c13[m].iloc[0]

    def ci(r, f="{:.2f}"):
        return (f + " [" + f + ", " + f + "]").format(r.estimate, r.lo, r.hi)

    add("c13_rho_by_degree", "; ".join(f"degree {p}: " + ", ".join(f"{g13('data', 'all', 'rho', p, k).estimate:.3f}" for k in range(1, 6)) for p in range(4)),
        "HEK293 pooled bias-corrected ISI correlation, lags 1-5, after removing a polynomial trend of degree 0-3 (all segments)")
    add("c13_rho1_by_degree", "; ".join(f"degree {p}: {ci(g13('data', 'all', 'rho', p, 1), '{:.3f}')}" for p in (1, 2, 3)),
        "lag-1 correlation with 95 % segment bootstrap")
    add("c13_R5_by_degree", "; ".join(f"degree {p}: {ci(g13('data', 'all', 'R5', p, 0))}" for p in (1, 2, 3)), "R_5 = 1 + 2 sum_{k<=5} rho_k")
    for sub in ("short", "long"):
        add(f"c13_rho1_{sub}", "; ".join(f"degree {p}: {ci(g13('data', sub, 'rho', p, 1), '{:.3f}')}" for p in (1, 2, 3))
            + f"; R5 degree 1: {ci(g13('data', sub, 'R5', 1, 0))}; {int(g13('data', sub, 'rho', 1, 1).n_segments)} segments",
            f"the same for the {sub} segments (short: at most 22 spikes)")
    add("c13_dstat", ci(g13("data", "all", "dstat"), "{:+.3f}") + "; families: " + ", ".join(
        f"{t} {g13(t, 'all', 'dstat').estimate:+.3f}" for t in ("ren", "fast:0.1", "fast:0.2", "fast:0.3", "slow:0.5:0.8", "slow:0.5:0.95", "sin:0.6:2")
        if ((c13.source == t).any())),
        "lag-1 correlation of the first differences of the ISIs minus its permutation mean; it equals (rho_1 - rho_2)/(2 (1 - rho_1)) and is little affected by a smooth trend")
    if os.path.exists(f"{R}/c13_hek_drift_fit.csv"):
        f13 = pd.read_csv(f"{R}/c13_hek_drift_fit.csv")
        add("c13_fit", "; ".join(f"{r.family} {r.p_emp:.3f}/{r.p2_emp:.3f}" for r in f13.itertuples()),
            f"goodness of fit of the synthetic families to the data profile: p_emp / p2_emp (length split); {int(f13.nrep.iloc[0])} realisations each, half for the moments and half for the reference distribution; smallest possible value {1/(f13.nrep.iloc[0] - f13.nrep.iloc[0]//2 + 1):.4f}")
        add("c13_fit_not_rejected", ", ".join(f13[(f13.p_emp >= 0.05) & (f13.p2_emp >= 0.05)].family) or "none",
            "families with both p values at least 0.05")
for bt in ("train", "record"):
    fn = f"{R}/c13_check_boot{bt}_pooled.csv"
    if os.path.exists(fn):
        cb = pd.read_csv(fn)

        def gb(q, order, lag):
            return cb[(cb.source == "data") & (cb.subset == "all") & (cb.quantity == q) & (cb.order == order) & (cb.lag == lag)].iloc[0]

        add(f"c13_boot_{bt}", "; ".join(f"{nm} [{gb(q, o, l).lo:+.3f}, {gb(q, o, l).hi:+.3f}]" for nm, q, o, l in
                                        [("rho1 degree 1", "rho", 1, 1), ("rho1 degree 2", "rho", 2, 1), ("rho1 degree 3", "rho", 3, 1), ("dstat", "dstat", -1, 1)]),
            f"95 % intervals of the c13 statistics with a bootstrap over {bt}s instead of segments (./c13_hek_drift nrep=0 boot={bt})")
if os.path.exists(f"{R}/c13_hek_drift_pooled.csv"):
    add("c13_short_long_families", "; ".join(f"{t}: short {g13(t, 'short', 'rho', 1, 1).estimate:.3f}, long {g13(t, 'long', 'rho', 1, 1).estimate:.3f}"
                                             for t in ("fast:0.2", "slow:0.5:0.95", "sin:0.6:2") if (c13.source == t).any()),
        "pooled rho_1 (degree 1) returned by the estimator for synthetic families in the short and the long segments")
# c12: a slowly modulated train compatible with the HEK293 profile (rho_k = 0.5 x 0.95^k, CV 0.2) and its renewal control
if os.path.exists(f"{R}/c12_hek_slow.csv"):
    hs = pd.read_csv(f"{R}/c12_hek_slow.csv")
    hs = hs[hs.node == 4]
    for lam, nm in ((0.95, "c12_hek_slow"), (0.0, "c12_hek_slow_control")):
        q = hs[np.isclose(hs.lam, lam)]
        add(nm, "; ".join(f"tau {r.tau:g}: sim {100*r.abs_cv:+.3f} %, renewal {100*r.pred_ren:+.3f} %, asymptotic {100*r.pred:+.3f} %, quasi-static {100*r.quasi:+.3f} %"
                          for r in q.itertuples()) + f"; R {q.R.iloc[0]:.1f}, correlation time {q.corr_time_s.iloc[0]:.0f} s",
            f"p50/p65 shift relative to x*(ubar), case a:cvw:lam = {q.a.iloc[0]:g}:{q.cvw.iloc[0]:g}:{lam:g} (c12_nonrenewal, out=results/c12_hek_slow)")

# c14: timing effect on the plane (mean interval m, cycle CV) at tau = 60 s -- figure main_correction_map
import glob  # noqa: E402
s14 = []
for fn in sorted(glob.glob(f"{R}/c14_sim_m*.csv")):
    if fn.endswith("_replicates.csv") or os.path.getsize(fn) == 0:
        continue
    m_ = float(fn.split("_m")[-1][:-4])
    g14 = pd.read_csv(fn)
    for r in g14[g14.node == 4].itertuples():
        s14.append(dict(m=m_, cv=r.cv * (m_ - 5.0) / m_, exc=r.exc_cv, abs=r.abs_cv, pred=r.pred))
if s14:
    s14 = pd.DataFrame(s14)
    s14["ratio"] = s14.exc / s14.pred
    s14["off"] = -100 * ((1 + s14["abs"]) / (1 + s14.exc) - 1)
    add("c14_grid", f"m = {', '.join(f'{v:g}' for v in sorted(s14.m.unique()))} s; cycle CV = {', '.join(f'{v:.2f}' for v in sorted(s14.cv.round(2).unique()))}",
        "simulated points of the map (gamma intervals, tau = 60 s, runs of c03_downstream; scripts/run_c14_sims.sh)")
    for nm, q in (("all", s14), ("m_le_60", s14[s14.m <= 60]), ("m_le_120", s14[s14.m <= 120]), ("m_ge_180", s14[s14.m >= 180])):
        add(f"c14_timing_ratio_{nm}", f"{q.ratio.min():.3f}-{q.ratio.max():.3f}",
            "p50/p65 timing effect (irregular against periodic train, exc_cv) / first-order prediction")
    w = s14.loc[s14.ratio.idxmin()]
    add("c14_timing_worst", f"m {w.m:g} s, CV {w.cv:.2f}: sim {100*w.exc:.2f} %, pred {100*w.pred:.2f} %, ratio {w.ratio:.3f}", "point with the smallest ratio")
    add("c14_offset_pp", "; ".join(f"m {m_:g}: {q.off.min():.3f}-{q.off.max():.3f}" for m_, q in s14.groupby("m")),
        "periodic train below x*(ubar), per cent: P = (1 + abs_cv)/(1 + exc_cv) - 1 (its O(tau^-2) term; 1 + abs = (1 + exc)(1 + P))")
    add("c14_abs_ratio_all", f"{(s14['abs']/s14.pred).min():.3f}-{(s14['abs']/s14.pred).max():.3f}",
        "(<x_4>/x*_4 - 1)/prediction: includes the offset of the periodic train, so it is far from 1 where the prediction is small")
    t14 = pd.read_csv(f"{R}/c14_correction_map.csv")
    add("c14_pred_max", f"{-100*t14.rel4.min():.2f} % at m {t14.loc[t14.rel4.idxmin(), 'm']:.0f} s, CV {t14.loc[t14.rel4.idxmin(), 'cv']:.2f}",
        "largest predicted reduction on the map (m 25-280 s, CV 0-1.1)")
# c12: the slowly modulated train at the tau values of the heat map main_nonrenewal_map (independent trains, seed 2)
if os.path.exists(f"{R}/c12_hek_slow_fill.csv"):
    hf = pd.read_csv(f"{R}/c12_hek_slow_fill.csv")
    hf = hf[hf.node == 4]
    add("c12_hek_slow_fill", "; ".join(f"tau {r.tau:g}: sim/asymptotic {r.abs_cv/r.pred:.3f}" for r in hf.itertuples()),
        "p50/p65, case 0.141:0.14:0.95 (./c12_nonrenewal tau=120,600,2400 case=0.141:0.140:0.95 seed=2 out=results/c12_hek_slow_fill)")
    hs2 = pd.read_csv(f"{R}/c12_hek_slow.csv")
    hs2 = hs2[(hs2.node == 4) & (hs2.lam > 0)]
    add("c12_hek_slow_ratio", "; ".join(f"tau {r.tau:g}: {r.abs_cv/r.pred:.3f}" for r in hs2.itertuples()), "p50/p65 simulation/asymptotic prediction, slowly modulated train")
# r01: variance of p50/p65 at a point relative to d = 0 -- figure main_rd_filtering
for tag in ("K1", "K20wave", "K20mid", "K20indep"):
    fn = f"{R}/rd/r01_csf_{tag}.csv"
    if os.path.exists(fn):
        rr = pd.read_csv(fn)
        rr = rr[rr.name == "p50_p65"]
        add(f"rd_{tag}_var_ratio", "; ".join(f"tau {tau:g}: " + ", ".join(f"{v / gg[gg.d == 0].tauvar_pt.iloc[0]:.3f}" for v in gg[gg.d > 0].sort_values("d").tauvar_pt)
                                           for tau, gg in rr.groupby("tau")), "Var x_4(d)/Var x_4(0) at a point, d = 1e-4, 1e-3, 1e-2, 1e-1")

# equilibrium levels of the nodes at the reference input (figure main_node_map; text of the first-order section)
if os.path.exists(f"{R}/c11_robustness.csv"):
    xb = pd.read_csv(f"{R}/c11_robustness.csv")
    xb = xb[(xb.variant == "base") & (xb.tau == 60)].sort_values("node")
    add("xstar_nodes_base", ", ".join(f"{n}: {v:.3f}" for n, v in zip(xb.name, xb.xbar)),
        "equilibrium x*_i(ubar) of the averaged cascade at the reference input (mu = 55 s, w = 5 s, Con = 10)")

# reference values of the notation table (Table "Notation" of the main text)
import re  # noqa: E402
hdr = open(os.path.join(pc.ROOT, "src", "cascade.hpp")).read()
basal = [float(v) for v in re.search(r"BASAL_D\s*=\s*\{([^}]*)\}", hdr).group(1).split(",")]
hasout = [int(v) for v in re.search(r"HAS_OUT\s*=\s*\{([^}]*)\}", hdr).group(1).split(",")]
b_gain = float(re.search(r"double b = ([0-9.]+);", hdr).group(1))
Dnode = [basal[i] + (b_gain if hasout[i] else 0.0) for i in range(len(basal))]
add("ref_D_nodes", ", ".join(f"{v:g}" for v in Dnode), "deactivation inputs D_i = BASAL_D + b for nodes with an outgoing edge (src/cascade.hpp)")
add("ref_s0", f"{Dnode[0] / (1 + Dnode[0]):.4f}", "s_0 = S(D_0)")
if os.path.exists(f"{R}/c10_matched_load.csv"):
    r10 = pd.read_csv(f"{R}/c10_matched_load.csv")
    r10 = r10[(r10.cond == "A") & (r10.waveform == "square") & (r10.family == "gamma") & (r10.node == 4) & (r10.tau == r10.tau.min())]
    r55 = r10[r10.sigT == r10.sigT.max()].iloc[0]
    add("ref_pulse", f"m {r55.m:g} s, q {r55.q:.3f} s, ubar {r55.ubar:.4f}, Du {r55.Du:.4f} s (sigma_T {r55.sigT:g} s), x4* {r55.xstar:.4f}",
        "reference square-pulse train (w = 5 s, mu = 55 s, C_on = 10): load, mean input, integrated variability, equilibrium of p50/p65")
    add("ref_up", f"{r55.q / 5.0:.4f}", "u_p = q/w with w = 5 s (equals S(C/(1+C)) at C = 10)")

# c15: decay of the autocovariance of the input of the well-mixed Ca2+ model (necessary consequence of the mixing assumption)
if os.path.exists(f"{R}/c15_ca_autocov_summary.csv"):
    a15 = pd.read_csv(f"{R}/c15_ca_autocov_summary.csv")
    add("c15_last_002", "; ".join(f"CV {r.cv:.2f}: {r.last_002_s:.0f} s ({r.last_002_s / r.mean_isi_s:.1f} intervals)" for r in a15.itertuples()),
        "largest lag at which |C_u(t)/C_u(0)| is still 0.02; mean of 8 records of 400000 model time units")
    add("c15_tail", f"max |r| {a15.tail_max.min():.4f}-{a15.tail_max.max():.4f}, median SE {a15.tail_se.min():.4f}-{a15.tail_se.max():.4f}",
        "largest |C_u(t)/C_u(0)| over the lags of 300-1500 s and the median pointwise standard error there (the maximum over many lags is about 4 SE)")
    e15 = a15[a15.fit_points >= 3]
    add("c15_envelope", "; ".join(f"CV {r.cv:.2f}: {r.decay_time_s:.0f} s ({r.decay_time_isi:.2f} intervals, {int(r.fit_points)} lobes)" for r in e15.itertuples()),
        "decay time of the envelope of the autocovariance (fit to one extremum per lobe), where at least three extrema exceed 3 SE; descriptive")
    c7 = pd.read_csv(f"{R}/c07_ca_stats.csv")
    c7 = c7[c7.sweep == "sigH"].set_index("value")
    add("c15_Du_integral", "; ".join(f"sigH {r.sigH:g}: {r.Du_lagmax:.4f} +- {r.Du_lagmax_se:.4f} (cycles: {c7.Du[r.sigH]:.4f})" for r in a15.itertuples()),
        "Du from the integral of the autocovariance truncated at 1500 s (mean and SE of 8 records; truncation and centering bias not included) against the cycle-based value of c07, which comes from a separate record")

# c16: relaxation times of the averaged cascade
if os.path.exists(f"{R}/c16_timescales.csv"):
    t16 = pd.read_csv(f"{R}/c16_timescales.csv")
    for ub, g in t16[t16.tau == 60].groupby("ubar"):
        ch, ou = g[g.node <= 4], g[g.node >= 5]
        add(f"c16_time_constants_ubar{ub:g}",
            f"chain {ch.time_const_tau.min():.2f}-{ch.time_const_tau.max():.2f} tau ({ch.time_const_s.min()/60:.1f}-{ch.time_const_s.max()/60:.1f} min at tau = 60 s); "
            f"outputs {ou.time_const_tau.min():.2f}-{ou.time_const_tau.max():.2f} tau ({ou.time_const_s.min()/60:.1f}-{ou.time_const_s.max()/60:.1f} min)",
            "1/lambda_i with lambda_i = (a_i + S(D_i))/tau at the equilibrium; chain = nodes 0-4, outputs = nodes 5-7")

out = pd.DataFrame(rows)
out.to_csv(f"{R}/number_table.csv", index=False)
pd.set_option("display.max_colwidth", 90)
print(out[["key", "value"]].to_string(index=False))
