// c09_hek_renewal.cpp -- how far are the HEK293 Ca2+ spike trains (196 segments of the CSF paper data) from a stationary
// renewal process with interval-independent pulse marks?  This is the assumption behind the first-order timing
// correction, which is proportional to D_u = ubar^2 sigma_T^2 / m (m = mean ISI, sigma_T^2 = ISI variance); for a
// stationary non-renewal train sigma_T^2 is replaced by sigma_T^2 R, R = 1 + 2 sum_{k>=1} rho_k.
//
// Segments and detrending (as in the script data_dose_units.py of the repository KMOU-Calcium-experiment, which wrote segment_table.csv):
//   segment = one (train, file) group of events_canonical.csv with >= minspk spikes, spikes sorted by time;
//   ISI x_i = t_{i+1} - t_i inside the segment (i = 0..nI-1, nI = n - 1); detrended ISI y_i = mean(x) + residual of the
//   least-squares line of x_i against the time of the spike that ends the interval (t_{i+1});
//   CV_detr = sd(residual, ddof 1)/mean(x); serial = Pearson correlation of (z_0..z_{nI-2}) with (z_1..z_{nI-1}).
//   The segmentation, n, Tav, CV, CV_detr, serial, serial_detr, corr_isi_amp and corr_detr are checked against the
//   table(s); the program stops if a deviation exceeds tol (force=1 to continue).
//
// Per segment, for the raw (v = raw) and the detrended (v = detrended) ISIs:
//  1. rho_k, k = 1..5: Pearson correlation of the lagged pairs (z_i, z_{i+k}) (k = 1 is the table's serial correlation).
//     Permutation null (B shuffles of the ISIs of the segment): raw = shuffle x; detrended = shuffle y, rebuild the
//     spike times, detrend again (the same pipeline, so the null carries the bias of the detrending) and rescale to the
//     sample sd of y. Stored: rho_k, null mean, null sd.
//  3. mark correlations: corr(amplitude_n, preceding ISI), corr(amplitude_n, following ISI), the same with the width
//     W_n; null = the ISIs permuted against the marks.
//  4. window estimate of the fluctuation intensity. Input of the segment: square pulses of height up on
//     [t_i, t_i + W_i), i = 0..nI-1, on the domain [t_0, t_{nI}); ubar_seg = its time average. For L = c * m_seg
//     (c in Lmult) the domain is cut into nw = floor(nI/c) windows from the start (remainder dropped), and
//     num(L) = sum over windows of (int_window (u - ubar_seg) dt)^2. Segments with nw < minwin are left out at that L
//     (with nw = 1 the window integral equals minus the integral over the short remainder, i.e. not a long-window quantity).
//     Surrogates = the cycles (W_i, ISI_i) shuffled together (same B permutations); for v = detrended the train is rebuilt
//     from the detrended ISIs (an interval shorter than its pulse is lengthened to the pulse width) and the surrogate is
//     detrended again after the shuffle, as in 1.
//     Second window type (prefix Dc): cycle-aligned windows = blocks of c consecutive cycles (from spike to spike, mean
//     length c m_seg), numc(L) = sum over blocks of (u_p sum W_i - ubar_seg sum ISI_i)^2. A fixed-time window cuts through
//     the spike sequence at both ends, which adds a term that does not grow with L (of the order of one pulse per edge,
//     not small against the timing term unless c CV^2 >> 1) and that depends on the phase of the spikes at the window
//     edges; the cycle-aligned window has no such term.
// Pooled over the segments of a subset (all | protocol | dose | raw CV <= cvsplit | n <= nsplit, n > nsplit spikes):
//   rho           weighted mean of (rho_k - null mean), weights = number of pairs nI - k
//   rho_uncorr    the same without the null mean;  rho_null = weighted null mean (the small-sample bias)
//   R             R_K = 1 + 2 sum_{k<=K} rho (bias-corrected), K = 1..5
//   rho_unweighted, R_unweighted   the same with equal weights for all segments (long segments do not dominate)
//   corr_amp_prev, corr_amp_next, corr_W_prev, corr_W_next   weighted mean (weights nI) of (corr - null mean)
//   D_over_pred   sum num(L) / sum [ubar_seg^2 sigma_T,seg^2 / m_seg * nw L]   (ratio estimator D(L) over the renewal
//                 prediction; raw: raw train and raw sigma_T; detrended: detrended train and detrended sigma_T)
//   Draw_over_pred_detr   raw train over the renewal prediction with the detrended sigma_T (variant = detrended)
//   D_over_surr   sum num(L) / sum <num(L)>_shuffles   (data over shuffled surrogate: the same estimator on both sides)
//   Dsurr_over_pred   sum <num(L)>_shuffles / prediction   (the finite-window bias of the estimator for a renewal train:
//                 window edges that cut through the spike sequence add a term that does not grow with L, the pulse-width
//                 variance adds to the timing term, and the subtraction of the segment mean and intervals longer than L
//                 remove variance)
//   D_excess_over_pred   (data - shuffle mean) / prediction = D_over_pred - Dsurr_over_pred; the terms that do not depend
//                 on the order of the intervals cancel, so 1 + this value is a window estimate of R at that L
//   Dn_*          the same with every segment divided by its own renewal prediction (num/(ubar^2 sigma_T^2), time in
//                 units of m_seg), so that every window has the same weight; D_* is dominated by the few segments with
//                 the largest ISI variance, Dn_* is not.
//   Dc_*, Dcn_*   the same for the cycle-aligned windows
// Intervals: percentile bootstrap over segments (boot=segment) or over records (boot=record), nboot resamples.
// p-values: two-sided permutation p of the pooled statistic (the B joint shuffles), 2 min(p_lower, p_upper).
//
// Calibration mode (synth=1): the ISIs of every segment are replaced by synthetic ones with the same number and mean,
//   x_i = m exp(cv z_i - cv^2/2) (1 + d l_i),  z_i = sqrt(a) s_i + sqrt(1 - a) e_i,  s = stationary AR(1) with coefficient
//   phi, e = white noise, l_i = linear ramp from -1 to 1 over the segment, d uniform in (-syn_drift, syn_drift);
//   serial correlation of z: rho_k = a phi^k (a = 0: renewal). The marks are permuted within the segment (widths capped
//   at half the shortest interval). The table check is skipped. Use another out= (it does not describe the data).
//
// Usage: ./c09_hek_renewal [events=data/hek293/events_canonical.csv]
//            [table=data/hek293/segment_table.csv]
//            [table2=data/hek293/m1_data_train_stats.csv]
//            [B=2000] [nboot=2000] [seed=20261130] [up=0.476190476 (= 10/21)] [Lmult=2,4,8 (integers)] [minwin=2]
//            [minspk=10]
//            [width=obs|mean (mean: every pulse of a segment gets the mean width of the segment, i.e. timing only)]
//            [boot=segment|record] [cvsplit=1] [nsplit=22] [cvmax=0 (>0: drop segments with raw CV above it)]
//            [tol=1e-8] [force=0] [threads=8 (at most 8)] [out=results/c09_hek_renewal]
//            [synth=0] [syn_cv=0.2] [syn_a=0] [syn_phi=0.3] [syn_drift=0]
// Output: <out>_segments.csv, <out>_pooled.csv, <out>.meta (run settings and the table check)
// Columns of <out>_segments.csv: seg_id,segment,train,record,ST,dose,protocol,n,n_isi,Tav,CV_raw,CV_detr,ubar,
//   then for v in raw, detr and k = 1..5: rho<k>_<v>,rho<k>_<v>_null,rho<k>_<v>_nullsd;
//   then for v and each mark correlation: corr_{amp,W}_{prev,next}_<v>, ..._nullsd;
//   then for each c in Lmult: nwin_L<c> and, for v, Dn_L<c>_<v> = num/(renewal prediction), Dn_L<c>_<v>_surr (shuffle mean),
//   Dcn_L<c>_<v>, Dcn_L<c>_<v>_surr (cycle-aligned windows)
// Columns of <out>_pooled.csv: quantity,variant,subset,k_or_L,estimate,ci_lo,ci_hi,p_value,n_segments
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include "cli.hpp"

using namespace cnd;

namespace {

constexpr int KMAX = 5;  // lags
constexpr int NM = 4;    // mark correlations
constexpr int NV = 2;    // 0 raw, 1 detrended
const char* const VNAME[NV] = {"raw", "detrended"};
const char* const VSHORT[NV] = {"raw", "detr"};
const char* const MNAME[NM] = {"corr_amp_prev", "corr_amp_next", "corr_W_prev", "corr_W_next"};
const double NaN = std::numeric_limits<double>::quiet_NaN();

struct Cfg {
    int B = 2000, nboot = 2000, minwin = 2, NL = 3, SV = 0, stride = 0;
    unsigned long long seed = 20261130ULL;
    double up = 10.0 / 21.0;
    std::vector<double> cs;  // window lengths in units of the mean ISI of the segment
    bool wmean = false, boot_record = false;
    int offr(int v, int k) const { return v * SV + k; }              // rho_{k+1}
    int offm(int v, int j) const { return v * SV + KMAX + j; }       // mark correlation j
    int offd(int v, int l) const { return v * SV + KMAX + NM + l; }  // window numerator at Lmult[l], fixed-time windows
    int offc(int v, int l) const { return v * SV + KMAX + NM + NL + l; }  // the same, cycle-aligned windows
    int offw(int wt, int v, int l) const { return wt == 0 ? offd(v, l) : offc(v, l); }
};

struct Seg {
    std::string segment, train, record, protocol;
    int ST = 0, dose = 0, nI = 0, clamped = 0;
    std::vector<double> t, amp, W;  // spikes, sorted by time
    std::vector<double> x, y;       // raw and detrended ISIs
    double Tav = 0, sd[NV] = {0, 0}, cv[NV] = {0, 0}, ubar = 0, q[NV] = {0, 0};  // q = ubar^2 sd^2 / Tav
    std::vector<int> nwin;          // windows per Lmult
    std::vector<double> L;          // window length (s) per Lmult
    std::vector<double> val, perm, nmean, nsd;  // data values [stride], shuffles [B*stride], null mean and sd [stride]
    const double* src(int b, int stride) const { return b < 0 ? val.data() : perm.data() + static_cast<std::size_t>(b) * stride; }
};

std::vector<std::string> split(std::string line) {
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
    std::vector<std::string> f;
    std::string c;
    std::stringstream ss(line);
    while (std::getline(ss, c, ',')) f.push_back(c);
    if (!line.empty() && line.back() == ',') f.push_back("");
    return f;
}

struct Csv {
    std::vector<std::string> head;
    std::vector<std::vector<std::string>> rows;
    explicit Csv(const std::string& file) {
        std::ifstream in(file);
        if (!in) throw std::runtime_error("cannot open " + file);
        std::string line;
        std::getline(in, line);
        head = split(line);
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            auto f = split(line);
            if (f.size() != head.size()) throw std::runtime_error("bad row in " + file + ": " + line);
            rows.push_back(f);
        }
    }
    bool has(const std::string& n) const { return std::find(head.begin(), head.end(), n) != head.end(); }
    std::size_t col(const std::string& n) const {
        auto it = std::find(head.begin(), head.end(), n);
        if (it == head.end()) throw std::runtime_error("missing column " + n);
        return static_cast<std::size_t>(it - head.begin());
    }
};

double mean_of(const double* a, int n) {
    double s = 0;
    for (int i = 0; i < n; ++i) s += a[i];
    return s / n;
}
double sd_of(const double* a, int n) {  // ddof = 1
    const double m = mean_of(a, n);
    double s = 0;
    for (int i = 0; i < n; ++i) s += (a[i] - m) * (a[i] - m);
    return std::sqrt(s / (n - 1));
}
double pearson(const double* a, const double* b, int n) {
    if (n < 3) return NaN;
    const double ma = mean_of(a, n), mb = mean_of(b, n);
    double saa = 0, sbb = 0, sab = 0;
    for (int i = 0; i < n; ++i) {
        const double da = a[i] - ma, db = b[i] - mb;
        saa += da * da; sbb += db * db; sab += da * db;
    }
    if (!(saa > 0 && sbb > 0)) return NaN;
    return sab / std::sqrt(saa * sbb);
}
// out = mean(x) + scale * (residual of the least-squares line of x against t); scale = target_sd/sd(residual) if target_sd > 0
void detrend(const double* x, const double* t, int n, double* out, double target_sd) {
    const double mx = mean_of(x, n), mt = mean_of(t, n);
    double stt = 0, stx = 0;
    for (int i = 0; i < n; ++i) { stt += (t[i] - mt) * (t[i] - mt); stx += (t[i] - mt) * (x[i] - mx); }
    const double b = stt > 0 ? stx / stt : 0.0;
    double ss = 0;
    for (int i = 0; i < n; ++i) { out[i] = (x[i] - mx) - b * (t[i] - mt); ss += out[i] * out[i]; }
    const double sdres = std::sqrt(ss / (n - 1));
    const double sc = (target_sd > 0 && sdres > 0) ? target_sd / sdres : 1.0;
    for (int i = 0; i < n; ++i) out[i] = mx + sc * out[i];
}
// Window numerators of the square-pulse input built from the cycles (pulse w_i, then silence up to T_i):
// num = fixed-time windows of length L = c m, numc = blocks of c consecutive cycles.
// s, on: scratch of size n + 1. Returns the number of intervals lengthened to the pulse width.
int window_sums(const double* w, const double* T, int n, const Cfg& c, double* num, double* numc, int* nwin, double* Lout,
                std::vector<double>& s, std::vector<double>& on) {
    int clamped = 0;
    s[0] = 0; on[0] = 0;
    for (int i = 0; i < n; ++i) {
        const double Ti = T[i] < w[i] ? (++clamped, w[i]) : T[i];
        s[i + 1] = s[i] + Ti;
        on[i + 1] = on[i] + w[i];
    }
    const double tot = s[n], ubar = c.up * on[n] / tot, m = tot / n;
    for (int l = 0; l < c.NL; ++l) {
        const double L = c.cs[l] * m;
        const int nw = static_cast<int>(std::floor(n / c.cs[l] + 1e-9));
        double acc = 0, Fprev = 0;
        int i = 0;
        for (int j = 1; j <= nw; ++j) {
            const double tau = std::min(j * L, tot);
            while (i < n - 1 && s[i + 1] <= tau) ++i;
            const double F = on[i] + std::min(tau - s[i], w[i]);
            const double d = c.up * (F - Fprev) - ubar * L;
            acc += d * d;
            Fprev = F;
        }
        num[l] = acc;
        const int cb = static_cast<int>(std::lround(c.cs[l]));
        double accc = 0;
        for (int j = 0; j + 1 <= n / cb; ++j) {
            const double d = c.up * (on[(j + 1) * cb] - on[j * cb]) - ubar * (s[(j + 1) * cb] - s[j * cb]);
            accc += d * d;
        }
        numc[l] = accc;
        if (nwin) nwin[l] = nw;
        if (Lout) Lout[l] = L;
    }
    return clamped;
}

void process(Seg& g, const Cfg& c, unsigned long long seed) {
    const int n = g.nI;
    g.x.resize(n); g.y.resize(n);
    for (int i = 0; i < n; ++i) g.x[i] = g.t[i + 1] - g.t[i];
    detrend(g.x.data(), g.t.data() + 1, n, g.y.data(), 0.0);
    g.Tav = mean_of(g.x.data(), n);
    g.sd[0] = sd_of(g.x.data(), n); g.sd[1] = sd_of(g.y.data(), n);
    for (int v = 0; v < NV; ++v) g.cv[v] = g.sd[v] / g.Tav;
    // cycles: pulse of spike i, then the interval to spike i + 1
    std::vector<double> wc(g.W.begin(), g.W.begin() + n);
    if (c.wmean) { const double wm = mean_of(wc.data(), n); std::fill(wc.begin(), wc.end(), wm); }
    double on = 0;
    for (int i = 0; i < n; ++i) on += std::min(wc[i], g.x[i]);
    g.ubar = c.up * on / (g.t[n] - g.t[0]);
    for (int v = 0; v < NV; ++v) g.q[v] = g.ubar * g.ubar * g.sd[v] * g.sd[v] / g.Tav;
    // marks: pairs with the preceding ISI (spike i + 1, x_i) and with the following ISI (spike i, x_i)
    const double* mk[NM] = {g.amp.data() + 1, g.amp.data(), g.W.data() + 1, g.W.data()};

    g.val.assign(c.stride, NaN); g.nwin.assign(c.NL, 0); g.L.assign(c.NL, 0.0);
    std::vector<double> s(n + 1), o(n + 1), num(c.NL), numc(c.NL);
    for (int v = 0; v < NV; ++v) {
        const double* z = v == 0 ? g.x.data() : g.y.data();
        for (int k = 1; k <= KMAX; ++k) g.val[c.offr(v, k - 1)] = pearson(z, z + k, n - k);
        for (int j = 0; j < NM; ++j) g.val[c.offm(v, j)] = pearson(mk[j], z, n);
        const int cl = window_sums(wc.data(), z, n, c, num.data(), numc.data(), v == 0 ? g.nwin.data() : nullptr,
                                   v == 0 ? g.L.data() : nullptr, s, o);
        if (v == 1) g.clamped = cl;
        for (int l = 0; l < c.NL; ++l) { g.val[c.offd(v, l)] = num[l]; g.val[c.offc(v, l)] = numc[l]; }
    }

    // permutation null (same shuffles for the serial correlations, the mark correlations and the window surrogates)
    g.perm.assign(static_cast<std::size_t>(c.B) * c.stride, NaN);
    std::mt19937_64 rng(seed);
    std::vector<int> pi(n);
    std::vector<double> xs(n), ys(n), ws(n), ts(n), yd(n);
    for (int b = 0; b < c.B; ++b) {
        for (int i = 0; i < n; ++i) pi[i] = i;
        for (int i = n - 1; i > 0; --i) std::swap(pi[i], pi[static_cast<int>(rng() % static_cast<unsigned long long>(i + 1))]);
        double tc = 0;
        for (int i = 0; i < n; ++i) { xs[i] = g.x[pi[i]]; ys[i] = g.y[pi[i]]; ws[i] = wc[pi[i]]; tc += ys[i]; ts[i] = tc; }
        detrend(ys.data(), ts.data(), n, yd.data(), g.sd[1]);
        double* pv = g.perm.data() + static_cast<std::size_t>(b) * c.stride;
        for (int v = 0; v < NV; ++v) {
            const double* z = v == 0 ? xs.data() : yd.data();
            for (int k = 1; k <= KMAX; ++k) pv[c.offr(v, k - 1)] = pearson(z, z + k, n - k);
            const double* zm = v == 0 ? xs.data() : ys.data();  // marks: plain permutation of the ISIs
            for (int j = 0; j < NM; ++j) pv[c.offm(v, j)] = pearson(mk[j], zm, n);
            window_sums(ws.data(), z, n, c, num.data(), numc.data(), nullptr, nullptr, s, o);
            for (int l = 0; l < c.NL; ++l) { pv[c.offd(v, l)] = num[l]; pv[c.offc(v, l)] = numc[l]; }
        }
    }
    g.nmean.assign(c.stride, NaN); g.nsd.assign(c.stride, NaN);
    for (int e = 0; e < c.stride; ++e) {
        double sm = 0, sq = 0; int cnt = 0;
        for (int b = 0; b < c.B; ++b) {
            const double r = g.perm[static_cast<std::size_t>(b) * c.stride + e];
            if (std::isfinite(r)) { sm += r; ++cnt; }
        }
        if (cnt < 2) continue;
        const double mu = sm / cnt;
        for (int b = 0; b < c.B; ++b) {
            const double r = g.perm[static_cast<std::size_t>(b) * c.stride + e];
            if (std::isfinite(r)) sq += (r - mu) * (r - mu);
        }
        g.nmean[e] = mu; g.nsd[e] = std::sqrt(sq / (cnt - 1));
    }
}

struct Desc { std::string q; int v; double kl; bool has_p; };
struct Pool { std::vector<double> est; std::vector<int> nseg; };

// pooled statistics of the segments idx (with multiplicity); b < 0: data, b >= 0: shuffle b in place of the data
Pool pooled(const std::vector<Seg>& S, const std::vector<int>& idx, int b, const Cfg& c, std::vector<Desc>* descs) {
    Pool P;
    auto put = [&](const std::string& q, int v, double kl, bool hp, double val, int n) {
        if (descs) descs->push_back({q, v, kl, hp});
        P.est.push_back(val); P.nseg.push_back(n);
    };
    for (int v = 0; v < NV; ++v) {
        double rc[KMAX], ru[KMAX], rn[KMAX], rq[KMAX]; int ns[KMAX];
        for (int k = 0; k < KMAX; ++k) {
            double A = 0, U = 0, M = 0, Wt = 0, Q = 0; ns[k] = 0;
            for (int si : idx) {
                const Seg& g = S[si];
                const double r = g.src(b, c.stride)[c.offr(v, k)], mu = g.nmean[c.offr(v, k)], w = g.nI - (k + 1);
                if (!(w > 0) || !std::isfinite(r) || !std::isfinite(mu)) continue;
                A += w * (r - mu); U += w * r; M += w * mu; Wt += w; Q += r - mu; ++ns[k];
            }
            rc[k] = A / Wt; ru[k] = U / Wt; rn[k] = M / Wt; rq[k] = Q / ns[k];
        }
        for (int k = 0; k < KMAX; ++k) put("rho", v, k + 1, true, rc[k], ns[k]);
        for (int k = 0; k < KMAX; ++k) put("rho_uncorr", v, k + 1, true, ru[k], ns[k]);
        for (int k = 0; k < KMAX; ++k) put("rho_null", v, k + 1, false, rn[k], ns[k]);
        double acc = 0;
        for (int k = 0; k < KMAX; ++k) { acc += rc[k]; put("R", v, k + 1, true, 1.0 + 2.0 * acc, ns[k]); }
        for (int k = 0; k < KMAX; ++k) put("rho_unweighted", v, k + 1, true, rq[k], ns[k]);
        acc = 0;
        for (int k = 0; k < KMAX; ++k) { acc += rq[k]; put("R_unweighted", v, k + 1, true, 1.0 + 2.0 * acc, ns[k]); }
        for (int j = 0; j < NM; ++j) {
            double A = 0, Wt = 0; int n = 0;
            for (int si : idx) {
                const Seg& g = S[si];
                const double r = g.src(b, c.stride)[c.offm(v, j)], mu = g.nmean[c.offm(v, j)];
                if (!std::isfinite(r) || !std::isfinite(mu)) continue;
                A += g.nI * (r - mu); Wt += g.nI; ++n;
            }
            put(MNAME[j], v, 0, true, A / Wt, n);
        }
    }
    for (int wt = 0; wt < 2; ++wt) {  // 0 fixed-time windows, 1 cycle-aligned windows
        const std::string pa = wt == 0 ? "D" : "Dc", pn = wt == 0 ? "Dn" : "Dcn";
        for (int l = 0; l < c.NL; ++l) {
            double N[NV] = {0, 0}, Pp[NV] = {0, 0}, Sg[NV] = {0, 0}, Nn[NV] = {0, 0}, Sn[NV] = {0, 0}, PNn = 0, Ncr = 0;
            int n = 0;
            for (int si : idx) {
                const Seg& g = S[si];
                if (g.nwin[l] < c.minwin) continue;
                const double* val = g.src(b, c.stride);
                for (int v = 0; v < NV; ++v) {
                    const double num = val[c.offw(wt, v, l)], sm = g.nmean[c.offw(wt, v, l)];
                    N[v] += num; Sg[v] += sm; Pp[v] += g.q[v] * g.nwin[l] * g.L[l];
                    Nn[v] += num / (g.q[v] * g.Tav); Sn[v] += sm / (g.q[v] * g.Tav);
                }
                PNn += g.nwin[l] * c.cs[l];
                Ncr += val[c.offw(wt, 0, l)] / (g.q[1] * g.Tav);
                ++n;
            }
            for (int v = 0; v < NV; ++v) {
                put(pa + "_over_pred", v, c.cs[l], true, N[v] / Pp[v], n);
                put(pa + "_over_surr", v, c.cs[l], true, N[v] / Sg[v], n);
                put(pa + "surr_over_pred", v, c.cs[l], false, Sg[v] / Pp[v], n);
                put(pa + "_excess_over_pred", v, c.cs[l], true, (N[v] - Sg[v]) / Pp[v], n);
                put(pn + "_over_pred", v, c.cs[l], true, Nn[v] / PNn, n);
                put(pn + "_over_surr", v, c.cs[l], true, Nn[v] / Sn[v], n);
                put(pn + "surr_over_pred", v, c.cs[l], false, Sn[v] / PNn, n);
                put(pn + "_excess_over_pred", v, c.cs[l], true, (Nn[v] - Sn[v]) / PNn, n);
            }
            put(pa + "raw_over_pred_detr", 1, c.cs[l], false, N[0] / Pp[1], n);
            put(pn + "raw_over_pred_detr", 1, c.cs[l], false, Ncr / PNn, n);
        }
    }
    return P;
}

double quantile(std::vector<double> v, double qq) {
    v.erase(std::remove_if(v.begin(), v.end(), [](double z) { return !std::isfinite(z); }), v.end());
    if (v.empty()) return NaN;
    std::sort(v.begin(), v.end());
    const double pos = qq * (v.size() - 1);
    const std::size_t i = static_cast<std::size_t>(pos);
    if (i + 1 >= v.size()) return v.back();
    return v[i] + (pos - i) * (v[i + 1] - v[i]);
}

struct Result { std::vector<Desc> d; Pool p; std::vector<double> lo, hi, pval; };

Result analyse(const std::vector<Seg>& S, const std::vector<int>& idx, const Cfg& c, unsigned long long seed) {
    Result R;
    R.p = pooled(S, idx, -1, c, &R.d);
    const std::size_t nq = R.p.est.size();
    // bootstrap over segments or over records
    std::vector<std::vector<int>> groups;
    if (c.boot_record) {
        std::map<std::string, std::vector<int>> m;
        for (int si : idx) m[S[si].record].push_back(si);
        for (auto& kv : m) groups.push_back(kv.second);
    } else {
        for (int si : idx) groups.push_back({si});
    }
    std::mt19937_64 rng(seed);
    std::vector<std::vector<double>> bs(nq);
    std::vector<int> res;
    for (int r = 0; r < c.nboot; ++r) {
        res.clear();
        for (std::size_t i = 0; i < groups.size(); ++i) {
            const auto& gsel = groups[rng() % groups.size()];
            res.insert(res.end(), gsel.begin(), gsel.end());
        }
        const Pool pb = pooled(S, res, -1, c, nullptr);
        for (std::size_t e = 0; e < nq; ++e) bs[e].push_back(pb.est[e]);
    }
    R.lo.resize(nq); R.hi.resize(nq); R.pval.assign(nq, NaN);
    for (std::size_t e = 0; e < nq; ++e) { R.lo[e] = quantile(bs[e], 0.025); R.hi[e] = quantile(bs[e], 0.975); }
    // permutation p-values of the pooled statistics
    std::vector<int> ge(nq, 0), le(nq, 0);
    for (int b = 0; b < c.B; ++b) {
        const Pool pb = pooled(S, idx, b, c, nullptr);
        for (std::size_t e = 0; e < nq; ++e) { ge[e] += pb.est[e] >= R.p.est[e]; le[e] += pb.est[e] <= R.p.est[e]; }
    }
    for (std::size_t e = 0; e < nq; ++e)
        if (R.d[e].has_p && std::isfinite(R.p.est[e]))
            R.pval[e] = std::min(1.0, 2.0 * std::min(1 + ge[e], 1 + le[e]) / (c.B + 1.0));
    return R;
}

}  // namespace

int main(int argc, char** argv) {
    const auto t0 = std::chrono::steady_clock::now();
    Args a(argc, argv);
    const std::string base = "data/hek293/";
    const std::string f_ev = a.str("events", base + "events_canonical.csv");
    const std::string f_tab = a.str("table", base + "segment_table.csv");
    const std::string f_tab2 = a.str("table2", base + "m1_data_train_stats.csv");
    const std::string out = a.str("out", "results/c09_hek_renewal");
    Cfg c;
    c.B = static_cast<int>(a.integer("B", 2000));
    c.nboot = static_cast<int>(a.integer("nboot", 2000));
    c.seed = static_cast<unsigned long long>(a.integer("seed", 20261130));
    c.up = a.pos("up", 10.0 / 21.0);
    c.cs = a.list("Lmult", {2, 4, 8});
    c.NL = static_cast<int>(c.cs.size());
    c.minwin = static_cast<int>(a.integer("minwin", 2));
    const int minspk = static_cast<int>(a.integer("minspk", 10));
    const std::string width = a.str("width", "obs"), boot = a.str("boot", "segment");
    if (width != "obs" && width != "mean") throw std::invalid_argument("width must be obs or mean");
    if (boot != "segment" && boot != "record") throw std::invalid_argument("boot must be segment or record");
    c.wmean = width == "mean"; c.boot_record = boot == "record";
    const double cvsplit = a.num("cvsplit", 1.0), cvmax = a.num("cvmax", 0.0), tol = a.pos("tol", 1e-8);
    const int nsplit = static_cast<int>(a.integer("nsplit", 22));
    const bool force = a.integer("force", 0) != 0;
    const unsigned nthr = static_cast<unsigned>(std::max(1L, std::min(8L, a.integer("threads", 8))));
    if (c.B < 10 || c.nboot < 10 || c.NL < 1 || minspk < KMAX + 5) throw std::invalid_argument("B, nboot >= 10, minspk >= 10");
    for (double m : c.cs)
        if (!(m >= 1) || std::fabs(m - std::round(m)) > 1e-9) throw std::invalid_argument("Lmult must be integers >= 1");
    c.SV = KMAX + NM + 2 * c.NL; c.stride = NV * c.SV;

    // ---- events -> segments (train, file), in the order of first appearance ------------------------------------
    std::vector<Seg> all;
    {
        Csv ev(f_ev);
        const auto iR = ev.col("record"), iS = ev.col("ST"), iD = ev.col("dose"), iP = ev.col("protocol"), iT = ev.col("train"),
                   it = ev.col("time"), iA = ev.col("amplitude"), iW = ev.col("W"), iF = ev.col("file");
        std::map<std::string, std::size_t> where;
        for (const auto& f : ev.rows) {
            std::string seg = f[iF];
            if (seg.size() > 4 && seg.compare(seg.size() - 4, 4, ".csv") == 0) seg.resize(seg.size() - 4);
            const std::string key = f[iT] + "|" + seg;
            auto w = where.find(key);
            if (w == where.end()) {
                w = where.emplace(key, all.size()).first;
                Seg g; g.segment = seg; g.train = f[iT]; g.record = f[iR]; g.protocol = f[iP];
                g.ST = std::atoi(f[iS].c_str()); g.dose = std::atoi(f[iD].c_str());
                all.push_back(g);
            }
            Seg& g = all[w->second];
            g.t.push_back(Args::parse_num("time", f[it]));
            g.amp.push_back(Args::parse_num("amplitude", f[iA]));
            g.W.push_back(Args::parse_num("W", f[iW]));
        }
    }
    std::vector<Seg> S;
    std::size_t n_events = 0, n_short = 0;
    for (auto& g : all) {
        n_events += g.t.size();
        if (static_cast<int>(g.t.size()) < minspk) { ++n_short; continue; }
        std::vector<std::size_t> ord(g.t.size());
        for (std::size_t i = 0; i < ord.size(); ++i) ord[i] = i;
        std::stable_sort(ord.begin(), ord.end(), [&](std::size_t p, std::size_t q) { return g.t[p] < g.t[q]; });
        Seg h = g;
        for (std::size_t i = 0; i < ord.size(); ++i) { h.t[i] = g.t[ord[i]]; h.amp[i] = g.amp[ord[i]]; h.W[i] = g.W[ord[i]]; }
        h.nI = static_cast<int>(h.t.size()) - 1;
        for (int i = 0; i < h.nI; ++i) if (!(h.t[i + 1] > h.t[i])) throw std::runtime_error("non-increasing spike times in " + h.train);
        S.push_back(h);
    }
    all.clear();

    // ---- calibration mode: synthetic intervals in place of the data ----------------------------------------------
    const bool synth = a.integer("synth", 0) != 0;
    const double syn_cv = a.pos("syn_cv", 0.2), syn_a = a.num("syn_a", 0.0), syn_phi = a.num("syn_phi", 0.3),
                 syn_drift = a.num("syn_drift", 0.0);
    if (synth) {
        if (syn_a < 0 || syn_a > 1 || std::fabs(syn_phi) >= 1 || syn_drift < 0 || syn_drift >= 1)
            throw std::invalid_argument("need 0 <= syn_a <= 1, |syn_phi| < 1, 0 <= syn_drift < 1");
        for (std::size_t si = 0; si < S.size(); ++si) {
            Seg& g = S[si];
            std::mt19937_64 rng(c.seed + 31337ULL * (si + 1) + 17ULL);
            std::normal_distribution<double> gauss(0.0, 1.0);
            std::uniform_real_distribution<double> uni(-1.0, 1.0);
            const int n = g.nI;
            const double m = (g.t[n] - g.t[0]) / n, d = syn_drift * uni(rng);
            std::vector<double> x(n);
            double sl = gauss(rng), xmin = 1e300;
            for (int i = 0; i < n; ++i) {
                if (i > 0) sl = syn_phi * sl + std::sqrt(1.0 - syn_phi * syn_phi) * gauss(rng);
                const double z = std::sqrt(syn_a) * sl + std::sqrt(1.0 - syn_a) * gauss(rng);
                x[i] = m * std::exp(syn_cv * z - 0.5 * syn_cv * syn_cv) * (1.0 + d * (n > 1 ? -1.0 + 2.0 * i / (n - 1.0) : 0.0));
                xmin = std::min(xmin, x[i]);
            }
            for (int i = 0; i < n; ++i) g.t[i + 1] = g.t[i] + x[i];
            for (int i = n; i > 0; --i) {
                const int j = static_cast<int>(rng() % static_cast<unsigned long long>(i + 1));
                std::swap(g.amp[i], g.amp[j]); std::swap(g.W[i], g.W[j]);
            }
            for (double& w : g.W) w = std::min(w, 0.5 * xmin);
        }
    }

    // ---- per-segment statistics and permutation nulls (threads) -----------------------------------------------
    {
        std::atomic<std::size_t> next{0};
        std::vector<std::thread> pool;
        for (unsigned th = 0; th < std::min<std::size_t>(nthr, S.size()); ++th)
            pool.emplace_back([&] {
                for (std::size_t i; (i = next.fetch_add(1)) < S.size();) process(S[i], c, c.seed + 1000003ULL * (i + 1));
            });
        for (auto& th : pool) th.join();
    }

    // ---- check against the segment table(s) ---------------------------------------------------------------------
    std::map<std::string, std::size_t> key2seg;
    for (std::size_t i = 0; i < S.size(); ++i) key2seg[S[i].train + "|" + S[i].segment] = i;
    std::string check_txt;
    bool check_ok = true;
    if (synth) check_txt = "calibration mode (synth=1): synthetic intervals, table check skipped\n";
    for (const std::string& ft : {f_tab, f_tab2}) {
        if (synth || ft.empty() || ft == "none") continue;
        Csv tb(ft);
        const auto iT = tb.col("train"), iG = tb.col("segment"), iN = tb.col("n"), iA = tb.col("Tav"),
                   iCr = tb.col(tb.has("CV_raw") ? "CV_raw" : "CV"), iCd = tb.col("CV_detr"),
                   iSr = tb.col(tb.has("serial_raw") ? "serial_raw" : "serial"), iSd = tb.col("serial_detr"),
                   iKr = tb.col(tb.has("corr_raw") ? "corr_raw" : "corr_isi_amp"), iKd = tb.col("corr_detr");
        double dev[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        std::size_t matched = 0, rows10 = 0;
        for (const auto& f : tb.rows) {
            if (std::atoi(f[iN].c_str()) < minspk) continue;
            ++rows10;
            auto w = key2seg.find(f[iT] + "|" + f[iG]);
            if (w == key2seg.end()) continue;
            ++matched;
            const Seg& g = S[w->second];
            const double mine[8] = {static_cast<double>(g.nI + 1), g.Tav, g.cv[0], g.cv[1], g.val[c.offr(0, 0)], g.val[c.offr(1, 0)],
                                    g.val[c.offm(0, 0)], g.val[c.offm(1, 0)]};
            const std::size_t cols[8] = {iN, iA, iCr, iCd, iSr, iSd, iKr, iKd};
            for (int j = 0; j < 8; ++j) dev[j] = std::max(dev[j], std::fabs(mine[j] - std::atof(f[cols[j]].c_str())));
        }
        const bool ok = matched == rows10 && matched == S.size() && *std::max_element(dev, dev + 8) <= tol;
        check_ok = check_ok && ok;
        char buf[1024];
        std::snprintf(buf, sizeof buf,
                      "check %s\n  segments here %zu, table rows (n >= %d) %zu, matched %zu -> %s\n"
                      "  max |dev|: n %.3g, Tav %.3g, CV_raw %.3g, CV_detr %.3g, serial_raw %.3g, serial_detr %.3g, "
                      "corr_isi_amp_raw %.3g, corr_detr %.3g\n",
                      ft.c_str(), S.size(), minspk, rows10, matched, ok ? "OK" : "MISMATCH", dev[0], dev[1], dev[2], dev[3],
                      dev[4], dev[5], dev[6], dev[7]);
        check_txt += buf;
    }
    std::printf("%s", check_txt.c_str());
    if (!check_ok && !force) {
        std::fprintf(stderr, "segment table not reproduced (tol %g); nothing written. force=1 to continue.\n", tol);
        return 2;
    }

    // ---- optional exclusion, per-segment output -------------------------------------------------------------------
    std::vector<int> keep;
    for (std::size_t i = 0; i < S.size(); ++i)
        if (!(cvmax > 0) || S[i].cv[0] <= cvmax) keep.push_back(static_cast<int>(i));
    long n_isi = 0, n_clamp = 0, n_clamp_seg = 0;
    for (int i : keep) { n_isi += S[i].nI; n_clamp += S[i].clamped; n_clamp_seg += S[i].clamped > 0; }

    FILE* fs = open_out(out + "_segments.csv");
    std::fprintf(fs, "seg_id,segment,train,record,ST,dose,protocol,n,n_isi,Tav,CV_raw,CV_detr,ubar");
    for (int v = 0; v < NV; ++v)
        for (int k = 1; k <= KMAX; ++k) std::fprintf(fs, ",rho%d_%s,rho%d_%s_null,rho%d_%s_nullsd", k, VSHORT[v], k, VSHORT[v], k, VSHORT[v]);
    for (int v = 0; v < NV; ++v)
        for (int j = 0; j < NM; ++j) std::fprintf(fs, ",%s_%s,%s_%s_nullsd", MNAME[j], VSHORT[v], MNAME[j], VSHORT[v]);
    for (int l = 0; l < c.NL; ++l) {
        std::fprintf(fs, ",nwin_L%g", c.cs[l]);
        for (int wt = 0; wt < 2; ++wt)
            for (int v = 0; v < NV; ++v) {
                const char* pn = wt == 0 ? "Dn" : "Dcn";
                std::fprintf(fs, ",%s_L%g_%s,%s_L%g_%s_surr", pn, c.cs[l], VSHORT[v], pn, c.cs[l], VSHORT[v]);
            }
    }
    std::fprintf(fs, "\n");
    for (int i : keep) {
        const Seg& g = S[i];
        std::fprintf(fs, "%d,%s,%s,%s,%d,%d,%s,%d,%d,%.10g,%.10g,%.10g,%.10g", i, g.segment.c_str(), g.train.c_str(), g.record.c_str(),
                     g.ST, g.dose, g.protocol.c_str(), g.nI + 1, g.nI, g.Tav, g.cv[0], g.cv[1], g.ubar);
        for (int v = 0; v < NV; ++v)
            for (int k = 0; k < KMAX; ++k)
                std::fprintf(fs, ",%.10g,%.6g,%.6g", g.val[c.offr(v, k)], g.nmean[c.offr(v, k)], g.nsd[c.offr(v, k)]);
        for (int v = 0; v < NV; ++v)
            for (int j = 0; j < NM; ++j) std::fprintf(fs, ",%.10g,%.6g", g.val[c.offm(v, j)], g.nsd[c.offm(v, j)]);
        for (int l = 0; l < c.NL; ++l) {
            std::fprintf(fs, ",%d", g.nwin[l]);
            for (int wt = 0; wt < 2; ++wt)
                for (int v = 0; v < NV; ++v) {
                    const double den = g.q[v] * g.Tav * g.nwin[l] * c.cs[l];  // renewal prediction of the numerator
                    if (g.nwin[l] >= 1) std::fprintf(fs, ",%.6g,%.6g", g.val[c.offw(wt, v, l)] / den, g.nmean[c.offw(wt, v, l)] / den);
                    else std::fprintf(fs, ",nan,nan");
                }
        }
        std::fprintf(fs, "\n");
    }
    std::fclose(fs);

    // ---- pooled statistics by subset ------------------------------------------------------------------------------
    std::vector<std::pair<std::string, std::vector<int>>> subsets;
    subsets.push_back({"all", keep});
    for (const char* pr : {"constant", "step", "pre-exposed"}) {
        std::vector<int> id;
        for (int i : keep) if (S[i].protocol == pr) id.push_back(i);
        if (!id.empty()) subsets.push_back({std::string("protocol:") + pr, id});
    }
    {
        std::map<int, std::vector<int>> bd;
        for (int i : keep) bd[S[i].dose].push_back(i);
        for (auto& kv : bd) subsets.push_back({"dose:" + std::to_string(kv.first), kv.second});
    }
    if (cvsplit > 0) {
        std::vector<int> id;
        for (int i : keep) if (S[i].cv[0] <= cvsplit) id.push_back(i);
        char nm[64]; std::snprintf(nm, sizeof nm, "CVraw<=%g", cvsplit);
        if (!id.empty() && id.size() < keep.size()) subsets.push_back({nm, id});
    }
    if (nsplit > 0) {
        std::vector<int> lo, hi;
        for (int i : keep) (S[i].nI + 1 <= nsplit ? lo : hi).push_back(i);
        if (!lo.empty() && !hi.empty()) {
            subsets.push_back({"n<=" + std::to_string(nsplit), lo});
            subsets.push_back({"n>" + std::to_string(nsplit), hi});
        }
    }
    std::vector<Result> res(subsets.size());
    {
        std::atomic<std::size_t> next{0};
        std::vector<std::thread> pool;
        for (unsigned th = 0; th < std::min<std::size_t>(nthr, subsets.size()); ++th)
            pool.emplace_back([&] {
                for (std::size_t i; (i = next.fetch_add(1)) < subsets.size();)
                    res[i] = analyse(S, subsets[i].second, c, c.seed + 7919ULL * (i + 1) + 99991ULL);
            });
        for (auto& th : pool) th.join();
    }
    FILE* fp = open_out(out + "_pooled.csv");
    std::fprintf(fp, "quantity,variant,subset,k_or_L,estimate,ci_lo,ci_hi,p_value,n_segments\n");
    for (std::size_t i = 0; i < subsets.size(); ++i) {
        const Result& r = res[i];
        for (std::size_t e = 0; e < r.d.size(); ++e)
            std::fprintf(fp, "%s,%s,%s,%g,%.8g,%.8g,%.8g,%.6g,%d\n", r.d[e].q.c_str(), VNAME[r.d[e].v], subsets[i].first.c_str(),
                         r.d[e].kl, r.p.est[e], r.lo[e], r.hi[e], r.pval[e], r.p.nseg[e]);
    }
    std::fclose(fp);

    // ---- meta and summary -----------------------------------------------------------------------------------------
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    FILE* fm = open_out(out + ".meta");
    for (int i = 0; i < argc; ++i) std::fprintf(fm, "%s%s", i ? " " : "", argv[i]);
    std::string cs_txt;
    for (double m : c.cs) { char b2[32]; std::snprintf(b2, sizeof b2, "%s%g", cs_txt.empty() ? "" : ",", m); cs_txt += b2; }
    std::fprintf(fm, "\nsettings: events=%s table=%s table2=%s B=%d nboot=%d seed=%llu up=%.9g Lmult=%s minwin=%d minspk=%d width=%s "
                     "boot=%s cvsplit=%g nsplit=%d cvmax=%g tol=%g threads=%u out=%s\n",
                 f_ev.c_str(), f_tab.c_str(), f_tab2.c_str(), c.B, c.nboot, c.seed, c.up, cs_txt.c_str(), c.minwin, minspk,
                 width.c_str(), boot.c_str(), cvsplit, nsplit, cvmax, tol, nthr, out.c_str());
    if (synth) std::fprintf(fm, "SYNTHETIC INTERVALS: synth=1 syn_cv=%g syn_a=%g syn_phi=%g syn_drift=%g\n", syn_cv, syn_a, syn_phi, syn_drift);
    std::fprintf(fm, "events %zu in %zu (train, file) groups, %zu groups with < %d spikes dropped; segments %zu, used %zu, ISIs %ld\n",
                 n_events, S.size() + n_short, n_short, minspk, S.size(), keep.size(), n_isi);
    std::fprintf(fm, "detrended train (item 4): %ld intervals in %ld segments shorter than the pulse, lengthened to the pulse width\n",
                 n_clamp, n_clamp_seg);
    std::fprintf(fm, "%s", check_txt.c_str());
    std::fprintf(fm, "conventions: rho_k = Pearson correlation of lagged pairs; sd with ddof 1 (also for the detrended ISIs, as in the "
                     "table); pooled weights = number of pairs; intervals = 2.5 and 97.5 %% bootstrap percentiles over %ss; "
                     "p = two-sided permutation p-value\n", boot.c_str());
    std::fprintf(fm, "run time %.2f s\n", secs);
    std::fclose(fm);

    std::printf("%zu segments (%zu used), %ld ISIs; %ld detrended intervals lengthened to the pulse width (%ld segments)\n", S.size(),
                keep.size(), n_isi, n_clamp, n_clamp_seg);
    for (std::size_t i = 0; i < subsets.size(); ++i) {
        const Result& r = res[i];
        std::printf("-- subset %s (%zu segments)\n", subsets[i].first.c_str(), subsets[i].second.size());
        for (std::size_t e = 0; e < r.d.size(); ++e) {
            const std::string& q = r.d[e].q;
            const bool show = i == 0 ? (q != "rho_uncorr" && q != "rho_null" && q != "rho_unweighted")
                                     : ((q == "rho" && r.d[e].kl == 1) || (q == "R" && r.d[e].kl == KMAX) || q == "Dcn_over_surr");
            if (!show) continue;
            std::printf("   %-22s %-9s %2g  %8.4f [%8.4f, %8.4f]  p = %-8.3g n = %d\n", q.c_str(), VNAME[r.d[e].v], r.d[e].kl, r.p.est[e],
                        r.lo[e], r.hi[e], r.pval[e], r.p.nseg[e]);
        }
    }
    std::printf("wrote %s_segments.csv, %s_pooled.csv, %s.meta  (%.2f s)\n", out.c_str(), out.c_str(), out.c_str(), secs);
    return 0;
}
