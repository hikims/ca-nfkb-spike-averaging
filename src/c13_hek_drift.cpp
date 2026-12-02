// c13_hek_drift.cpp -- what carries the positive pooled serial correlation of the HEK293 interspike intervals (c09)?
//
// c09 finds pooled, bias-corrected correlations of the linearly detrended ISIs of 0.17, 0.15, 0.11, 0.09, 0.05 at lags 1-5.
// Skupin et al. (2008) reported uncorrelated consecutive ISIs. Three readings are compared here:
//   fast   dependence between neighbouring intervals (short memory, rho_k decays geometrically from lag 1);
//   slow   a stationary slow modulation of the intervals (memory of several intervals);
//   drift  independent intervals on top of a smooth change of the rate within the segment that a straight line does
//          not remove (a non-stationarity, no dependence between intervals).
//
// Statistics (per segment, pooled as in c09):
//   rho_k^(p), k = 1..5, p = 0..3: Pearson correlation of the lagged pairs of the residuals of the least-squares polynomial
//       of degree p of the ISIs x_i against the time of the spike that ends the interval (p = 0: raw, p = 1: the detrending
//       of c09 and of the data papers). Permutation null of order p (B shuffles): y = mean + residual is shuffled, the spike
//       times are rebuilt, the polynomial of degree p is removed again (the null carries the bias of the detrending).
//       For p = 0 and p = 1 the shuffles and the seeds are those of c09, so these columns reproduce c09.
//   dstat: lag-1 correlation of the first differences d_i = x_{i+1} - x_i of the raw ISIs; null = shuffled raw ISIs.
//       For independent intervals it is about -1/2 whatever smooth trend they sit on; in general
//       dstat + 1/2 = (rho_1 - rho_2) / (2 (1 - rho_1)), i.e. it sees only how fast the correlation falls from lag 1 to 2.
//   pooled: rho = sum_w (rho - null mean) / sum_w, weights = number of pairs (nI - k; nI - 2 for dstat);
//       R5^(p) = 1 + 2 sum_{k<=5} rho_k^(p). Subsets: all | short (n <= nsplit spikes) | long. Percentile bootstrap (nboot) for
//       the data over segments (boot=segment), over trains = cells (boot=train) or over records (boot=record); segments of
//       one train or record need not be independent, so the last two are sensitivity checks of the intervals.
//
// Synthetic families (same number of intervals and mean per segment as the data; nrep realisations each):
//   x_i = m exp(sg (z_i + kappa g(u_i)) - sg^2/2),   u_i = (time at the start of interval i) / (n m),
//   sg^2 = log(1 + cv_i^2) with cv_i the CV of the linearly detrended ISIs of that segment, so that for kappa = 0 the ISIs
//   have that CV (six segments have cv_i > 1). rho_k below are the correlations of z; those of the ISIs are
//   (exp(sg^2 rho_k) - 1)/(exp(sg^2) - 1), a little smaller (0.470 instead of 0.475 for rho = 0.475 at cv = 0.2).
//   ren              z white, kappa = 0
//   fast:phi         z = AR(1) with coefficient phi (rho_k = phi^k)
//   slow:a:phi       z = sqrt(a) s + sqrt(1 - a) e, s = stationary AR(1)(phi), e white (rho_k = a phi^k)
//   sin:kappa:fmax   z white, g(u) = sqrt(2) sin(2 pi f u + theta), f ~ U(0.25, fmax) cycles per segment, theta ~ U(0, 2 pi)
//   exp:kappa        z white, g(u) = +-(exp(-u/l) - mean)/sd, l ~ U(0.15, 0.6) (a relaxation at the start of the segment)
//   per:kappa:Pmin:Pmax   z white, g = sqrt(2) sin(2 pi t / (P m) + theta), period P ~ U(Pmin, Pmax) in units of the mean ISI
//                    (an absolute time scale: long segments hold more cycles than short ones), theta ~ U(0, 2 pi)
//   kappa = amplitude of the slow change in units of the sd of z. It is a function of time, not of the index.
//   The statistics used here do not establish whether a slow variation is a non-stationary drift or a stationary
//   modulation; "fast" and "slow" are stationary by construction, "sin", "exp" and "per" are deterministic functions of
//   time with random parameters.
// For every family: mean and 2.5/97.5 percentiles of the pooled statistics over the realisations, and a comparison with
// the data on the vector v = (rho_1, rho_3, rho_5 at p = 1; rho_1, rho_3 at p = 2; rho_1, rho_3 at p = 3; dstat), subset all:
//   T = (v - mean)' Cov^-1 (v - mean) with mean and Cov over the realisations of the family, p_emp = share of the
//   realisations with T >= T(data) (with the +1 correction). The raw correlations (p = 0) are left out of v: a linear
//   trend is present in the records and is not part of any of the three readings.
//   A family with p_emp below a few per cent does not reproduce the profile of the data at that parameter; a family that
//   is not rejected is compatible with it, which is not evidence that it is the mechanism.
//   Second comparison (T2, p2_emp; added after the first run, which showed that the data differ between short and long
//   segments): the same with rho_1 at p = 1 and p = 3 taken separately for the short and the long segments (10 components).
//   Mean and Cov come from the first half of the realisations; the reference distribution of T is that of the second half,
//   so the data and the reference are both external to the fitted moments (p_emp = (1 + #{T_ref >= T_data})/(n_ref + 1)).
//   The families treat the segments as independent.
//
// Usage: ./c13_hek_drift [events=data/hek293/events_canonical.csv]
//            [minspk=10] [nsplit=22] [B=2000] [Bsyn=300] [nboot=2000] [nrep=800] [seed=20261130] [threads=0 (all)]
//            [boot=segment|train|record]
//            [fam=ren,fast:0.1,fast:0.2,fast:0.3,slow:0.3:0.8,slow:0.5:0.8,slow:0.5:0.9,slow:0.4:0.95,slow:0.5:0.95,slow:0.6:0.95,
//                 slow:0.5:0.97,slow:0.7:0.97,sin:0.6:1,sin:0.8:1,sin:0.6:2,sin:0.7:2,sin:0.6:3,exp:0.75,exp:1,
//                 per:0.6:15:60,per:0.7:20:80,per:0.7:30:120]
//            (the default list is the result of two exploratory scans, results/c13_scan1_*; a family that is not rejected at
//             one of several parameter values was looked for, so p_emp is a goodness-of-fit value, not a selection test)
//            [out=results/c13_hek_drift]
// Output: <out>_pooled.csv  source,subset,quantity,order,lag,estimate,lo,hi,n_segments
//             (data: estimate and bootstrap interval; family: mean and 2.5/97.5 percentiles over the realisations)
//         <out>_fit.csv     family,kind,par1,par2,par3,nrep,T_data,p_emp,T2_data,p2_emp, then the z-scores (data - mean)/sd
//                           of the 8 components and of rho_1 (p = 1, 3) in the short and the long segments
//         <out>.meta        settings, the c09 check values, run time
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

constexpr int KMAX = 5;             // lags 1..5
constexpr int NP = 4;               // detrending orders 0..3
constexpr int NQ = NP * KMAX + 1;   // per-segment statistics: rho_k^(p), then dstat
constexpr int NSUB = 3;             // all, short, long
const char* const SUBNAME[NSUB] = {"all", "short", "long"};
constexpr int NPOOL = NP * KMAX + NP + 1 + NP + 1;  // rho (20), R5 (4), dstat, rho_null at lag 1 (4), dstat_null
constexpr double PI = 3.14159265358979323846;
const double NaN = std::numeric_limits<double>::quiet_NaN();

struct Seg {
    std::string train, segment, record;
    std::vector<double> t;  // spike times, sorted
    int nI = 0;
    double Tav = 0, cv1 = 0;  // mean ISI and CV of the linearly detrended ISIs
};
struct SegStat { int nI = 0, nspk = 0; double val[NQ], mu[NQ]; };

double pearson(const double* a, const double* b, int n) {
    if (n < 3) return NaN;
    double ma = 0, mb = 0;
    for (int i = 0; i < n; ++i) { ma += a[i]; mb += b[i]; }
    ma /= n; mb /= n;
    double saa = 0, sbb = 0, sab = 0;
    for (int i = 0; i < n; ++i) {
        const double da = a[i] - ma, db = b[i] - mb;
        saa += da * da; sbb += db * db; sab += da * db;
    }
    if (!(saa > 0 && sbb > 0)) return NaN;
    return sab / std::sqrt(saa * sbb);
}

// out = residual of the least-squares polynomial of degree p of x against t (Gram-Schmidt on 1, u, .., u^p with u in [-1, 1]);
// work: (p + 1) n doubles
void poly_resid(const double* x, const double* t, int n, int p, double* out, double* work) {
    double tmin = t[0], tmax = t[0];
    for (int i = 1; i < n; ++i) { tmin = std::min(tmin, t[i]); tmax = std::max(tmax, t[i]); }
    const double h = tmax > tmin ? 2.0 / (tmax - tmin) : 0.0;
    for (int i = 0; i < n; ++i) out[i] = x[i];
    for (int j = 0; j <= p; ++j) {
        double* q = work + static_cast<std::size_t>(j) * n;
        for (int i = 0; i < n; ++i) {
            const double u = h * (t[i] - tmin) - 1.0;
            double v = 1.0;
            for (int e = 0; e < j; ++e) v *= u;
            q[i] = v;
        }
        for (int pass = 0; pass < 2; ++pass)
            for (int l = 0; l < j; ++l) {
                const double* ql = work + static_cast<std::size_t>(l) * n;
                double dot = 0;
                for (int i = 0; i < n; ++i) dot += q[i] * ql[i];
                for (int i = 0; i < n; ++i) q[i] -= dot * ql[i];
            }
        double nn = 0;
        for (int i = 0; i < n; ++i) nn += q[i] * q[i];
        nn = std::sqrt(nn);
        if (!(nn > 1e-10)) { for (int i = 0; i < n; ++i) q[i] = 0.0; continue; }
        for (int i = 0; i < n; ++i) q[i] /= nn;
        double dot = 0;
        for (int i = 0; i < n; ++i) dot += q[i] * out[i];
        for (int i = 0; i < n; ++i) out[i] -= dot * q[i];
    }
}

struct Scratch {
    std::vector<double> r[NP], y[NP], ys, ts, z, work, d, xs, x, te;
    std::vector<int> pi;
    void fit(int n) {
        if (static_cast<int>(ys.size()) >= n) return;
        for (int p = 0; p < NP; ++p) { r[p].resize(n); y[p].resize(n); }
        ys.resize(n); ts.resize(n); z.resize(n); work.resize(static_cast<std::size_t>(NP) * n); d.resize(n); xs.resize(n);
        x.resize(n); te.resize(n); pi.resize(n);
    }
};

// statistics of one segment: x = ISIs (n), te = time of the spike that ends each interval
void seg_stats(const double* x, const double* te, int n, int B, unsigned long long seed, SegStat& s, Scratch& w) {
    w.fit(n);
    s.nI = n;
    double mx = 0;
    for (int i = 0; i < n; ++i) mx += x[i];
    mx /= n;
    for (int p = 0; p < NP; ++p) {
        poly_resid(x, te, n, p, w.r[p].data(), w.work.data());
        for (int i = 0; i < n; ++i) w.y[p][i] = mx + w.r[p][i];
        for (int k = 1; k <= KMAX; ++k) s.val[p * KMAX + k - 1] = pearson(w.r[p].data(), w.r[p].data() + k, n - k);
    }
    for (int i = 0; i + 1 < n; ++i) w.d[i] = x[i + 1] - x[i];
    s.val[NQ - 1] = pearson(w.d.data(), w.d.data() + 1, n - 2);

    double sum[NQ]; int cnt[NQ];
    for (int e = 0; e < NQ; ++e) { sum[e] = 0; cnt[e] = 0; }
    std::mt19937_64 rng(seed);
    for (int b = 0; b < B; ++b) {
        for (int i = 0; i < n; ++i) w.pi[i] = i;
        for (int i = n - 1; i > 0; --i) std::swap(w.pi[i], w.pi[static_cast<int>(rng() % static_cast<unsigned long long>(i + 1))]);
        for (int p = 0; p < NP; ++p) {
            double tc = 0;
            for (int i = 0; i < n; ++i) { w.ys[i] = w.y[p][w.pi[i]]; tc += w.ys[i]; w.ts[i] = tc; }
            const double* zz = w.ys.data();
            if (p > 0) { poly_resid(w.ys.data(), w.ts.data(), n, p, w.z.data(), w.work.data()); zz = w.z.data(); }
            for (int k = 1; k <= KMAX; ++k) {
                const double r = pearson(zz, zz + k, n - k);
                if (std::isfinite(r)) { sum[p * KMAX + k - 1] += r; ++cnt[p * KMAX + k - 1]; }
            }
        }
        for (int i = 0; i < n; ++i) w.xs[i] = x[w.pi[i]];
        for (int i = 0; i + 1 < n; ++i) w.d[i] = w.xs[i + 1] - w.xs[i];
        const double r = pearson(w.d.data(), w.d.data() + 1, n - 2);
        if (std::isfinite(r)) { sum[NQ - 1] += r; ++cnt[NQ - 1]; }
    }
    for (int e = 0; e < NQ; ++e) s.mu[e] = cnt[e] > 1 ? sum[e] / cnt[e] : NaN;
}

// pooled statistics of the segments idx (with multiplicity); out[NPOOL]; returns the number of segments used at lag 1
int pool(const std::vector<SegStat>& S, const std::vector<int>& idx, double* out) {
    int nseg = 0;
    for (int p = 0; p < NP; ++p) {
        double acc = 0;
        for (int k = 0; k < KMAX; ++k) {
            double A = 0, M = 0, W = 0; int ns = 0;
            for (int si : idx) {
                const SegStat& g = S[si];
                const double r = g.val[p * KMAX + k], mu = g.mu[p * KMAX + k], wt = g.nI - (k + 1);
                if (!(wt > 0) || !std::isfinite(r) || !std::isfinite(mu)) continue;
                A += wt * (r - mu); M += wt * mu; W += wt; ++ns;
            }
            out[p * KMAX + k] = W > 0 ? A / W : NaN;
            acc += out[p * KMAX + k];
            if (k == 0) { out[NP * KMAX + NP + 1 + p] = W > 0 ? M / W : NaN; if (p == 1) nseg = ns; }
        }
        out[NP * KMAX + p] = 1.0 + 2.0 * acc;
    }
    double A = 0, M = 0, W = 0;
    for (int si : idx) {
        const SegStat& g = S[si];
        const double r = g.val[NQ - 1], mu = g.mu[NQ - 1], wt = g.nI - 2;
        if (!(wt > 0) || !std::isfinite(r) || !std::isfinite(mu)) continue;
        A += wt * (r - mu); M += wt * mu; W += wt;
    }
    out[NP * KMAX + NP] = W > 0 ? A / W : NaN;
    out[NPOOL - 1] = W > 0 ? M / W : NaN;
    return nseg;
}

struct PoolName { const char* q; int order, lag; };
PoolName pool_name(int e) {
    if (e < NP * KMAX) return {"rho", e / KMAX, e % KMAX + 1};
    if (e < NP * KMAX + NP) return {"R5", e - NP * KMAX, 0};
    if (e == NP * KMAX + NP) return {"dstat", -1, 1};
    if (e < NPOOL - 1) return {"rho_null", e - (NP * KMAX + NP + 1), 1};
    return {"dstat_null", -1, 1};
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

struct Family { std::string tag, kind; double a = 0, b = 0, c = 0; };

Family parse_family(const std::string& s) {
    Family F; F.tag = s;
    std::vector<std::string> f;
    std::stringstream ss(s); std::string item;
    while (std::getline(ss, item, ':')) f.push_back(item);
    if (f.empty()) throw std::invalid_argument("empty family");
    F.kind = f[0];
    auto need = [&](std::size_t n) { if (f.size() != n + 1) throw std::invalid_argument("family " + s + ": wrong number of parameters"); };
    if (F.kind == "ren") need(0);
    else if (F.kind == "fast") { need(1); F.a = Args::parse_num("fam", f[1]); if (std::fabs(F.a) >= 1) throw std::invalid_argument("fast: |phi| < 1"); }
    else if (F.kind == "slow") {
        need(2); F.a = Args::parse_num("fam", f[1]); F.b = Args::parse_num("fam", f[2]);
        if (F.a < 0 || F.a > 1 || std::fabs(F.b) >= 1) throw std::invalid_argument("slow: 0 <= a <= 1, |phi| < 1");
    } else if (F.kind == "sin") {
        need(2); F.a = Args::parse_num("fam", f[1]); F.b = Args::parse_num("fam", f[2]);
        if (F.a < 0 || F.b < 0.25) throw std::invalid_argument("sin: kappa >= 0, fmax >= 0.25");
    } else if (F.kind == "exp") { need(1); F.a = Args::parse_num("fam", f[1]); if (F.a < 0) throw std::invalid_argument("exp: kappa >= 0"); }
    else if (F.kind == "per") {
        need(3); F.a = Args::parse_num("fam", f[1]); F.b = Args::parse_num("fam", f[2]); F.c = Args::parse_num("fam", f[3]);
        if (F.a < 0 || !(F.b > 0) || F.c < F.b) throw std::invalid_argument("per: kappa >= 0, 0 < Pmin <= Pmax");
    } else throw std::invalid_argument("unknown family " + s);
    return F;
}

// synthetic ISIs of one segment (n intervals, mean m, cv), see the header
void synth(const Family& F, int n, double m, double cv, std::mt19937_64& rng, double* x) {
    std::normal_distribution<double> gauss(0.0, 1.0);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    double phi = 0, a = 0, kappa = 0;
    int gk = 0;                                  // 0 none, 1 sine (cycles per segment), 2 exponential, 3 sine (period in ISIs)
    double f = 0, th = 0, l = 1, gm = 0, gs = 1, sgn = 1, om = 0;
    if (F.kind == "fast") { phi = F.a; a = 1.0; }
    else if (F.kind == "slow") { a = F.a; phi = F.b; }
    else if (F.kind == "sin") { kappa = F.a; gk = 1; f = 0.25 + (F.b - 0.25) * uni(rng); th = 2.0 * PI * uni(rng); }
    else if (F.kind == "exp") {
        kappa = F.a; gk = 2; l = 0.15 + 0.45 * uni(rng); sgn = uni(rng) < 0.5 ? -1.0 : 1.0;
        gm = l * (1.0 - std::exp(-1.0 / l));
        gs = std::sqrt(std::max(1e-12, 0.5 * l * (1.0 - std::exp(-2.0 / l)) - gm * gm));
    } else if (F.kind == "per") {
        kappa = F.a; gk = 3; om = 2.0 * PI / ((F.b + (F.c - F.b) * uni(rng)) * m); th = 2.0 * PI * uni(rng);
    }
    double s = gauss(rng), t = 0;
    const double T = n * m, sg = std::sqrt(std::log1p(cv * cv));
    for (int i = 0; i < n; ++i) {
        if (i > 0) s = phi * s + std::sqrt(1.0 - phi * phi) * gauss(rng);
        const double z = std::sqrt(a) * s + std::sqrt(1.0 - a) * gauss(rng);
        const double u = t / T;
        double g = 0;
        if (gk == 1) g = std::sqrt(2.0) * std::sin(2.0 * PI * f * u + th);
        else if (gk == 2) g = sgn * (std::exp(-u / l) - gm) / gs;
        else if (gk == 3) g = std::sqrt(2.0) * std::sin(om * t + th);
        x[i] = m * std::exp(sg * (z + kappa * g) - 0.5 * sg * sg);
        t += x[i];
    }
}

// solves M y = rhs (n x n, row-major), partial pivoting; false if singular
bool solve_dense(std::vector<double> M, std::vector<double>& rhs, int n) {
    for (int c = 0; c < n; ++c) {
        int piv = c;
        for (int r = c + 1; r < n; ++r) if (std::fabs(M[r * n + c]) > std::fabs(M[piv * n + c])) piv = r;
        if (std::fabs(M[piv * n + c]) < 1e-300) return false;
        if (piv != c) { for (int k = 0; k < n; ++k) std::swap(M[c * n + k], M[piv * n + k]); std::swap(rhs[c], rhs[piv]); }
        for (int r = c + 1; r < n; ++r) {
            const double fct = M[r * n + c] / M[c * n + c];
            for (int k = c; k < n; ++k) M[r * n + k] -= fct * M[c * n + k];
            rhs[r] -= fct * rhs[c];
        }
    }
    for (int r = n - 1; r >= 0; --r) {
        double acc = rhs[r];
        for (int k = r + 1; k < n; ++k) acc -= M[r * n + k] * rhs[k];
        rhs[r] = acc / M[r * n + r];
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const auto t0 = std::chrono::steady_clock::now();
    Args a(argc, argv);
    const std::string f_ev = a.str("events", "data/hek293/events_canonical.csv");
    const std::string out = a.str("out", "results/c13_hek_drift");
    const int minspk = static_cast<int>(a.integer("minspk", 10)), nsplit = static_cast<int>(a.integer("nsplit", 22));
    const int B = static_cast<int>(a.integer("B", 2000)), Bsyn = static_cast<int>(a.integer("Bsyn", 300));
    const int nboot = static_cast<int>(a.integer("nboot", 2000)), nrep = static_cast<int>(a.integer("nrep", 800));
    const std::string boot = a.str("boot", "segment");
    if (boot != "segment" && boot != "train" && boot != "record") throw std::invalid_argument("boot must be segment, train or record");
    const unsigned long long seed = static_cast<unsigned long long>(a.integer("seed", 20261130));
    long thr = a.integer("threads", 0);
    if (thr <= 0) thr = std::max(1u, std::thread::hardware_concurrency());
    if (B < 10 || Bsyn < 10 || nboot < 10 || nrep < 0 || minspk < KMAX + 5) throw std::invalid_argument("B, Bsyn, nboot >= 10, minspk >= 10");
    std::vector<Family> fams;
    for (const auto& s : a.slist("fam", {"ren", "fast:0.1", "fast:0.2", "fast:0.3", "slow:0.3:0.8", "slow:0.5:0.8", "slow:0.5:0.9",
                                         "slow:0.4:0.95", "slow:0.5:0.95", "slow:0.6:0.95", "slow:0.5:0.97", "slow:0.7:0.97", "sin:0.6:1",
                                         "sin:0.8:1", "sin:0.6:2", "sin:0.7:2", "sin:0.6:3", "exp:0.75", "exp:1", "per:0.6:15:60",
                                         "per:0.7:20:80", "per:0.7:30:120"}))
        fams.push_back(parse_family(s));

    // ---- events -> segments (train, file), as in c09 ------------------------------------------------------------
    std::vector<Seg> S;
    {
        std::ifstream in(f_ev);
        if (!in) throw std::runtime_error("cannot open " + f_ev);
        auto split = [](std::string line) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
            std::vector<std::string> f; std::string c; std::stringstream ss(line);
            while (std::getline(ss, c, ',')) f.push_back(c);
            if (!line.empty() && line.back() == ',') f.push_back("");
            return f;
        };
        std::string line;
        std::getline(in, line);
        const auto head = split(line);
        auto col = [&](const std::string& n) {
            auto it = std::find(head.begin(), head.end(), n);
            if (it == head.end()) throw std::runtime_error("missing column " + n);
            return static_cast<std::size_t>(it - head.begin());
        };
        const auto iT = col("train"), it = col("time"), iF = col("file"), iR = col("record");
        std::vector<Seg> all;
        std::map<std::string, std::size_t> where;
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            const auto f = split(line);
            if (f.size() != head.size()) throw std::runtime_error("bad row: " + line);
            std::string seg = f[iF];
            if (seg.size() > 4 && seg.compare(seg.size() - 4, 4, ".csv") == 0) seg.resize(seg.size() - 4);
            const std::string key = f[iT] + "|" + seg;
            auto w = where.find(key);
            if (w == where.end()) { w = where.emplace(key, all.size()).first; Seg g; g.train = f[iT]; g.segment = seg; g.record = f[iR]; all.push_back(g); }
            all[w->second].t.push_back(Args::parse_num("time", f[it]));
        }
        for (auto& g : all) {
            if (static_cast<int>(g.t.size()) < minspk) continue;
            std::stable_sort(g.t.begin(), g.t.end());
            g.nI = static_cast<int>(g.t.size()) - 1;
            for (int i = 0; i < g.nI; ++i) if (!(g.t[i + 1] > g.t[i])) throw std::runtime_error("non-increasing spike times in " + g.train);
            S.push_back(g);
        }
    }
    const int ns = static_cast<int>(S.size());
    if (ns < 3) throw std::runtime_error("too few segments");
    int nmax = 0;
    for (const auto& g : S) nmax = std::max(nmax, g.nI);

    // ---- data: per-segment statistics ----------------------------------------------------------------------------
    std::vector<SegStat> D(ns);
    {
        std::atomic<int> next{0};
        std::vector<std::thread> pl;
        for (long th = 0; th < std::min<long>(thr, ns); ++th)
            pl.emplace_back([&] {
                Scratch w; w.fit(nmax);
                for (int i; (i = next.fetch_add(1)) < ns;) {
                    Seg& g = S[i];
                    const int n = g.nI;
                    for (int j = 0; j < n; ++j) w.x[j] = g.t[j + 1] - g.t[j];
                    seg_stats(w.x.data(), g.t.data() + 1, n, B, seed + 1000003ULL * (i + 1), D[i], w);
                    D[i].nspk = n + 1;
                    double m = 0, ss = 0;
                    for (int j = 0; j < n; ++j) m += w.x[j];
                    m /= n;
                    poly_resid(w.x.data(), g.t.data() + 1, n, 1, w.z.data(), w.work.data());
                    for (int j = 0; j < n; ++j) ss += w.z[j] * w.z[j];
                    g.Tav = m; g.cv1 = std::sqrt(ss / (n - 1)) / m;
                }
            });
        for (auto& th : pl) th.join();
    }
    std::vector<int> sub[NSUB];
    for (int i = 0; i < ns; ++i) { sub[0].push_back(i); sub[D[i].nspk <= nsplit ? 1 : 2].push_back(i); }

    std::vector<double> dest(NSUB * NPOOL), dlo(NSUB * NPOOL, NaN), dhi(NSUB * NPOOL, NaN);
    int dn[NSUB], ngroups[NSUB] = {0, 0, 0};
    {
        std::mt19937_64 rng(seed + 99991ULL);
        std::vector<int> res;
        std::vector<double> pb(NPOOL);
        for (int q = 0; q < NSUB; ++q) {
            dn[q] = sub[q].empty() ? 0 : pool(D, sub[q], dest.data() + q * NPOOL);
            if (sub[q].empty()) { for (int e = 0; e < NPOOL; ++e) dest[q * NPOOL + e] = NaN; continue; }
            std::vector<std::vector<double>> bs(NPOOL);
            std::vector<std::vector<int>> groups;
            if (boot == "segment") { for (int si : sub[q]) groups.push_back({si}); }
            else {
                std::map<std::string, std::vector<int>> mg;
                for (int si : sub[q]) mg[boot == "train" ? S[si].train : S[si].record].push_back(si);
                for (auto& kv : mg) groups.push_back(kv.second);
            }
            ngroups[q] = static_cast<int>(groups.size());
            for (int r = 0; r < nboot; ++r) {
                res.clear();
                for (std::size_t i = 0; i < groups.size(); ++i) {
                    const auto& gsel = groups[rng() % groups.size()];
                    res.insert(res.end(), gsel.begin(), gsel.end());
                }
                pool(D, res, pb.data());
                for (int e = 0; e < NPOOL; ++e) bs[e].push_back(pb[e]);
            }
            for (int e = 0; e < NPOOL; ++e) { dlo[q * NPOOL + e] = quantile(bs[e], 0.025); dhi[q * NPOOL + e] = quantile(bs[e], 0.975); }
        }
    }

    // ---- synthetic families ----------------------------------------------------------------------------------------
    const int nf = static_cast<int>(fams.size());
    std::vector<std::vector<double>> rep(nf, std::vector<double>(static_cast<std::size_t>(std::max(nrep, 0)) * NSUB * NPOOL, NaN));
    if (nrep > 0) {
        std::atomic<long> next{0};
        const long njob = static_cast<long>(nf) * nrep;
        std::vector<std::thread> pl;
        for (long th = 0; th < std::min<long>(thr, njob); ++th)
            pl.emplace_back([&] {
                Scratch w; w.fit(nmax);
                std::vector<SegStat> Y(ns);
                for (long job; (job = next.fetch_add(1)) < njob;) {
                    const int fi = static_cast<int>(job / nrep), r = static_cast<int>(job % nrep);
                    for (int i = 0; i < ns; ++i) {
                        const int n = S[i].nI;
                        std::mt19937_64 rng(seed + 7919ULL * (fi + 1) + 104729ULL * (r + 1) + 1299709ULL * (i + 1));
                        synth(fams[fi], n, S[i].Tav, S[i].cv1, rng, w.x.data());
                        double tc = 0;
                        for (int j = 0; j < n; ++j) { tc += w.x[j]; w.te[j] = tc; }
                        seg_stats(w.x.data(), w.te.data(), n, Bsyn, rng(), Y[i], w);
                        Y[i].nspk = n + 1;
                    }
                    double* dst = rep[fi].data() + static_cast<std::size_t>(r) * NSUB * NPOOL;
                    for (int q = 0; q < NSUB; ++q) if (!sub[q].empty()) pool(Y, sub[q], dst + q * NPOOL);
                }
            });
        for (auto& th : pl) th.join();
    }

    // ---- output ----------------------------------------------------------------------------------------------------
    FILE* fp = open_out(out + "_pooled.csv");
    std::fprintf(fp, "source,subset,quantity,order,lag,estimate,lo,hi,n_segments\n");
    for (int q = 0; q < NSUB; ++q)
        for (int e = 0; e < NPOOL; ++e) {
            const PoolName pn = pool_name(e);
            std::fprintf(fp, "data,%s,%s,%d,%d,%.6f,%.6f,%.6f,%d\n", SUBNAME[q], pn.q, pn.order, pn.lag, dest[q * NPOOL + e],
                         dlo[q * NPOOL + e], dhi[q * NPOOL + e], dn[q]);
        }
    std::vector<double> col(std::max(nrep, 0));
    for (int fi = 0; fi < nf && nrep > 0; ++fi)
        for (int q = 0; q < NSUB; ++q)
            for (int e = 0; e < NPOOL; ++e) {
                double m = 0; int cnt = 0;
                for (int r = 0; r < nrep; ++r) {
                    col[r] = rep[fi][static_cast<std::size_t>(r) * NSUB * NPOOL + q * NPOOL + e];
                    if (std::isfinite(col[r])) { m += col[r]; ++cnt; }
                }
                const PoolName pn = pool_name(e);
                std::fprintf(fp, "%s,%s,%s,%d,%d,%.6f,%.6f,%.6f,%d\n", fams[fi].tag.c_str(), SUBNAME[q], pn.q, pn.order, pn.lag,
                             cnt ? m / cnt : NaN, quantile(col, 0.025), quantile(col, 0.975), dn[q]);
            }
    std::fclose(fp);

    // comparison of the data with every family: v (8 components, subset all) and v2 (rho_1 at p = 1, 3 split by length)
    const int R1 = 1 * KMAX, R2 = 2 * KMAX, R3 = 3 * KMAX, DS = NP * KMAX + NP, SH = 1 * NPOOL, LG = 2 * NPOOL;
    const std::vector<int> comp1 = {R1 + 0, R1 + 2, R1 + 4, R2 + 0, R2 + 2, R3 + 0, R3 + 2, DS};
    const std::vector<int> comp2 = {SH + R1 + 0, LG + R1 + 0, R1 + 2, R1 + 4, R2 + 0, R2 + 2, SH + R3 + 0, LG + R3 + 0, R3 + 2, DS};
    const std::vector<int> zc = {R1 + 0, R1 + 2, R1 + 4, R2 + 0, R2 + 2, R3 + 0, R3 + 2, DS, SH + R1 + 0, LG + R1 + 0, SH + R3 + 0, LG + R3 + 0};
    const char* const zname[12] = {"z_rho1_p1", "z_rho3_p1", "z_rho5_p1", "z_rho1_p2", "z_rho3_p2", "z_rho1_p3", "z_rho3_p3", "z_dstat",
                                   "z_rho1_p1_short", "z_rho1_p1_long", "z_rho1_p3_short", "z_rho1_p3_long"};
    fp = open_out(out + "_fit.csv");
    std::fprintf(fp, "family,kind,par1,par2,par3,nrep,T_data,p_emp,T2_data,p2_emp");
    for (const char* c : zname) std::fprintf(fp, ",%s", c);
    std::fprintf(fp, "\n");
    const std::size_t blk = static_cast<std::size_t>(NSUB) * NPOOL;
    const int nh = nrep / 2;  // moments from realisations [0, nh), reference distribution from [nh, nrep)
    for (int fi = 0; fi < nf && nh > 12; ++fi) {
        auto fit = [&](const std::vector<int>& comp, double& Td, double& pe) {
            const int nc = static_cast<int>(comp.size());
            std::vector<double> mu(nc, 0.0), C(static_cast<std::size_t>(nc) * nc, 0.0), v(nc);
            for (int r = 0; r < nh; ++r)
                for (int c = 0; c < nc; ++c) mu[c] += rep[fi][r * blk + comp[c]];
            for (int c = 0; c < nc; ++c) mu[c] /= nh;
            for (int r = 0; r < nh; ++r) {
                for (int c = 0; c < nc; ++c) v[c] = rep[fi][r * blk + comp[c]] - mu[c];
                for (int c = 0; c < nc; ++c) for (int e = 0; e < nc; ++e) C[c * nc + e] += v[c] * v[e];
            }
            for (double& z : C) z /= (nh - 1);
            auto Tof = [&](const double* src) {
                std::vector<double> dv(nc), y(nc);
                for (int c = 0; c < nc; ++c) { dv[c] = src[comp[c]] - mu[c]; y[c] = dv[c]; }
                if (!solve_dense(C, y, nc)) return NaN;
                double T = 0;
                for (int c = 0; c < nc; ++c) T += dv[c] * y[c];
                return T;
            };
            Td = Tof(dest.data());
            int ge = 0;
            for (int r = nh; r < nrep; ++r) ge += Tof(rep[fi].data() + r * blk) >= Td;
            pe = (1.0 + ge) / (nrep - nh + 1.0);
        };
        double T1, p1, T2, p2;
        fit(comp1, T1, p1); fit(comp2, T2, p2);
        std::fprintf(fp, "%s,%s,%g,%g,%g,%d,%.4f,%.5f,%.4f,%.5f", fams[fi].tag.c_str(), fams[fi].kind.c_str(), fams[fi].a, fams[fi].b,
                     fams[fi].c, nrep, T1, p1, T2, p2);
        for (int c : zc) {
            double m = 0, ss = 0;
            for (int r = 0; r < nrep; ++r) m += rep[fi][r * blk + c];
            m /= nrep;
            for (int r = 0; r < nrep; ++r) ss += (rep[fi][r * blk + c] - m) * (rep[fi][r * blk + c] - m);
            std::fprintf(fp, ",%.3f", (dest[c] - m) / std::sqrt(ss / (nrep - 1)));
        }
        std::fprintf(fp, "\n");
    }
    std::fclose(fp);

    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fp = open_out(out + ".meta");
    std::fprintf(fp, "program=c13_hek_drift\nevents=%s\nsegments=%d\nsegments_short=%d\nsegments_long=%d\nminspk=%d\nnsplit=%d\n", f_ev.c_str(),
                 ns, static_cast<int>(sub[1].size()), static_cast<int>(sub[2].size()), minspk, nsplit);
    std::fprintf(fp, "B=%d\nBsyn=%d\nnboot=%d\nnrep=%d\nseed=%llu\nthreads=%ld\nboot=%s\nboot_groups_all=%d\nfamilies=", B, Bsyn, nboot, nrep, seed, thr,
                 boot.c_str(), ngroups[0]);
    for (int fi = 0; fi < nf; ++fi) std::fprintf(fp, "%s%s", fi ? "," : "", fams[fi].tag.c_str());
    std::fprintf(fp, "\ncheck_c09_rho_raw=");
    for (int k = 0; k < KMAX; ++k) std::fprintf(fp, "%s%.6f", k ? "," : "", dest[0 * KMAX + k]);
    std::fprintf(fp, "\ncheck_c09_rho_detrended=");
    for (int k = 0; k < KMAX; ++k) std::fprintf(fp, "%s%.6f", k ? "," : "", dest[1 * KMAX + k]);
    std::fprintf(fp, "\nseconds=%.1f\n", sec);
    std::fclose(fp);

    std::printf("c13_hek_drift: %d segments (%d short, %d long), %.1f s\n", ns, static_cast<int>(sub[1].size()),
                static_cast<int>(sub[2].size()), sec);
    std::printf("data, all segments (pooled, bias-corrected; [95%% bootstrap]):\n");
    for (int p = 0; p < NP; ++p) {
        std::printf("  order %d: rho_1..5 =", p);
        for (int k = 0; k < KMAX; ++k) std::printf(" %+.3f", dest[p * KMAX + k]);
        std::printf("   R5 = %.2f [%.2f, %.2f]   null rho_1 = %+.3f\n", dest[NP * KMAX + p], dlo[NP * KMAX + p], dhi[NP * KMAX + p],
                    dest[NP * KMAX + NP + 1 + p]);
    }
    std::printf("  dstat = %+.4f [%+.4f, %+.4f]   (null mean %+.3f)\n", dest[NP * KMAX + NP], dlo[NP * KMAX + NP], dhi[NP * KMAX + NP],
                dest[NPOOL - 1]);
    return 0;
}
