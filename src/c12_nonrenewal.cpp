// c12_nonrenewal.cpp -- first-order correction of every cascade node for a NON-renewal input (sigma = 0).
//
// Statement under test: for a stationary, mixing input the stationary mean of node i is
//   x*_i(ubar) + c_i/tau + O(tau^-3/2)
// with the formula of the renewal case (theory.hpp::downstream_first_order_general); the input enters only through
// its mean ubar and Du = integral of the autocovariance of u. For zero-baseline square pulses (width w, level u_p)
// with a stationary, serially correlated sequence of off-intervals T_k (mean mu):
//   ubar = u_p w/(w+mu),   Du = ubar^2 sigma_inf^2/(w+mu),   sigma_inf^2 = Var(T) + 2 sum_{k>=1} Cov(T_0, T_k).
// The statement is asymptotic in tau >> (correlation time of the input); the tau scan shows where it fails.
//
// Input ("hmm"): hidden two-state Markov chain s_k in {+,-} with symmetric switching probability pi = (1 - lam)/2 per
// cycle (second eigenvalue lam in (-1,1); lam < 0 means pi > 1/2), started from its stationary law (1/2,1/2). Given s_k
// the off-interval T_k is gamma with mean mu (1 +- a) and within-state coefficient of variation cvw (shape 1/cvw^2):
//   E T = mu,   Var(T) = cvw^2 mu^2 (1 + a^2) + a^2 mu^2,   Cov(T_0, T_k) = a^2 mu^2 lam^k  (k >= 1),
//   sigma_inf^2 = Var(T) + 2 a^2 mu^2 lam/(1 - lam),   R = sigma_inf^2/Var(T),   rho_k = a^2 lam^k/(cvw^2 (1 + a^2) + a^2).
// The marginal law of T does not depend on lam: cases with the same (a, cvw) have the same interval histogram and
// different Du. lam = 0 is a renewal train (i.i.d. two-component mixture) and is the control.
//
// For every (tau, case): reps independent replicates of the deterministic cascade (RK4 as in c03, start at
// averaged_state(ubar), burn-in of burn*tau seconds AND at least 20/(1 - |lam|) cycles, then ncyc recorded cycles).
// Per replicate: time average of every node (trapezoid in time), recorded duration T_r, time average of u
// (= u_p w ncyc/T_r).
//   abs_i        estimand <x_i>/x*_i(ubar) - 1
//   abs_raw      replicate mean and standard error
//   abs_cv       control variate Z = <u>/ubar - 1 with known mean E0 = 0, cross-fitted, replicate-bootstrap SE
//                (stats.hpp::cv_boot). E0 = 0 holds up to an O(1/ncyc) ratio bias: a record is a fixed number of
//                cycles, so E Z = sigma_inf^2/(ncyc (w+mu)^2) + O(ncyc^-2) (1.1e-5 for R = 9 at the defaults; the
//                measured mean of Z is printed next to this value).
//   pred         downstream_first_order_general(p, ubar, Du),  Du     = ubar^2 sigma_inf^2/(w+mu)  (correlated)
//   pred_ren     the same with                                 Du_ren = ubar^2 Var(T)/(w+mu)       (serial correlation ignored)
//   quasi        sum_s (w+mu_s)/(2 (w+mu)) x*_i(u_p w/(w+mu_s)) / x*_i(ubar) - 1,  mu_s = mu (1 +- a)
//                (modulation much slower than tau: time-weighted mixture of the two averaged equilibria)
//   sig2inf_est  Var over replicates of T_r, divided by ncyc, against sig2inf_formula (relative SE about sqrt(2/reps):
//                a coarse check of the Du formula from the simulated trains themselves)
//   corr_time_s  (w+mu)/(1 - |lam|), a rough input correlation time (w+mu for lam = 0)
// No exact mean of node 0 is used here, so all 8 nodes are tests.
// Seeds: replicate r of case number ic (position in case=) at tau number it (position in tau=) uses
//   seed*1000003 + 7919 r + 17 + 104729 ic + 15485863 it      (independent trains in every row of the output).
// <out>.meta: command line, settings, and per case the formula values next to the mean, variance and rho_1, rho_2 of
// 4e6 generated intervals (check of the generator). <out>_replicates.csv: per-replicate values.
//
// Usage: ./c12_nonrenewal [tau=60,120,300,600,1200,2400] [case=0.5:0.5:-0.8,0.5:0.5:0,0.5:0.5:0.8,0.5:0.5:0.9,0.27:0.5:0.8]
//                         [mu=55] [w=5] [Con=10] [reps=64] [ncyc=400000] [hmax=0.5] [burn=20] [nboot=1000] [threads=0]
//                         [seed=1] [out=results/c12_nonrenewal]
//        case = list of a:cvw:lam (0 <= a < 1, cvw >= 0, -1 < lam < 1); the last default is HEK293-like
//        (rho_1 = 0.17, R = 2.7). Run time of the defaults: about 3 min on 32 threads (88 CPU min).
// Output columns: tau,a,cvw,lam,R,corr_time_s,node,name,pred,pred_ren,quasi,abs_raw,abs_raw_se,abs_cv,abs_cv_se,sig2inf_formula,sig2inf_est
#include <atomic>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>
#include "cascade.hpp"
#include "cli.hpp"
#include "stats.hpp"
#include "theory.hpp"

using namespace cnd;

struct Hmm {
    double a, cvw, lam;
    double var(double mu) const { return mu * mu * (cvw * cvw * (1.0 + a * a) + a * a); }
    double sig2inf(double mu) const { return var(mu) + 2.0 * a * a * mu * mu * lam / (1.0 - lam); }
    double rho(int k) const { return a * a * std::pow(lam, k) / (cvw * cvw * (1.0 + a * a) + a * a); }
    long burn_cycles() const { return static_cast<long>(std::ceil(20.0 / (1.0 - std::fabs(lam)))); }
};

static Hmm parse_case(const std::string& s) {
    std::stringstream ss(s);
    std::string item;
    std::vector<double> v;
    while (std::getline(ss, item, ':')) v.push_back(Args::parse_num("case", item));
    if (v.size() != 3) throw std::invalid_argument("case must be a:cvw:lam, got " + s);
    const Hmm c{v[0], v[1], v[2]};
    if (!(c.a >= 0.0 && c.a < 1.0) || !(c.cvw >= 0.0) || !(c.lam > -1.0 && c.lam < 1.0) || !(c.a > 0.0 || c.cvw > 0.0))
        throw std::invalid_argument("case needs 0 <= a < 1, cvw >= 0, -1 < lam < 1 and a + cvw > 0: " + s);
    return c;
}

// off-intervals of the hidden Markov train: next() draws T_k given s_k and then moves the chain to s_{k+1}
template <class RNG>
class HmmIntervals {
public:
    HmmIntervals(const Hmm& c, double mu, RNG& rng)
        : rng_(rng), pi_(0.5 * (1.0 - c.lam)), mp_(mu * (1.0 + c.a)), mm_(mu * (1.0 - c.a)), det_(!(c.cvw > 0.0)),
          gp_(det_ ? 1.0 : 1.0 / (c.cvw * c.cvw), det_ ? 1.0 : mp_ * c.cvw * c.cvw),
          gm_(det_ ? 1.0 : 1.0 / (c.cvw * c.cvw), det_ ? 1.0 : mm_ * c.cvw * c.cvw) {
        plus_ = U_(rng_) < 0.5;  // stationary law
    }
    double next() {
        const double d = det_ ? (plus_ ? mp_ : mm_) : (plus_ ? gp_(rng_) : gm_(rng_));
        if (U_(rng_) < pi_) plus_ = !plus_;
        return d;
    }
private:
    RNG& rng_;
    double pi_, mp_, mm_;
    bool det_, plus_ = true;
    std::gamma_distribution<double> gp_, gm_;
    std::uniform_real_distribution<double> U_{0.0, 1.0};
};

struct Res { std::array<double, NN> xm; double T, um; };  // time averages of the nodes, recorded duration, time average of u

// time averages over ncyc cycles after a burn-in of burn*tau seconds and at least 20/(1 - |lam|) cycles
static Res run_train(const CascadePar& p, const Hmm& c, double mu, double w, double up, long ncyc, double hmax,
                     double burn, unsigned long seed) {
    std::mt19937_64 rng(seed);
    HmmIntervals<std::mt19937_64> off(c, mu, rng);
    std::array<double, NN> x = averaged_state(p, up * w / (w + mu));
    std::array<double, NN> acc{}, cyc{};  // cyc: sums of one cycle (two-level summation as in c10)
    double T = 0.0;
    auto integrate = [&](double dur, double u, bool record) {
        const int n = std::max(1, static_cast<int>(std::ceil(dur / hmax)));
        const double h = dur / n;
        for (int k = 0; k < n; ++k) {
            const std::array<double, NN> x0 = x;
            rk4(p, x, u, h);
            if (record) for (int i = 0; i < NN; ++i) cyc[i] += 0.5 * h * (x0[i] + x[i]);
        }
    };
    const long nbmin = c.burn_cycles();
    double tb = 0.0;
    for (long nb = 0; tb < burn * p.tau || nb < nbmin; ++nb) { const double d = off.next(); integrate(w, up, false); integrate(d, 0.0, false); tb += w + d; }
    for (long k = 0; k < ncyc; ++k) {
        const double d = off.next();
        integrate(w, up, true); integrate(d, 0.0, true);
        for (int i = 0; i < NN; ++i) { acc[i] += cyc[i]; cyc[i] = 0.0; }
        T += w + d;
    }
    Res r;
    for (int i = 0; i < NN; ++i) r.xm[i] = acc[i] / T;
    r.T = T;
    r.um = up * w * static_cast<double>(ncyc) / T;
    return r;
}

// mean, variance and serial correlations rho_1, rho_2 of n generated intervals (check of the generator)
static std::array<double, 4> interval_stats(const Hmm& c, double mu, long n, unsigned long seed) {
    std::mt19937_64 rng(seed);
    HmmIntervals<std::mt19937_64> off(c, mu, rng);
    double s = 0, s2 = 0, c1 = 0, c2 = 0;
    double t2 = off.next() - mu;  // T_{k-2} - mu
    double t1 = off.next() - mu;  // T_{k-1} - mu
    for (long k = 0; k < n; ++k) {
        const double t = off.next() - mu;
        s += t; s2 += t * t; c1 += t * t1; c2 += t * t2;
        t2 = t1; t1 = t;
    }
    const double m = s / n, v = s2 / n - m * m;
    return {mu + m, v, (c1 / n - m * m) / v, (c2 / n - m * m) / v};
}

int main(int argc, char** argv) {
    Args a(argc, argv);
    const auto taus = a.poslist("tau", {60, 120, 300, 600, 1200, 2400});
    std::vector<Hmm> cases;
    for (const auto& s : a.slist("case", {"0.5:0.5:-0.8", "0.5:0.5:0", "0.5:0.5:0.8", "0.5:0.5:0.9", "0.27:0.5:0.8"})) cases.push_back(parse_case(s));
    if (cases.empty()) throw std::invalid_argument("case must not be empty");
    const double mu = a.pos("mu", 55.0), w = a.pos("w", 5.0), Con = a.pos("Con", 10.0);
    const long reps = a.integer("reps", 64), ncyc = a.integer("ncyc", 400000), nboot = a.integer("nboot", 1000);
    if (reps < 4 || ncyc < 1 || nboot < 1) throw std::invalid_argument("reps >= 4, ncyc >= 1 and nboot >= 1 required");
    const double hmax = a.pos("hmax", 0.5), burn = a.num("burn", 20.0);
    unsigned nthr = static_cast<unsigned>(a.integer("threads", 0));
    if (nthr == 0) nthr = std::max(1u, std::thread::hardware_concurrency());
    const unsigned long seed0 = static_cast<unsigned long>(a.integer("seed", 1));
    const std::string out = a.str("out", "results/c12_nonrenewal");
    const std::size_t nc = cases.size(), nt = taus.size(), nr = static_cast<std::size_t>(reps);

    CascadePar p0; p0.sigma = 0.0;
    const double up = p0.u_of_C(Con), m = w + mu, ub = up * w / m;

    FILE* fm = open_out(out + ".meta");
    for (int k = 0; k < argc; ++k) std::fprintf(fm, "%s%s", argv[k], k + 1 < argc ? " " : "\n");
    std::fprintf(fm, "settings applied: tau=");
    for (std::size_t k = 0; k < nt; ++k) std::fprintf(fm, "%g%s", taus[k], k + 1 < nt ? "," : "");
    std::fprintf(fm, " case=");
    for (std::size_t k = 0; k < nc; ++k) std::fprintf(fm, "%g:%g:%g%s", cases[k].a, cases[k].cvw, cases[k].lam, k + 1 < nc ? "," : "");
    std::fprintf(fm, " mu=%g w=%g Con=%g reps=%ld ncyc=%ld hmax=%g burn=%g nboot=%ld threads=%u seed=%lu; u_p=%.10g ubar=%.10g\n",
                 mu, w, Con, reps, ncyc, hmax, burn, nboot, nthr, seed0, up, ub);
    std::fprintf(fm, "sigma=0, RK4; seed of replicate r, case ic, tau it = seed*1000003 + 7919 r + 17 + 104729 ic + 15485863 it\n");
    std::fprintf(fm, "a,cvw,lam,pi,var_T,sig2inf,R,rho1,rho2,corr_time_s,Du,Du_ren,burn_cycles_min,Zbias,gen_mean_T,gen_var_T,gen_rho1,gen_rho2\n");
    for (std::size_t ic = 0; ic < nc; ++ic) {
        const Hmm& c = cases[ic];
        const auto g = interval_stats(c, mu, 4000000L, seed0 + 7UL * ic + 123456789UL);
        std::fprintf(fm, "%g,%g,%g,%g,%.8g,%.8g,%.6g,%.6g,%.6g,%g,%.8g,%.8g,%ld,%.3e,%.6g,%.6g,%.4f,%.4f\n", c.a, c.cvw, c.lam,
                     0.5 * (1.0 - c.lam), c.var(mu), c.sig2inf(mu), c.sig2inf(mu) / c.var(mu), c.rho(1), c.rho(2),
                     m / (1.0 - std::fabs(c.lam)), ub * ub * c.sig2inf(mu) / m, ub * ub * c.var(mu) / m, c.burn_cycles(),
                     c.sig2inf(mu) / (static_cast<double>(ncyc) * m * m), g[0], g[1], g[2], g[3]);
        std::printf("# case %g:%g:%g  R=%.4g rho1=%.4f | generator (4e6 intervals): mean %.4f (%.4g), var %.2f (%.2f), rho1 %.4f (%.4f), rho2 %.4f (%.4f)\n",
                    c.a, c.cvw, c.lam, c.sig2inf(mu) / c.var(mu), c.rho(1), g[0], mu, g[1], c.var(mu), g[2], c.rho(1), g[3], c.rho(2));
    }
    std::fclose(fm);
    std::fflush(stdout);

    FILE* fo = open_out(out + ".csv");
    FILE* fr = open_out(out + "_replicates.csv");
    std::fprintf(fo, "tau,a,cvw,lam,R,corr_time_s,node,name,pred,pred_ren,quasi,abs_raw,abs_raw_se,abs_cv,abs_cv_se,sig2inf_formula,sig2inf_est\n");
    std::fprintf(fr, "tau,a,cvw,lam,rep,T_r,u_mean,node,mean\n");
    std::printf("# per row: p50_p65 (node 4) abs_cv +- se | pred | pred_ren | quasi (all %%) | abs_cv/pred node 4, min-max over nodes |"
                " sig2inf est/formula | mean Z +- se (ratio bias expected)\n");

    for (std::size_t it = 0; it < nt; ++it) {
        CascadePar p; p.tau = taus[it]; p.sigma = 0.0;
        const auto xstar = averaged_state(p, ub);
        // one queue of (case, replicate) for this tau
        std::vector<std::vector<Res>> res(nc, std::vector<Res>(nr));
        std::atomic<std::size_t> next{0};
        std::vector<std::thread> pool;
        for (unsigned t = 0; t < nthr; ++t)
            pool.emplace_back([&]() {
                for (;;) {
                    const std::size_t k = next.fetch_add(1);
                    if (k >= nc * nr) break;
                    const std::size_t ic = k / nr, r = k % nr;
                    res[ic][r] = run_train(p, cases[ic], mu, w, up, ncyc, hmax, burn,
                                           seed0 * 1000003UL + 7919UL * r + 17UL + 104729UL * ic + 15485863UL * it);
                }
            });
        for (auto& th : pool) th.join();

        for (std::size_t ic = 0; ic < nc; ++ic) {
            const Hmm& c = cases[ic];
            const std::vector<Res>& rr = res[ic];
            const double s2 = c.sig2inf(mu), R = s2 / c.var(mu), tc = m / (1.0 - std::fabs(c.lam));
            const auto pred = downstream_first_order_general(p, ub, ub * ub * s2 / m);
            const auto pren = downstream_first_order_general(p, ub, ub * ub * c.var(mu) / m);
            const double mup = mu * (1.0 + c.a), mum = mu * (1.0 - c.a);
            const auto xp = averaged_state(p, up * w / (w + mup)), xm = averaged_state(p, up * w / (w + mum));
            std::vector<double> Z(nr), Tr(nr);
            for (std::size_t r = 0; r < nr; ++r) { Z[r] = rr[r].um / ub - 1.0; Tr[r] = rr[r].T; }
            const auto zm = mean_se(Z), tm = mean_se(Tr);
            const double s2est = tm.second * tm.second * static_cast<double>(reps) / static_cast<double>(ncyc);  // sample variance of T_r / ncyc
            for (std::size_t r = 0; r < nr; ++r)
                for (int i = 0; i < NN; ++i)
                    std::fprintf(fr, "%g,%g,%g,%g,%zu,%.12g,%.12g,%d,%.12g\n", p.tau, c.a, c.cvw, c.lam, r, rr[r].T, rr[r].um, i, rr[r].xm[i]);
            double rmin = 1e300, rmax = -1e300, cv4 = NAN, se4 = NAN;
            for (int i = 0; i < NN; ++i) {
                std::vector<double> Y(nr);
                for (std::size_t r = 0; r < nr; ++r) Y[r] = rr[r].xm[i] / xstar[i] - 1.0;
                const auto raw = mean_se(Y);
                const auto cv = cv_boot(Y, Z, 0.0, nboot, seed0 + 99991UL * it + 131UL * ic + 17UL * i);
                const double quasi = ((w + mup) * xp[i] + (w + mum) * xm[i]) / (2.0 * m) / xstar[i] - 1.0;
                std::fprintf(fo, "%g,%g,%g,%g,%.6g,%g,%d,%s,%.6g,%.6g,%.6g,%.6g,%.3g,%.6g,%.3g,%.6g,%.6g\n", p.tau, c.a, c.cvw, c.lam, R, tc,
                             i, NODE_NAME[i], pred[i], pren[i], quasi, raw.first, raw.second, cv.first, cv.second, s2, s2est);
                rmin = std::min(rmin, cv.first / pred[i]); rmax = std::max(rmax, cv.first / pred[i]);
                if (i == 4) {
                    cv4 = cv.first; se4 = cv.second;
                    std::printf("tau=%g case=%g:%g:%g R=%.3f  %+.4f +- %.4f | %+.4f | %+.4f | %+.4f |", p.tau, c.a, c.cvw, c.lam, R,
                                100 * cv4, 100 * se4, 100 * pred[i], 100 * pren[i], 100 * quasi);
                }
            }
            std::printf(" %.3f, %.3f-%.3f | %.3f | %+.2e +- %.1e (%.2e)\n", cv4 / pred[4], rmin, rmax, s2est / s2, zm.first, zm.second,
                        s2 / (static_cast<double>(ncyc) * m * m));
        }
        std::fflush(fo); std::fflush(fr); std::fflush(stdout);
    }
    std::fclose(fo); std::fclose(fr);
    return 0;
}
