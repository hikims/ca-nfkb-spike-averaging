// c03_downstream.cpp -- Theorem 3 beyond the input node: O(1/tau) correction of every cascade node (sigma = 0).
//
// Deterministic cascade (RK4) driven by renewal square pulses (width w, u = u_p during a pulse, 0 between pulses).
// For each (tau, family, cv) the time average of every node is compared with the periodic train of the same rate and
// load; the relative excess is compared with the linear-response prediction theory.hpp::downstream_first_order().
// Node 0 is also compared with the exact Lemma 1.
//
// Two estimands:
//   excess vs periodic :  <x_i>_train / <x_i>_periodic - 1      (periodic and constant references differ at O(tau^-2))
//   absolute           :  <x_i>_train / x*_i(ubar) - 1           (the quantity of the theorem: c_i/tau + O(tau^-3/2))
// Both are compared with rel_pred = c_i/(tau x*_i). Control variate: node 0, whose exact mean is known (Lemma 1);
// the coefficient is cross-fitted (2 folds, by replicate parity) and the SE is a replicate bootstrap that repeats the fit
// (nboot resamples). Node 0's control-variate estimate equals Lemma 1 by construction (not a validation).
// Per-replicate means are written to <out>_replicates.csv and the command line to <out>.meta.
//
// Usage: ./c03_downstream [tau=60,120,300,600] [fam=gamma,invgauss,lognormal] [cv=0.5,1.0] [mu=55] [w=5] [Con=10]
//                         [reps=64] [ncyc=400000] [hmax=0.5] [burn=20] [nboot=1000] [threads=0] [seed=1]
//                         [out=results/c03_downstream]
// Output columns: tau,family,cv,skew,node,name,pred,exc_raw,exc_raw_se,exc_cv,exc_cv_se,abs_raw,abs_raw_se,abs_cv,abs_cv_se,lemma1_exc,lemma1_abs
#include <cstdio>
#include <thread>
#include <vector>
#include "cascade.hpp"
#include "cli.hpp"
#include "inputs.hpp"
#include "theory.hpp"

using namespace cnd;

// time averages of all nodes over ncyc cycles after a burn-in of burn*tau seconds
static std::array<double, NN> run_train(const CascadePar& p, const OffInterval& off, double w, double up,
                                        long ncyc, double hmax, double burn, unsigned long seed) {
    std::mt19937_64 rng(seed);
    std::array<double, NN> x = averaged_state(p, up * w / (w + off.mu()));
    std::array<double, NN> acc{};
    double T = 0.0;
    auto integrate = [&](double dur, double u, bool record) {
        const int n = std::max(1, static_cast<int>(std::ceil(dur / hmax)));
        const double h = dur / n;
        for (int k = 0; k < n; ++k) {
            std::array<double, NN> x0 = x;
            rk4(p, x, u, h);
            if (record) for (int i = 0; i < NN; ++i) acc[i] += 0.5 * h * (x0[i] + x[i]);
        }
        if (record) T += dur;
    };
    double tb = 0.0;
    while (tb < burn * p.tau) { const double d = off.draw(rng); integrate(w, up, false); integrate(d, 0.0, false); tb += w + d; }
    for (long c = 0; c < ncyc; ++c) { const double d = off.draw(rng); integrate(w, up, true); integrate(d, 0.0, true); }
    for (int i = 0; i < NN; ++i) acc[i] /= T;
    return acc;
}

int main(int argc, char** argv) {
    Args a(argc, argv);
    const auto taus = a.list("tau", {60, 120, 300, 600});
    const auto fams = a.slist("fam", {"gamma", "invgauss", "lognormal"});
    const auto cvs = a.list("cv", {0.5, 1.0});
    const double mu = a.pos("mu", 55.0), w = a.pos("w", 5.0), Con = a.pos("Con", 10.0);
    const long reps = a.integer("reps", 64), ncyc = a.integer("ncyc", 400000), nboot = a.integer("nboot", 1000);
    if (reps < 4 || ncyc < 1) throw std::invalid_argument("reps >= 4 and ncyc >= 1 required");
    const double hmax = a.pos("hmax", 0.5), burn = a.num("burn", 20.0);
    unsigned nthr = static_cast<unsigned>(a.integer("threads", 0));
    if (nthr == 0) nthr = std::max(1u, std::thread::hardware_concurrency());
    const unsigned long seed0 = static_cast<unsigned long>(a.integer("seed", 1));
    const std::string out = a.str("out", "results/c03_downstream");

    FILE* fm = open_out(out + ".meta");
    for (int k = 0; k < argc; ++k) std::fprintf(fm, "%s%s", argv[k], k + 1 < argc ? " " : "\n");
    std::fprintf(fm, "defaults applied: reps=%ld ncyc=%ld hmax=%g burn=%g nboot=%ld seed=%lu mu=%g w=%g Con=%g\n",
                 reps, ncyc, hmax, burn, nboot, seed0, mu, w, Con);
    std::fclose(fm);
    FILE* fo = open_out(out + ".csv");
    FILE* fr = open_out(out + "_replicates.csv");
    std::fprintf(fo, "tau,family,cv,skew,node,name,pred,exc_raw,exc_raw_se,exc_cv,exc_cv_se,abs_raw,abs_raw_se,abs_cv,abs_cv_se,lemma1_exc,lemma1_abs\n");
    std::fprintf(fr, "tau,family,cv,rep,node,mean\n");

    // cross-fitted control-variate estimate on index set idx (fold = original index parity)
    auto cv_est = [](const std::vector<double>& Y, const std::vector<double>& Z, double E0, const std::vector<long>& idx) {
        double est = 0;
        for (int f = 0; f < 2; ++f) {
            double my = 0, mz = 0; long n = 0;
            for (long r : idx) if (r % 2 != f) { my += Y[r]; mz += Z[r]; ++n; }
            double beta = 0;
            if (n > 1) {
                my /= n; mz /= n;
                double c = 0, v = 0;
                for (long r : idx) if (r % 2 != f) { c += (Y[r] - my) * (Z[r] - mz); v += (Z[r] - mz) * (Z[r] - mz); }
                beta = v > 0 ? c / v : 0.0;
            }
            for (long r : idx) if (r % 2 == f) est += Y[r] - beta * (Z[r] - E0);
        }
        return est / static_cast<double>(idx.size());
    };
    auto mean_se = [](const std::vector<double>& v) {
        double m = 0, m2 = 0; for (double x : v) { m += x; m2 += x * x; }
        m /= v.size();
        return std::make_pair(m, std::sqrt(std::max(0.0, m2 / v.size() - m * m) / (v.size() - 1)));
    };

    for (double tau : taus) {
        CascadePar p; p.tau = tau; p.sigma = 0.0;
        const double up = p.u_of_C(Con), s0 = S(p.D(0));
        const double ub = up * w / (w + mu);
        const auto xstar = averaged_state(p, ub);
        const OffInterval per("periodic", mu, 0.0);
        const auto xp = run_train(p, per, w, up, ncyc, hmax, burn, seed0);
        const double ex_per = lemma1_mean(up, s0, tau, w, mu, laplace("periodic", mu, 0.0, s0 / tau));
        for (const auto& fam : fams)
            for (double cv : cvs) {
                const OffInterval off(fam, mu, cv);
                std::vector<std::array<double, NN>> res(reps);
                std::vector<std::thread> pool;
                for (unsigned t = 0; t < nthr; ++t)
                    pool.emplace_back([&, t]() {
                        for (long r = t; r < reps; r += nthr)
                            res[r] = run_train(p, off, w, up, ncyc, hmax, burn, seed0 * 1000003UL + 7919UL * r + 17UL);
                    });
                for (auto& th : pool) th.join();
                for (long r = 0; r < reps; ++r)
                    for (int i = 0; i < NN; ++i)
                        std::fprintf(fr, "%g,%s,%g,%ld,%d,%.12g\n", tau, fam.c_str(), cv, r, i, res[r][i]);
                const auto pred = downstream_first_order(p, up, w, mu, cv);
                const double ex = lemma1_mean(up, s0, tau, w, mu, laplace(fam, mu, cv, s0 / tau));
                const double E0e = ex / ex_per - 1.0, E0a = ex / xstar[0] - 1.0;
                std::vector<double> Ze(reps), Za(reps);
                for (long r = 0; r < reps; ++r) { Ze[r] = res[r][0] / xp[0] - 1.0; Za[r] = res[r][0] / xstar[0] - 1.0; }
                std::vector<long> all(reps);
                for (long r = 0; r < reps; ++r) all[r] = r;
                std::mt19937_64 brng(seed0 + 99991UL * static_cast<unsigned long>(tau) + static_cast<unsigned long>(cv * 1000));
                std::uniform_int_distribution<long> pick(0, reps - 1);
                std::vector<std::vector<long>> boots(nboot, std::vector<long>(reps));
                for (auto& b : boots) for (auto& r : b) r = pick(brng);
                for (int i = 0; i < NN; ++i) {
                    std::vector<double> Ye(reps), Ya(reps);
                    for (long r = 0; r < reps; ++r) { Ye[r] = res[r][i] / xp[i] - 1.0; Ya[r] = res[r][i] / xstar[i] - 1.0; }
                    const auto re = mean_se(Ye), ra = mean_se(Ya);
                    const double ce = cv_est(Ye, Ze, E0e, all), ca = cv_est(Ya, Za, E0a, all);
                    std::vector<double> be(nboot), ba(nboot);
                    for (long b = 0; b < nboot; ++b) { be[b] = cv_est(Ye, Ze, E0e, boots[b]); ba[b] = cv_est(Ya, Za, E0a, boots[b]); }
                    const double se_e = mean_se(be).second * std::sqrt(nboot - 1.0), se_a = mean_se(ba).second * std::sqrt(nboot - 1.0);
                    std::fprintf(fo, "%g,%s,%g,%g,%d,%s,%.6g,%.6g,%.3g,%.6g,%.3g,%.6g,%.3g,%.6g,%.3g,%.6g,%.6g\n", tau, fam.c_str(), cv,
                                 off.skew(), i, NODE_NAME[i], pred[i], re.first, re.second, ce, se_e, ra.first, ra.second, ca, se_a,
                                 i == 0 ? E0e : NAN, i == 0 ? E0a : NAN);
                }
                std::fflush(fo); std::fflush(fr);
                std::printf("tau=%g %s cv=%g done\n", tau, fam.c_str(), cv);
            }
    }
    std::fclose(fo); std::fclose(fr);
    return 0;
}
