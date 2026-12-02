// c02_node0.cpp -- Lemma 1 (exact mean of the input node CaS) and Theorem 3 (first-order 1/tau correction).
//
// Part A (grid): relative effect of interval irregularity, exact Lemma 1 vs the first-order Theorem 3,
//   rel_exact = <x0>_family / <x0>_periodic - 1,  rel_thm3 = -cv^2 mu^2/(2 tau (mu+w)) s0 ub/(s0+ub)
//   -> results/c02_node0_grid.csv  (tau,family,cv,skew,rel_exact,rel_thm3,ratio)
// Part B (Monte Carlo): event-driven exact simulation of node 0 alone (closed-form solution on each segment) against
//   Lemma 1 -> results/c02_node0_mc.csv  (tau,family,cv,rep,mc,exact,rel_err)
//
// Usage: ./c02_node0 [tau=30,60,120,300,600,1800] [fam=gamma,invgauss,lognormal] [cv=0.2,0.5,0.75,1.0]
//                    [mu=55] [w=5] [Con=10] [mc_tau=60,300] [mc_cv=0.5,1.0] [mc_cycles=400000] [mc_reps=16] [seed=2]
// Part B output also has the per-group mean and SE (results/c02_node0_mc_summary.csv).
#include <cstdio>
#include "cascade.hpp"
#include "cli.hpp"
#include "inputs.hpp"
#include "theory.hpp"

using namespace cnd;

int main(int argc, char** argv) {
    Args a(argc, argv);
    const auto taus = a.list("tau", {30, 60, 120, 300, 600, 1800});
    const auto fams = a.slist("fam", {"gamma", "invgauss", "lognormal"});
    const auto cvs = a.list("cv", {0.2, 0.5, 0.75, 1.0});
    const double mu = a.num("mu", 55.0), w = a.num("w", 5.0), Con = a.num("Con", 10.0);
    const long mc_cycles = a.integer("mc_cycles", 400000), mc_reps = a.integer("mc_reps", 16);
    const auto mc_taus = a.list("mc_tau", {60, 300});
    const auto mc_cvs = a.list("mc_cv", {0.5, 1.0});
    std::mt19937_64 rng(static_cast<unsigned long>(a.integer("seed", 2)));

    CascadePar p;
    const double up = p.u_of_C(Con), s0 = S(p.D(0));

    FILE* fg = open_out("results/c02_node0_grid.csv");
    std::fprintf(fg, "tau,family,cv,skew,rel_exact,rel_thm3,ratio\n");
    for (double tau : taus) {
        const double g = s0 / tau;
        const double per = lemma1_mean(up, s0, tau, w, mu, laplace("periodic", mu, 0, g));
        for (const auto& fam : fams)
            for (double cv : cvs) {
                const double ex = lemma1_mean(up, s0, tau, w, mu, laplace(fam, mu, cv, g)) / per - 1.0;
                const double th = thm3_node0(up, s0, tau, w, mu, cv);
                std::fprintf(fg, "%g,%s,%g,%g,%.8g,%.8g,%.6f\n", tau, fam.c_str(), cv,
                             OffInterval(fam, mu, cv).skew(), ex, th, ex / th);
            }
    }
    std::fclose(fg);

    FILE* fm = open_out("results/c02_node0_mc.csv");
    FILE* fs = open_out("results/c02_node0_mc_summary.csv");
    std::fprintf(fs, "tau,family,cv,reps,mean_rel_err,se\n");
    std::fprintf(fm, "tau,family,cv,rep,mc,exact,rel_err\n");
    for (double tau : mc_taus) {
        const double k = (up + s0) / tau, g = s0 / tau, xs = up / (up + s0), beta = std::exp(-k * w);
        for (const auto& fam : fams)
            for (double cv : mc_cvs) {
                const OffInterval off(fam, mu, cv);
                const double ex = lemma1_mean(up, s0, tau, w, mu, laplace(fam, mu, cv, g));
                double s1 = 0, s2 = 0;
                for (long r = 0; r < mc_reps; ++r) {
                    double x = 0.0, acc = 0.0, T = 0.0;
                    for (long c = 0; c < mc_cycles + 2000; ++c) {
                        const double d = off.draw(rng);
                        const bool rec = c >= 2000;
                        if (rec) acc += xs * w + (x - xs) * (1.0 - beta) / k;   // pulse: relax to xs at rate k
                        x = xs + (x - xs) * beta;
                        const double e = std::exp(-g * d);                      // off: decay at rate g
                        if (rec) { acc += x * (1.0 - e) / g; T += w + d; }
                        x *= e;
                    }
                    const double mc = acc / T;
                    std::fprintf(fm, "%g,%s,%g,%ld,%.8g,%.8g,%.3e\n", tau, fam.c_str(), cv, r, mc, ex, mc / ex - 1.0);
                    s1 += mc / ex - 1.0; s2 += (mc / ex - 1.0) * (mc / ex - 1.0);
                }
                const double mm = s1 / mc_reps;
                std::fprintf(fs, "%g,%s,%g,%ld,%.4e,%.3e\n", tau, fam.c_str(), cv, mc_reps, mm,
                             std::sqrt(std::max(0.0, s2 / mc_reps - mm * mm) / (mc_reps - 1)));
            }
    }
    std::fclose(fm); std::fclose(fs);
    std::printf("wrote results/c02_node0_grid.csv, results/c02_node0_mc.csv\n");
    return 0;
}
