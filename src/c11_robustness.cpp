// c11_robustness.cpp -- how far the counting statement survives outside the equal-time-scale feed-forward tree (gennet.hpp):
//   node-specific time scales tau_i = tau * theta_i (fast input kinase, fast IKK, slow outputs, mixed) and negative feedback
//   (p50/p65 -| IkBa release signal with gain fb; three-stage loop p50/p65 -> IkBa mRNA -> IkBa protein -| p50/p65).
// Input: square pulses (height u_p, width w), off-intervals periodic or gamma (cv), mean cycle m = w + mu.
// For every variant and tau:
//   xbar      equilibrium of the averaged network (input ubar); `res`/`osc` tell whether the averaged system settles,
//             `alpha` = spectral abscissa of Theta^-1 J (negative = linearly stable),
//   per_abs   <x_i>_periodic / xbar_i - 1          (zero up to O(tau^-2) when every node is slow; a fast node changes the
//                                                   load functional, so this need not be small then),
//   gam_abs   <x_i>_gamma / xbar_i - 1             (control variate = node 0 with its exact mean, cross-fitted, bootstrap SE),
//   excess    gam_abs - per_abs                    (the timing effect at fixed rate and load),
//   pred      first-order prediction c_i/(tau xbar_i) of gennet.hpp (derived for slow nodes),
//   half_rel  <x_i> for a periodic train with the same pulses at half the rate, relative to the full-rate periodic train
//             (rate dependence, for contrast with the timing effect).
//
// Usage: ./c11_robustness [tau=60,300] [cv=1] [mu=55] [w=5] [Con=10] [reps=32] [ncyc=100000] [burn=30] [nboot=1000]
//                         [threads=0] [seed=6]
// Output: results/c11_robustness.csv
//   variant,tau,node,name,theta,xbar,alpha,res,osc,per_abs,gam_abs,gam_se,excess,pred,half_rel
#include <cstdio>
#include <thread>
#include <vector>
#include "cli.hpp"
#include "gennet.hpp"
#include "inputs.hpp"
#include "stats.hpp"
#include "theory.hpp"

using namespace cnd;

static std::vector<double> run_train(const GenNet& g, double tau, const OffInterval& off, double w, double up, long ncyc,
                                     double burn, unsigned long seed, const std::vector<double>& x0) {
    std::mt19937_64 rng(seed);
    std::vector<double> x = x0, acc(g.N, 0.0), xo(g.N);
    std::vector<std::vector<double>> wk;
    double thmin = 1e9, thmax = 0;
    for (double t : g.theta) { thmin = std::min(thmin, t); thmax = std::max(thmax, t); }
    const double hmax = std::min(0.5, 0.1 * tau * thmin);
    double T = 0.0;
    auto integrate = [&](double dur, double u, bool record) {
        const int n = std::max(1, static_cast<int>(std::ceil(dur / hmax)));
        const double h = dur / n;
        for (int k = 0; k < n; ++k) {
            xo = x;
            g.rk4(x, u, tau, h, wk);
            if (record) for (int i = 0; i < g.N; ++i) acc[i] += 0.5 * h * (xo[i] + x[i]);
        }
        if (record) T += dur;
    };
    double tb = 0.0;
    while (tb < burn * tau * thmax) { const double d = off.draw(rng); integrate(w, up, false); integrate(d, 0.0, false); tb += w + d; }
    for (long c = 0; c < ncyc; ++c) { const double d = off.draw(rng); integrate(w, up, true); integrate(d, 0.0, true); }
    for (double& v : acc) v /= T;
    return acc;
}

int main(int argc, char** argv) {
    Args a(argc, argv);
    const auto taus = a.list("tau", {60, 300});
    const double cv = a.num("cv", 1.0), mu = a.pos("mu", 55.0), w = a.pos("w", 5.0), Con = a.pos("Con", 10.0);
    const long reps = a.integer("reps", 32), ncyc = a.integer("ncyc", 100000), nboot = a.integer("nboot", 1000);
    const double burn = a.num("burn", 30.0);
    unsigned nthr = static_cast<unsigned>(a.integer("threads", 0));
    if (nthr == 0) nthr = std::max(1u, std::thread::hardware_concurrency());
    const unsigned long seed0 = static_cast<unsigned long>(a.integer("seed", 6));
    if (reps < 4) throw std::invalid_argument("reps >= 4");

    CascadePar cp;
    const double up = cp.u_of_C(Con), m = w + mu, ub = up * w / m, Du = ub * ub * cv * cv * mu * mu / m;

    std::vector<std::pair<std::string, GenNet>> V;
    V.push_back({"base", GenNet::tree()});
    for (double th : {0.3, 0.1, 0.03, 0.01}) { GenNet g = GenNet::tree(); g.theta[0] = th; char nm[64]; std::snprintf(nm, 64, "fastCaS_%g", th); V.push_back({nm, g}); }
    { GenNet g = GenNet::tree(); g.theta[2] = 0.1; V.push_back({"fastIKK_0.1", g}); }
    { GenNet g = GenNet::tree(); g.theta[5] = g.theta[6] = g.theta[7] = 10.0; V.push_back({"slowOut_10", g}); }
    { GenNet g = GenNet::tree(); const double th[NN] = {0.3, 1, 0.3, 3, 1, 10, 10, 10}; for (int i = 0; i < NN; ++i) g.theta[i] = th[i]; V.push_back({"mixed", g}); }
    for (double fb : {0.5, 2.0, 5.0}) { GenNet g = GenNet::tree(); g.inh[3].push_back({4, fb}); char nm[64]; std::snprintf(nm, 64, "fb_%g", fb); V.push_back({nm, g}); }
    for (double fb : {5.0, 20.0}) {
        GenNet g = GenNet::tree();
        const int mr = g.add_node("IkBa_mRNA", 4, 0.05, 1.0), pr = g.add_node("IkBa_protein", mr, 0.05, 1.0);
        g.inh[4].push_back({pr, fb});
        char nm[64]; std::snprintf(nm, 64, "fbloop_%g", fb); V.push_back({nm, g});
    }

    FILE* fo = open_out("results/c11_robustness.csv");
    std::fprintf(fo, "variant,tau,node,name,theta,xbar,alpha,res,osc,per_abs,gam_abs,gam_se,excess,pred,half_rel\n");
    const OffInterval per("periodic", mu, 0.0), perhalf("periodic", 2 * m - w, 0.0), gam("gamma", mu, cv);
    for (const auto& vg : V) {
        const GenNet& g = vg.second;
        double res, osc;
        const auto xb = g.equilibrium(ub, res, osc);
        const double alpha = spectral_abscissa(g, g.jacobian(xb, ub));
        double r2, o2;
        const auto xbh = g.equilibrium(up * w / (2 * m), r2, o2);
        for (double tau : taus) {
            std::vector<double> pred, tv;
            const bool ok = gen_first_order(g, tau, ub, Du, xb, pred, tv);
            const auto xp = run_train(g, tau, per, w, up, ncyc, burn, seed0, xb);
            const auto xh = run_train(g, tau, perhalf, w, up, ncyc / 2, burn, seed0, xbh);
            std::vector<std::vector<double>> R(reps);
            std::vector<std::thread> pool;
            for (unsigned t = 0; t < nthr; ++t)
                pool.emplace_back([&, t]() {
                    for (long r = t; r < reps; r += nthr) R[r] = run_train(g, tau, gam, w, up, ncyc, burn, seed0 * 1000003UL + 7919UL * r + 3UL, xb);
                });
            for (auto& t : pool) t.join();
            const double s0 = S(g.basal[0] + g.outw[0]), tau0 = tau * g.theta[0];
            const double E0 = lemma1_mean(up, s0, tau0, w, mu, laplace("gamma", mu, cv, s0 / tau0)) / xb[0] - 1.0;
            std::vector<double> Z(reps);
            for (long r = 0; r < reps; ++r) Z[r] = R[r][0] / xb[0] - 1.0;
            for (int i = 0; i < g.N; ++i) {
                std::vector<double> Y(reps);
                for (long r = 0; r < reps; ++r) Y[r] = R[r][i] / xb[i] - 1.0;
                const auto e = cv_boot(Y, Z, E0, nboot, seed0 + 17UL * i);
                const double pa = xp[i] / xb[i] - 1.0;
                std::fprintf(fo, "%s,%g,%d,%s,%g,%.8g,%.5g,%.2e,%.2e,%.6g,%.6g,%.3g,%.6g,%.6g,%.6g\n", vg.first.c_str(), tau, i,
                             g.name[i].c_str(), g.theta[i], xb[i], alpha, res, osc, pa, e.first, e.second, e.first - pa,
                             ok ? pred[i] : NAN, xh[i] / xp[i] - 1.0);
            }
            std::fflush(fo);
        }
        std::printf("%s done (alpha = %.4f, osc = %.1e)\n", vg.first.c_str(), alpha, osc); std::fflush(stdout);
    }
    std::fclose(fo);
    return 0;
}
