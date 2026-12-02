// c08_covariance.cpp -- test of the mechanism behind the downstream correction:
// tau * Cov(x_i, x_j) of the driven deterministic cascade (stationary, fresh renewal trains, no tiling) against the
// Lyapunov covariance Sigmahat = tau * Sigma (theory.hpp::lyapunov_sigma; proof_downstream.tex Lemma 4).
// Time covariances are computed per replicate over a long recorded window (after burn-in); mean and SE over replicates.
//
// Usage: ./c08_covariance [tau=60,120,300,600,1200] [fam=gamma] [cv=1.0] [mu=55] [w=5] [Con=10] [reps=16] [ncyc=200000]
//                         [hmax=0.5] [burn=20] [threads=0] [seed=4]
// Output: results/c08_covariance.csv  tau,family,cv,i,j,name_i,name_j,tauCov_sim,se,tauCov_lyap,ratio
#include <cstdio>
#include <thread>
#include <vector>
#include "cascade.hpp"
#include "cli.hpp"
#include "inputs.hpp"
#include "theory.hpp"

using namespace cnd;

int main(int argc, char** argv) {
    Args a(argc, argv);
    const auto taus = a.list("tau", {60, 120, 300, 600, 1200});
    const auto fams = a.slist("fam", {"gamma"});
    const auto cvs = a.list("cv", {1.0});
    const double mu = a.pos("mu", 55.0), w = a.pos("w", 5.0), Con = a.pos("Con", 10.0);
    const long reps = a.integer("reps", 16), ncyc = a.integer("ncyc", 200000);
    const double hmax = a.pos("hmax", 0.5), burn = a.num("burn", 20.0);
    unsigned nthr = static_cast<unsigned>(a.integer("threads", 0));
    if (nthr == 0) nthr = std::max(1u, std::thread::hardware_concurrency());
    const unsigned long seed0 = static_cast<unsigned long>(a.integer("seed", 4));
    if (reps < 2) throw std::invalid_argument("reps >= 2");

    FILE* fo = open_out("results/c08_covariance.csv");
    std::fprintf(fo, "tau,family,cv,i,j,name_i,name_j,tauCov_sim,se,tauCov_lyap,ratio\n");
    for (double tau : taus) {
        CascadePar p; p.tau = tau;
        const double up = p.u_of_C(Con), ub = up * w / (w + mu);
        for (const auto& fam : fams)
            for (double cv : cvs) {
                const OffInterval off(fam, mu, cv);
                const auto Sg = lyapunov_sigma(p, up, w, mu, cv);
                std::vector<std::array<std::array<double, NN>, NN>> C(reps);
                std::vector<std::thread> pool;
                for (unsigned th = 0; th < nthr; ++th)
                    pool.emplace_back([&, th]() {
                        for (long r = th; r < reps; r += nthr) {
                            std::mt19937_64 rng(seed0 * 1000003UL + 7919UL * r);
                            std::array<double, NN> x = averaged_state(p, ub), m1{};
                            std::array<std::array<double, NN>, NN> m2{};
                            double T = 0;
                            auto integ = [&](double dur, double u, bool rec) {
                                const int n = std::max(1, static_cast<int>(std::ceil(dur / hmax)));
                                const double h = dur / n;
                                for (int k = 0; k < n; ++k) {
                                    auto x0 = x;
                                    rk4(p, x, u, h);
                                    if (!rec) continue;
                                    for (int i = 0; i < NN; ++i) {
                                        const double xi = 0.5 * (x0[i] + x[i]);
                                        m1[i] += xi * h;
                                        for (int j = 0; j <= i; ++j) m2[i][j] += 0.5 * (x0[i] * x0[j] + x[i] * x[j]) * h;
                                    }
                                    T += h;
                                }
                            };
                            double tb = 0;
                            while (tb < burn * tau) { const double d = off.draw(rng); integ(w, up, false); integ(d, 0.0, false); tb += w + d; }
                            for (long c = 0; c < ncyc; ++c) { const double d = off.draw(rng); integ(w, up, true); integ(d, 0.0, true); }
                            for (int i = 0; i < NN; ++i)
                                for (int j = 0; j <= i; ++j) C[r][i][j] = tau * (m2[i][j] / T - (m1[i] / T) * (m1[j] / T));
                        }
                    });
                for (auto& th : pool) th.join();
                for (int i = 0; i < NN; ++i)
                    for (int j = 0; j <= i; ++j) {
                        double m = 0, s2 = 0;
                        for (long r = 0; r < reps; ++r) { m += C[r][i][j]; s2 += C[r][i][j] * C[r][i][j]; }
                        m /= reps;
                        const double se = std::sqrt(std::max(0.0, s2 / reps - m * m) / (reps - 1));
                        const double ly = tau * Sg[i][j];
                        std::fprintf(fo, "%g,%s,%g,%d,%d,%s,%s,%.6g,%.3g,%.6g,%.5f\n", tau, fam.c_str(), cv, i, j, NODE_NAME[i],
                                     NODE_NAME[j], m, se, ly, ly != 0 ? m / ly : NAN);
                    }
                std::fflush(fo);
            }
    }
    std::fclose(fo);
    std::printf("wrote results/c08_covariance.csv\n");
    return 0;
}
