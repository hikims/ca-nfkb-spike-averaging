// c05_pathwise.cpp -- rate check of the counting theorem (theory/proof_counting.tex, Theorem 1(i)):
// pathwise error  E sup_{s <= S} |y(s) - ybar(s)|_inf  between the cascade driven by renewal square pulses and the averaged
// cascade started at the same point (sigma = 0, RK4). Predicted: O(tau^{-1/2}) for renewal trains (sigma_T > 0),
// O(tau^{-1}) for the periodic train.
// Also reports  E sup_{s <= S} |U(s)|  (fluctuation integral in slow time) to show that the error tracks it.
//
// Usage: ./c05_pathwise [tau=30,60,120,240,480,960,1920] [fam=periodic,gamma,invgauss] [cv=0.5,1.0] [S=5] [mu=55] [w=5]
//                       [Con=10] [reps=64] [h=0.25] [x0=0] [threads=0] [seed=3]
// Output: results/c05_pathwise.csv  tau,family,cv,err_sup_mean,err_sup_se,U_sup_mean,p65_err_sup_mean
#include <cstdio>
#include <thread>
#include <vector>
#include "cascade.hpp"
#include "cli.hpp"
#include "inputs.hpp"

using namespace cnd;

int main(int argc, char** argv) {
    Args a(argc, argv);
    const auto taus = a.list("tau", {30, 60, 120, 240, 480, 960, 1920});
    const auto fams = a.slist("fam", {"periodic", "gamma", "invgauss"});
    const auto cvs = a.list("cv", {0.5, 1.0});
    const double Sslow = a.num("S", 5.0), mu = a.num("mu", 55.0), w = a.num("w", 5.0), Con = a.num("Con", 10.0);
    const double hmax = a.num("h", 0.25), xinit = a.num("x0", 0.0);
    const long reps = a.integer("reps", 64);
    unsigned nthr = static_cast<unsigned>(a.integer("threads", 0));
    if (nthr == 0) nthr = std::max(1u, std::thread::hardware_concurrency());
    const unsigned long seed0 = static_cast<unsigned long>(a.integer("seed", 3));

    FILE* fo = open_out("results/c05_pathwise.csv");
    std::fprintf(fo, "tau,family,cv,err_sup_mean,err_sup_se,U_sup_mean,p65_err_sup_mean\n");
    for (double tau : taus) {
        CascadePar p; p.tau = tau;
        const double up = p.u_of_C(Con), ub = up * w / (w + mu);
        for (const auto& fam : fams)
            for (double cv : cvs) {
                if (fam == "periodic" && cv != cvs.front()) continue;
                const OffInterval off(fam, mu, fam == "periodic" ? 0.0 : cv);
                const long R = fam == "periodic" ? 1 : reps;
                std::vector<double> es(R), us(R), e4(R);
                std::vector<std::thread> pool;
                for (unsigned t = 0; t < nthr; ++t)
                    pool.emplace_back([&, t]() {
                        for (long r = t; r < R; r += nthr) {
                            std::mt19937_64 rng(seed0 * 1000003UL + 7919UL * r);
                            std::array<double, NN> y, yb;
                            y.fill(xinit); yb.fill(xinit);
                            const double Tend = Sslow * tau;
                            double t_ = 0, U = 0, esup = 0, usup = 0, e4sup = 0;
                            bool on = false; double left = 0;
                            while (t_ < Tend) {
                                if (left <= 0) { on = !on; left = on ? w : off.draw(rng); }
                                const double dur = std::min({left, hmax, Tend - t_});
                                const double u = on ? up : 0.0;
                                rk4(p, y, u, dur); rk4(p, yb, ub, dur);
                                U += (u - ub) * dur / tau;
                                left -= dur; t_ += dur;
                                double e = 0;
                                for (int i = 0; i < NN; ++i) e = std::max(e, std::fabs(y[i] - yb[i]));
                                esup = std::max(esup, e); usup = std::max(usup, std::fabs(U));
                                e4sup = std::max(e4sup, std::fabs(y[4] - yb[4]));
                            }
                            es[r] = esup; us[r] = usup; e4[r] = e4sup;
                        }
                    });
                for (auto& th : pool) th.join();
                double m = 0, m2 = 0, mu_ = 0, m4 = 0;
                for (long r = 0; r < R; ++r) { m += es[r]; m2 += es[r] * es[r]; mu_ += us[r]; m4 += e4[r]; }
                m /= R; mu_ /= R; m4 /= R;
                const double se = R > 1 ? std::sqrt(std::max(0.0, m2 / R - m * m) / (R - 1)) : 0.0;
                std::fprintf(fo, "%g,%s,%g,%.6g,%.3g,%.6g,%.6g\n", tau, fam.c_str(), off.cv(), m, se, mu_, m4);
                std::fflush(fo);
            }
        std::printf("tau=%g done\n", tau);
    }
    std::fclose(fo);
    return 0;
}
