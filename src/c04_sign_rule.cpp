// c04_sign_rule.cpp -- fast single-stage decoder with a Hill readout (sign of the regularity effect).
//
// Decoder: at each spike X -> a + (1-a) X; between spikes dX/dt = -g X (g = gmu/mu). Readout r(X) = X^n/(K^n + X^n),
// integrated exactly over each interval: int_0^T r(Y e^{-g t}) dt = ln((K^n + Y^n)/(K^n + Y^n e^{-n g T}))/(n g).
// Linear mean from Lemma 1 (w -> 0): <X> = E[Y](1 - L(g))/(g mu), E[Y] = a/(1 - (1-a) L(g)).
// K is set to Kmult times the periodic-train mean of X.
//
// Usage: ./c04_sign_rule [mu=93] [a=0.3] [gmu=0.3,1,3] [nH=1,2,4] [Kmult=1,1.5,2] [fam=gamma,invgauss,lognormal]
//                        [cv=0.1,0.2,0.3,0.5,0.75,1.0] [n=400000] [seed=20261130]
// Output: results/c04_sign_rule.csv  gmu,nH,Kmult,family,cv,skew,xbar_exact,xbar_sim,xbar_rel,hill_sim,hill_rel
#include <cstdio>
#include "cli.hpp"
#include "inputs.hpp"
#include "theory.hpp"

using namespace cnd;

static void simulate(const OffInterval& off, double g, double a, double K, double nH, long n, std::mt19937_64& rng,
                     double& xbar, double& hill) {
    const double Kn = std::pow(K, nH);
    double y = a, sx = 0, sh = 0, T = 0;
    for (long i = 0; i < n + 2000; ++i) {
        const double t = off.draw(rng), e = std::exp(-g * t);
        if (i >= 2000) {
            sx += y * (1 - e) / g;
            sh += std::log((Kn + std::pow(y, nH)) / (Kn + std::pow(y, nH) * std::exp(-nH * g * t))) / (nH * g);
            T += t;
        }
        y = a + (1 - a) * y * e;
    }
    xbar = sx / T; hill = sh / T;
}

int main(int argc, char** argv) {
    Args A(argc, argv);
    const double mu = A.num("mu", 93.0), a = A.num("a", 0.3);
    const auto gmus = A.list("gmu", {0.3, 1.0, 3.0});
    const auto nHs = A.list("nH", {1, 2, 4});
    const auto Km = A.list("Kmult", {1.0, 1.5, 2.0});
    const auto fams = A.slist("fam", {"gamma", "invgauss", "lognormal"});
    const auto cvs = A.list("cv", {0.1, 0.2, 0.3, 0.5, 0.75, 1.0});
    const long n = A.integer("n", 400000);
    std::mt19937_64 rng(static_cast<unsigned long>(A.integer("seed", 20261130)));

    FILE* fo = open_out("results/c04_sign_rule.csv");
    std::fprintf(fo, "gmu,nH,Kmult,family,cv,skew,xbar_exact,xbar_sim,xbar_rel,hill_sim,hill_rel\n");
    for (double gmu : gmus) {
        const double g = gmu / mu;
        auto xexact = [&](const std::string& f, double cv) {
            const double L = laplace(f, mu, cv, g);
            return a / (1 - (1 - a) * L) * (1 - L) / (g * mu);
        };
        const double x0 = xexact("periodic", 0);
        const OffInterval per("periodic", mu, 0);
        for (double nH : nHs)
            for (double km : Km) {
                const double K = km * x0;
                double xp, hp;
                simulate(per, g, a, K, nH, 20000, rng, xp, hp);
                for (const auto& f : fams)
                    for (double cv : cvs) {
                        const OffInterval off(f, mu, cv);
                        double xs, hs;
                        simulate(off, g, a, K, nH, n, rng, xs, hs);
                        const double xe = xexact(f, cv);
                        std::fprintf(fo, "%g,%g,%g,%s,%g,%g,%.8g,%.8g,%.6g,%.8g,%.6g\n", gmu, nH, km, f.c_str(), cv,
                                     off.skew(), xe, xs, xe / x0, hs, hs / hp);
                    }
            }
    }
    std::fclose(fo);
    std::printf("wrote results/c04_sign_rule.csv\n");
    return 0;
}
