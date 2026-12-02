// cascade.hpp -- canonical branch of the bounded stochastic extended Boolean NF-kB model
// (pathway model of M. Kim, Math. Biosci., 2026) with one added input node CaS.
//
//   tau dx_i = [ alpha (1 - x_i) S(A_i) - beta x_i S(D_i) ] dt + sigma sqrt(tau) x_i (1 - x_i) dW_i,   S(z) = z/(1+z)
//
// Nodes (same node equations, edge gain b = fixed_weight = 0.5, basal deactivation 0.05 (0.02 for the phenotype),
// deactivation input of a node with outgoing edges += its out-weight wk = 0.5, alpha = beta = 1):
//   0 CaS (new; A_0 = kc C/(Kc + C))   1 TAK1_TAB   2 NEMO_IKK   3 IkBa_release   4 p50_p65
//   5 TNFa   6 p100   7 Phenotype_canonical
// Edges: CaS->TAK1->IKK->IkBa_release->p50_p65->{TNFa, p100, Phenotype}.
// Time is in seconds; tau is the (uncalibrated) model time unit of the NF-kB model in seconds.
// The Ca2+ time unit of the CSF paper is 0.527 s (used when Ca traces are read).
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <random>

namespace cnd {

constexpr int NN = 8;
constexpr std::array<int, NN> PARENT = {-1, 0, 1, 2, 3, 4, 4, 4};
constexpr std::array<int, NN> HAS_OUT = {1, 1, 1, 1, 1, 0, 0, 0};
constexpr std::array<double, NN> BASAL_D = {0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.02};
constexpr const char* NODE_NAME[NN] = {"CaS", "TAK1_TAB", "NEMO_IKK", "IkBa_release",
                                       "p50_p65", "TNFa", "p100", "Phenotype_can"};

inline double S(double z) { z = std::max(0.0, z); return z / (1.0 + z); }
inline double dS(double z) { return 1.0 / ((1.0 + z) * (1.0 + z)); }
inline double d2S(double z) { return -2.0 / ((1.0 + z) * (1.0 + z) * (1.0 + z)); }

struct CascadePar {
    double tau = 60.0;    // s per NF-kB model time unit
    double b = 0.5;       // edge gain (fixed_weight, rb-combination of a single weight)
    double kc = 1.0;      // Ca2+ -> CaS gain
    double Kc = 1.0;      // Ca2+ half-saturation (Ca model units)
    double sigma = 0.0;   // Jacobi noise amplitude (MBS default 0.01)
    // inhibition input of NEMO_IKK, added to the pre-saturation deactivation input as in the MBS model
    double inhib_ikk = 0.0;
    double D(int i) const {
        double d = BASAL_D[i] + (HAS_OUT[i] ? b : 0.0);
        if (i == 2) d += inhib_ikk;
        return d;
    }
    double u_of_C(double C) const { return S(kc * C / (Kc + C)); }  // S(A_0), the averaged quantity
};

// drift in units of 1/s, u = S(A_0) (input already passed through S)
inline void drift(const CascadePar& p, const std::array<double, NN>& x, double u, std::array<double, NN>& f) {
    for (int i = 0; i < NN; ++i) {
        const double sa = (i == 0) ? u : S(p.b * x[PARENT[i]]);
        f[i] = ((1.0 - x[i]) * sa - x[i] * S(p.D(i))) / p.tau;
    }
}

// one deterministic RK4 step of length h with constant input u
inline void rk4(const CascadePar& p, std::array<double, NN>& x, double u, double h) {
    std::array<double, NN> k1, k2, k3, k4, y;
    drift(p, x, u, k1);
    for (int i = 0; i < NN; ++i) y[i] = x[i] + 0.5 * h * k1[i];
    drift(p, y, u, k2);
    for (int i = 0; i < NN; ++i) y[i] = x[i] + 0.5 * h * k2[i];
    drift(p, y, u, k3);
    for (int i = 0; i < NN; ++i) y[i] = x[i] + h * k3[i];
    drift(p, y, u, k4);
    for (int i = 0; i < NN; ++i) x[i] += h / 6.0 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
}

// one projected Euler-Maruyama step (as in the MBS code: clamp to [0,1])
template <class RNG>
inline void em(const CascadePar& p, std::array<double, NN>& x, double u, double h, RNG& rng) {
    std::normal_distribution<double> N01(0.0, 1.0);
    std::array<double, NN> f;
    drift(p, x, u, f);
    const double sq = p.sigma * std::sqrt(h / p.tau);
    for (int i = 0; i < NN; ++i) {
        double y = x[i] + f[i] * h + sq * x[i] * (1.0 - x[i]) * N01(rng);
        x[i] = std::min(1.0, std::max(0.0, y));
    }
}

// stationary point of the averaged (deterministic, constant-input) cascade
inline std::array<double, NN> averaged_state(const CascadePar& p, double ubar) {
    std::array<double, NN> x{};
    for (int i = 0; i < NN; ++i) {
        const double sa = (i == 0) ? ubar : S(p.b * x[PARENT[i]]);
        x[i] = sa / (sa + S(p.D(i)));
    }
    return x;
}

}  // namespace cnd
