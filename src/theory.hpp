// theory.hpp -- closed-form results of theory/notes.tex
//   laplace()          Laplace transform L(s) = E exp(-s T) of the off-interval distribution
//   lemma1_mean()      Lemma 1: exact stationary time average of the input node for renewal square pulses
//   thm3_node0()       Theorem 3: first-order (1/tau) relative correction of node 0, -cv^2 mu^2/(2 tau (mu+w)) s0 ub/(s0+ub)
//   downstream_first_order_general(p, ub, Du)  the same for any input with mean ub and fluctuation intensity Du
//   downstream_first_order()  linear-response prediction of the O(1/tau) relative correction of every node:
//        node 0 from Theorem 3; fluctuations of u treated as white noise with the renewal-CLT intensity
//        D_u = ub^2 sigma_T^2/(mu + w); covariance Sigma from the Lyapunov equation of the linearised cascade;
//        downstream mean shift from the second-order expansion of the drift (Hessian of S(b x_parent)).
#pragma once
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>
#include "cascade.hpp"

namespace cnd {

inline double laplace(const std::string& fam, double mu, double cv, double s) {
    if (fam == "periodic" || cv <= 0.0) return std::exp(-s * mu);
    if (fam == "gamma") { const double k = 1.0 / (cv * cv); return std::pow(1.0 + s * mu / k, -k); }
    if (fam == "invgauss") { const double lam = mu / (cv * cv); return std::exp(lam / mu * (1.0 - std::sqrt(1.0 + 2.0 * mu * mu * s / lam))); }
    if (fam == "lognormal") {  // Gauss-Hermite-free: trapezoid on z in [-12, 12]
        const double s2 = std::log(1.0 + cv * cv), m = std::log(mu) - 0.5 * s2, sd = std::sqrt(s2);
        const int n = 4000; const double a = -12.0, h = 24.0 / n;
        double acc = 0.0;
        for (int i = 0; i <= n; ++i) {
            const double z = a + i * h, wgt = (i == 0 || i == n) ? 0.5 : 1.0;
            acc += wgt * std::exp(-s * std::exp(m + sd * z)) * std::exp(-0.5 * z * z);
        }
        return acc * h / std::sqrt(2.0 * M_PI);
    }
    throw std::invalid_argument("laplace: unknown family " + fam);
}

// Lemma 1. u_p = S(A_0) during a pulse of width w, 0 between pulses (C_off = 0); off-intervals with Laplace L(gamma).
inline double lemma1_mean(double up, double s0, double tau, double w, double mu, double L_gamma) {
    const double k = (up + s0) / tau, g = s0 / tau, xs = up / (up + s0), beta = std::exp(-k * w), a = xs * (1.0 - beta);
    const double EY = a / (1.0 - beta * L_gamma), EZ = EY * L_gamma;
    return (EY * (1.0 - L_gamma) / g + xs * w + (EZ - xs) * (1.0 - beta) / k) / (w + mu);
}

inline double thm3_node0(double up, double s0, double tau, double w, double mu, double cv) {
    const double ub = up * w / (w + mu);
    return -(cv * cv * mu * mu / (2.0 * tau * (mu + w))) * s0 * ub / (s0 + ub);
}

// solve the Lyapunov equation A S + S A^T + Q = 0 (n = NN) by Gaussian elimination on the Kronecker system
inline std::array<std::array<double, NN>, NN> lyapunov(const std::array<std::array<double, NN>, NN>& A,
                                                       const std::array<std::array<double, NN>, NN>& Q) {
    const int n = NN, m = n * n;
    std::vector<double> M(static_cast<std::size_t>(m) * m, 0.0), rhs(m);
    auto id = [](int i, int j) { return i * NN + j; };
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            const int r = id(i, j);
            rhs[r] = -Q[i][j];
            for (int k = 0; k < n; ++k) {
                M[static_cast<std::size_t>(r) * m + id(k, j)] += A[i][k];
                M[static_cast<std::size_t>(r) * m + id(i, k)] += A[j][k];
            }
        }
    for (int c = 0; c < m; ++c) {  // partial pivoting
        int piv = c;
        for (int r = c + 1; r < m; ++r) if (std::fabs(M[static_cast<std::size_t>(r) * m + c]) > std::fabs(M[static_cast<std::size_t>(piv) * m + c])) piv = r;
        if (piv != c) { for (int k = 0; k < m; ++k) std::swap(M[static_cast<std::size_t>(c) * m + k], M[static_cast<std::size_t>(piv) * m + k]); std::swap(rhs[c], rhs[piv]); }
        const double d = M[static_cast<std::size_t>(c) * m + c];
        for (int r = c + 1; r < m; ++r) {
            const double f = M[static_cast<std::size_t>(r) * m + c] / d;
            if (f == 0.0) continue;
            for (int k = c; k < m; ++k) M[static_cast<std::size_t>(r) * m + k] -= f * M[static_cast<std::size_t>(c) * m + k];
            rhs[r] -= f * rhs[c];
        }
    }
    std::vector<double> xs(m);
    for (int r = m - 1; r >= 0; --r) {
        double acc = rhs[r];
        for (int k = r + 1; k < m; ++k) acc -= M[static_cast<std::size_t>(r) * m + k] * xs[k];
        xs[r] = acc / M[static_cast<std::size_t>(r) * m + r];
    }
    std::array<std::array<double, NN>, NN> Sg{};
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) Sg[i][j] = xs[id(i, j)];
    return Sg;
}

// ---- general input: mean ub and fluctuation intensity Du (Var of int (u - ub) dt ~ Du * t; units s) ------------------
// For a renewal train with fixed load per cycle q = int (u - u_off) dt and cycle length C (mean m, variance sigma_T^2):
//   ub = u_off + q/m,   Du = (ub - u_off)^2 sigma_T^2 / m     (any pulse waveform; proof_downstream.tex)
// stationary covariance of the linearised cascade (fast time, i.e. Sigma = Sigmahat/tau of proof_downstream.tex)
inline std::array<std::array<double, NN>, NN> lyapunov_sigma_general(const CascadePar& p, double ub, double Du) {
    if (Du == 0.0) return std::array<std::array<double, NN>, NN>{};
    const auto xb = averaged_state(p, ub);
    const double s0 = S(p.D(0));
    std::array<std::array<double, NN>, NN> A{}, Q{};
    A[0][0] = -(ub + s0) / p.tau;
    for (int i = 1; i < NN; ++i) {
        const int q = PARENT[i];
        A[i][i] = -(S(p.b * xb[q]) + S(p.D(i))) / p.tau;
        A[i][q] = (1.0 - xb[i]) * p.b * dS(p.b * xb[q]) / p.tau;
    }
    const double g0 = (1.0 - xb[0]) / p.tau;
    Q[0][0] = g0 * g0 * Du;
    return lyapunov(A, Q);
}

// O(1/tau) relative correction c_i/(tau x*_i) of each node mean (relative to the averaged cascade), general (ub, Du):
//   c_0/tau = -(1 - x*_0) Du / (2 tau (s0 + ub)),  downstream by the drift Hessian and the Lyapunov covariance
inline std::array<double, NN> downstream_first_order_general(const CascadePar& p, double ub, double Du) {
    const auto xb = averaged_state(p, ub);
    const double s0 = S(p.D(0));
    const auto Sg = lyapunov_sigma_general(p, ub, Du);
    std::array<double, NN> dm{};
    dm[0] = -(1.0 - xb[0]) * Du / (2.0 * p.tau * (s0 + ub));
    for (int i = 1; i < NN; ++i) {
        const int q = PARENT[i];
        const double z = p.b * xb[q];
        const double dFdq = (1.0 - xb[i]) * p.b * dS(z);
        const double dFdi = -(S(z) + S(p.D(i)));
        const double h = 0.5 * ((1.0 - xb[i]) * p.b * p.b * d2S(z) * Sg[q][q] + 2.0 * (-p.b * dS(z)) * Sg[i][q]);
        dm[i] = -(dFdq * dm[q] + h) / dFdi;
    }
    std::array<double, NN> rel{};
    for (int i = 0; i < NN; ++i) rel[i] = dm[i] / xb[i];
    return rel;
}

// square pulses (on-level up, width w, zero baseline), off-intervals with mean mu and coefficient of variation cv
inline std::array<std::array<double, NN>, NN> lyapunov_sigma(const CascadePar& p, double up, double w, double mu, double cv) {
    const double ub = up * w / (w + mu);
    return lyapunov_sigma_general(p, ub, ub * ub * cv * cv * mu * mu / (mu + w));
}
inline std::array<double, NN> downstream_first_order(const CascadePar& p, double up, double w, double mu, double cv) {
    const double ub = up * w / (w + mu);
    return downstream_first_order_general(p, ub, ub * ub * cv * cv * mu * mu / (mu + w));
}

}  // namespace cnd
