// rd_theory.hpp -- first-order (1/tau) correction of the reaction-diffusion decoder (theory/proof_rd.tex, Proposition):
//   E y_i(z) = x*_i + c_i(z)/tau + ...,   input = K equal blocks, block k driven by an independent stationary train with the
//   same mean ub and fluctuation intensity Du (block-constant in space). Decoder: node 0 local, nodes i >= 1 diffuse with d.
// Method (exact for the semi-discrete system on the decoder grid of N points, Neumann by ghost points):
//   * discrete cosine modes phi_n(j) = cos(n pi j/(N-1)), eigenvalues -kappa_n of the discrete Laplacian;
//   * mode n of the linearised decoder is the ODE cascade with decay rates a_i - d kappa_n (i >= 1), all modes driven by the
//     same node-0 fluctuation of the block; cross-mode covariances X^(nm) solve the Sylvester equations
//       A^(n) X + X A^(m)T + q00 e0 e0^T = 0,  solved by recursion down the tree (the Jacobian is lower triangular);
//   * Sigmahat_ij(z,z) = sum_{n,m} B_nm X^(nm)_ij phi_n(z) phi_m(z),  B_nm = sum_k c_k^(n) c_k^(m) (block projections);
//   * c_0 = -(1 - x*_0) Du / (2 (s0 + ub));  d c_i'' + dF_i/dx_i c_i + dF_i/dx_p c_p + h_i = 0 with the Hessian term
//     h_i = (1/2)(F_i,pp Sigmahat_pp + 2 F_i,ip Sigmahat_ip)(z,z), solved in mode space.
// Limits: d = 0 or K = 1 give the well-mixed (ODE) values of theory.hpp; d -> infinity leaves the block average (variance/K).
#pragma once
#include <array>
#include <cmath>
#include <vector>
#include "cascade.hpp"

namespace cnd {

inline int rd_block(int j, int N, int K) { return std::min(K - 1, j * K / N); }

struct RDFirstOrder {
    std::vector<std::array<double, NN>> rel;      // rel[j][i] = c_i(z_j) / (tau x*_i)
    std::vector<std::array<double, NN>> tauvar;   // Sigmahat_ii(z_j, z_j) = tau * Var x_i(z_j)
    std::array<double, NN> rel_mean{};            // domain average of rel (trapezoid)
    std::array<double, NN> tauvar_mean{};
};

inline RDFirstOrder rd_first_order(const CascadePar& p, double d, int N, int K, double ub, double Du) {
    const auto xb = averaged_state(p, ub);
    const double s0 = S(p.D(0));
    std::array<double, NN> a{}, g{};
    a[0] = -(ub + s0);
    for (int i = 1; i < NN; ++i) {
        const int q = PARENT[i];
        a[i] = -(S(p.b * xb[q]) + S(p.D(i)));
        g[i] = (1.0 - xb[i]) * p.b * dS(p.b * xb[q]);
    }
    const double q00 = (1.0 - xb[0]) * (1.0 - xb[0]) * Du;
    const double dz = 1.0 / (N - 1);
    std::vector<double> kap(N), Nn(N), w(N, 1.0), phi(static_cast<std::size_t>(N) * N);
    w[0] = w[N - 1] = 0.5;
    for (int n = 0; n < N; ++n) {
        const double sn = std::sin(0.5 * M_PI * n / (N - 1));
        kap[n] = 4.0 * sn * sn / (dz * dz);
        Nn[n] = (n == 0 || n == N - 1) ? (N - 1.0) : 0.5 * (N - 1.0);
        for (int j = 0; j < N; ++j) phi[static_cast<std::size_t>(n) * N + j] = std::cos(M_PI * n * j / (N - 1));
    }
    // block projections and B_nm
    std::vector<double> c(static_cast<std::size_t>(K) * N, 0.0), B(static_cast<std::size_t>(N) * N, 0.0);
    for (int j = 0; j < N; ++j) {
        const int k = rd_block(j, N, K);
        for (int n = 0; n < N; ++n) c[static_cast<std::size_t>(k) * N + n] += w[j] * phi[static_cast<std::size_t>(n) * N + j] / Nn[n];
    }
    for (int k = 0; k < K; ++k)
        for (int n = 0; n < N; ++n) {
            const double cn = c[static_cast<std::size_t>(k) * N + n];
            if (cn == 0.0) continue;
            for (int m = 0; m < N; ++m) B[static_cast<std::size_t>(n) * N + m] += cn * c[static_cast<std::size_t>(k) * N + m];
        }
    // Sigmahat_ij(z,z) for all i, j
    std::vector<std::array<std::array<double, NN>, NN>> Sg(N);
    for (auto& M : Sg) for (auto& r : M) r.fill(0.0);
    std::array<std::array<double, NN>, NN> X;
    for (int n = 0; n < N; ++n)
        for (int m = 0; m < N; ++m) {
            const double bnm = B[static_cast<std::size_t>(n) * N + m];
            if (std::fabs(bnm) < 1e-300) continue;
            for (int i = 0; i < NN; ++i)
                for (int j = 0; j < NN; ++j) {
                    if (i == 0 && j == 0) { X[0][0] = -q00 / (2.0 * a[0]); continue; }
                    const double ai = a[i] - (i >= 1 ? d * kap[n] : 0.0), aj = a[j] - (j >= 1 ? d * kap[m] : 0.0);
                    double num = 0.0;
                    if (i >= 1) num += g[i] * X[PARENT[i]][j];
                    if (j >= 1) num += g[j] * X[i][PARENT[j]];
                    X[i][j] = -num / (ai + aj);
                }
            for (int z = 0; z < N; ++z) {
                const double f = bnm * phi[static_cast<std::size_t>(n) * N + z] * phi[static_cast<std::size_t>(m) * N + z];
                if (f == 0.0) continue;
                for (int i = 0; i < NN; ++i) for (int j = 0; j < NN; ++j) Sg[z][i][j] += f * X[i][j];
            }
        }
    // corrections c_i(z) in mode space
    std::vector<std::array<double, NN>> chat(N), cz(N);
    for (auto& v : chat) v.fill(0.0);
    chat[0][0] = -(1.0 - xb[0]) * Du / (2.0 * (s0 + ub));
    for (int i = 1; i < NN; ++i) {
        const int q = PARENT[i];
        const double zz = p.b * xb[q];
        const double Fpp = (1.0 - xb[i]) * p.b * p.b * d2S(zz), Fip = -p.b * dS(zz);
        for (int n = 0; n < N; ++n) {
            double hhat = 0.0;
            for (int z = 0; z < N; ++z)
                hhat += w[z] * 0.5 * (Fpp * Sg[z][q][q] + 2.0 * Fip * Sg[z][i][q]) * phi[static_cast<std::size_t>(n) * N + z];
            hhat /= Nn[n];
            chat[n][i] = (g[i] * chat[n][q] + hhat) / (-a[i] + d * kap[n]);
        }
    }
    RDFirstOrder out;
    out.rel.resize(N); out.tauvar.resize(N);
    for (int z = 0; z < N; ++z)
        for (int i = 0; i < NN; ++i) {
            double v = 0.0;
            for (int n = 0; n < N; ++n) v += chat[n][i] * phi[static_cast<std::size_t>(n) * N + z];
            out.rel[z][i] = v / (p.tau * xb[i]);
            out.tauvar[z][i] = Sg[z][i][i];
        }
    for (int i = 0; i < NN; ++i) {
        double s = 0, sv = 0;
        for (int z = 0; z < N; ++z) { s += w[z] * out.rel[z][i]; sv += w[z] * out.tauvar[z][i]; }
        out.rel_mean[i] = s / (N - 1); out.tauvar_mean[i] = sv / (N - 1);
    }
    return out;
}

}  // namespace cnd
