// gennet.hpp -- general bounded network with the MBS node rule (for robustness tests beyond the feed-forward tree):
//   tau theta_i dx_i/dt = (1 - x_i) S(A_i) - x_i S(D_i),   S(z) = z/(1+z),
//   A_0 = input u (already saturated: S(A_0) := u),  A_i = b * x_{act(i)}  (one activating parent),
//   D_i = basal_i + outw_i + sum over inhibition edges (h -> i) of gain_h * x_h.
// theta_i = node-specific time-scale factor; inhibition edges allow feedback (e.g. p50/p65 -| IkBa release signal).
// Provided: drift, RK4 step, averaged equilibrium (relaxation), Jacobian, spectral abscissa, and the first-order (1/tau)
// correction of the stationary means for an input with mean ub and fluctuation intensity Du when every node is slow:
//   J^theta Sigma + Sigma J^theta^T + Q = 0,  J^theta = Theta^-1 J,  Q_00 = (1 - x*_0)^2 Du / theta_0^2,
//   J c = -r,  r_0 = -(1 - x*_0) Du / (2 theta_0),  r_i = (1/2) Hessian(F_i) : Sigma   (i >= 1),   E x = x* + c/tau.
// For the tree with theta = 1 this is theory.hpp::downstream_first_order_general. Restrictions: no inhibition edge into the
// input node (gen_first_order returns false); the formula assumes a stable equilibrium (check `alpha`, `res`, `osc`).
// spectral_abscissa() is a growth-rate estimate from the linear flow, not an eigenvalue solver.
#pragma once
#include <algorithm>
#include <cmath>
#include <complex>
#include <string>
#include <utility>
#include <vector>
#include "cascade.hpp"

namespace cnd {

struct GenNet {
    int N = 0;
    double b = 0.5;
    std::vector<int> act;                                   // activating parent (-1 for the input node)
    std::vector<std::vector<std::pair<int, double>>> inh;   // inhibition edges into node i: (from, gain)
    std::vector<double> basal, outw, theta;
    std::vector<std::string> name;

    static GenNet tree() {                                  // the reduced MBS tree of cascade.hpp
        GenNet g; g.N = NN;
        for (int i = 0; i < NN; ++i) {
            g.act.push_back(PARENT[i]); g.inh.emplace_back(); g.basal.push_back(BASAL_D[i]);
            g.outw.push_back(HAS_OUT[i] ? 0.5 : 0.0); g.theta.push_back(1.0); g.name.push_back(NODE_NAME[i]);
        }
        return g;
    }
    int add_node(const std::string& nm, int act_parent, double basal_d, double th) {
        act.push_back(act_parent); inh.emplace_back(); basal.push_back(basal_d); outw.push_back(0.0); theta.push_back(th);
        name.push_back(nm);
        if (act_parent >= 0) outw[act_parent] = b;          // the parent now has an outgoing activation edge
        return N++;
    }
    double Dval(int i, const std::vector<double>& x) const {
        double d = basal[i] + outw[i];
        for (const auto& e : inh[i]) d += e.second * x[e.first];
        return d;
    }
    void drift(const std::vector<double>& x, double u, double tau, std::vector<double>& f) const {
        for (int i = 0; i < N; ++i) {
            const double sa = (i == 0) ? u : S(b * x[act[i]]);
            f[i] = ((1.0 - x[i]) * sa - x[i] * S(Dval(i, x))) / (tau * theta[i]);
        }
    }
    void rk4(std::vector<double>& x, double u, double tau, double h, std::vector<std::vector<double>>& w) const {
        if (w.size() != 5) w.assign(5, std::vector<double>(N));
        drift(x, u, tau, w[0]);
        for (int i = 0; i < N; ++i) w[4][i] = x[i] + 0.5 * h * w[0][i];
        drift(w[4], u, tau, w[1]);
        for (int i = 0; i < N; ++i) w[4][i] = x[i] + 0.5 * h * w[1][i];
        drift(w[4], u, tau, w[2]);
        for (int i = 0; i < N; ++i) w[4][i] = x[i] + h * w[2][i];
        drift(w[4], u, tau, w[3]);
        for (int i = 0; i < N; ++i) x[i] += h / 6.0 * (w[0][i] + 2 * w[1][i] + 2 * w[2][i] + w[3][i]);
    }
    // averaged equilibrium by relaxation in slow time; returns the residual max|drift| in `res`; `osc` = amplitude of x over the
    // last quarter (non-zero if the averaged system does not settle)
    std::vector<double> equilibrium(double ub, double& res, double& osc, double T = 4000.0) const {
        std::vector<double> x(N, 0.0), f(N), lo(N, 1e9), hi(N, -1e9);
        std::vector<std::vector<double>> w;
        const double thmin = *std::min_element(theta.begin(), theta.end());
        const double h = 0.05 * std::min(1.0, thmin);
        const long n = static_cast<long>(T / h);
        for (long k = 0; k < n; ++k) {
            rk4(x, ub, 1.0, h, w);
            if (k > 3 * n / 4) for (int i = 0; i < N; ++i) { lo[i] = std::min(lo[i], x[i]); hi[i] = std::max(hi[i], x[i]); }
        }
        drift(x, ub, 1.0, f);
        res = 0; osc = 0;
        for (int i = 0; i < N; ++i) { res = std::max(res, std::fabs(f[i] * theta[i])); osc = std::max(osc, hi[i] - lo[i]); }
        return x;
    }
    // Jacobian of the unscaled drift F (slow time, theta not applied)
    std::vector<double> jacobian(const std::vector<double>& x, double ub) const {
        std::vector<double> J(static_cast<std::size_t>(N) * N, 0.0);
        for (int i = 0; i < N; ++i) {
            const double A = (i == 0) ? 0.0 : b * x[act[i]], D = Dval(i, x);
            J[i * N + i] = -((i == 0 ? ub : S(A)) + S(D));
            if (i > 0) J[i * N + act[i]] += (1.0 - x[i]) * b * dS(A);
            for (const auto& e : inh[i]) J[i * N + e.first] += -x[i] * e.second * dS(D);
        }
        return J;
    }
};

// dense Gaussian elimination with partial pivoting: solves M y = rhs in place (M is n x n, row-major)
inline bool solve_dense(std::vector<double> M, std::vector<double>& rhs, int n) {
    for (int c = 0; c < n; ++c) {
        int piv = c;
        for (int r = c + 1; r < n; ++r) if (std::fabs(M[r * n + c]) > std::fabs(M[piv * n + c])) piv = r;
        if (std::fabs(M[piv * n + c]) < 1e-300) return false;
        if (piv != c) { for (int k = 0; k < n; ++k) std::swap(M[c * n + k], M[piv * n + k]); std::swap(rhs[c], rhs[piv]); }
        for (int r = c + 1; r < n; ++r) {
            const double f = M[r * n + c] / M[c * n + c];
            if (f == 0.0) continue;
            for (int k = c; k < n; ++k) M[r * n + k] -= f * M[c * n + k];
            rhs[r] -= f * rhs[c];
        }
    }
    for (int r = n - 1; r >= 0; --r) {
        double acc = rhs[r];
        for (int k = r + 1; k < n; ++k) acc -= M[r * n + k] * rhs[k];
        rhs[r] = acc / M[r * n + r];
    }
    return true;
}

// largest real part of the eigenvalues of Theta^-1 J (unshifted QR iterations on the Hessenberg form are overkill for N <= 12:
// use the characteristic growth rate from a long power-type iteration of exp(A t) instead)
inline double spectral_abscissa(const GenNet& g, const std::vector<double>& J) {
    const int n = g.N;
    std::vector<double> v(n), w(n), k1(n), k2(n), k3(n), k4(n), t(n);
    for (int i = 0; i < n; ++i) v[i] = 1.0 + 0.37 * i;       // generic start
    auto mul = [&](const std::vector<double>& x, std::vector<double>& y) {
        for (int i = 0; i < n; ++i) { double s = 0; for (int j = 0; j < n; ++j) s += J[i * n + j] * x[j]; y[i] = s / g.theta[i]; }
    };
    const double thmin = *std::min_element(g.theta.begin(), g.theta.end());
    const double h = 0.02 * std::min(1.0, thmin);
    double lognorm = 0, t0 = 0, l0 = 0; const long nst = static_cast<long>(3000.0 / h);
    for (long s = 0; s < nst; ++s) {
        mul(v, k1); for (int i = 0; i < n; ++i) t[i] = v[i] + 0.5 * h * k1[i];
        mul(t, k2); for (int i = 0; i < n; ++i) t[i] = v[i] + 0.5 * h * k2[i];
        mul(t, k3); for (int i = 0; i < n; ++i) t[i] = v[i] + h * k3[i];
        mul(t, k4); for (int i = 0; i < n; ++i) v[i] += h / 6.0 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
        double nv = 0; for (double x : v) nv += x * x; nv = std::sqrt(nv);
        lognorm += std::log(nv); for (double& x : v) x /= nv;
        if (s == nst / 2) { t0 = (s + 1) * h; l0 = lognorm; }
    }
    return (lognorm - l0) / (nst * h - t0);                 // asymptotic growth rate = spectral abscissa
}

// first-order correction c_i / (tau x*_i) for input (ub, Du); also returns tau*Var diag in `tauvar`. false if singular.
inline bool gen_first_order(const GenNet& g, double tau, double ub, double Du, const std::vector<double>& xs,
                            std::vector<double>& rel, std::vector<double>& tauvar) {
    const int n = g.N, m = n * n;
    if (!g.inh[0].empty()) return false;                     // inhibition into the input node is not covered by this formula
    const auto J = g.jacobian(xs, ub);
    std::vector<double> A(m);                                // Theta^-1 J
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) A[i * n + j] = J[i * n + j] / g.theta[i];
    std::vector<double> M(static_cast<std::size_t>(m) * m, 0.0), q(m, 0.0);
    q[0] = -(1.0 - xs[0]) * (1.0 - xs[0]) * Du / (g.theta[0] * g.theta[0]);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            const int r = i * n + j;
            for (int k = 0; k < n; ++k) { M[static_cast<std::size_t>(r) * m + k * n + j] += A[i * n + k]; M[static_cast<std::size_t>(r) * m + i * n + k] += A[j * n + k]; }
        }
    if (!solve_dense(M, q, m)) return false;                 // q now holds Sigma_hat (slow time)
    std::vector<double> r(n, 0.0);
    r[0] = -(1.0 - xs[0]) * Du / (2.0 * g.theta[0]);
    for (int i = 1; i < n; ++i) {
        const int a = g.act[i];
        const double Aval = g.b * xs[a], D = g.Dval(i, xs);
        double h = (1.0 - xs[i]) * g.b * g.b * d2S(Aval) * q[a * n + a] + 2.0 * (-g.b * dS(Aval)) * q[i * n + a];
        for (const auto& e : g.inh[i])
            h += -xs[i] * e.second * e.second * d2S(D) * q[e.first * n + e.first] + 2.0 * (-e.second * dS(D)) * q[i * n + e.first];
        // cross terms between two different inhibitors of the same node
        for (std::size_t p1 = 0; p1 < g.inh[i].size(); ++p1)
            for (std::size_t p2 = p1 + 1; p2 < g.inh[i].size(); ++p2)
                h += 2.0 * (-xs[i] * g.inh[i][p1].second * g.inh[i][p2].second * d2S(D)) * q[g.inh[i][p1].first * n + g.inh[i][p2].first];
        r[i] = 0.5 * h;
    }
    std::vector<double> c(n);
    for (int i = 0; i < n; ++i) c[i] = -r[i];
    if (!solve_dense(J, c, n)) return false;
    rel.resize(n); tauvar.resize(n);
    for (int i = 0; i < n; ++i) { rel[i] = c[i] / (tau * xs[i]); tauvar[i] = q[i * n + i]; }
    return true;
}

}  // namespace cnd
