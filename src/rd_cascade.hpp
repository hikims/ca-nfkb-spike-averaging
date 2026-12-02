// rd_cascade.hpp -- reaction-diffusion version of the decoder cascade (DESIGN_v4_RD_KO.md, theory/proof_rd.tex):
//   tau x_0,t = (1-x_0) u(z,t) - s_0 x_0                         (CaS does not diffuse: membrane/locally bound kinase)
//   tau x_i,t = d x_i,zz + (1-x_i) S(b x_p(i)) - x_i S(D_i)      (i >= 1), z in (0,1), Neumann
// Splitting per step h (seconds): RK4 for the local reaction at every grid point, then Crank-Nicolson diffusion of nodes i >= 1.
// averaged_rd_state(): stationary solution for a given time-averaged input field ubar(z) (pseudo-time iteration with implicit
// diffusion; the averaged problem is a contracting cooperative system, so the iteration converges to the unique solution).
#pragma once
#include <array>
#include <memory>
#include <vector>
#include "cascade.hpp"
#include "rd_ca.hpp"

namespace cnd {

struct RDDecoder {
    CascadePar p;
    double d = 0.0;            // diffusion of nodes i >= 1 (domain^2 per cascade time unit)
    int Nd = 101;
    std::vector<std::array<double, NN>> x;   // x[j][i]: grid point j, node i
    RDDecoder(const CascadePar& par, double dif, int n) : p(par), d(dif), Nd(n), x(n), col_(n) {
        for (int i = 0; i < NN; ++i) sd_[i] = S(p.D(i));
    }
    void init(const std::vector<std::array<double, NN>>& x0) { x = x0; }
    // one step of length h seconds with input field u[j] (already S(kc C/(Kc+C)))
    void step(const std::vector<double>& u, double h) {
        for (int j = 0; j < Nd; ++j) rk4_local(x[j], u[j], h);
        if (d <= 0) return;
        if (!cn_ || h != hcn_) { cn_.reset(new CNDiffusion(Nd, d / p.tau, h, 1.0 / (Nd - 1))); hcn_ = h; }
        for (int i = 1; i < NN; ++i) {
            for (int j = 0; j < Nd; ++j) col_[j] = x[j][i];
            cn_->step(col_);
            for (int j = 0; j < Nd; ++j) x[j][i] = col_[j];
        }
    }

private:
    // same arithmetic as cascade.hpp::rk4 with the constants S(D_i) precomputed
    void f_local(const std::array<double, NN>& y, double u, std::array<double, NN>& f) const {
        f[0] = ((1.0 - y[0]) * u - y[0] * sd_[0]) / p.tau;
        for (int i = 1; i < NN; ++i) {
            const double z = std::max(0.0, p.b * y[PARENT[i]]);
            f[i] = ((1.0 - y[i]) * (z / (1.0 + z)) - y[i] * sd_[i]) / p.tau;
        }
    }
    void rk4_local(std::array<double, NN>& y, double u, double h) const {
        std::array<double, NN> k1, k2, k3, k4, t;
        f_local(y, u, k1);
        for (int i = 0; i < NN; ++i) t[i] = y[i] + 0.5 * h * k1[i];
        f_local(t, u, k2);
        for (int i = 0; i < NN; ++i) t[i] = y[i] + 0.5 * h * k2[i];
        f_local(t, u, k3);
        for (int i = 0; i < NN; ++i) t[i] = y[i] + h * k3[i];
        f_local(t, u, k4);
        for (int i = 0; i < NN; ++i) y[i] += h / 6.0 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
    }
    std::array<double, NN> sd_{};
    std::vector<double> col_;
    std::unique_ptr<CNDiffusion> cn_;
    double hcn_ = -1.0;
};

// stationary averaged RD state for input field ub(z): backward-Euler diffusion + explicit reaction in slow time, to tolerance
inline std::vector<std::array<double, NN>> averaged_rd_state(const CascadePar& p, double d, const std::vector<double>& ub,
                                                             double tol = 1e-13, int maxit = 200000) {
    const int Nd = static_cast<int>(ub.size());
    std::vector<std::array<double, NN>> x(Nd);
    for (int j = 0; j < Nd; ++j) x[j] = averaged_state(p, ub[j]);
    if (d <= 0) return x;
    const double ds = 1.0, dz = 1.0 / (Nd - 1), r = d * ds / (dz * dz);
    std::vector<double> a(Nd, -r), b(Nd, 1 + 2 * r), c(Nd, -r), cp(Nd), dp(Nd), rhs(Nd), nx(Nd);
    c[0] = -2 * r; a[Nd - 1] = -2 * r;
    CascadePar q = p; q.tau = 1.0;   // slow time
    for (int it = 0; it < maxit; ++it) {
        double ch = 0;
        for (int i = 1; i < NN; ++i) {
            for (int j = 0; j < Nd; ++j) {
                std::array<double, NN> f;
                drift(q, x[j], ub[j], f);
                rhs[j] = x[j][i] + ds * f[i];
            }
            cp[0] = c[0] / b[0]; dp[0] = rhs[0] / b[0];
            for (int j = 1; j < Nd; ++j) { const double m = b[j] - a[j] * cp[j - 1]; cp[j] = c[j] / m; dp[j] = (rhs[j] - a[j] * dp[j - 1]) / m; }
            nx[Nd - 1] = dp[Nd - 1];
            for (int j = Nd - 2; j >= 0; --j) nx[j] = dp[j] - cp[j] * nx[j + 1];
            for (int j = 0; j < Nd; ++j) { ch = std::max(ch, std::fabs(nx[j] - x[j][i])); x[j][i] = nx[j]; }
        }
        if (ch < tol) break;
    }
    return x;
}

}  // namespace cnd
