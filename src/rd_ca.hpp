// rd_ca.hpp -- the author's IP3-Ca2+-H models in one space dimension (z in (0,1), Neumann), two kinetics:
//
// kin = 0  AIMS Mathematics 2026, Eqs. 2.6-2.8, Table 1:
//   C_t = dC C_xx + alpha P/(1+P) C/(1+C) H - beta C^2/(kS^2+C^2) - mu C
//   P_t = dP P_xx + gamma S/(1+S) + rho C/(kC+C) - lambda P
//   H_t = (1/epsH) (kH^2/(kH^2+C^2) - H)
//   localized stimulus S(x) = S0 exp(-(x-x0)^2/sig^2) * (tau_s > 0 ? exp(-t/tau_s) : 1)
//
// kin = 1  "spatial CSF model": the kinetics of the CSF first-passage paper (kernel m1_noiseform_sde.c, mech = 2, nA = 2,
//          reference set REF = csf_ref()) with the diffusion operators of the AIMS model and a uniform stimulus S:
//   C_t = dC C_xx + Jin + alpha P/(kP+P) C^2/(kA^2+C^2) H - beta C^2/(kS^2+C^2) - mu C
//   P_t = dP P_xx + gamma S/(1+S) + rho C/(kC+C) - lambda P
//   H_t = (1/epsH) [ fP fC Q (1-H) - fPq fC (1-Q) H ] + sigH sqrt(H(1-H)) xi_k(t)
//   Q = kH^2/(kH^2+C^2), fP = 1 + gH P/(dH+P), fPq = 1 + qoff gH P/(dH+P), fC = 1 + rC C^2/(kR^2+C^2)
//   Noise: the domain is divided into `nblock` equal blocks (release sites / receptor clusters); block k has its own
//   Wiener process W_k, so every point carries exactly the bounded (Jacobi) noise of the CSF model. nblock = 1 with uniform
//   initial data is the CSF model itself (the fields stay uniform and diffusion is inactive).
//
// Numerics: explicit Euler(-Maruyama) for the reaction as in the two source codes, Crank-Nicolson for diffusion (Thomas
// algorithm, Neumann by ghost points). kin = 0 clips to the invariant region (AIMS code); kin = 1 reflects (CSF kernel).
// Legacy option for kin = 0: nblock = 0 and sigH > 0 gives independent noise per grid point with amplitude sigH/sqrt(dx).
#pragma once
#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

namespace cnd {

struct CaPar {
    int kin = 0;
    double dC = 0.02, dP = 0.02, alpha = 3.5, beta = 0.26, mu = 0.001, gamma = 4.2, rho = 2.4, lambda = 0.001;
    double kS = 0.20, kC = 0.08, kH = 0.15, epsH = 70.0;
    double S0 = 3.0, x0 = 0.5, sig = 0.08, tau_s = 0.0;   // kin = 0: localized stimulus (tau_s <= 0: constant in time)
    double Jin = 0.0, kA = 1.0, kP = 1.0, gH = 0.0, dH = 1.0, qoff = 1.0, rC = 0.0, kR = -1.0, S = 1.0;   // kin = 1 extras
    double sigH = 0.0;
    int nblock = 0;
    int Nx = 200;
    double dt = 1e-3;
    double C0 = 0.10, P0 = 0.05, H0 = 1.0;
};

// reference set of the CSF paper (HEK293 geometry): REF of m1_isi_variability/run_m1_isi_sweeps.sh, S = 1
inline CaPar csf_ref() {
    CaPar p;
    p.kin = 1;
    p.alpha = 20.0; p.beta = 4.0; p.gamma = 4.2; p.rho = 0.024; p.mu = 0.001; p.lambda = 0.001;
    p.kS = 0.25; p.kC = 0.08; p.kH = 0.15; p.epsH = 1000.0;
    p.Jin = 0.02; p.kA = 0.4; p.kP = 1.0; p.gH = 30.0; p.dH = 10000.0; p.qoff = 0.0; p.rC = 300.0; p.kR = 1.0; p.S = 1.0;
    p.nblock = 1; p.dt = 0.01;
    p.P0 = p.gamma * p.S / (1.0 + p.S) / p.lambda;   // start IP3 at its slow equilibrium (relaxation time 1/lambda = 1000)
    return p;
}

// Crank-Nicolson diffusion step for one field with coefficient d (Neumann)
class CNDiffusion {
public:
    CNDiffusion(int n, double d, double dt, double dx) : n_(n), r_(d * dt / (dx * dx)), a_(n), b_(n), c_(n), cp_(n), dp_(n), rhs_(n) {
        for (int i = 0; i < n; ++i) { a_[i] = -0.5 * r_; b_[i] = 1 + r_; c_[i] = -0.5 * r_; }
        c_[0] = -r_;            // ghost point u_{-1} = u_1
        a_[n - 1] = -r_;        // ghost point u_n = u_{n-2}
    }
    void step(std::vector<double>& u) {
        if (r_ == 0.0) return;
        for (int i = 0; i < n_; ++i) {
            const double ul = (i == 0) ? u[1] : u[i - 1], ur = (i == n_ - 1) ? u[n_ - 2] : u[i + 1];
            rhs_[i] = u[i] + 0.5 * r_ * (ul - 2 * u[i] + ur);
        }
        cp_[0] = c_[0] / b_[0]; dp_[0] = rhs_[0] / b_[0];
        for (int i = 1; i < n_; ++i) {
            const double m = b_[i] - a_[i] * cp_[i - 1];
            cp_[i] = c_[i] / m; dp_[i] = (rhs_[i] - a_[i] * dp_[i - 1]) / m;
        }
        u[n_ - 1] = dp_[n_ - 1];
        for (int i = n_ - 2; i >= 0; --i) u[i] = dp_[i] - cp_[i] * u[i + 1];
    }
private:
    int n_; double r_;
    std::vector<double> a_, b_, c_, cp_, dp_, rhs_;
};

class CaRD {
public:
    explicit CaRD(const CaPar& p, unsigned long seed = 1)
        : p_(p), dx_(1.0 / (p.Nx - 1)), C(p.Nx, p.C0), P(p.Nx, p.P0), H(p.Nx, p.H0),
          difC_(p.Nx, p.dC, p.dt, dx_), difP_(p.Nx, p.dP, p.dt, dx_), rng_(seed), Sx_(p.Nx),
          g_(std::max(1, p.nblock)) {
        for (int i = 0; i < p.Nx; ++i) { const double x = i * dx_; Sx_[i] = p.S0 * std::exp(-(x - p.x0) * (x - p.x0) / (p.sig * p.sig)); }
    }
    void step() { if (p_.kin == 1) step_csf(); else step_aims(); t_ += p_.dt; }
    double t() const { return t_; }
    double dx() const { return dx_; }
    const CaPar& par() const { return p_; }
    int block_of(int i) const { return std::min(p_.nblock - 1, i * p_.nblock / p_.Nx); }

private:
    void step_aims() {
        const double dt = p_.dt, decay = (p_.tau_s > 0) ? std::exp(-t_ / p_.tau_s) : 1.0;
        std::normal_distribution<double> N01(0, 1);
        const bool blocks = p_.nblock >= 1 && p_.sigH > 0;
        if (blocks) for (auto& g : g_) g = N01(rng_);
        const double nh = p_.sigH * (blocks ? std::sqrt(dt) : std::sqrt(dt / dx_));
        for (int i = 0; i < p_.Nx; ++i) {
            const double c = std::max(0.0, C[i]), q = std::max(0.0, P[i]), h = std::min(1.0, std::max(0.0, H[i]));
            const double s = Sx_[i] * decay;
            const double fC = p_.alpha * q / (1 + q) * c / (1 + c) * h - p_.beta * c * c / (p_.kS * p_.kS + c * c) - p_.mu * c;
            const double fP = p_.gamma * s / (1 + s) + p_.rho * c / (p_.kC + c) - p_.lambda * q;
            const double fH = (p_.kH * p_.kH / (p_.kH * p_.kH + c * c) - h) / p_.epsH;
            C[i] = std::max(0.0, c + dt * fC);
            P[i] = std::max(0.0, q + dt * fP);
            double hn = h + dt * fH;
            if (nh > 0) hn += nh * std::sqrt(std::max(0.0, h * (1 - h))) * (blocks ? g_[block_of(i)] : N01(rng_));
            H[i] = std::min(1.0, std::max(0.0, hn));
        }
        difC_.step(C); difP_.step(P);
    }
    void step_csf() {
        const double dt = p_.dt, sq = std::sqrt(dt);
        std::normal_distribution<double> N01(0, 1);
        if (p_.sigH > 0) for (auto& g : g_) g = N01(rng_);
        const double kA2 = p_.kA * p_.kA, kS2 = p_.kS * p_.kS, kH2 = p_.kH * p_.kH;
        const double kR = p_.kR > 0 ? p_.kR : p_.kH, kR2 = kR * kR, sprod = p_.gamma * p_.S / (1.0 + p_.S);
        for (int i = 0; i < p_.Nx; ++i) {
            double c = C[i], q = P[i], h = H[i];
            const double c2 = c * c;
            const double fCa = p_.Jin + p_.alpha * q / (p_.kP + q) * c2 / (kA2 + c2) * h - p_.beta * c2 / (kS2 + c2) - p_.mu * c;
            const double fP = sprod + p_.rho * c / (p_.kC + c) - p_.lambda * q;
            const double x = p_.gH * q / (p_.dH + q), fPr = 1.0 + x, fPq = 1.0 + p_.qoff * x;
            const double fC = 1.0 + p_.rC * c2 / (kR2 + c2), Q = kH2 / (kH2 + c2);
            const double fH = (fPr * fC * Q * (1.0 - h) - fPq * fC * (1.0 - Q) * h) / p_.epsH;
            c += dt * fCa; q += dt * fP; h += dt * fH;
            if (p_.sigH > 0) {
                const double hh = std::min(1.0, std::max(0.0, h));
                h += p_.sigH * std::sqrt(hh * (1.0 - hh)) * sq * g_[block_of(i)];
            }
            if (c < 0) c = -c;
            if (q < 0) q = -q;
            if (h < 0) h = -h;
            if (h > 1) h = 2.0 - h;
            C[i] = c; P[i] = q; H[i] = h;
        }
        difC_.step(C); difP_.step(P);
    }

    CaPar p_;
    double dx_;
public:
    std::vector<double> C, P, H;
private:
    CNDiffusion difC_, difP_;
    std::mt19937_64 rng_;
    std::vector<double> Sx_, g_;
    double t_ = 0.0;
};

}  // namespace cnd
