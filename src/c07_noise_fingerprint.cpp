// c07_noise_fingerprint.cpp -- two applications of the counting theorem to the author's Ca2+ model (CSF kinetics, well-mixed:
// rd_ca.hpp with K = 1 noise block, which is the CSF model itself).
// Revised 2026-11-30: the input mean ubar and the fluctuation intensity Du are MEASURED on the simulated traces. The earlier
// version reduced each train to square pulses of width W50 on a zero baseline; that misses the inter-spike baseline of
// u = S(C/(1+C)) (about one third of ubar) and overestimates Du by a factor of about 2.5.
//
// Measured per run (after burn-in), with cycles = intervals between successive spike onsets (C crossing 1 upwards):
//   rate r = 1/mean cycle [1/s],  ubar = time mean of u,  u_base = time mean of u while C < 0.5 (inter-spike level),
//   load per spike q = (ubar - u_base)/r,  ISI CV,
//   Du = [Var(R) + 2 sum_{k=1..5} Cov(R_n, R_{n+k})] / mean cycle,   R_n = integral over cycle n of (u - ubar) dt
//   (long-run variance of the cycle rewards truncated at lag 5; the lag-0 and lag-20 versions are written for sensitivity,
//    and Du_fixedload = (ubar - u_base)^2 Var(T)/mean cycle is the constant-baseline, fixed-load renewal formula).
//  (a) noise -> rate: along the receptor-noise sweep sigH the predicted output x*(ubar)(1 + c/tau) is split into
//        rate part        x*(u_base0 + q0 r(sigH))            (baseline and load frozen at their sigH = 0 values),
//        load part        x*(ubar(sigH)) minus the rate part  (spike shape and baseline change with the noise),
//        irregularity     first-order correction c_i/tau with the measured Du (theory.hpp, general (ubar, Du) form).
//  (b) inhibitor fingerprint: Ca-side inhibition = lower stimulus S (sigH fixed) moves the cascade along the curve
//      x*(ubar(S)); NF-kB-side inhibition = extra deactivation input of NEMO_IKK at S = 1 leaves ubar and CaS unchanged.
//
// Usage: ./c07_noise_fingerprint [tau=60,300] [sigH=0,0.01,...,0.12] [S=0.4,...,1.6] [sigH_S=0.03] [ikk=0,0.05,0.1,0.2,0.3,0.5,0.8]
//                                [T=400000] [burn=3000] [threads=0] [seed=1]
// Output: results/c07_ca_stats.csv       sweep,value,rate_per_h,mean_isi_s,cv,ubar,u_base,q,Du,Du_lag0,Du_lag20,Du_fixedload,Du_renewal0
//         results/c07_noise_to_rate.csv  sigH,cv,rate_per_h,tau,node,name,x_rate,x_avg,rel_first,x_total
//         results/c07_fingerprint.csv    side,level,tau,ubar,node,name,x
#include <cstdio>
#include <thread>
#include <vector>
#include "cascade.hpp"
#include "cli.hpp"
#include "inputs.hpp"
#include "rd_ca.hpp"
#include "theory.hpp"

using namespace cnd;

struct CaStat { double value, rate, misi, cv, ubar, ubase, q, Du, Du0, Du_lag0, Du_lag20, Du_fixed; };

static CaStat run_ca(double sigH, double Sstim, double T, double burn, unsigned long seed) {
    CaPar p = csf_ref();
    p.sigH = sigH; p.S = Sstim; p.P0 = p.gamma * p.S / (1.0 + p.S) / p.lambda; p.Nx = 4; p.nblock = 1;
    CaRD m(p, seed);
    CascadePar cp;
    for (long k = 0; k < static_cast<long>(burn / p.dt); ++k) m.step();
    const long n = static_cast<long>(T / p.dt);
    const double dts = p.dt * T_CA;
    std::vector<double> cycU, cycT;       // per-cycle integral of u and length (s)
    double su = 0, sbase = 0, tbase = 0, accU = 0, accT = 0;
    bool armed = true, started = false;
    for (long k = 0; k < n; ++k) {
        m.step();
        const double c = m.C[0], u = cp.u_of_C(c);
        su += u;
        if (c < 0.5) { sbase += u; tbase += 1; armed = true; }
        if (armed && c >= 1.0) {          // spike onset: close the running cycle
            if (started) { cycU.push_back(accU); cycT.push_back(accT); }
            started = true; accU = 0; accT = 0; armed = false;
        }
        if (started) { accU += u * dts; accT += dts; }
    }
    CaStat s{};
    const double ub = su / n;
    const std::size_t N = cycT.size();
    double mT = 0, mR = 0;
    std::vector<double> R(N);
    for (std::size_t i = 0; i < N; ++i) { mT += cycT[i] / N; R[i] = cycU[i] - ub * cycT[i]; mR += R[i] / N; }
    double vT = 0, vR = 0;
    for (std::size_t i = 0; i < N; ++i) { vT += (cycT[i] - mT) * (cycT[i] - mT) / N; vR += (R[i] - mR) * (R[i] - mR) / N; }
    double cov = 0, cov20 = 0;
    for (int kk = 1; kk <= 20 && static_cast<std::size_t>(kk) < N; ++kk) {
        double ck = 0;
        for (std::size_t i = 0; i + kk < N; ++i) ck += (R[i] - mR) * (R[i + kk] - mR);
        if (kk <= 5) cov += ck / (N - kk);
        cov20 += ck / (N - kk);
    }
    s.rate = 1.0 / mT; s.misi = mT; s.cv = std::sqrt(vT) / mT; s.ubar = ub;
    s.ubase = tbase > 0 ? sbase / tbase : 0.0;
    s.q = (ub - s.ubase) * mT;
    s.Du = (vR + 2 * cov) / mT;           // truncated at lag 5 (not clamped; a negative value would be reported as such)
    s.Du_lag0 = vR / mT;                  // lag-0 term only (independent cycle rewards)
    s.Du_lag20 = (vR + 2 * cov20) / mT;   // truncation at lag 20, sensitivity of the cut-off
    s.Du_fixed = (ub - s.ubase) * (ub - s.ubase) * vT / mT;   // constant baseline + fixed load per cycle (renewal)
    s.Du0 = ub * ub * vT / mT;            // zero-baseline square-pulse formula, for comparison only
    return s;
}

int main(int argc, char** argv) {
    Args a(argc, argv);
    const auto taus = a.list("tau", {60, 300});
    const auto sigs = a.list("sigH", {0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12});
    const auto Ss = a.list("S", {0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6});
    const double sigS = a.num("sigH_S", 0.03), T = a.pos("T", 400000), burn = a.num("burn", 3000);
    const auto ikks = a.list("ikk", {0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8});
    unsigned nthr = static_cast<unsigned>(a.integer("threads", 0));
    if (nthr == 0) nthr = std::max(1u, std::thread::hardware_concurrency());
    const unsigned long seed = static_cast<unsigned long>(a.integer("seed", 1));

    std::vector<CaStat> st(sigs.size() + Ss.size());
    std::vector<std::thread> pool;
    for (unsigned th = 0; th < nthr; ++th)
        pool.emplace_back([&, th]() {
            for (std::size_t k = th; k < st.size(); k += nthr) {
                if (k < sigs.size()) { st[k] = run_ca(sigs[k], 1.0, T, burn, seed + k); st[k].value = sigs[k]; }
                else { const std::size_t j = k - sigs.size(); st[k] = run_ca(sigS, Ss[j], T, burn, seed + 100 + j); st[k].value = Ss[j]; }
            }
        });
    for (auto& t : pool) t.join();

    FILE* fc = open_out("results/c07_ca_stats.csv");
    std::fprintf(fc, "sweep,value,rate_per_h,mean_isi_s,cv,ubar,u_base,q,Du,Du_lag0,Du_lag20,Du_fixedload,Du_renewal0\n");
    for (std::size_t k = 0; k < st.size(); ++k)
        std::fprintf(fc, "%s,%g,%.3f,%.4f,%.4f,%.6f,%.6f,%.5f,%.6g,%.6g,%.6g,%.6g,%.6g\n", k < sigs.size() ? "sigH" : "S", st[k].value,
                     3600 * st[k].rate, st[k].misi, st[k].cv, st[k].ubar, st[k].ubase, st[k].q, st[k].Du, st[k].Du_lag0, st[k].Du_lag20,
                     st[k].Du_fixed, st[k].Du0);
    std::fclose(fc);

    FILE* fa = open_out("results/c07_noise_to_rate.csv");
    std::fprintf(fa, "sigH,cv,rate_per_h,tau,node,name,x_rate,x_avg,rel_first,x_total\n");
    std::size_t k0 = sigs.size();
    for (std::size_t k = 0; k < sigs.size(); ++k) if (sigs[k] == 0.0) k0 = k;
    if (k0 == sigs.size()) throw std::invalid_argument("the sigH list must contain 0 (reference of the rate/load split)");
    const CaStat& s0 = st[k0];
    for (std::size_t k = 0; k < sigs.size(); ++k)
        for (double tau : taus) {
            CascadePar p; p.tau = tau;
            const auto xr = averaged_state(p, s0.ubase + s0.q * st[k].rate);
            const auto xa = averaged_state(p, st[k].ubar);
            const auto rel = downstream_first_order_general(p, st[k].ubar, std::max(0.0, st[k].Du));
            for (int i = 0; i < NN; ++i)
                std::fprintf(fa, "%g,%.4f,%.3f,%g,%d,%s,%.8g,%.8g,%.6g,%.8g\n", st[k].value, st[k].cv, 3600 * st[k].rate, tau, i,
                             NODE_NAME[i], xr[i], xa[i], rel[i], xa[i] * (1 + rel[i]));
        }
    std::fclose(fa);

    FILE* fb = open_out("results/c07_fingerprint.csv");
    std::fprintf(fb, "side,level,tau,ubar,node,name,x\n");
    std::size_t kref = sigs.size();
    for (std::size_t j = 0; j < Ss.size(); ++j) if (std::fabs(Ss[j] - 1.0) < 1e-9) kref = sigs.size() + j;
    if (kref == sigs.size()) throw std::invalid_argument("the S list must contain 1 (reference of the fingerprint)");
    for (double tau : taus) {
        for (std::size_t j = 0; j < Ss.size(); ++j) {
            const CaStat& s = st[sigs.size() + j];
            CascadePar p; p.tau = tau;
            const auto rel = downstream_first_order_general(p, s.ubar, std::max(0.0, s.Du));
            const auto x = averaged_state(p, s.ubar);
            for (int i = 0; i < NN; ++i) std::fprintf(fb, "Ca_stimulus,%g,%g,%.6f,%d,%s,%.8g\n", s.value, tau, s.ubar, i, NODE_NAME[i], x[i] * (1 + rel[i]));
        }
        for (double kk : ikks) {
            const CaStat& s = st[kref];
            CascadePar p; p.tau = tau; p.inhib_ikk = kk;
            const auto rel = downstream_first_order_general(p, s.ubar, std::max(0.0, s.Du));
            const auto x = averaged_state(p, s.ubar);
            for (int i = 0; i < NN; ++i) std::fprintf(fb, "NFkB_IKK,%g,%g,%.6f,%d,%s,%.8g\n", kk, tau, s.ubar, i, NODE_NAME[i], x[i] * (1 + rel[i]));
        }
    }
    std::fclose(fb);
    std::printf("wrote results/c07_ca_stats.csv results/c07_noise_to_rate.csv results/c07_fingerprint.csv\n");
    return 0;
}
