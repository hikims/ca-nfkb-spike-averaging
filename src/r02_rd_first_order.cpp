// r02_rd_first_order.cpp -- controlled test of the spatial first-order correction (theory/proof_rd.tex, Proposition;
// rd_theory.hpp): reaction-diffusion decoder (sigma = 0) driven by K independent fresh renewal square-pulse trains, one per
// block (block-constant input field, all blocks with the same statistics). For every (tau, d) the time average of every node
// at every grid point is compared with x*_i (1 + c_i(z)/(tau x*_i)).
// Input per block: pulses of height u_p = S(C_on/(1+C_on)) and width w, off-intervals i.i.d. (family, mean mu, cv); within a
// time step the input of a block is the exact step average of its pulse train (the load is preserved).
// Estimands per replicate (relative to the averaged state, which is uniform here):
//   dom_i = domain average of <x_i>(z)/x*_i - 1,   nuc_i = the same over the nucleus |z - zN| <= wN.
// Control variate for both: dom_0 (node 0, whose exact mean is Lemma 1), cross-fitted, replicate-bootstrap SE.
//
// Usage: ./r02_rd_first_order [tau=60,120,300] [d=0,1e-3,1e-2,1e-1] [K=20] [Nd=101] [fam=gamma] [cv=1] [mu=55] [w=5] [Con=10]
//                             [reps=16] [ncyc=30000] [h=1] [burn=20] [zN=0.52] [wN=0.1] [nboot=1000] [threads=0] [seed=5] [tag=]
// Output: results/rd/r02_first_order.csv
//           tau,d,K,node,name,ode,pred_dom,dom_raw,dom_raw_se,dom_cv,dom_cv_se,pred_nuc,nuc_raw,nuc_raw_se,nuc_cv,nuc_cv_se,pred_tauvar,tauvar_sim,tauvar_se
//           (ode = well-mixed prediction c_i/(tau x*_i); tauvar = domain average of tau * temporal variance of x_i(z))
//         results/rd/r02_profile.csv   tau,d,z,node,pred,sim,se      (nodes 1 and 4)
//         results/rd/r02_theory_curve.csv  d,K,node,name,crel_dom,tauvar_dom   (tau * relative correction, any tau; fine d grid)
#include <cstdio>
#include <sys/stat.h>
#include <thread>
#include <vector>
#include "cascade.hpp"
#include "cli.hpp"
#include "inputs.hpp"
#include "rd_cascade.hpp"
#include "rd_theory.hpp"
#include "stats.hpp"
#include "theory.hpp"

using namespace cnd;

struct RepOut { std::vector<std::array<double, NN>> mean, var; };

static RepOut run_rep(const CascadePar& p, double d, int Nd, int K, const OffInterval& off, double w, double up, long ncyc,
                      double h, double burn, unsigned long seed) {
    const double m = w + off.mu(), ub = up * w / m;
    RDDecoder dec(p, d, Nd);
    std::vector<std::array<double, NN>> x0(Nd, averaged_state(p, ub));
    dec.init(x0);
    std::vector<std::mt19937_64> rng;
    for (int k = 0; k < K; ++k) rng.emplace_back(seed * 7919UL + 104729UL * k + 13UL);
    std::vector<char> on(K, 0);
    std::vector<double> left(K), uk(K), u(Nd);
    std::uniform_real_distribution<double> U01(0.0, 1.0);
    for (int k = 0; k < K; ++k) left[k] = U01(rng[k]) * m;        // random initial phase (off)
    std::vector<int> blk(Nd);
    for (int j = 0; j < Nd; ++j) blk[j] = rd_block(j, Nd, K);
    const long nb = std::lround(burn * p.tau / h), nrec = std::lround(ncyc * m / h);
    RepOut out; out.mean.assign(Nd, {}); out.var.assign(Nd, {});
    std::vector<std::array<double, NN>> s2(Nd);
    for (auto& v : s2) v.fill(0.0);
    for (long s = 0; s < nb + nrec; ++s) {
        for (int k = 0; k < K; ++k) {
            double rem = h, frac = 0.0;
            while (rem > 0) {
                const double take = std::min(rem, left[k]);
                if (on[k]) frac += take;
                left[k] -= take; rem -= take;
                if (left[k] <= 0) { on[k] = !on[k]; left[k] = on[k] ? w : off.draw(rng[k]); }
            }
            uk[k] = up * frac / h;
        }
        for (int j = 0; j < Nd; ++j) u[j] = uk[blk[j]];
        dec.step(u, h);
        if (s >= nb)
            for (int j = 0; j < Nd; ++j)
                for (int i = 0; i < NN; ++i) { const double v = dec.x[j][i]; out.mean[j][i] += v; s2[j][i] += v * v; }
    }
    for (int j = 0; j < Nd; ++j)
        for (int i = 0; i < NN; ++i) {
            out.mean[j][i] /= nrec;
            out.var[j][i] = s2[j][i] / nrec - out.mean[j][i] * out.mean[j][i];
        }
    return out;
}

int main(int argc, char** argv) {
    Args a(argc, argv);
    const auto taus = a.list("tau", {60, 120, 300});
    const auto ds = a.list("d", {0, 1e-3, 1e-2, 1e-1});
    const int K = static_cast<int>(a.integer("K", 20)), Nd = static_cast<int>(a.integer("Nd", 101));
    const std::string fam = a.str("fam", "gamma");
    const double cv = a.num("cv", 1.0), mu = a.pos("mu", 55.0), w = a.pos("w", 5.0), Con = a.pos("Con", 10.0);
    const long reps = a.integer("reps", 16), ncyc = a.integer("ncyc", 30000), nboot = a.integer("nboot", 1000);
    const double h = a.pos("h", 1.0), burn = a.num("burn", 20.0), zN = a.num("zN", 0.52), wN = a.pos("wN", 0.1);
    unsigned nthr = static_cast<unsigned>(a.integer("threads", 0));
    if (nthr == 0) nthr = std::max(1u, std::thread::hardware_concurrency());
    const unsigned long seed0 = static_cast<unsigned long>(a.integer("seed", 5));
    if (reps < 4 || K < 1 || Nd < 3) throw std::invalid_argument("reps >= 4, K >= 1, Nd >= 3");
    const std::string tag = a.str("tag", "");      // file suffix (e.g. tag=_h05 for a refinement run)
    mkdir("results/rd", 0755);

    CascadePar p0;
    const double up = p0.u_of_C(Con), m = w + mu, ub = up * w / m, Du = ub * ub * cv * cv * mu * mu / m, s0 = S(p0.D(0));
    const OffInterval off(fam, mu, cv);
    std::vector<double> wz(Nd, 1.0);
    wz[0] = wz[Nd - 1] = 0.5;
    std::vector<int> nuc;
    for (int j = 0; j < Nd; ++j) if (std::fabs(static_cast<double>(j) / (Nd - 1) - zN) <= wN + 1e-12) nuc.push_back(j);

    FILE* fo = open_out("results/rd/r02_first_order" + tag + ".csv");
    std::fprintf(fo, "tau,d,K,node,name,ode,pred_dom,dom_raw,dom_raw_se,dom_cv,dom_cv_se,pred_nuc,nuc_raw,nuc_raw_se,nuc_cv,nuc_cv_se,pred_tauvar,tauvar_sim,tauvar_se\n");
    FILE* fp = open_out("results/rd/r02_profile" + tag + ".csv");
    std::fprintf(fp, "tau,d,z,node,pred,sim,se\n");
    FILE* fm = open_out("results/rd/r02_first_order" + tag + ".meta");
    for (int k = 0; k < argc; ++k) std::fprintf(fm, "%s%s", argv[k], k + 1 < argc ? " " : "\n");
    std::fprintf(fm, "settings: K=%d Nd=%d fam=%s cv=%g mu=%g w=%g Con=%g reps=%ld ncyc=%ld h=%g burn=%g zN=%g wN=%g nboot=%ld seed=%lu; ub=%.6f Du=%.6f\n",
                 K, Nd, fam.c_str(), cv, mu, w, Con, reps, ncyc, h, burn, zN, wN, nboot, seed0, ub, Du);
    std::fclose(fm);

    for (double tau : taus) {
        CascadePar p; p.tau = tau;
        const auto xs = averaged_state(p, ub);
        const auto ode = downstream_first_order_general(p, ub, Du);
        const double E0 = lemma1_mean(up, s0, tau, w, mu, laplace(fam, mu, cv, s0 / tau)) / xs[0] - 1.0;
        for (double d : ds) {
            const auto th = rd_first_order(p, d, Nd, K, ub, Du);
            std::vector<RepOut> R(reps);
            std::vector<std::thread> pool;
            for (unsigned t = 0; t < nthr; ++t)
                pool.emplace_back([&, t]() {
                    for (long r = t; r < reps; r += nthr)
                        R[r] = run_rep(p, d, Nd, K, off, w, up, ncyc, h, burn, seed0 * 1000003UL + 7919UL * r + static_cast<unsigned long>(tau));
                });
            for (auto& t : pool) t.join();
            std::vector<double> Z(reps);
            auto domavg = [&](long r, int i) { double s = 0; for (int j = 0; j < Nd; ++j) s += wz[j] * (R[r].mean[j][i] / xs[i] - 1.0); return s / (Nd - 1); };
            for (long r = 0; r < reps; ++r) Z[r] = domavg(r, 0);
            for (int i = 0; i < NN; ++i) {
                std::vector<double> Yd(reps), Yn(reps), V(reps);
                double pn = 0;
                for (int j : nuc) pn += th.rel[j][i] / nuc.size();
                for (long r = 0; r < reps; ++r) {
                    Yd[r] = domavg(r, i);
                    double sn = 0, sv = 0;
                    for (int j : nuc) sn += (R[r].mean[j][i] / xs[i] - 1.0) / nuc.size();
                    for (int j = 0; j < Nd; ++j) sv += wz[j] * R[r].var[j][i];
                    Yn[r] = sn; V[r] = tau * sv / (Nd - 1);
                }
                const auto rd_ = mean_se(Yd), rn = mean_se(Yn), rv = mean_se(V);
                const auto cd = cv_boot(Yd, Z, E0, nboot, seed0 + 31UL * i), cn = cv_boot(Yn, Z, E0, nboot, seed0 + 37UL * i);
                std::fprintf(fo, "%g,%g,%d,%d,%s,%.6g,%.6g,%.6g,%.3g,%.6g,%.3g,%.6g,%.6g,%.3g,%.6g,%.3g,%.6g,%.6g,%.3g\n", tau, d, K, i,
                             NODE_NAME[i], ode[i], th.rel_mean[i], rd_.first, rd_.second, cd.first, cd.second, pn, rn.first, rn.second,
                             cn.first, cn.second, th.tauvar_mean[i], rv.first, rv.second);
            }
            for (int i : {1, 4})
                for (int j = 0; j < Nd; ++j) {
                    std::vector<double> y(reps);
                    for (long r = 0; r < reps; ++r) y[r] = R[r].mean[j][i] / xs[i] - 1.0;
                    const auto ms = mean_se(y);
                    std::fprintf(fp, "%g,%g,%.4f,%d,%.6g,%.6g,%.3g\n", tau, d, static_cast<double>(j) / (Nd - 1), i, th.rel[j][i], ms.first, ms.second);
                }
            std::fflush(fo); std::fflush(fp);
            std::printf("tau=%g d=%g done\n", tau, d); std::fflush(stdout);
        }
    }
    std::fclose(fo); std::fclose(fp);

    FILE* fc = open_out("results/rd/r02_theory_curve" + tag + ".csv");
    std::fprintf(fc, "d,K,node,name,crel_dom,tauvar_dom\n");
    CascadePar p1; p1.tau = 1.0;    // tau * relative correction
    for (int kk : {1, 5, 20, 50}) {
        if (kk > Nd / 2) continue;
        for (int e = 0; e <= 28; ++e) {
            const double d = (e == 0) ? 0.0 : std::pow(10.0, -6.0 + 0.25 * (e - 1));
            const auto th = rd_first_order(p1, d, Nd, kk, ub, Du);
            for (int i = 0; i < NN; ++i) std::fprintf(fc, "%g,%d,%d,%s,%.8g,%.8g\n", d, kk, i, NODE_NAME[i], th.rel_mean[i], th.tauvar_mean[i]);
        }
    }
    std::fclose(fc);
    std::printf("wrote results/rd/r02_first_order%s.csv, r02_profile%s.csv, r02_theory_curve%s.csv\n", tag.c_str(), tag.c_str(), tag.c_str());
    return 0;
}
