// c15_ca_autocov.cpp -- decay of the autocovariance of the transformed input u(t) = S(C/(1+C)) of the well-mixed Ca2+ model
// (rd_ca.hpp with K = 1 noise block, the CSF model; same set-up as c07_noise_fingerprint.cpp).
//
// Purpose: Theorem 2(b) assumes a stationary, strongly mixing input. Mixing cannot be tested on a simulated trace, but it implies
// that the autocovariance C_u(t) = Cov(u(0), u(t)) decays and is integrable. This program measures C_u for several amplitudes of
// the receptor noise and reports how fast its envelope decays and how the running integral
//     Du(L) = int_{-L}^{L} C_u(t) dt
// settles. It is a check of a necessary consequence of the assumption, not of the assumption itself.
//
// For every noise amplitude sigH and every replicate (independent seed): the trace of u is sampled every `stride` steps after a
// burn-in; C_u is the biased sample autocovariance (divisor N) up to the lag `lagmax`; the cycle statistics (mean interval, CV)
// are those of the spike onsets (C crossing 1 upwards after C < 0.5), as in c07.
// Decay, measured on the replicate-mean normalized autocovariance r(t) = C_u(t)/C_u(0):
//   last_005_s, last_002_s  the largest lag at which |r| is still 0.05 or 0.02 (the lag after which |r| stays below that level);
//   tail_max, tail_se       the largest |r| at lags of 300 s and more and the median standard error there (sampling floor);
//   envelope                one extremum per lobe (a lobe is a run of lags on which r keeps its sign): the largest |r| of every
//                           lobe that begins after half a mean interval, up to the first lobe whose extremum falls below `floor`
//                           standard errors, is fitted by least squares, ln|r| = a - t/t_c, when there are at least three lobes;
//                           t_c is given in seconds and in mean intervals (nan when the oscillation is damped too fast to fit).
//                           The fit is descriptive: it is not used in any other calculation.
//
// Usage: ./c15_ca_autocov [sigH=0.03,0.05,0.09,0.12] [S=1] [T=400000] [burn=3000] [reps=8] [stride=100] [lagmax=1500]
//                         [floor=3] [threads=0] [seed=1]
//        T and burn are in Ca2+ model time units (1 unit = T_CA s), lagmax in seconds.
// Output: results/c15_ca_autocov.csv          sigH,lag_s,acf,acf_se,Du_running,Du_running_se
//         results/c15_ca_autocov_summary.csv  sigH,mean_isi_s,cv,ubar,var_u,last_005_s,last_002_s,tail_max,tail_se,decay_time_s,
//                                             decay_time_isi,fit_points,fit_from_s,fit_to_s,Du_100s,Du_300s,Du_lagmax,Du_lagmax_se
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <thread>
#include <vector>
#include "cascade.hpp"
#include "cli.hpp"
#include "inputs.hpp"
#include "rd_ca.hpp"

using namespace cnd;

struct Run {
    double misi = 0, cv = 0, ubar = 0, var = 0;
    std::vector<double> acf;    // C_u(k h)/C_u(0), k = 0..K
    std::vector<double> Du;     // running integral int_{-kh}^{kh} C_u dt (trapezoidal rule)
};

static Run run_one(double sigH, double Sstim, double T, double burn, int stride, int K, unsigned long seed) {
    CaPar p = csf_ref();
    p.sigH = sigH; p.S = Sstim; p.P0 = p.gamma * p.S / (1.0 + p.S) / p.lambda; p.Nx = 4; p.nblock = 1;
    CaRD m(p, seed);
    CascadePar cp;
    for (long k = 0; k < static_cast<long>(burn / p.dt); ++k) m.step();
    const long n = static_cast<long>(T / p.dt);
    const double dts = p.dt * T_CA, h = stride * dts;
    std::vector<double> u;
    u.reserve(static_cast<std::size_t>(n / stride) + 1);
    std::vector<double> cyc;
    double acc = 0;
    bool armed = true, started = false;
    for (long k = 0; k < n; ++k) {
        m.step();
        const double c = m.C[0];
        if (k % stride == 0) u.push_back(cp.u_of_C(c));
        if (c < 0.5) armed = true;
        if (armed && c >= 1.0) {
            if (started) cyc.push_back(acc);
            started = true; acc = 0; armed = false;
        }
        if (started) acc += dts;
    }
    Run r;
    const std::size_t N = u.size();
    if (N <= static_cast<std::size_t>(K) || cyc.size() < 10) throw std::runtime_error("record too short for the requested lag");
    double mT = 0, vT = 0, mu = 0;
    for (double t : cyc) mT += t / cyc.size();
    for (double t : cyc) vT += (t - mT) * (t - mT) / cyc.size();
    for (double v : u) mu += v / N;
    for (double& v : u) v -= mu;
    r.misi = mT; r.cv = std::sqrt(vT) / mT; r.ubar = mu;
    std::vector<double> C(K + 1, 0.0);
    for (int k = 0; k <= K; ++k) {
        double s = 0;
        for (std::size_t i = 0; i + k < N; ++i) s += u[i] * u[i + k];
        C[k] = s / N;
    }
    r.var = C[0];
    r.acf.resize(K + 1); r.Du.resize(K + 1);
    double run = 0;                                    // int_0^{kh} C_u dt by the trapezoidal rule
    for (int k = 0; k <= K; ++k) {
        if (k > 0) run += 0.5 * h * (C[k - 1] + C[k]);
        r.acf[k] = C[k] / C[0];
        r.Du[k] = 2 * run;
    }
    return r;
}

int main(int argc, char** argv) {
    Args a(argc, argv);
    const auto sigs = a.poslist("sigH", {0.03, 0.05, 0.09, 0.12});
    const double Sstim = a.pos("S", 1.0), T = a.pos("T", 400000), burn = a.num("burn", 3000), lagmax = a.pos("lagmax", 1500);
    const double flo = a.pos("floor", 3.0);
    const int reps = static_cast<int>(a.integer("reps", 8)), stride = static_cast<int>(a.integer("stride", 100));
    if (reps < 2 || stride < 1) throw std::invalid_argument("reps >= 2 and stride >= 1 are required");
    unsigned nthr = static_cast<unsigned>(a.integer("threads", 0));
    if (nthr == 0) nthr = std::max(1u, std::thread::hardware_concurrency());
    const unsigned long seed = static_cast<unsigned long>(a.integer("seed", 1));
    const double h = stride * csf_ref().dt * T_CA;
    const int K = static_cast<int>(lagmax / h);

    const std::size_t nrun = sigs.size() * reps;
    std::vector<Run> R(nrun);
    std::vector<std::thread> pool;
    for (unsigned th = 0; th < nthr; ++th)
        pool.emplace_back([&, th]() {
            for (std::size_t j = th; j < nrun; j += nthr)
                R[j] = run_one(sigs[j / reps], Sstim, T, burn, stride, K, seed + 1000 * (j / reps) + j % reps);
        });
    for (auto& t : pool) t.join();

    FILE* fa = open_out("results/c15_ca_autocov.csv");
    FILE* fs = open_out("results/c15_ca_autocov_summary.csv");
    std::fprintf(fa, "sigH,lag_s,acf,acf_se,Du_running,Du_running_se\n");
    std::fprintf(fs, "sigH,mean_isi_s,cv,ubar,var_u,last_005_s,last_002_s,tail_max,tail_se,decay_time_s,decay_time_isi,fit_points,fit_from_s,fit_to_s,Du_100s,Du_300s,Du_lagmax,Du_lagmax_se\n");
    for (std::size_t s = 0; s < sigs.size(); ++s) {
        std::vector<double> m(K + 1, 0.0), se(K + 1, 0.0), md(K + 1, 0.0), sd(K + 1, 0.0);
        double misi = 0, cv = 0, ub = 0, var = 0;
        for (int q = 0; q < reps; ++q) {
            const Run& r = R[s * reps + q];
            misi += r.misi / reps; cv += r.cv / reps; ub += r.ubar / reps; var += r.var / reps;
            for (int k = 0; k <= K; ++k) { m[k] += r.acf[k] / reps; md[k] += r.Du[k] / reps; }
        }
        for (int q = 0; q < reps; ++q) {
            const Run& r = R[s * reps + q];
            for (int k = 0; k <= K; ++k) {
                se[k] += (r.acf[k] - m[k]) * (r.acf[k] - m[k]);
                sd[k] += (r.Du[k] - md[k]) * (r.Du[k] - md[k]);
            }
        }
        for (int k = 0; k <= K; ++k) {
            se[k] = std::sqrt(se[k] / (reps - 1) / reps);
            sd[k] = std::sqrt(sd[k] / (reps - 1) / reps);
            std::fprintf(fa, "%g,%.4f,%.6g,%.3g,%.6g,%.3g\n", sigs[s], k * h, m[k], se[k], md[k], sd[k]);
        }
        // last lags at which |acf| reaches 0.05 and 0.02; sampling floor at lags of 300 s and more
        double last05 = 0, last02 = 0, tail_max = 0;
        std::vector<double> tail_se;
        for (int k = 0; k <= K; ++k) {
            const double v = std::fabs(m[k]);
            if (v >= 0.05) last05 = k * h;
            if (v >= 0.02) last02 = k * h;
            if (k * h >= 300.0) { tail_max = std::max(tail_max, v); tail_se.push_back(se[k]); }
        }
        double tse = std::nan("");
        if (!tail_se.empty()) { std::nth_element(tail_se.begin(), tail_se.begin() + tail_se.size() / 2, tail_se.end()); tse = tail_se[tail_se.size() / 2]; }
        // envelope: one extremum per lobe (run of lags with the same sign), lobes that begin after half a mean interval
        double sx = 0, sy = 0, sxx = 0, sxy = 0, t_from = 0, t_to = 0;
        int np = 0;
        int k = std::max(1, static_cast<int>(0.5 * misi / h));
        while (k < K && (m[k] > 0) == (m[k - 1] > 0)) ++k;          // go to the beginning of the next lobe
        while (k < K) {
            int kbest = k, kend = k;
            while (kend < K && (m[kend] > 0) == (m[k] > 0)) { if (std::fabs(m[kend]) > std::fabs(m[kbest])) kbest = kend; ++kend; }
            if (kend >= K) break;                                    // lobe cut by the end of the window
            const double v = std::fabs(m[kbest]);
            if (v < flo * se[kbest]) break;
            const double t = kbest * h, y = std::log(v);
            if (np == 0) t_from = t;
            t_to = t;
            sx += t; sy += y; sxx += t * t; sxy += t * y; ++np;
            k = kend;
        }
        double tc = std::nan("");
        if (np >= 3) { const double slope = (np * sxy - sx * sy) / (np * sxx - sx * sx); if (slope < 0) tc = -1.0 / slope; }
        const int k100 = std::min(K, static_cast<int>(100.0 / h)), k300 = std::min(K, static_cast<int>(300.0 / h));
        std::fprintf(fs, "%g,%.3f,%.4f,%.6f,%.6g,%.1f,%.1f,%.4f,%.4f,%.2f,%.3f,%d,%.1f,%.1f,%.6g,%.6g,%.6g,%.3g\n", sigs[s], misi, cv, ub, var,
                     last05, last02, tail_max, tse, tc, tc / misi, np, t_from, t_to, md[k100], md[k300], md[K], sd[K]);
        std::printf("sigH=%g  mean ISI %.1f s  CV %.3f  |r|<0.05 after %.0f s, <0.02 after %.0f s; tail max %.4f (se %.4f); envelope %.1f s (%.2f intervals, %d lobes, %.0f-%.0f s)  Du(300 s) %.4g  Du(%g s) %.4g +- %.2g\n",
                    sigs[s], misi, cv, last05, last02, tail_max, tse, tc, tc / misi, np, t_from, t_to, md[k300], lagmax, md[K], sd[K]);
    }
    std::fclose(fa); std::fclose(fs);
    std::printf("wrote results/c15_ca_autocov.csv results/c15_ca_autocov_summary.csv\n");
    return 0;
}
