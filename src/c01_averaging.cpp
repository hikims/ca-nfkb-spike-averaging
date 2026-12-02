// c01_averaging.cpp -- Theorem 2 (counting / averaging): the cascade driven by Ca2+ spikes against the deterministic
// cascade with the constant input ubar = <S(kc C/(Kc+C))>_t, for
//   (a) traces of the author's Ca2+ model (results/ca_traces/, make traces): sigH = 0, 0.02, 0.05, 0.09
//   (b) optogenetic-like square-pulse protocols (Nikpour et al. 2025): 5 s pulses, regular 60 s, exponential (random)
//       60 s, gamma(k=4) 60 s, regular 120 s; C_on = 10, C_off = 0.02 (Ca model baseline)
// Revised on 2026-11-30:
//   * every run starts at the averaged equilibrium of its own train (no start-from-zero transient), burns in nb*tau seconds
//     and records exactly nr*tau seconds (segments are split at both window boundaries);
//   * the reference is replicate-matched: rel_r = <x>_r / x*(ubar_r) - 1 with ubar_r measured over the recorded window,
//     then mean and SE over replicates (no Jensen bias from averaging ubar first);
//   * for sigma > 0 every replicate has its own Brownian path, also for single-train inputs (reps noise realisations).
// Inputs shorter than the run are tiled (a finite-record test, see README); rate_per_h is counted on the whole train.
//
// Usage: ./c01_averaging [tau=10,60,300,1800] [sigma=0,0.01] [nb=40] [nr=80] [h=0.25] [reps=8] [threads=0]
// Output: results/c01_averaging.csv
//   input,tau,sigma,R,rec_s,rate_per_h,ubar,node,rel_mean,rel_se
#include <cstdio>
#include <thread>
#include <vector>
#include "cascade.hpp"
#include "cli.hpp"
#include "inputs.hpp"

using namespace cnd;

struct Input { std::string name; std::vector<std::vector<Segment>> trains; };

static std::vector<Segment> protocol(const std::string& kind, double period, std::mt19937_64& rng, double Ttot) {
    const double w = 5.0, Con = 10.0, Coff = 0.02;
    std::string fam = "periodic"; double cv = 0.0;
    if (kind == "random") { fam = "gamma"; cv = 1.0; }
    if (kind == "gamma4") { fam = "gamma"; cv = 0.5; }
    OffInterval off(fam, period - w, cv);   // mean pulse period = period
    std::vector<Segment> s; double t = 0;
    while (t < Ttot) { s.push_back({w, Con}); const double d = off.draw(rng); s.push_back({d, Coff}); t += w + d; }
    return s;
}

static double count_spikes(const std::vector<Segment>& s, double thr = 1.0) {
    int n = 0; double prev = s.empty() ? 0.0 : s.front().C;   // a train starting above threshold is not counted
    for (const auto& g : s) { if (g.C >= thr && prev < thr) ++n; prev = g.C; }
    return n;
}

int main(int argc, char** argv) {
    Args a(argc, argv);
    const auto taus = a.list("tau", {10, 60, 300, 1800});
    const auto sigmas = a.list("sigma", {0.0, 0.01});
    const double nb = a.pos("nb", 40), nr = a.pos("nr", 80), hmax = a.pos("h", 0.25);
    const long reps = a.integer("reps", 8);
    if (reps < 2) throw std::invalid_argument("reps must be >= 2");
    unsigned nthr = static_cast<unsigned>(a.integer("threads", 0));
    if (nthr == 0) nthr = std::max(1u, std::thread::hardware_concurrency());

    std::vector<Input> inputs;
    for (std::string s : {"0", "0.02", "0.05", "0.09"}) {
        Input in{"Ca_model_sigH" + s, {}};
        const long n = (s == "0") ? 1 : reps;
        for (long k = 1; k <= n; ++k) in.trains.push_back(read_ca_trace("results/ca_traces/sigH" + s + "_seed" + std::to_string(k) + ".csv"));
        inputs.push_back(in);
    }
    std::mt19937_64 rng(11);
    for (auto pr : std::vector<std::pair<std::string, double>>{{"regular", 60}, {"random", 60}, {"gamma4", 60}, {"regular", 120}}) {
        Input in{"pulse_" + pr.first + std::to_string(static_cast<int>(pr.second)), {}};
        const long n = (pr.first == "regular") ? 1 : reps;
        for (long k = 0; k < n; ++k) in.trains.push_back(protocol(pr.first, pr.second, rng, 4 * 3600.0));
        inputs.push_back(in);
    }

    FILE* fo = open_out("results/c01_averaging.csv");
    std::fprintf(fo, "input,tau,sigma,R,rec_s,rate_per_h,ubar,node,rel_mean,rel_se\n");
    for (double sigma : sigmas)
        for (double tau : taus) {
            CascadePar p; p.tau = tau; p.sigma = sigma;
            for (const auto& in : inputs) {
                const long NT = static_cast<long>(in.trains.size());
                // deterministic single-train inputs need only one run; noisy runs get reps Brownian paths
                const long R = (sigma == 0.0 && NT == 1) ? 1 : std::max(NT, reps);
                std::vector<std::array<double, NN>> rel(R);
                std::vector<double> ub(R), rate(R), recs(R);
                std::vector<std::thread> pool;
                for (unsigned th = 0; th < nthr; ++th)
                    pool.emplace_back([&, th]() {
                        for (long r = th; r < R; r += nthr) {
                            const auto& tr = in.trains[r % NT];
                            double Ttr = 0, Utr = 0;
                            for (const auto& g : tr) { Ttr += g.dur; Utr += p.u_of_C(g.C) * g.dur; }
                            rate[r] = count_spikes(tr) / Ttr * 3600.0;
                            const double t0 = nb * tau, t1 = t0 + nr * tau;
                            std::mt19937_64 g(1000003UL * (r + 1) + static_cast<unsigned long>(tau));
                            std::array<double, NN> x = averaged_state(p, Utr / Ttr), acc{};
                            double t = 0, Tacc = 0, uacc = 0;
                            std::size_t k = 0;
                            while (t < t1) {
                                const Segment& sg = tr[k]; k = (k + 1) % tr.size();
                                const double u = p.u_of_C(sg.C);
                                double left = sg.dur;
                                while (left > 0 && t < t1) {
                                    // stop exactly at the window start and end
                                    double piece = left;
                                    if (t < t0 && t + piece > t0) piece = t0 - t;
                                    if (t + piece > t1) piece = t1 - t;
                                    const bool rec = t >= t0;
                                    const int n = std::max(1, static_cast<int>(std::ceil(piece / hmax)));
                                    const double h = piece / n;
                                    for (int j = 0; j < n; ++j) {
                                        auto x0 = x;
                                        if (sigma > 0) em(p, x, u, h, g); else rk4(p, x, u, h);
                                        if (rec) for (int i = 0; i < NN; ++i) acc[i] += 0.5 * h * (x0[i] + x[i]);
                                    }
                                    if (rec) { Tacc += piece; uacc += u * piece; }
                                    t += piece; left -= piece;
                                }
                            }
                            ub[r] = uacc / Tacc; recs[r] = Tacc;
                            const auto xa = averaged_state(p, ub[r]);
                            for (int i = 0; i < NN; ++i) rel[r][i] = acc[i] / Tacc / xa[i] - 1.0;
                        }
                    });
                for (auto& th : pool) th.join();
                double ubm = 0, rm = 0, recm = 0;
                for (long r = 0; r < R; ++r) { ubm += ub[r] / R; rm += rate[r] / R; recm += recs[r] / R; }
                for (int i = 0; i < NN; ++i) {
                    double m = 0, m2 = 0;
                    for (const auto& v : rel) { m += v[i]; m2 += v[i] * v[i]; }
                    m /= R;
                    const double se = R > 1 ? std::sqrt(std::max(0.0, m2 / R - m * m) / (R - 1)) : NAN;  // NaN = not estimated
                    std::fprintf(fo, "%s,%g,%g,%ld,%.1f,%.3f,%.6g,%s,%.6g,%.3g\n", in.name.c_str(), tau, sigma, R, recm, rm, ubm,
                                 NODE_NAME[i], m, se);
                }
                std::fflush(fo);
            }
            std::printf("sigma=%g tau=%g done\n", sigma, tau);
        }
    std::fclose(fo);
    return 0;
}
