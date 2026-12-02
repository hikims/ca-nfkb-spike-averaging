// c10_matched_load.cpp -- matched-load test of the first-order theory: at O(1/tau) the response of every node should
// depend on the pulse train only through (ubar, Du) (theory.hpp::downstream_first_order_general, proof_downstream.tex).
//
// Deterministic cascade (sigma = 0, RK4) driven by a renewal train. Cycle n = pulse (waveform of duration w_s <= cmin,
// load q = int (u - u_off) dt) followed by an off interval at u_off. Cycle length C_n = cmin + G_n, G_n i.i.d. from
// `family` with mean m - cmin and standard deviation sigT (OffInterval(family, m - cmin, sigT/(m - cmin)); sigT = 0 is
// periodic); the off interval is C_n - w_s. Theory:
//   <x_i> = x*_i(ubar) (1 + pred_i) + O(tau^-3/2),   ubar = u_off + q/m,   Du = (ubar - u_off)^2 sigT^2 / m.
// Waveforms (all with load exactly q; q0 = (10/21)*5 s is the reference load of c03):
//   square    height q/5 for 5 s              wide      height q/10 for 10 s
//   triangle  symmetric, base 10 s, peak q/5  expdecay  a exp(-t/3) on [0,15) s, a = q/(3 (1 - exp(-5)))
// Inside a pulse the step is ws/ceil(ws/hpulse) and the constant input of a step is the exact average of the waveform
// over the step (load preserved to rounding); off intervals use steps <= hoff. Time averages: trapezoid in time (as in
// c03) over ncyc cycles after a burn-in of burn*tau seconds (whole cycles), start = averaged_state(p, ubar).
// Conditions (column cond):
//   A   waveform test: m = 60, u_off = 0, q = q0, gamma, sigT = 0, 27.5, 55, four waveforms
//   B   skewness test: m = 60, u_off = 0, q = q0, square, sigT = 55, gamma | invgauss | lognormal
//       (the gamma row is the A/square/55 run, not recomputed)
//   C   baseline test: m = 60, gamma, square on u_off = 0.02 with q = (q0/60 - 0.02) 60 (same ubar as A), sigT = 27.5, 55
//   D1  rate test: m = 120, gamma, wide (10 s, height q0/5, load 2 q0: same ubar as A), sigT = 110
//   D2  rate test: m = 120, gamma, square, load q0 (ubar halved), sigT = 110
// Seeds: seed + replicate index for every stochastic run (all tau, all conditions), so the cycle sequence of a replicate
// is the same for the four waveforms of A (common random numbers) and dsq is a paired difference. Periodic: 1 replicate.
// Runs are distributed over the threads replicate by replicate (one queue for all conditions).
//
// Usage: ./c10_matched_load [tau=60,120,300,600] [cond=A,B,C,D] [reps=32] [ncyc=200000] [hpulse=0.1] [hoff=0.5]
//                           [burn=20] [cmin=15] [threads=12] [seed=1] [out=results/c10_matched_load]
//        ./c10_matched_load validate=1 [tau=60,120,240,480,960] [reps=..] [ncyc=..] ...   (checks only, stdout, no files)
// Output <out>.csv columns:
//   cond,waveform,family,sigT,m,q,uoff,tau,node,name,ubar,Du,xstar,abs_mean,abs_se,pred,dsq_mean,dsq_se
//   abs  = <x_i>/x*_i(ubar) - 1 per replicate (mean, standard error over replicates; se = nan for 1 replicate)
//   pred = downstream_first_order_general(p, ubar, Du)[i]
//   dsq  = paired difference abs(waveform) - abs(square), same seed (condition A only; nan elsewhere)
// <out>.meta: command line and settings. stdout (diagnostics, not in the CSV): measured <u>/ubar - 1 per run group,
// node 0 against the exact Lemma 1 (flat pulses, u_off = 0), and the rate-matched estimate <x_i>/x*_i(<u>) - 1.
#include <atomic>
#include <cstdio>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include "cascade.hpp"
#include "cli.hpp"
#include "inputs.hpp"
#include "theory.hpp"

using namespace cnd;

// ---- waveforms: cumulative fraction of the load delivered up to time t (0 at t = 0, 1 at t = dur) -----------------
static double cum_square(double t) { return t / 5.0; }
static double cum_wide(double t) { return t / 10.0; }
static double cum_triangle(double t) { return t <= 5.0 ? t * t / 50.0 : 1.0 - (10.0 - t) * (10.0 - t) / 50.0; }
static double cum_expdecay(double t) { return std::expm1(-t / 3.0) / std::expm1(-5.0); }

struct Wave { const char* name; double dur; double (*cum)(double); bool flat; };
static const Wave WAVES[4] = {{"square", 5.0, cum_square, true}, {"wide", 10.0, cum_wide, true},
                              {"triangle", 10.0, cum_triangle, false}, {"expdecay", 15.0, cum_expdecay, false}};

struct Case {
    std::string cond, fam;
    int wave;          // index into WAVES
    double sigT, m, q, uoff;
    int sq = -1;       // case index of the square waveform on the same trains (dsq reference); -1 = none
    int alias = -1;    // case index whose runs are reused (identical train and waveform); -1 = own runs
};

// one run group: everything the integrator needs
struct Train {
    OffInterval gap;
    std::vector<double> ulev;  // constant input of each pulse step (u_off + step average of the waveform)
    double hp, ws, cmin, uoff, ubar;
};

static Train make_train(const Case& c, double cmin, double hpulse) {
    const Wave& w = WAVES[c.wave];
    if (w.dur > cmin) throw std::invalid_argument("cmin must be >= the pulse duration");
    if (!(c.m > cmin)) throw std::invalid_argument("m must be > cmin");
    const std::string fam = c.sigT > 0.0 ? c.fam : std::string("periodic");
    Train tr{OffInterval(fam, c.m - cmin, c.sigT / (c.m - cmin)), {}, 0.0, w.dur, cmin, c.uoff, c.uoff + c.q / c.m};
    const int n = std::max(1, static_cast<int>(std::ceil(w.dur / hpulse - 1e-9)));
    tr.hp = w.dur / n;
    tr.ulev.resize(static_cast<std::size_t>(n));
    for (int k = 0; k < n; ++k) {
        const double t0 = w.dur * k / n, t1 = w.dur * (k + 1) / n;
        const double u = c.uoff + c.q * (w.cum(t1) - w.cum(t0)) / tr.hp;
        if (!(u >= 0.0 && u <= 1.0)) throw std::invalid_argument("input outside [0,1]");
        tr.ulev[static_cast<std::size_t>(k)] = u;
    }
    return tr;
}

struct Res { std::array<double, NN> xm; double um; };  // time averages of the nodes and of the input

// time averages over ncyc cycles after a burn-in of burn*tau seconds (whole cycles)
static Res run_train(const CascadePar& p, const Train& tr, long ncyc, double hoff, double burn, unsigned long seed) {
    std::mt19937_64 rng(seed);
    std::array<double, NN> x = averaged_state(p, tr.ubar);
    std::array<double, NN> acc{}, cyc{};  // cyc: sums of one cycle (two-level summation keeps the rounding error small)
    double T = 0.0, U = 0.0, ucyc = 0.0;
    auto step = [&](double u, double h, bool record) {
        const std::array<double, NN> x0 = x;
        rk4(p, x, u, h);
        if (record) {
            for (int i = 0; i < NN; ++i) cyc[i] += 0.5 * h * (x0[i] + x[i]);
            ucyc += u * h;
        }
    };
    auto cycle = [&](bool record) {
        const double C = tr.cmin + tr.gap.draw(rng);
        for (double u : tr.ulev) step(u, tr.hp, record);
        const double off = C - tr.ws;
        if (off > 0.0) {
            const long n = std::max(1L, static_cast<long>(std::ceil(off / hoff)));
            const double h = off / static_cast<double>(n);
            for (long k = 0; k < n; ++k) step(tr.uoff, h, record);
        }
        if (record) {
            for (int i = 0; i < NN; ++i) { acc[i] += cyc[i]; cyc[i] = 0.0; }
            U += ucyc; ucyc = 0.0;
            T += C;
        }
        return C;
    };
    double tb = 0.0;
    while (tb < burn * p.tau) tb += cycle(false);
    for (long c = 0; c < ncyc; ++c) cycle(true);
    Res r;
    for (int i = 0; i < NN; ++i) r.xm[i] = acc[i] / T;
    r.um = U / T;
    return r;
}

// run fn(k) for k = 0..n-1 on nthr threads (dynamic queue)
template <class F>
static void parallel_for(std::size_t n, unsigned nthr, F fn) {
    std::atomic<std::size_t> next{0};
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < nthr; ++t)
        pool.emplace_back([&]() {
            for (;;) {
                const std::size_t k = next.fetch_add(1);
                if (k >= n) break;
                fn(k);
            }
        });
    for (auto& th : pool) th.join();
}

static std::pair<double, double> mean_se(const std::vector<double>& v) {
    double m = 0.0;
    for (double x : v) m += x;
    m /= static_cast<double>(v.size());
    if (v.size() < 2) return {m, NAN};
    double s2 = 0.0;
    for (double x : v) s2 += (x - m) * (x - m);
    return {m, std::sqrt(s2 / static_cast<double>(v.size() - 1) / static_cast<double>(v.size()))};
}

// exact stationary mean of node 0 (Lemma 1) for a flat pulse of duration ws and height q/ws on zero baseline;
// off interval = (cmin - ws) + G, so its Laplace transform is exp(-(cmin - ws) s) L_G(s)
static double lemma1_abs(const CascadePar& p, const Case& c, double cmin) {
    const Wave& w = WAVES[c.wave];
    const double s0 = S(p.D(0)), g = s0 / p.tau, mg = c.m - cmin;
    const std::string fam = c.sigT > 0.0 ? c.fam : std::string("periodic");
    const double L = std::exp(-(cmin - w.dur) * g) * laplace(fam, mg, c.sigT / mg, g);
    const double ex = lemma1_mean(c.q / w.dur, s0, p.tau, w.dur, c.m - w.dur, L);
    return ex / averaged_state(p, c.q / c.m)[0] - 1.0;
}

static const double Q0 = (10.0 / 21.0) * 5.0;  // reference load (s): square pulse u_p = 10/21, width 5 s

// ---- checks (stdout only) ------------------------------------------------------------------------------------------
static void validate(const std::vector<double>& taus, long reps, long ncyc, double hpulse, double hoff, double burn,
                     double cmin, unsigned nthr, unsigned long seed0) {
    std::printf("# check 1: periodic square train (m = 60, q = q0): abs = <x>/x* - 1 must be O(tau^-2)\n");
    std::printf("# tau   abs[CaS]        Lemma1[CaS]     abs[p50_p65]    abs[Phenotype]  tau^2*abs[CaS] tau^2*abs[p65]\n");
    Case per{"V", "periodic", 0, 0.0, 60.0, Q0, 0.0};
    const Train trp = make_train(per, cmin, hpulse);
    std::vector<Res> rp(taus.size());
    parallel_for(taus.size(), nthr, [&](std::size_t k) {
        CascadePar p; p.tau = taus[k]; p.sigma = 0.0;
        rp[k] = run_train(p, trp, ncyc, hoff, burn, seed0);
    });
    std::vector<std::array<double, NN>> ab(taus.size());
    for (std::size_t k = 0; k < taus.size(); ++k) {
        CascadePar p; p.tau = taus[k]; p.sigma = 0.0;
        const auto xs = averaged_state(p, trp.ubar);
        for (int i = 0; i < NN; ++i) ab[k][i] = rp[k].xm[i] / xs[i] - 1.0;
        std::printf("%-6g %-15.8e %-15.8e %-15.8e %-15.8e %-14.6g %-14.6g\n", taus[k], ab[k][0], lemma1_abs(p, per, cmin),
                    ab[k][4], ab[k][7], taus[k] * taus[k] * ab[k][0], taus[k] * taus[k] * ab[k][4]);
    }
    for (std::size_t k = 0; k + 1 < taus.size(); ++k) {
        std::printf("# tau %g -> %g (x%g): abs ratio by node", taus[k], taus[k + 1], taus[k + 1] / taus[k]);
        for (int i = 0; i < NN; ++i) std::printf(" %.4f", ab[k][i] / ab[k + 1][i]);
        std::printf("\n");
    }
    std::printf("# check 2: stochastic trains (gamma, m = 60, sigT = 55, q = q0, tau = %g, %ld x %ld cycles):\n", taus[0], reps, ncyc);
    std::printf("# waveform  ubar          mean(<u>/ubar-1)  se         max|<u>/ubar-1|  abs[CaS]       se        Lemma1[CaS]\n");
    for (int w = 0; w < 4; ++w) {
        Case c{"V", "gamma", w, 55.0, 60.0, Q0, 0.0};
        const Train tr = make_train(c, cmin, hpulse);
        CascadePar p; p.tau = taus[0]; p.sigma = 0.0;
        std::vector<Res> r(static_cast<std::size_t>(reps));
        parallel_for(r.size(), nthr, [&](std::size_t k) { r[k] = run_train(p, tr, ncyc, hoff, burn, seed0 + k); });
        const auto xs = averaged_state(p, tr.ubar);
        std::vector<double> du, a0;
        double mx = 0.0;
        for (const Res& q : r) {
            du.push_back(q.um / tr.ubar - 1.0);
            a0.push_back(q.xm[0] / xs[0] - 1.0);
            mx = std::max(mx, std::fabs(du.back()));
        }
        const auto u = mean_se(du), a = mean_se(a0);
        std::printf("%-10s %-13.10f %-+17.3e %-10.2e %-16.3e %-+14.6e %-9.2e ", WAVES[w].name, tr.ubar, u.first, u.second, mx, a.first, a.second);
        if (WAVES[w].flat) std::printf("%+.6e\n", lemma1_abs(p, c, cmin));
        else std::printf("-\n");
    }
}

int main(int argc, char** argv) {
    Args a(argc, argv);
    const bool val = a.integer("validate", 0) != 0;
    const auto taus = a.list("tau", val ? std::vector<double>{60, 120, 240, 480, 960} : std::vector<double>{60, 120, 300, 600});
    const auto conds = a.slist("cond", {"A", "B", "C", "D"});
    const long reps = a.integer("reps", 32), ncyc = a.integer("ncyc", 200000);
    if (reps < 2 || ncyc < 1) throw std::invalid_argument("reps >= 2 and ncyc >= 1 required");
    const double hpulse = a.pos("hpulse", 0.1), hoff = a.pos("hoff", 0.5), burn = a.num("burn", 20.0), cmin = a.pos("cmin", 15.0);
    unsigned nthr = static_cast<unsigned>(a.integer("threads", 12));
    if (nthr == 0) nthr = std::max(1u, std::thread::hardware_concurrency());
    const unsigned long seed0 = static_cast<unsigned long>(a.integer("seed", 1));
    const std::string out = a.str("out", "results/c10_matched_load");
    if (val) { validate(taus, reps, ncyc, hpulse, hoff, burn, cmin, nthr, seed0); return 0; }

    // ---- conditions ----------------------------------------------------------------------------------------------
    auto want = [&](const std::string& c) { for (const auto& s : conds) if (s == c) return true; return false; };
    for (const auto& s : conds) if (s != "A" && s != "B" && s != "C" && s != "D") throw std::invalid_argument("unknown cond: " + s);
    std::vector<Case> cases;
    int a_sq55 = -1;
    if (want("A"))
        for (double sT : {0.0, 27.5, 55.0}) {
            const int sq = static_cast<int>(cases.size());
            for (int w = 0; w < 4; ++w) {
                cases.push_back({"A", sT > 0.0 ? "gamma" : "periodic", w, sT, 60.0, Q0, 0.0});
                cases.back().sq = sq;
            }
            if (sT == 55.0) a_sq55 = sq;
        }
    if (want("B"))
        for (const char* fam : {"gamma", "invgauss", "lognormal"}) {
            cases.push_back({"B", fam, 0, 55.0, 60.0, Q0, 0.0});
            if (std::string(fam) == "gamma") cases.back().alias = a_sq55;
        }
    if (want("C"))
        for (double sT : {27.5, 55.0}) cases.push_back({"C", "gamma", 0, sT, 60.0, (Q0 / 60.0 - 0.02) * 60.0, 0.02});
    if (want("D")) {
        cases.push_back({"D1", "gamma", 1, 110.0, 120.0, 2.0 * Q0, 0.0});
        cases.push_back({"D2", "gamma", 0, 110.0, 120.0, Q0, 0.0});
    }
    const std::size_t nc = cases.size(), nt = taus.size();
    std::vector<Train> trains;
    for (const Case& c : cases) trains.push_back(make_train(c, cmin, hpulse));

    FILE* fm = open_out(out + ".meta");
    for (int k = 0; k < argc; ++k) std::fprintf(fm, "%s%s", argv[k], k + 1 < argc ? " " : "\n");
    std::fprintf(fm, "settings applied: tau=");
    for (std::size_t k = 0; k < nt; ++k) std::fprintf(fm, "%g%s", taus[k], k + 1 < nt ? "," : "");
    std::fprintf(fm, " cond=");
    for (std::size_t k = 0; k < conds.size(); ++k) std::fprintf(fm, "%s%s", conds[k].c_str(), k + 1 < conds.size() ? "," : "");
    std::fprintf(fm, " reps=%ld ncyc=%ld hpulse=%g hoff=%g burn=%g cmin=%g threads=%u seed=%lu q0=%.10g\n",
                 reps, ncyc, hpulse, hoff, burn, cmin, nthr, seed0, Q0);
    std::fprintf(fm, "sigma=0, RK4; seed of replicate r = seed + r (all tau, all conditions); periodic cases: 1 replicate\n");
    std::fprintf(fm, "cond,waveform,family,sigT,m,q,uoff,pulse_dur,pulse_steps,ubar,replicates\n");
    for (std::size_t ic = 0; ic < nc; ++ic)
        std::fprintf(fm, "%s,%s,%s,%g,%g,%.10g,%g,%g,%zu,%.10g,%ld%s\n", cases[ic].cond.c_str(), WAVES[cases[ic].wave].name,
                     cases[ic].fam.c_str(), cases[ic].sigT, cases[ic].m, cases[ic].q, cases[ic].uoff, trains[ic].ws,
                     trains[ic].ulev.size(), trains[ic].ubar, cases[ic].sigT > 0.0 ? reps : 1L,
                     cases[ic].alias >= 0 ? " (runs of A/square/55 reused)" : "");
    std::fclose(fm);

    // ---- runs: one queue of (case, tau, replicate) ---------------------------------------------------------------
    struct Task { std::size_t ic, it, r; };
    std::vector<Task> tasks;
    std::vector<std::vector<std::vector<Res>>> res(nc, std::vector<std::vector<Res>>(nt));
    for (std::size_t it = 0; it < nt; ++it)
        for (std::size_t ic = 0; ic < nc; ++ic) {
            if (cases[ic].alias >= 0) continue;
            const std::size_t n = cases[ic].sigT > 0.0 ? static_cast<std::size_t>(reps) : 1;
            res[ic][it].resize(n);
            for (std::size_t r = 0; r < n; ++r) tasks.push_back({ic, it, r});
        }
    std::printf("# %zu runs on %u threads\n", tasks.size(), nthr);
    std::fflush(stdout);
    std::atomic<std::size_t> done{0};
    parallel_for(tasks.size(), nthr, [&](std::size_t k) {
        const Task& t = tasks[k];
        CascadePar p; p.tau = taus[t.it]; p.sigma = 0.0;
        res[t.ic][t.it][t.r] = run_train(p, trains[t.ic], ncyc, hoff, burn, seed0 + t.r);
        const std::size_t d = done.fetch_add(1) + 1;
        if (d % 100 == 0 || d == tasks.size()) { std::printf("# %zu/%zu runs done\n", d, tasks.size()); std::fflush(stdout); }
    });

    // ---- output --------------------------------------------------------------------------------------------------
    FILE* fo = open_out(out + ".csv");
    std::fprintf(fo, "cond,waveform,family,sigT,m,q,uoff,tau,node,name,ubar,Du,xstar,abs_mean,abs_se,pred,dsq_mean,dsq_se\n");
    std::printf("# diagnostics: du = <u>/ubar - 1 (mean, se); node 0 vs exact Lemma 1 (flat pulses on zero baseline);\n");
    std::printf("#              rm = rate-matched estimate <x_i>/x*_i(<u>) - 1 (mean, se) for CaS and p50_p65\n");
    std::printf("# cond wave family sigT tau | du_mean du_se | abs0 se lemma1 | rm0 se | rm4 se pred4\n");
    for (std::size_t ic = 0; ic < nc; ++ic) {
        const Case& c = cases[ic];
        const Train& tr = trains[ic];
        for (std::size_t it = 0; it < nt; ++it) {
            CascadePar p; p.tau = taus[it]; p.sigma = 0.0;
            const std::vector<Res>& rr = res[c.alias >= 0 ? static_cast<std::size_t>(c.alias) : ic][it];
            const std::size_t n = rr.size();
            const double Du = (tr.ubar - c.uoff) * (tr.ubar - c.uoff) * c.sigT * c.sigT / c.m;
            const auto xs = averaged_state(p, tr.ubar);
            const auto pred = downstream_first_order_general(p, tr.ubar, Du);
            const std::vector<Res>* sq = (c.cond == "A" && c.sq >= 0) ? &res[static_cast<std::size_t>(c.sq)][it] : nullptr;
            std::vector<double> v(n), d(n), du(n);
            std::pair<double, double> rm0{NAN, NAN}, rm4{NAN, NAN}, a0{NAN, NAN};
            for (std::size_t r = 0; r < n; ++r) du[r] = rr[r].um / tr.ubar - 1.0;
            for (int i = 0; i < NN; ++i) {
                const std::size_t ui = static_cast<std::size_t>(i);
                for (std::size_t r = 0; r < n; ++r) v[r] = rr[r].xm[ui] / xs[ui] - 1.0;
                const auto ab = mean_se(v);
                std::pair<double, double> ds{NAN, NAN};
                if (sq) {
                    for (std::size_t r = 0; r < n; ++r) d[r] = (rr[r].xm[ui] - (*sq)[r].xm[ui]) / xs[ui];
                    ds = mean_se(d);
                }
                std::fprintf(fo, "%s,%s,%s,%g,%g,%.10g,%g,%g,%d,%s,%.10g,%.10g,%.12g,%.9g,%.4g,%.9g,%.9g,%.4g\n", c.cond.c_str(),
                             WAVES[c.wave].name, c.fam.c_str(), c.sigT, c.m, c.q, c.uoff, taus[it], i, NODE_NAME[i], tr.ubar, Du,
                             xs[ui], ab.first, ab.second, pred[ui] + 0.0, ds.first, ds.second);  // + 0.0: no "-0"
                if (i == 0) a0 = ab;
                if (i == 0 || i == 4) {
                    for (std::size_t r = 0; r < n; ++r) v[r] = rr[r].xm[ui] / averaged_state(p, rr[r].um)[ui] - 1.0;
                    (i == 0 ? rm0 : rm4) = mean_se(v);
                }
            }
            const auto dum = mean_se(du);
            const double lem = (WAVES[c.wave].flat && c.uoff == 0.0) ? lemma1_abs(p, c, cmin) : NAN;
            std::printf("%-2s %-8s %-9s %-4g %-4g | %+.3e %.1e | %+.6e %.1e %+.6e | %+.6e %.1e | %+.6e %.1e %+.6e\n", c.cond.c_str(),
                        WAVES[c.wave].name, c.fam.c_str(), c.sigT, taus[it], dum.first, dum.second, a0.first, a0.second, lem,
                        rm0.first, rm0.second, rm4.first, rm4.second, pred[4]);
        }
    }
    std::fclose(fo);
    std::printf("wrote %s.csv, %s.meta\n", out.c_str(), out.c_str());
    return 0;
}
