// r01_rd_counting.cpp -- counting theorem for the reaction-diffusion decoder (theory/proof_rd.tex) driven by a recorded Ca2+ field.
// Input: results/rd/ca_<tag>.bin from r00_rd_ca_record (C(z,t) on the decoder grid, time step h seconds).
// For every (tau, d): the decoder starts at the averaged RD state of the whole record, burns in nb*tau seconds and records nr*tau
// seconds (the record is tiled if it is shorter). The recorded time average <x_i>(z) is compared with the stationary averaged RD
// state for the input field ubar(z) measured over the same window (counting theorem), and the temporal variance of the
// output is recorded (spatial filtering of the fluctuations by diffusion).
// Output: results/rd/r01_<tag>.csv
//   tau,d,node,name,ubar_min,ubar_max,sup_rel_err,nuc_rel_err,pt_rel_err,nuc_mean,nuc_avg,tauvar_pt,tauvar_nuc
//   sup_rel_err = max_z |<x_i>(z)/xbar_i(z) - 1|; nuc = spatial mean over the nucleus z in [zN - wN, zN + wN]; pt = the point zN;
//   tauvar = tau * temporal variance of x_i (at the point zN / of the nucleus mean) over the recorded window.
// and results/rd/r01_<tag>_profile.csv (z, ubar, averaged and simulated means of nodes 0, 4, 7 at the largest tau, every d).
//
// Usage: ./r01_rd_counting [tag=csf_K1] [tau=60,300] [d=0,1e-4,1e-3,1e-2,1e-1] [nb=40] [nr=80] [zN=0.52] [wN=0.1] [threads=0]
//   (zN = 0.52 is the centre of a noise block for K = 20; the nucleus then covers four blocks.)
#include <cstdio>
#include <cstdint>
#include <thread>
#include <vector>
#include "cascade.hpp"
#include "cli.hpp"
#include "rd_cascade.hpp"

using namespace cnd;

int main(int argc, char** argv) {
    Args a(argc, argv);
    const std::string tag = a.str("tag", "csf_K1");
    const auto taus = a.list("tau", {60, 300});
    const auto ds = a.list("d", {0, 1e-4, 1e-3, 1e-2, 1e-1});
    const double nb = a.pos("nb", 40), nr = a.pos("nr", 80), zN = a.num("zN", 0.52), wN = a.pos("wN", 0.1);
    unsigned nthr = static_cast<unsigned>(a.integer("threads", 0));
    if (nthr == 0) nthr = std::max(1u, std::thread::hardware_concurrency());

    FILE* fb = std::fopen(("results/rd/ca_" + tag + ".bin").c_str(), "rb");
    if (!fb) throw std::runtime_error("run r00_rd_ca_record first (results/rd/ca_" + tag + ".bin)");
    int32_t Nd, nt; double h;
    if (std::fread(&Nd, 4, 1, fb) != 1 || std::fread(&nt, 4, 1, fb) != 1 || std::fread(&h, 8, 1, fb) != 1) throw std::runtime_error("bad header");
    std::vector<float> C(static_cast<std::size_t>(Nd) * nt);
    if (std::fread(C.data(), sizeof(float), C.size(), fb) != C.size()) throw std::runtime_error("short record");
    std::fclose(fb);
    std::printf("record %d x %d, step %.4f s, length %.0f s\n", nt, Nd, h, nt * h);
    const int jN = static_cast<int>(std::lround(zN * (Nd - 1)));
    std::vector<int> nuc;
    for (int j = 0; j < Nd; ++j) if (std::fabs(static_cast<double>(j) / (Nd - 1) - zN) <= wN + 1e-12) nuc.push_back(j);

    struct Job { double tau, d; };
    std::vector<Job> jobs;
    for (double t : taus) for (double d : ds) jobs.push_back({t, d});
    struct Res { std::vector<double> ub; std::vector<std::array<double, NN>> xs, xa; std::array<double, NN> vpt, vnuc; bool tiled; };
    std::vector<Res> res(jobs.size());
    std::vector<std::thread> pool;
    for (unsigned th = 0; th < nthr; ++th)
        pool.emplace_back([&, th]() {
            for (std::size_t k = th; k < jobs.size(); k += nthr) {
                CascadePar p; p.tau = jobs[k].tau;
                std::vector<double> ub0(Nd, 0.0);
                for (int32_t it = 0; it < nt; ++it)
                    for (int j = 0; j < Nd; ++j) ub0[j] += p.u_of_C(C[static_cast<std::size_t>(it) * Nd + j]) / nt;
                RDDecoder dec(p, jobs[k].d, Nd);
                dec.init(averaged_rd_state(p, jobs[k].d, ub0, 1e-12));
                const long n0 = std::lround(nb * p.tau / h), n1 = n0 + std::lround(nr * p.tau / h);
                res[k].tiled = n1 > nt;
                std::vector<double> u(Nd), uacc(Nd, 0.0);
                std::vector<std::array<double, NN>> acc(Nd);
                for (auto& v : acc) v.fill(0.0);
                std::array<double, NN> s1p{}, s2p{}, s1n{}, s2n{};
                for (long s = 0; s < n1; ++s) {
                    const std::size_t off = static_cast<std::size_t>(s % nt) * Nd;
                    for (int j = 0; j < Nd; ++j) u[j] = p.u_of_C(C[off + j]);
                    const auto xold = dec.x;
                    dec.step(u, h);
                    if (s >= n0) {
                        for (int j = 0; j < Nd; ++j) {
                            uacc[j] += u[j];
                            for (int i = 0; i < NN; ++i) acc[j][i] += 0.5 * (xold[j][i] + dec.x[j][i]);
                        }
                        for (int i = 0; i < NN; ++i) {
                            const double xp = dec.x[jN][i];
                            double xn = 0;
                            for (int j : nuc) xn += dec.x[j][i];
                            xn /= nuc.size();
                            s1p[i] += xp; s2p[i] += xp * xp; s1n[i] += xn; s2n[i] += xn * xn;
                        }
                    }
                }
                const double nrec = static_cast<double>(n1 - n0);
                for (int j = 0; j < Nd; ++j) { uacc[j] /= nrec; for (int i = 0; i < NN; ++i) acc[j][i] /= nrec; }
                for (int i = 0; i < NN; ++i) {
                    res[k].vpt[i] = p.tau * (s2p[i] / nrec - (s1p[i] / nrec) * (s1p[i] / nrec));
                    res[k].vnuc[i] = p.tau * (s2n[i] / nrec - (s1n[i] / nrec) * (s1n[i] / nrec));
                }
                res[k].ub = uacc; res[k].xs = acc;
                res[k].xa = averaged_rd_state(p, jobs[k].d, uacc, 1e-13);
            }
        });
    for (auto& t : pool) t.join();

    FILE* fo = open_out("results/rd/r01_" + tag + ".csv");
    std::fprintf(fo, "tau,d,node,name,ubar_min,ubar_max,sup_rel_err,nuc_rel_err,pt_rel_err,nuc_mean,nuc_avg,tauvar_pt,tauvar_nuc\n");
    for (std::size_t k = 0; k < jobs.size(); ++k) {
        const auto& r = res[k];
        if (r.tiled) std::printf("note: tau=%g needs more than the record length; the record was tiled\n", jobs[k].tau);
        double umin = 1e9, umax = -1e9;
        for (double v : r.ub) { umin = std::min(umin, v); umax = std::max(umax, v); }
        for (int i = 0; i < NN; ++i) {
            double sup = 0, ns = 0, na = 0;
            for (int j = 0; j < Nd; ++j) sup = std::max(sup, std::fabs(r.xs[j][i] / r.xa[j][i] - 1.0));
            for (int j : nuc) { ns += r.xs[j][i]; na += r.xa[j][i]; }
            std::fprintf(fo, "%g,%g,%d,%s,%.6g,%.6g,%.6g,%.6g,%.6g,%.8g,%.8g,%.6g,%.6g\n", jobs[k].tau, jobs[k].d, i, NODE_NAME[i], umin, umax,
                         sup, ns / na - 1.0, r.xs[jN][i] / r.xa[jN][i] - 1.0, ns / nuc.size(), na / nuc.size(), r.vpt[i], r.vnuc[i]);
        }
    }
    std::fclose(fo);
    FILE* fp = open_out("results/rd/r01_" + tag + "_profile.csv");
    std::fprintf(fp, "tau,d,z,ubar,x0_avg,x4_avg,x7_avg,x0_sim,x4_sim,x7_sim\n");
    const double tmax = taus.back();
    for (std::size_t k = 0; k < jobs.size(); ++k) {
        if (jobs[k].tau != tmax) continue;
        for (int j = 0; j < Nd; ++j)
            std::fprintf(fp, "%g,%g,%.4f,%.8g,%.8g,%.8g,%.8g,%.8g,%.8g,%.8g\n", jobs[k].tau, jobs[k].d, static_cast<double>(j) / (Nd - 1),
                         res[k].ub[j], res[k].xa[j][0], res[k].xa[j][4], res[k].xa[j][7], res[k].xs[j][0], res[k].xs[j][4], res[k].xs[j][7]);
    }
    std::fclose(fp);
    std::printf("wrote results/rd/r01_%s.csv\n", tag.c_str());
    return 0;
}
