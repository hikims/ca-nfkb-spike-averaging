// r03_rd_kymograph.cpp -- space-time record of the reaction-diffusion decoder when diffusion of the downstream species
// is switched on (illustration of the spatial filtering quantified by r01_rd_counting; not a separate result).
// Input: results/rd/ca_<tag>.bin from r00_rd_ca_record (C(z,t) on the decoder grid, time step h seconds).
// The decoder starts at the averaged reaction-diffusion state of the whole record for d = 0, burns in nb*tau seconds with
// d = 0, is recorded for n0*tau seconds with d = 0, and then for n1*tau seconds with d = d1 (the state is carried over;
// only the diffusion coefficient changes at t = 0). Node 4 (p50/p65) is written every `every` steps.
// Output: results/rd/r03_kymo_<tag>.csv   first row "t,z_0,...,z_{Nd-1}", then one row per sample: time relative to the
//                                         switch (s) and x_4(z,t)
//         results/rd/r03_kymo_<tag>.meta  command line, settings, and
//           ref_x4            space-time mean of x_4 over the recorded part with d = 0 (reference level of the figure)
//           var_pt_before/after   temporal variance of x_4 at the point zN before the switch and after it (the first
//                             skip*tau seconds after the switch are left out), and their ratio (compare r01: tauvar_pt)
//           sd_space_before/after time average of the spatial standard deviation of x_4 over the domain
//
// Usage: ./r03_rd_kymograph [tag=csf_K20indep] [tau=60] [d1=1e-2] [nb=40] [n0=25] [n1=25] [every=8] [zN=0.52] [skip=5]
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include "cascade.hpp"
#include "cli.hpp"
#include "rd_cascade.hpp"

using namespace cnd;

int main(int argc, char** argv) {
    Args a(argc, argv);
    const std::string tag = a.str("tag", "csf_K20indep");
    const double tau = a.pos("tau", 60.0), d1 = a.pos("d1", 1e-2), nb = a.pos("nb", 40.0), n0 = a.pos("n0", 25.0), n1 = a.pos("n1", 25.0);
    const double zN = a.num("zN", 0.52), skip = a.num("skip", 5.0);
    const long every = a.integer("every", 8);
    if (every < 1) throw std::invalid_argument("every >= 1 required");

    FILE* fb = std::fopen(("results/rd/ca_" + tag + ".bin").c_str(), "rb");
    if (!fb) throw std::runtime_error("run r00_rd_ca_record first (results/rd/ca_" + tag + ".bin)");
    int32_t Nd, nt; double h;
    if (std::fread(&Nd, 4, 1, fb) != 1 || std::fread(&nt, 4, 1, fb) != 1 || std::fread(&h, 8, 1, fb) != 1) throw std::runtime_error("bad header");
    std::vector<float> C(static_cast<std::size_t>(Nd) * nt);
    if (std::fread(C.data(), sizeof(float), C.size(), fb) != C.size()) throw std::runtime_error("short record");
    std::fclose(fb);

    CascadePar p; p.tau = tau;
    std::vector<double> ub0(Nd, 0.0);
    for (int32_t it = 0; it < nt; ++it)
        for (int j = 0; j < Nd; ++j) ub0[j] += p.u_of_C(C[static_cast<std::size_t>(it) * Nd + j]) / nt;
    const long sb = std::lround(nb * tau / h), s0 = std::lround(n0 * tau / h), s1 = std::lround(n1 * tau / h), ss = std::lround(skip * tau / h);
    if (sb + s0 + s1 > nt) throw std::runtime_error("record too short for nb + n0 + n1");
    const int jN = static_cast<int>(std::lround(zN * (Nd - 1)));

    const std::string out = "results/rd/r03_kymo_" + tag;
    FILE* fo = open_out(out + ".csv");
    std::fprintf(fo, "t");
    for (int j = 0; j < Nd; ++j) std::fprintf(fo, ",%.4f", static_cast<double>(j) / (Nd - 1));
    std::fprintf(fo, "\n");

    RDDecoder dec(p, 0.0, Nd);
    dec.init(averaged_rd_state(p, 0.0, ub0, 1e-12));
    std::vector<double> u(Nd);
    auto advance = [&](RDDecoder& D, long s) {
        const std::size_t off = static_cast<std::size_t>(s) * Nd;
        for (int j = 0; j < Nd; ++j) u[j] = p.u_of_C(C[off + j]);
        D.step(u, h);
    };
    for (long s = 0; s < sb; ++s) advance(dec, s);

    double ref = 0, m1b = 0, m2b = 0, m1a = 0, m2a = 0, sdb = 0, sda = 0;
    long nbf = 0, naf = 0, nrows = 0;
    auto space_sd = [&](const RDDecoder& D) {
        double m = 0, q = 0;
        for (int j = 0; j < Nd; ++j) { m += D.x[j][4]; q += D.x[j][4] * D.x[j][4]; }
        m /= Nd;
        return std::sqrt(std::max(0.0, q / Nd - m * m));
    };
    auto write = [&](const RDDecoder& D, long k) {
        std::fprintf(fo, "%.3f", static_cast<double>(k) * h);
        for (int j = 0; j < Nd; ++j) std::fprintf(fo, ",%.7g", D.x[j][4]);
        std::fprintf(fo, "\n");
        ++nrows;
    };
    for (long k = -s0; k < 0; ++k) {            // d = 0
        advance(dec, sb + s0 + k);
        for (int j = 0; j < Nd; ++j) ref += dec.x[j][4];
        const double xp = dec.x[jN][4];
        m1b += xp; m2b += xp * xp; sdb += space_sd(dec); ++nbf;
        if ((k + s0) % every == 0) write(dec, k + 1);
    }
    ref /= static_cast<double>(nbf) * Nd;
    RDDecoder dec1(p, d1, Nd);                   // the same state, diffusion d1 from now on
    dec1.init(dec.x);
    for (long k = 0; k < s1; ++k) {
        advance(dec1, sb + s0 + k);
        if (k >= ss) { const double xp = dec1.x[jN][4]; m1a += xp; m2a += xp * xp; sda += space_sd(dec1); ++naf; }
        if (k % every == 0) write(dec1, k + 1);
    }
    std::fclose(fo);
    const double vb = m2b / nbf - (m1b / nbf) * (m1b / nbf), va = m2a / naf - (m1a / naf) * (m1a / naf);
    FILE* fm = open_out(out + ".meta");
    for (int k = 0; k < argc; ++k) std::fprintf(fm, "%s%s", argv[k], k + 1 < argc ? " " : "\n");
    std::fprintf(fm, "settings: tag=%s tau=%g d1=%g nb=%g n0=%g n1=%g every=%ld zN=%g skip=%g; record step %.4f s, Nd=%d, rows=%ld\n",
                 tag.c_str(), tau, d1, nb, n0, n1, every, zN, skip, h, Nd, nrows);
    std::fprintf(fm, "ref_x4=%.8g\nvar_pt_before=%.6g\nvar_pt_after=%.6g\nvar_ratio=%.4f\nsd_space_before=%.6g\nsd_space_after=%.6g\n",
                 ref, vb, va, va / vb, sdb / nbf, sda / naf);
    std::fclose(fm);
    std::printf("wrote %s.csv (%ld rows) and %s.meta; var_pt after/before = %.4f\n", out.c_str(), nrows, out.c_str(), va / vb);
    return 0;
}
