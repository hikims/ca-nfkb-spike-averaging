// r00_rd_ca_record.cpp -- Ca2+ field of the author's reaction-diffusion models (rd_ca.hpp) for the reaction-diffusion decoder.
//   kin=csf  (default) spatial CSF model: CSF reference kinetics + diffusion, uniform stimulus S, `K` independent noise blocks
//   kin=aims AIMS Table 1 kinetics with a constant localized stimulus
// After a burn-in, C(z,t) is interpolated onto the decoder grid (Nd points on [0,1]) and written every rec_dt model units.
// File results/rd/ca_<tag>.bin: header (int32 Nd, int32 nt, float64 rec_dt in seconds), then nt*Nd float32 (time-major).
// File results/rd/ca_<tag>_isi.csv, one row per decoder grid point:
//   z,spikes,mean_isi_s,cv,skew,ubar,corr_center,mean_peak
//   spikes = upward crossings of C = 1 (re-armed below 0.5); ubar = time mean of u = S(C/(1+C)); corr_center = Pearson
//   correlation of u(z,t) with u(0.5,t) (1 = synchronized field); mean_peak = mean spike maximum of C.
// Time unit: 1 Ca model unit = T_CA = 0.527 s (CSF calibration).
//
// Usage: ./r00_rd_ca_record [kin=csf] [sigH=0.03] [K=1] [dC=0.02] [dP=0.02] [S=1] [T=150000] [burn=3000] [rec_dt=0.5]
//                           [Nx=201] [dt=0.01] [Nd=101] [seed=1] [tag=...] [norecord=0]
#include <cstdio>
#include <cstdint>
#include <string>
#include <sys/stat.h>
#include "cascade.hpp"
#include "cli.hpp"
#include "inputs.hpp"
#include "rd_ca.hpp"

using namespace cnd;

int main(int argc, char** argv) {
    Args a(argc, argv);
    const std::string kin = a.str("kin", "csf");
    if (kin != "csf" && kin != "aims") throw std::invalid_argument("kin must be csf or aims");
    CaPar p = (kin == "csf") ? csf_ref() : CaPar();
    p.sigH = a.num("sigH", kin == "csf" ? 0.03 : 0.0);
    p.nblock = static_cast<int>(a.integer("K", kin == "csf" ? 1 : 0));
    p.dC = a.num("dC", p.dC); p.dP = a.num("dP", p.dP);
    if (kin == "csf") { p.S = a.pos("S", 1.0); p.P0 = p.gamma * p.S / (1.0 + p.S) / p.lambda; }
    // default Nx = 201 with Nd = 101: every decoder point is a Ca grid point (no interpolation across noise blocks)
    p.Nx = static_cast<int>(a.integer("Nx", 201));
    p.dt = a.pos("dt", kin == "csf" ? 0.01 : 0.002);
    const double T = a.pos("T", 150000), burn = a.num("burn", 3000), rec_dt = a.pos("rec_dt", kin == "csf" ? 0.5 : 0.1);
    const int Nd = static_cast<int>(a.integer("Nd", 101));
    const bool norec = a.integer("norecord", 0) != 0;
    const std::string tag = a.str("tag", kin + "_sigH" + a.str("sigH", "x") + "_K" + a.str("K", "x") + "_dC" + a.str("dC", "x"));
    if (p.Nx < 4 || Nd < 2) throw std::invalid_argument("Nx >= 4 and Nd >= 2");
    mkdir("results/rd", 0755);

    CaRD m(p, static_cast<unsigned long>(a.integer("seed", 1)));
    if (kin == "csf" && p.nblock < 1) throw std::invalid_argument("K >= 1 required for kin=csf");
    if (p.sigH < 0 || p.dC < 0 || p.dP < 0) throw std::invalid_argument("sigH, dC, dP must be >= 0");
    const long nb = static_cast<long>(burn / p.dt), every = std::max(1L, static_cast<long>(std::lround(rec_dt / p.dt)));
    const double rec_act = every * p.dt;            // interval actually simulated between samples (model units)
    const int32_t nt = static_cast<int32_t>(T / rec_act);
    for (long k = 0; k < nb; ++k) m.step();

    FILE* fb = nullptr;
    const int32_t nd32 = Nd; const double rs = rec_act * T_CA;
    if (!norec) {
        fb = std::fopen(("results/rd/ca_" + tag + ".bin").c_str(), "wb");
        if (!fb) throw std::runtime_error("cannot write record");
        std::fwrite(&nd32, 4, 1, fb); std::fwrite(&nt, 4, 1, fb); std::fwrite(&rs, 8, 1, fb);
    }
    CascadePar cp;   // only for u_of_C (kc = Kc = 1)
    std::vector<float> row(Nd);
    std::vector<double> last(Nd, -1.0), s1(Nd, 0.0), s2(Nd, 0.0), s3(Nd, 0.0), su(Nd, 0.0), suu(Nd, 0.0), suc(Nd, 0.0),
        peak(Nd, 0.0), speak(Nd, 0.0), u(Nd);
    std::vector<long> nisi(Nd, 0), nsp(Nd, 0), npk(Nd, 0);
    std::vector<char> armed(Nd, 1), inspk(Nd, 0);
    const double dxc = 1.0 / (p.Nx - 1);
    const int jc = Nd / 2;
    for (int32_t it = 0; it < nt; ++it) {
        for (long k = 0; k < every; ++k) m.step();
        for (int j = 0; j < Nd; ++j) {
            const double z = static_cast<double>(j) / (Nd - 1), fi = z / dxc;
            const int inear = static_cast<int>(std::lround(fi));
            int i0 = std::min(p.Nx - 2, static_cast<int>(fi));
            double f = fi - i0;
            if (std::fabs(fi - inear) < 1e-9) { i0 = std::min(p.Nx - 2, inear); f = (inear == i0) ? 0.0 : 1.0; }   // exact grid point
            const double c = (1 - f) * m.C[i0] + f * m.C[i0 + 1];
            row[j] = static_cast<float>(c);
            u[j] = cp.u_of_C(c);
            if (armed[j] && c >= 1.0) {
                const double t = (it + 1) * rec_act * T_CA;
                if (last[j] >= 0) { const double d = t - last[j]; s1[j] += d; s2[j] += d * d; s3[j] += d * d * d; ++nisi[j]; }
                last[j] = t; ++nsp[j]; armed[j] = 0; inspk[j] = 1; peak[j] = c;
            } else if (!armed[j]) {
                peak[j] = std::max(peak[j], c);
                if (c < 0.5) { armed[j] = 1; speak[j] += peak[j]; ++npk[j]; inspk[j] = 0; }
            }
        }
        for (int j = 0; j < Nd; ++j) { su[j] += u[j]; suu[j] += u[j] * u[j]; suc[j] += u[j] * u[jc]; }
        if (fb) std::fwrite(row.data(), sizeof(float), Nd, fb);
    }
    if (fb) std::fclose(fb);

    FILE* fs = open_out("results/rd/ca_" + tag + "_isi.csv");
    std::fprintf(fs, "z,spikes,mean_isi_s,cv,skew,ubar,corr_center,mean_peak\n");
    const double mc = su[jc] / nt, vc = suu[jc] / nt - mc * mc;
    for (int j = 0; j < Nd; ++j) {
        const double n = static_cast<double>(nisi[j]);
        const double mm = nisi[j] ? s1[j] / n : NAN, var = nisi[j] > 1 ? std::max(0.0, s2[j] / n - mm * mm) : NAN;
        const double sk = (nisi[j] > 2 && var > 0) ? (s3[j] / n - 3 * mm * var - mm * mm * mm) / std::pow(var, 1.5) : NAN;
        const double mj = su[j] / nt, vj = suu[j] / nt - mj * mj;
        const double cc = (vj > 0 && vc > 0) ? (suc[j] / nt - mj * mc) / std::sqrt(vj * vc) : NAN;
        std::fprintf(fs, "%.4f,%ld,%.4f,%.4f,%.4f,%.6f,%.4f,%.4f\n", static_cast<double>(j) / (Nd - 1), nsp[j], mm,
                     std::sqrt(var) / mm, sk, mj, cc, npk[j] ? speak[j] / npk[j] : NAN);
    }
    std::fclose(fs);
    const double mcen = nisi[jc] ? s1[jc] / nisi[jc] : NAN;
    std::printf("%s: %d x %d samples, %.0f s; centre: %ld spikes, mean ISI %.3f s (%.3f units), CV %.4f, mean peak %.3f\n",
                tag.c_str(), nt, Nd, nt * rs, nsp[jc], mcen, mcen / T_CA,
                nisi[jc] > 1 ? std::sqrt(std::max(0.0, s2[jc] / nisi[jc] - mcen * mcen)) / mcen : NAN,
                npk[jc] ? speak[jc] / npk[jc] : NAN);
    return 0;
}
