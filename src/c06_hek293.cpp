// c06_hek293.cpp -- counting theorem applied to the HEK293 Ca2+ spike trains (196 segments of the CSF paper data).
//
// For every segment (mean ISI Tav, ISI CV, spike width W, amplitude A) the cascade input is modelled as renewal square
// pulses: width w = W, off-interval mean Tav - W, off-interval CV = CV*Tav/(Tav - W), on-level u_p = S(kc C_on/(Kc+C_on)).
//   load=width : C_on = Cref (same amplitude for all cells; amplitudes are not comparable across records)
//   load=amp   : C_on = Cref * A / median(A over the segments of the same record)   (within-record amplitude weighting)
// Predicted stationary output: averaged cascade x*(ubar), ubar = u_p W / Tav (counting theorem), plus the first-order
// correction c_i/tau (proof_downstream.tex), for tau in the list.
//
// Usage: ./c06_hek293 [data=data/hek293/m1_data_train_stats.csv]
//                     [tau=60,300] [Cref=10] [load=width,amp] [out=results/c06_hek293.csv]
// Output columns: segment,record,ST,dose,protocol,Tav,CV,skew,W,amp,load,tau,ubar,node,name,xstar,rel_first
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include "cascade.hpp"
#include "cli.hpp"
#include "theory.hpp"

using namespace cnd;

struct Seg { std::string seg, record, st, protocol; double dose, Tav, CV, skew, W, amp; };

static std::vector<Seg> read_segments(const std::string& file) {
    std::ifstream in(file);
    if (!in) throw std::runtime_error("cannot open " + file);
    std::string line;
    std::getline(in, line);
    std::vector<std::string> head;
    { std::stringstream ss(line); std::string c; while (std::getline(ss, c, ',')) head.push_back(c); }
    auto col = [&](const std::string& n) {
        auto it = std::find(head.begin(), head.end(), n);
        if (it == head.end()) throw std::runtime_error("missing column " + n);
        return static_cast<std::size_t>(it - head.begin());
    };
    const auto iS = col("segment"), iR = col("record"), iT = col("ST"), iP = col("protocol"), iD = col("dose"),
               iA = col("Tav"), iC = col("CV"), iK = col("skew"), iW = col("W_median"), iM = col("amp_median");
    std::vector<Seg> v;
    while (std::getline(in, line)) {
        std::vector<std::string> f; std::stringstream ss(line); std::string c;
        while (std::getline(ss, c, ',')) f.push_back(c);
        v.push_back({f[iS], f[iR], f[iT], f[iP], std::atof(f[iD].c_str()), std::atof(f[iA].c_str()),
                     std::atof(f[iC].c_str()), std::atof(f[iK].c_str()), std::atof(f[iW].c_str()), std::atof(f[iM].c_str())});
    }
    return v;
}

int main(int argc, char** argv) {
    Args a(argc, argv);
    const std::string data = a.str("data", "data/hek293/m1_data_train_stats.csv");
    const auto taus = a.list("tau", {60, 300});
    const double Cref = a.num("Cref", 10.0);
    const auto loads = a.slist("load", {"width", "amp"});
    const auto segs = read_segments(data);

    std::map<std::string, std::vector<double>> amps;
    for (const auto& s : segs) amps[s.record].push_back(s.amp);
    std::map<std::string, double> amed;
    for (auto& kv : amps) { auto v = kv.second; std::sort(v.begin(), v.end()); amed[kv.first] = v[v.size() / 2]; }

    FILE* fo = open_out(a.str("out", "results/c06_hek293.csv"));
    std::fprintf(fo, "segment,record,ST,dose,protocol,Tav,CV,skew,W,amp,load,tau,ubar,node,name,xstar,rel_first\n");
    int skipped = 0;
    for (const auto& s : segs) {
        if (!(s.Tav > s.W && s.W > 0)) { ++skipped; continue; }
        const double mu = s.Tav - s.W, cv_off = s.CV * s.Tav / mu;
        for (const auto& ld : loads) {
            const double Con = (ld == "amp") ? Cref * s.amp / amed[s.record] : Cref;
            for (double tau : taus) {
                CascadePar p; p.tau = tau;
                const double up = p.u_of_C(Con), ub = up * s.W / s.Tav;
                const auto xs = averaged_state(p, ub);
                const auto rel = downstream_first_order(p, up, s.W, mu, cv_off);
                for (int i = 0; i < NN; ++i)
                    std::fprintf(fo, "%s,%s,%s,%g,%s,%.6g,%.6g,%.6g,%.6g,%.6g,%s,%g,%.8g,%d,%s,%.8g,%.6g\n", s.seg.c_str(),
                                 s.record.c_str(), s.st.c_str(), s.dose, s.protocol.c_str(), s.Tav, s.CV, s.skew, s.W, s.amp,
                                 ld.c_str(), tau, ub, i, NODE_NAME[i], xs[i], rel[i]);
            }
        }
    }
    std::fclose(fo);
    std::printf("%zu segments, %d skipped (Tav <= W)\n", segs.size(), skipped);
    return 0;
}
