// c14_correction_map.cpp -- first-order prediction of the stationary means on the plane (mean cycle length, cycle CV).
//
// Zero-baseline square pulses of width w and level u_p = S(A_0)(Con), cycle lengths T (onset to onset) with mean m and
// standard deviation CV * m (the off-interval has mean mu = m - w and the same standard deviation):
//   ubar = u_p w/m,   Du = ubar^2 sigma_T^2/m = (u_p w)^2 CV^2/m,
//   rel_i = c_i/(tau x*_i) = theory.hpp::downstream_first_order_general(p, ubar, Du)        (Theorem 2, all 8 nodes).
// The prediction depends on the interval law only through (m, CV). The grid is logarithmic in m and linear in CV.
// The simulations that are compared with this map are runs of c03_downstream with mu = m - w and off-interval
// coefficient of variation CV * m/(m - w) (Makefile target c14).
//
// Usage: ./c14_correction_map [tau=60] [mmin=25] [mmax=280] [nm=121] [cvmax=1.1] [ncv=111] [w=5] [Con=10]
//                             [out=results/c14_correction_map]
// Output columns: tau,m,cv,ubar,Du,xstar4,rel0,...,rel7     (rel_i dimensionless; multiply by 100 for percent)
#include <cmath>
#include <cstdio>
#include "cascade.hpp"
#include "cli.hpp"
#include "theory.hpp"

using namespace cnd;

int main(int argc, char** argv) {
    Args a(argc, argv);
    const double tau = a.pos("tau", 60.0), mmin = a.pos("mmin", 25.0), mmax = a.pos("mmax", 280.0);
    const double cvmax = a.pos("cvmax", 1.1), w = a.pos("w", 5.0), Con = a.pos("Con", 10.0);
    const long nm = a.integer("nm", 121), ncv = a.integer("ncv", 111);
    if (nm < 2 || ncv < 2 || mmin <= w || mmax <= mmin) throw std::invalid_argument("need nm, ncv >= 2 and w < mmin < mmax");
    const std::string out = a.str("out", "results/c14_correction_map");

    CascadePar p; p.tau = tau; p.sigma = 0.0;
    const double up = p.u_of_C(Con);
    FILE* fm = open_out(out + ".meta");
    for (int k = 0; k < argc; ++k) std::fprintf(fm, "%s%s", argv[k], k + 1 < argc ? " " : "\n");
    std::fprintf(fm, "settings applied: tau=%g mmin=%g mmax=%g nm=%ld cvmax=%g ncv=%ld w=%g Con=%g; u_p=%.10g load q=u_p*w=%.10g\n",
                 tau, mmin, mmax, nm, cvmax, ncv, w, Con, up, up * w);
    std::fclose(fm);
    FILE* fo = open_out(out + ".csv");
    std::fprintf(fo, "tau,m,cv,ubar,Du,xstar4,rel0,rel1,rel2,rel3,rel4,rel5,rel6,rel7\n");
    for (long i = 0; i < nm; ++i) {
        const double m = mmin * std::pow(mmax / mmin, static_cast<double>(i) / (nm - 1));
        const double ub = up * w / m;
        const auto xs = averaged_state(p, ub);
        for (long j = 0; j < ncv; ++j) {
            const double cv = cvmax * static_cast<double>(j) / (ncv - 1);
            const double Du = ub * ub * cv * cv * m;  // ubar^2 (cv m)^2 / m
            const auto rel = downstream_first_order_general(p, ub, Du);
            std::fprintf(fo, "%g,%.8g,%.6g,%.8g,%.8g,%.8g", tau, m, cv, ub, Du, xs[4]);
            for (int n = 0; n < NN; ++n) std::fprintf(fo, ",%.8g", rel[n]);
            std::fprintf(fo, "\n");
        }
    }
    std::fclose(fo);
    std::printf("wrote %s.csv (%ld x %ld grid, tau = %g s)\n", out.c_str(), nm, ncv, tau);
    return 0;
}
