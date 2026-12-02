// c16_timescales.cpp -- relaxation times of the averaged cascade at its equilibrium, in units of tau and in seconds.
//
// Node i obeys tau dx_i/dt = (1 - x_i) a_i - x_i S(D_i), with a_0 = ubar and a_i = S(b x*_{p(i)}) at the equilibrium, so its
// own relaxation rate is lambda_i = (a_i + S(D_i))/tau (the diagonal entry of the Jacobian, which is lower triangular on the
// tree). The time constant 1/lambda_i is written for the reference pulse train and for the mean input of the Ca2+ model.
//
// Usage: ./c16_timescales [ubar=0.0397,0.0692] [tau=60,300]
// Output: results/c16_timescales.csv  ubar,node,name,xstar,rate_per_tau,time_const_tau,tau,time_const_s
#include <cstdio>
#include "cascade.hpp"
#include "cli.hpp"

using namespace cnd;

int main(int argc, char** argv) {
    Args a(argc, argv);
    const auto ubs = a.poslist("ubar", {0.0397, 0.0692});
    const auto taus = a.poslist("tau", {60, 300});
    FILE* f = open_out("results/c16_timescales.csv");
    std::fprintf(f, "ubar,node,name,xstar,rate_per_tau,time_const_tau,tau,time_const_s\n");
    for (double ub : ubs) {
        CascadePar p;
        const auto x = averaged_state(p, ub);
        for (int i = 0; i < NN; ++i) {
            const double act = (i == 0) ? ub : S(p.b * x[PARENT[i]]);
            const double rate = act + S(p.D(i));
            for (double tau : taus)
                std::fprintf(f, "%g,%d,%s,%.6f,%.6f,%.4f,%g,%.2f\n", ub, i, NODE_NAME[i], x[i], rate, 1.0 / rate, tau, tau / rate);
            std::printf("ubar=%g  %-14s x*=%.4f  rate %.4f/tau  time constant %.2f tau\n", ub, NODE_NAME[i], x[i], rate, 1.0 / rate);
        }
    }
    std::fclose(f);
    std::printf("wrote results/c16_timescales.csv\n");
    return 0;
}
