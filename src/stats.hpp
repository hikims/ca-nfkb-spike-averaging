// stats.hpp -- replicate statistics shared by the validation programs:
//   mean_se()   mean and standard error
//   cv_est()    cross-fitted control-variate estimate: Y - beta (Z - E0) with beta fitted on the other fold (index parity)
//   cv_boot()   that estimate with a replicate-bootstrap standard error (the coefficient is re-fitted in every resample)
#pragma once
#include <cmath>
#include <random>
#include <utility>
#include <vector>

namespace cnd {

inline std::pair<double, double> mean_se(const std::vector<double>& v) {
    double m = 0, m2 = 0;
    for (double x : v) { m += x; m2 += x * x; }
    m /= v.size();
    return {m, v.size() > 1 ? std::sqrt(std::max(0.0, m2 / v.size() - m * m) / (v.size() - 1)) : NAN};
}

inline double cv_est(const std::vector<double>& Y, const std::vector<double>& Z, double E0, const std::vector<long>& idx) {
    double est = 0;
    for (int f = 0; f < 2; ++f) {
        double my = 0, mz = 0; long n = 0;
        for (long r : idx) if (r % 2 != f) { my += Y[r]; mz += Z[r]; ++n; }
        double beta = 0;
        if (n > 1) {
            my /= n; mz /= n;
            double c = 0, v = 0;
            for (long r : idx) if (r % 2 != f) { c += (Y[r] - my) * (Z[r] - mz); v += (Z[r] - mz) * (Z[r] - mz); }
            beta = v > 0 ? c / v : 0.0;
        }
        for (long r : idx) if (r % 2 == f) est += Y[r] - beta * (Z[r] - E0);
    }
    return est / static_cast<double>(idx.size());
}

inline std::pair<double, double> cv_boot(const std::vector<double>& Y, const std::vector<double>& Z, double E0, long nboot,
                                         unsigned long seed) {
    const long R = static_cast<long>(Y.size());
    std::vector<long> all(R);
    for (long r = 0; r < R; ++r) all[r] = r;
    const double est = cv_est(Y, Z, E0, all);
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<long> pick(0, R - 1);
    std::vector<double> b(nboot);
    std::vector<long> idx(R);
    for (long k = 0; k < nboot; ++k) { for (auto& r : idx) r = pick(rng); b[k] = cv_est(Y, Z, E0, idx); }
    double m = 0, m2 = 0;
    for (double x : b) { m += x; m2 += x * x; }
    m /= nboot;
    return {est, std::sqrt(std::max(0.0, m2 / nboot - m * m))};
}

}  // namespace cnd
