// inputs.hpp -- Ca2+ inputs as piecewise-constant segments (duration [s], C)
//   (a) renewal square pulses: pulse width w, amplitude C_on, baseline C_off, off-intervals i.i.d. with mean mu and
//       coefficient of variation cv, distribution family periodic | gamma | invgauss | lognormal
//   (b) traces of the author's Ca2+ model (external/m1_noiseform_sde.c, run with trace=1; CSV t,C,P,H in
//       model units; time unit 0.527 s) -> consecutive samples become segments
#pragma once
#include <cmath>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace cnd {

constexpr double T_CA = 0.527;  // s per Ca2+ model time unit (CSF paper)

struct Segment { double dur; double C; };

class OffInterval {
public:
    OffInterval(const std::string& family, double mu, double cv) : fam_(family), mu_(mu), cv_(cv) {
        if (fam_ != "periodic" && fam_ != "gamma" && fam_ != "invgauss" && fam_ != "lognormal")
            throw std::invalid_argument("unknown interval family: " + fam_);
        if (cv_ <= 0.0) fam_ = "periodic";
    }
    template <class RNG> double draw(RNG& rng) const {
        if (fam_ == "periodic") return mu_;
        if (fam_ == "gamma") {
            const double k = 1.0 / (cv_ * cv_);
            std::gamma_distribution<double> g(k, mu_ / k);
            return g(rng);
        }
        if (fam_ == "lognormal") {
            const double s2 = std::log(1.0 + cv_ * cv_);
            std::lognormal_distribution<double> g(std::log(mu_) - 0.5 * s2, std::sqrt(s2));
            return g(rng);
        }
        // inverse Gaussian, shape lam = mu/cv^2 (Michael, Schucany & Haas 1976)
        const double lam = mu_ / (cv_ * cv_);
        std::normal_distribution<double> N01(0.0, 1.0);
        std::uniform_real_distribution<double> U(0.0, 1.0);
        const double y = std::pow(N01(rng), 2);
        const double x = mu_ + mu_ * mu_ * y / (2 * lam) - mu_ / (2 * lam) * std::sqrt(4 * mu_ * lam * y + mu_ * mu_ * y * y);
        return (U(rng) <= mu_ / (mu_ + x)) ? x : mu_ * mu_ / x;
    }
    // skewness of the family at this cv (0 for periodic)
    double skew() const {
        if (fam_ == "periodic") return 0.0;
        if (fam_ == "gamma") return 2 * cv_;
        if (fam_ == "invgauss") return 3 * cv_;
        return 3 * cv_ + cv_ * cv_ * cv_;
    }
    const std::string& family() const { return fam_; }
    double mu() const { return mu_; }
    double cv() const { return fam_ == "periodic" ? 0.0 : cv_; }
private:
    std::string fam_;
    double mu_, cv_;
};

// generator of renewal square pulses; next() returns alternating pulse / off segments
template <class RNG>
class PulseTrain {
public:
    PulseTrain(const OffInterval& off, double w, double C_on, double C_off, RNG& rng)
        : off_(off), w_(w), on_(C_on), base_(C_off), rng_(rng) {}
    Segment next() {
        phase_ = !phase_;
        if (phase_) return {w_, on_};
        return {off_.draw(rng_), base_};
    }
private:
    OffInterval off_;
    double w_, on_, base_;
    RNG& rng_;
    bool phase_ = false;
};

// read a Ca2+ model trace (CSV with header t,C,...) into segments; time converted to seconds
inline std::vector<Segment> read_ca_trace(const std::string& file) {
    std::ifstream in(file);
    if (!in) throw std::runtime_error("cannot open " + file);
    std::string line;
    std::getline(in, line);
    std::vector<double> t, c;
    while (std::getline(in, line)) {
        std::stringstream ss(line);
        std::string a, b;
        std::getline(ss, a, ',');
        std::getline(ss, b, ',');
        t.push_back(std::atof(a.c_str()) * T_CA);
        c.push_back(std::atof(b.c_str()));
    }
    std::vector<Segment> seg;
    for (std::size_t i = 0; i + 1 < t.size(); ++i) seg.push_back({t[i + 1] - t[i], c[i]});
    return seg;
}

}  // namespace cnd
