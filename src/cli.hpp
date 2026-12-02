// cli.hpp -- key=value command-line parsing (same style as the Calcium kernels: ./prog key=value ...)
#pragma once
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <map>
#include <sstream>
#include <stdexcept>
#include <cstdlib>
#include <string>
#include <vector>
#include <cstdio>

namespace cnd {

class Args {
public:
    Args(int argc, char** argv) {
        for (int i = 1; i < argc; ++i) {
            std::string s(argv[i]);
            auto p = s.find('=');
            if (p == std::string::npos) throw std::invalid_argument("bad argument (expected key=value): " + s);
            kv_[s.substr(0, p)] = s.substr(p + 1);
        }
    }
    double num(const std::string& k, double def) const {
        auto it = kv_.find(k);
        return it == kv_.end() ? def : parse_num(k, it->second);
    }
    long integer(const std::string& k, long def) const {
        auto it = kv_.find(k);
        if (it == kv_.end()) return def;
        char* end = nullptr;
        errno = 0;
        const long v = std::strtol(it->second.c_str(), &end, 10);
        if (end == it->second.c_str() || *end != '\0' || errno == ERANGE) throw std::invalid_argument("not an integer: " + k + "=" + it->second);
        return v;
    }
    // list of positive numbers (throws otherwise)
    std::vector<double> poslist(const std::string& k, const std::vector<double>& def, bool allow_zero = false) const {
        const auto v = list(k, def);
        if (v.empty()) throw std::invalid_argument(k + " must not be empty");
        for (double x : v) if (!(x > 0 || (allow_zero && x == 0))) throw std::invalid_argument(k + " must be " + (allow_zero ? ">= 0" : "> 0"));
        return v;
    }
    // positive number (throws otherwise)
    double pos(const std::string& k, double def) const {
        const double v = num(k, def);
        if (!(v > 0)) throw std::invalid_argument(k + " must be > 0");
        return v;
    }
    static double parse_num(const std::string& k, const std::string& s) {
        char* end = nullptr;
        const double v = std::strtod(s.c_str(), &end);
        if (end == s.c_str() || *end != '\0' || !std::isfinite(v)) throw std::invalid_argument("not a finite number: " + k + "=" + s);
        return v;
    }
    std::string str(const std::string& k, const std::string& def) const {
        auto it = kv_.find(k);
        return it == kv_.end() ? def : it->second;
    }
    // comma-separated list of numbers, e.g. tau=60,300,1800
    std::vector<double> list(const std::string& k, const std::vector<double>& def) const {
        auto it = kv_.find(k);
        if (it == kv_.end()) return def;
        std::vector<double> v;
        std::stringstream ss(it->second);
        std::string item;
        while (std::getline(ss, item, ',')) v.push_back(parse_num(k, item));
        return v;
    }
    std::vector<std::string> slist(const std::string& k, const std::vector<std::string>& def) const {
        auto it = kv_.find(k);
        if (it == kv_.end()) return def;
        std::vector<std::string> v;
        std::stringstream ss(it->second);
        std::string item;
        while (std::getline(ss, item, ',')) v.push_back(item);
        return v;
    }
private:
    std::map<std::string, std::string> kv_;
};

// fopen that throws instead of returning NULL
inline FILE* open_out(const std::string& f) {
    FILE* fp = std::fopen(f.c_str(), "w");
    if (!fp) throw std::runtime_error("cannot write " + f);
    return fp;
}

}  // namespace cnd
