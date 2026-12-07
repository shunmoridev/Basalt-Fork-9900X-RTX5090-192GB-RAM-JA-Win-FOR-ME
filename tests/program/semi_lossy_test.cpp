#include "basalt/program/options.hpp"
#include "basalt/program/semi_lossy.hpp"

#include <array>
#include <cstdio>
#include <limits>

using namespace basalt::program;

int main() {
    int failures = 0;
    const auto check = [&](bool ok, const char* name) {
        if (!ok) { std::printf("FAIL: %s\n", name); ++failures; }
    };
    const CommonOptions defaults;
    check(defaults.semi_lossy_target == 0 && defaults.semi_lossy_conf == 0 &&
          defaults.semi_lossy_max_skip == 0, "disabled defaults");
    float p = -1;
    for (const char* bad : {"", "nan", "inf", "-0.01", "1.01", "0.5x"})
        check(!parse_semi_lossy(bad, 1.0f, p) && p == -1, bad);
    check(parse_semi_lossy("0", 1.0f, p) && p == 0, "probability lower bound");
    check(parse_semi_lossy("1", 1.0f, p) && p == 1, "probability upper bound");
    int m = -1;
    for (const char* bad : {"", "-1", "9", "1.5", "4x", "999999999999999"})
        check(!parse_semi_lossy(bad, kSemiLossyMaxSkip, m) && m == -1, bad);
    check(parse_semi_lossy("8", kSemiLossyMaxSkip, m) && m == 8, "skip upper bound");

    check(semi_lossy_ratio(-2, -1, -1), "target ratio includes equality");
    check(!semi_lossy_ratio(-3, -1, -1), "target ratio rejects the weaker draft");
    check(!semi_lossy_ratio(-std::numeric_limits<float>::infinity(), -1, -1), "target ratio needs a scored draft");
    constexpr std::array<int64_t, 2> eos = {8, 9};
    const auto safe = [&](int32_t id) { return semi_lossy_token(id, id == 7, eos); };
    check(safe(1) && !safe(-1) && !safe(7) && !safe(8) && !safe(9), "ordinary, invalid, control and EOS IDs");
    const std::array<float, 2> high = {0.99f, 0.95f};
    const std::array<float, 2> bad_conf = {1.5f, std::numeric_limits<float>::quiet_NaN()};
    check(semi_lossy_prefix(std::array<int32_t, 2>{1, 2}, high, 0.95f, safe) == 2, "block includes equality");
    check(semi_lossy_prefix(std::array<int32_t, 2>{1, 2}, high, 0.96f, safe) == 1, "low confidence ends the prefix");
    check(semi_lossy_prefix(std::array<int32_t, 2>{1, 2}, high, 0, safe) == 0, "disabled gate");
    check(semi_lossy_prefix(std::array<int32_t, 2>{1, 2}, bad_conf, 0.95f, safe) == 0, "invalid confidence");
    check(semi_lossy_prefix(std::array<int32_t, 2>{1, 7}, high, 0.95f, safe) == 1, "control ends the prefix");
    check(semi_lossy_prefix(std::array<int32_t, 2>{1, 8}, high, 0.95f, safe) == 1, "EOS ends the prefix");
    return failures ? 1 : 0;
}
