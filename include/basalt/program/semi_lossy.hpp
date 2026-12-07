#pragma once

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <span>
#include <string_view>

namespace basalt::program {

template <class T>
bool parse_semi_lossy(std::string_view raw, T max, T& value) {
    T v{};
    const auto result = std::from_chars(raw.data(), raw.data() + raw.size(), v);
    if (result.ec != std::errc{} || result.ptr != raw.data() + raw.size() || !(v >= T{} && v <= max)) return false;
    value = v;
    return true;
}

inline constexpr int kSemiLossyMaxSkip = 8;

inline bool semi_lossy_token(int32_t id, bool control, std::span<const int64_t> eos) {
    return id >= 0 && !control && std::find(eos.begin(), eos.end(), id) == eos.end();
}

inline bool semi_lossy_ratio(float draft_lp, float best_lp, float log_threshold) {
    return std::isfinite(draft_lp) && std::isfinite(best_lp) && draft_lp - best_lp >= log_threshold;
}

template <class Safe>
int semi_lossy_prefix(std::span<const int32_t> ids, std::span<const float> conf, float threshold, Safe safe) {
    if (threshold <= 0.0f || ids.size() != conf.size()) return 0;
    size_t i = 0;
    while (i < ids.size() && conf[i] >= threshold && conf[i] <= 1.0f && safe(ids[i])) ++i;
    return (int) i;
}

}  // namespace basalt::program
