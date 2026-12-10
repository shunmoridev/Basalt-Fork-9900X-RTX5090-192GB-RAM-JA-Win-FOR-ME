#pragma once

#include "basalt/models/qwen4exp/decode/verify.hpp"

namespace basalt::core {
inline constexpr int kSoloProfileStamps = 33;
uint64_t solo_aux_bytes(const ModelGeometry& g, const SessionState& ss, int rows, size_t slots, bool route_counts);
}
