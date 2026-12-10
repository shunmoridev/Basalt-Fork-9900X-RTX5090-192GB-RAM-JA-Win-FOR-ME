#pragma once
#include <cstdint>
#include <cstddef>
#include <set>

namespace basalt::prefill::mmq {
void fixup_sizes(int type, int64_t w_rows, int64_t max_rows, std::set<size_t>& sizes);
}
