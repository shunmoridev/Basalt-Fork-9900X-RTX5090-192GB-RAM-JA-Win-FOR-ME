#include "basalt/program/think_temperature.hpp"

#include <array>
#include <cstdio>

int main() {
    using basalt::program::ThinkTemperature;
    constexpr int32_t open = 248068, close = 248069;
    constexpr basalt::program::ThinkTemperatures settings{0.9f, 0.6f, open, close};
    const std::array<int64_t, 4> prompt{open, close, 100, open};
    const int32_t picks[]{7, close, 8, open, 9};
    ThinkTemperature phase(settings, 0.8f, prompt);
    if (!phase.active() || phase.temperature() != 0.9f || phase.prefix(picks, 5) != 2 ||
        phase.temperature() != 0.9f) return 1;
    phase.commit(picks[0]);
    phase.commit(picks[1]);
    if (phase.temperature() != 0.6f || phase.prefix(picks + 2, 3) != 2) return 2;
    phase.commit(open);
    if (phase.temperature() != 0.9f || phase.prefix(picks + 4, 1) != 1) return 3;
    const std::array<int64_t, 5> continued{open, close, 100, open, close};
    const ThinkTemperature continued_phase(settings, 0.8f, continued);
    if (continued_phase.temperature() != 0.6f || continued_phase.prefix(picks, 5) != 4) return 4;
    const ThinkTemperature greedy(settings, 0.0f, prompt);
    if (greedy.active() || greedy.prefix(picks, 5) != 5) return 5;
    const ThinkTemperature single({0.9f, -1.0f, open, close}, 0.8f, continued);
    if (single.temperature() != 0.8f || single.prefix(picks, 5) != 4) return 6;
    const ThinkTemperature equal({0.9f, 0.9f, open, close}, 0.8f, prompt);
    if (equal.temperature() != 0.9f || equal.prefix(picks, 5) != 2) return 7;
    std::puts("phase temperatures preserve the boundary pick and discard its speculative tail");
}
