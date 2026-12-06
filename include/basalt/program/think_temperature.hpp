#pragma once

#include <cstdint>
#include <span>

namespace basalt::program {

struct ThinkTemperatures {
    float think = -1.0f;
    float answer = -1.0f;
    int32_t open = -1;
    int32_t close = -1;

    bool configured() const { return think >= 0.0f || answer >= 0.0f; }
};

class ThinkTemperature {
public:
    ThinkTemperature() = default;
    ThinkTemperature(ThinkTemperatures settings, float base, std::span<const int64_t> prompt)
        : settings_(settings), base_(base), active_(base > 0 && settings.configured() &&
                                                   settings.open >= 0 && settings.close >= 0) {
        if (!active_) return;
        for (auto it = prompt.rbegin(); it != prompt.rend(); ++it) {
            if (*it != settings.open && *it != settings.close) continue;
            thinking_ = *it == settings.open;
            break;
        }
    }

    bool active() const { return active_; }
    float temperature() const { return temperature(thinking_); }

    int prefix(const int32_t* tokens, int n) const {
        if (!active_) return n;
        const float outgoing = temperature();
        bool thinking = thinking_;
        for (int i = 0; i < n; ++i) {
            thinking = phase_after(tokens[i], thinking);
            if (temperature(thinking) != outgoing) return i + 1;
        }
        return n;
    }

    void commit(int32_t token) {
        if (active_) thinking_ = phase_after(token, thinking_);
    }

private:
    bool phase_after(int32_t token, bool thinking) const {
        if (token == settings_.open) return true;
        if (token == settings_.close) return false;
        return thinking;
    }

    float temperature(bool thinking) const {
        const float value = thinking ? settings_.think : settings_.answer;
        return value >= 0.0f ? value : base_;
    }

    ThinkTemperatures settings_;
    float base_ = 0.0f;
    bool active_ = false;
    bool thinking_ = false;
};

}  // namespace basalt::program
