#pragma once

#include <algorithm>
#include "basalt/models/qwen4exp/options.hpp"

namespace basalt::models::qwen4exp::serve {

// Each request starts in MTP. A probe gives DFlash2 time to build an acceptance mean
// before comparing it with the cheaper MTP windows.
class DualDrafter {
public:
    bool block() const { return block_; }

    void proposed() {
        ++(block_ ? df2_steps : mtp_steps);
        pending_ = true;
    }

    void verified(int kept, bool own, const DualDraftOptions& options) {
        if (!pending_) return;
        pending_ = false;
        if (!own) return;
        float& mean = block_ ? df2_mean_ : mtp_mean_;
        mean = dwell_ == 0 ? (float) kept : 0.875f * mean + 0.125f * kept;
        ++dwell_;
        if (block_) {
            if (dwell_ >= 12 && mean < std::max(options.demote, 1.10f * mtp_mean_)) switch_gear();
        } else if (dwell_ >= (gear_switches == 0 ? 6 : options.probe_after * 3) && mean < 3.2f &&
                   (mean >= options.promote || (dwell_ >= options.probe_after && mean >= 1.95f))) {
            switch_gear();
        }
    }

    int mtp_steps = 0;
    int df2_steps = 0;
    int gear_switches = 0;

private:
    void switch_gear() {
        block_ = !block_;
        dwell_ = 0;
        ++gear_switches;
    }

    bool block_ = false;
    bool pending_ = false;
    int dwell_ = 0;
    float mtp_mean_ = 0.0f;
    float df2_mean_ = 0.0f;
};

}  // namespace basalt::models::qwen4exp::serve
