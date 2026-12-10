#pragma once

#include "basalt/core/draft_cum.hpp"
#include <algorithm>
#include <array>
#include <string_view>
#include "basalt/models/qwen4exp/options.hpp"
#include "basalt/program/json_scan.hpp"

namespace basalt::models::qwen4exp::serve {

enum DualTokenClass : uint8_t {
    CLASS_CODE_FENCE = 1, CLASS_CODE_STRUCT = 2, CLASS_KANA = 4,
    CLASS_THINK_OPEN = 8, CLASS_THINK_CLOSE = 16,
};

inline uint8_t classify_dual_token(std::string_view piece) {
    if (piece.find("```") != piece.npos) return CLASS_CODE_FENCE | CLASS_CODE_STRUCT;
    if (std::any_of(piece.begin(), piece.end(), [](unsigned char c) { return c >= 0x80; })) {
        for (size_t i = 0; i < piece.size();) {
            const uint32_t cp = basalt::program::json::next_cp(piece, i);
            if ((cp >= 0x3041 && cp <= 0x309f) || (cp >= 0x30a1 && cp <= 0x30ff) ||
                (cp >= 0xff66 && cp <= 0xff9f)) return CLASS_KANA;
        }
        return 0;
    }
    if (piece.find_first_of("[]{}();=<>|&+*") != piece.npos || piece.find('\t') != piece.npos)
        return CLASS_CODE_STRUCT;
    const size_t first = piece.find_first_not_of(" \r\n");
    if (first == piece.npos) return std::count(piece.begin(), piece.end(), ' ') >= 2 ? CLASS_CODE_STRUCT : 0;
    piece.remove_prefix(first);
    piece = piece.substr(0, piece.find_last_not_of(" \r\n") + 1);
    constexpr std::string_view syntax[] = {
        "def", "class", "import", "from", "return", "for", "while", "elif", "else", "try", "except", "raise",
        "assert", "break", "continue", "yield", "None", "True", "False", "struct", "namespace", "constexpr",
        "template", "public", "private", "void", "auto", "const", "let", "function", "async", "await", "=>",
        ":", "::", "!=", "**", "//", "++", "--", "->", "%", "/", "-",
    };
    return std::find(std::begin(syntax), std::end(syntax), piece) != std::end(syntax) ? CLASS_CODE_STRUCT : 0;
}

class DualWindowRule {
public:
    void propose(bool block, int64_t pos) {
        block_ = block;
        pos_ = pos;
        proposed = 0;
    }
    bool matches(int64_t pos, int rows, bool own) const {
        return pos_ >= 0 && pos_ == pos && (own || rows == 1) && rows - 1 <= proposed;
    }
    int window(const float* chance, int n, int mtp_cap, int block_cap) const {
        if (pos_ < 0) return 0;
        basalt::core::DraftRule rule;
        state().fill(rule);
        return basalt::core::DraftRuleAdapt::window(rule, chance, std::min(n, proposed), block_ ? block_cap : mtp_cap);
    }
    void observe(int rows, int keep, double ms) {
        auto& adapt = block_ ? block_rule_ : mtp_rule_;
        adapt.observe(rows - 1, keep - 1);
        adapt.observe_ms(rows, ms);
    }
    void finish() { pos_ = -1; }
    bool block() const { return block_; }
    int proposed = 0;

private:
    const basalt::core::DraftRuleAdapt& state() const { return block_ ? block_rule_ : mtp_rule_; }
    basalt::core::DraftRuleAdapt mtp_rule_, block_rule_;
    int64_t pos_ = -1;
    bool block_ = false;
};

// Each request starts in MTP. A probe gives DFlash2 time to build an acceptance mean
// before comparing it with the cheaper MTP windows.
class DualDrafter {
public:
    bool block() const { return block_; }

    void proposed() {
        ++(block_ ? df2_steps : mtp_steps);
        pending_ = true;
    }

    void committed(uint8_t token_class, bool react = true) {
        const uint8_t old = recent_[next_];
        code_ += !!(token_class & CLASS_CODE_STRUCT) - !!(old & CLASS_CODE_STRUCT);
        kana_ += !!(token_class & CLASS_KANA) - !!(old & CLASS_KANA);
        recent_[next_] = token_class;
        next_ = (next_ + 1) % recent_.size();
        if (count_ < recent_.size()) ++count_;
        if (token_class & CLASS_CODE_FENCE) in_code_fence_ = !in_code_fence_;
        if (token_class & CLASS_THINK_OPEN) in_thinking_ = true;
        if (token_class & CLASS_THINK_CLOSE) in_thinking_ = false;
        if (react && (token_class & (CLASS_CODE_FENCE | CLASS_THINK_CLOSE))) probe_ready_ = true;
    }

    void reset_context() {
        recent_ = {};
        next_ = count_ = code_ = kana_ = 0;
        in_code_fence_ = in_thinking_ = probe_ready_ = false;
        conf_ema_ = 0;
    }

    bool in_code_fence() const { return in_code_fence_; }
    bool in_thinking() const { return in_thinking_; }
    float code_ratio() const { return count_ == 0 ? 0 : (float) code_ / count_; }
    float kana_ratio() const { return count_ == 0 ? 0 : (float) kana_ / count_; }
    float conf_ema() const { return conf_ema_; }

    void verified(int kept, bool own, const DualDraftOptions& options, const float* confidence = nullptr, int offered = 0) {
        if (!pending_) return;
        pending_ = false;
        if (!own) return;
        if (options.context && confidence != nullptr && offered > 0) {
            float sum = 0;
            for (int i = 0; i < offered; ++i) sum += confidence[i];
            const float sample = sum / offered;
            conf_ema_ = 0.875f * conf_ema_ + 0.125f * sample;
        }
        float& mean = block_ ? df2_mean_ : mtp_mean_;
        mean = dwell_ == 0 ? (float) kept : 0.875f * mean + 0.125f * kept;
        ++dwell_;
        if (block_) {
            if (dwell_ >= 12 && mean < std::max(options.demote, 1.10f * mtp_mean_)) switch_gear();
        } else if (mean < options.retain_mtp && should_promote(mean, options)) {
            switch_gear();
        }
    }

    int mtp_steps = 0;
    int df2_steps = 0;
    int gear_switches = 0;

private:
    bool should_promote(float mean, const DualDraftOptions& options) const {
        int cooldown = gear_switches == 0 ? 6 : options.probe_after * 3;
        int probe_after = options.probe_after;
        float promote = options.promote;
        if (options.context) {
            if ((in_code_fence_ || code_ratio() >= options.code_ratio) && dwell_ >= options.code_dwell &&
                mean >= options.code_min_mean && mean < options.code_max_mean)
                return true;
            if (!in_code_fence_ && kana_ratio() >= options.kana_ratio) {
                cooldown *= options.kana_cooldown;
                probe_after *= options.kana_cooldown;
                promote += options.kana_promote_bonus;
            }
        }
        return (dwell_ >= cooldown || (options.context && probe_ready_ && dwell_ >= options.code_dwell)) &&
               (mean >= promote || (dwell_ >= probe_after && mean >= 1.95f));
    }

    void switch_gear() {
        block_ = !block_;
        dwell_ = 0;
        probe_ready_ = false;
        ++gear_switches;
    }

    bool block_ = false;
    bool pending_ = false;
    int dwell_ = 0;
    float mtp_mean_ = 0.0f;
    float df2_mean_ = 0.0f;
    std::array<uint8_t, 16> recent_{};
    size_t next_ = 0, count_ = 0;
    int code_ = 0, kana_ = 0;
    bool in_code_fence_ = false, in_thinking_ = false, probe_ready_ = false;
    float conf_ema_ = 0.0f;
};

}  // namespace basalt::models::qwen4exp::serve
