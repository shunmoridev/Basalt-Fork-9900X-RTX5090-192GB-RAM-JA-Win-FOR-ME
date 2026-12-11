#pragma once

#include "basalt/program/grammar/grammar.hpp"

#include <algorithm>
#include <span>

namespace basalt::program {

inline bool unspaced_lowercase(std::string_view bytes) {
    return !bytes.empty() && std::all_of(bytes.begin(), bytes.end(), [](char c) { return c >= 'a' && c <= 'z'; });
}

class AnswerBias {
public:
    void start(const grammar::Vocab& vocab, int open, int close, std::span<const int64_t> prompt,
               std::span<const int64_t> reply) {
        *this = {};
        vocab_ = &vocab;
        open_ = open;
        close_ = close;
        for (auto i = prompt.rbegin(); i != prompt.rend(); ++i) {
            if (*i != open && *i != close) continue;
            thinking_ = *i == open;
            break;
        }
        for (auto id : reply) commit((int32_t) id);
    }

    bool enabled() const { return vocab_ != nullptr; }
    bool applies() const { return enabled() && !thinking_ && outside_code() && word_start_; }

    void commit(int32_t id) {
        if (!enabled()) return;
        if (id == open_ || id == close_) {
            thinking_ = id == open_;
            delimiter_ = ticks_ = 0;
            indent_ = 0;
            fence_ = closing_line_ = escaped_ = false;
            word_start_ = true;
        } else if (!thinking_ && id >= 0 && (size_t) id < vocab_->size()) {
            for (unsigned char c : vocab_->bytes(id)) {
                if (c == '`' && !escaped_ && !closing_line_) {
                    if (!ticks_) at_margin_ = indent_ <= 3;
                    ++ticks_;
                    word_start_ = true;
                } else {
                    if (ticks_) finish_ticks();
                    if (closing_line_) {
                        if (c == '\n') { fence_ = false; delimiter_ = 0; }
                        if (c != ' ' && c != '\t' && c != '\r') closing_line_ = false;
                    }
                    word_start_ = !(c == ' ' || (c >= 9 && c <= 13) || (c >= 'a' && c <= 'z') ||
                                    (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_');
                }
                if (c == '\n') indent_ = 0;
                else if (c == ' ' && indent_ < 4) ++indent_;
                else indent_ = 4;
                escaped_ = !delimiter_ && !ticks_ && c == '\\' && !escaped_;
            }
        }
    }

    // The last row may emit a boundary. Its successor must be drafted and verified with the incoming bias.
    int window_rows(const int32_t* drafts, int count) const {
        if (!enabled()) return count + 1;
        auto next = *this;
        const bool active = applies();
        for (int i = 0; i < count; ++i) {
            next.commit(drafts[i]);
            if (next.applies() != active) return i + 1;
        }
        return count + 1;
    }

private:
    bool outside_code() const {
        if (fence_) return false;
        return ticks_ ? ticks_ == delimiter_ : delimiter_ == 0;
    }
    void finish_ticks() {
        if (!delimiter_) {
            delimiter_ = ticks_;
            fence_ = at_margin_ && ticks_ >= 3;
        } else if (fence_) {
            closing_line_ = at_margin_ && ticks_ >= delimiter_;
        } else if (ticks_ == delimiter_) {
            delimiter_ = 0;
        }
        ticks_ = 0;
    }
    const grammar::Vocab* vocab_ = nullptr;
    int open_ = -1, close_ = -1;
    size_t delimiter_ = 0, ticks_ = 0;
    int indent_ = 0;
    bool fence_ = false, closing_line_ = false, at_margin_ = false, escaped_ = false;
    bool thinking_ = false, word_start_ = true;
};

}  // namespace basalt::program
