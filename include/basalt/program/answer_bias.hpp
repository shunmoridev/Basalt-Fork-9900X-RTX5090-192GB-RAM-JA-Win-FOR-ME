#pragma once

#include "basalt/program/grammar/grammar.hpp"

#include <algorithm>
#include <span>

namespace basalt::program {

inline bool lowercase_word_token(std::string_view bytes) {
    if (!bytes.empty() && bytes.front() == ' ') bytes.remove_prefix(1);
    return !bytes.empty() && std::all_of(bytes.begin(), bytes.end(), [](char c) { return c >= 'a' && c <= 'z'; });
}

inline int8_t answer_word_start(std::string_view token) {
    // Plain tokens leave no pending escape, indentation or delimiter to parse on the next row.
    if (token.empty() || token.find_first_of("\n\r\t\v\f`\\") != token.npos || token.back() == ' ') return -1;
    return static_cast<unsigned char>(token.back()) >= 0x80;
}

class AnswerBias {
public:
    void start(const grammar::Vocab& vocab, int open, int close, std::span<const int64_t> prompt,
               std::span<const int64_t> reply, std::span<const int8_t> word_starts = {}) {
        *this = {};
        vocab_ = &vocab;
        word_starts_ = word_starts;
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
            word_start_ = false;
        } else if (!thinking_ && id >= 0 && (size_t) id < vocab_->size()) {
            if (!ticks_ && !closing_line_ && (size_t) id < word_starts_.size() && word_starts_[id] >= 0) {
                word_start_ = word_starts_[id] != 0;
                indent_ = 4;
                escaped_ = false;
                return;
            }
            for (unsigned char c : vocab_->bytes(id)) {
                if (c == '`' && !escaped_ && !closing_line_) {
                    if (!ticks_) at_margin_ = indent_ <= 3;
                    ++ticks_;
                    word_start_ = false;
                } else {
                    if (ticks_) finish_ticks();
                    if (closing_line_) {
                        if (c == '\n') { fence_ = false; delimiter_ = 0; }
                        if (c != ' ' && c != '\t' && c != '\r') closing_line_ = false;
                    }
                    if (c != ' ' && !(c >= 9 && c <= 13))
                        word_start_ = c >= 0x80;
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
    std::span<const int8_t> word_starts_;
    const grammar::Vocab* vocab_ = nullptr;
    int open_ = -1, close_ = -1;
    size_t delimiter_ = 0, ticks_ = 0;
    int indent_ = 0;
    bool fence_ = false, closing_line_ = false, at_margin_ = false, escaped_ = false;
    // Only a word right after non-ASCII text counts: after ASCII symbols it is a path, a command or a tool argument.
    bool thinking_ = false, word_start_ = false;
};

}  // namespace basalt::program
