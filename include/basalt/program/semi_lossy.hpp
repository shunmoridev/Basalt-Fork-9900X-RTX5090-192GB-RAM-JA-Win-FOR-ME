#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <span>
#include <string_view>

#include "basalt/program/options.hpp"
#include "basalt/program/tool_code_scope.hpp"

namespace basalt::program {

inline bool semi_lossy_loop_detected(std::span<const int32_t> consumed) {
    for (size_t period = 4; period <= 24; ++period) {
        const size_t copies = period >= 8 && period <= 16 ? 2 : 3;
        if (copies * period > consumed.size()) continue;
        const auto start = consumed.end() - copies * period;
        if (std::equal(start, consumed.end() - period, start + period)) return true;
    }
    return false;
}

inline bool parse_semi_lossy_scope(std::string_view raw, SemiLossyScope& value) {
    if (raw == "all") value = SemiLossyScope::All;
    else if (raw == "code") value = SemiLossyScope::Code;
    else if (raw == "code-safe") value = SemiLossyScope::CodeSafe;
    else if (raw == "code-tools") value = SemiLossyScope::CodeTools;
    else return false;
    return true;
}

enum TokenGuard : uint8_t {
    kNonAscii = 1 << 0, kDigit = 1 << 1, kOperator = 1 << 2, kStruct = 1 << 3, kLogicKw = 1 << 4,
};

inline constexpr std::string_view kCodeWhitespace = " \t\n\r\f\v";
inline constexpr std::array<std::string_view, 4> kCodeExcludedTags = {
    "<think>", "</think>", "<tool_call>", "</tool_call>",
};

inline uint8_t token_guard_flags(std::string_view bytes) {
    uint8_t flags = 0;
    for (unsigned char c : bytes) {
        if (c >= 0x80) flags |= kNonAscii;
        if (c >= '0' && c <= '9') flags |= kDigit;
        if (std::string_view("+-*/%<>=!&|^~?").find(c) != std::string_view::npos) flags |= kOperator;
        if (std::string_view("\n\r()[]{}:;,\"'`").find(c) != std::string_view::npos) flags |= kStruct;
    }
    const auto first = bytes.find_first_not_of(kCodeWhitespace);
    if (first == std::string_view::npos) return flags | kStruct;
    const auto word = bytes.substr(first, bytes.find_last_not_of(kCodeWhitespace) - first + 1);
    constexpr std::string_view keywords[] = {
        "not", "and", "or", "true", "false", "null", "none", "nil", "if", "else", "elif", "while", "for",
        "return", "break", "continue", "yield", "raise", "throw", "match", "case", "switch",
    };
    char lower[8];
    if (word.size() <= sizeof lower) {
        std::transform(word.begin(), word.end(), lower, [](char c) { return c >= 'A' && c <= 'Z' ? c + ('a' - 'A') : c; });
        if (std::find(std::begin(keywords), std::end(keywords), std::string_view(lower, word.size())) != std::end(keywords))
            flags |= kLogicKw;
    }
    return flags;
}

inline bool scoped_guard_blocks(SemiLossyScope scope, uint8_t target, uint8_t draft) {
    const uint8_t mask = scope == SemiLossyScope::CodeSafe ? kNonAscii | kDigit | kOperator | kStruct | kLogicKw : kNonAscii;
    return ((target | draft) & mask) != 0;
}

class CodeScopeTracker {
public:
    struct Token { std::string_view bytes; bool control; };
    explicit CodeScopeTracker(SemiLossyScope scope = SemiLossyScope::Code, bool marked_controls = false)
        : tools_(scope == SemiLossyScope::CodeTools), marked_controls_(tools_ && marked_controls) {}

    // Prompt text seeds the exclusions. Fence and raw-code detection start with the reply.
    void prompt(std::string_view bytes, bool control = false) {
        for (char c : bytes) {
            if (tools_) tool_byte(c, control);
            else tag_byte(c);
        }
    }
    template <class Text>
    bool advance_verified_prefix(std::span<const int32_t> ids, std::span<const int64_t> eos, Text text) {
        for (int32_t id : ids) {
            if (std::find(eos.begin(), eos.end(), id) != eos.end()) return false;
            consume(text(id));
        }
        return true;
    }
    bool in_code() const {
        if (tools_ && excluded_ == 2) return !tag_mask_ && tool_.in_code();
        return !excluded_ && !tag_mask_ && (fence_width_ > 0 || raw_ == Raw::Active) && line_ != Line::Markers && line_ != Line::Close;
    }
    // Return whether the entire token is eligible, including its boundaries. The copy used to probe a draft
    // never becomes request state until the corresponding tokens are emitted.
    bool consume(Token token) { return consume(token.bytes, token.control); }
    bool consume(std::string_view bytes, bool control = false) {
        bool body = !bytes.empty() && in_code();
        for (char c : bytes) {
            const bool was_excluded = excluded_ != 0;
            if (tools_ && (was_excluded || (marked_controls_ && control))) {
                body = tool_byte(c, control) && body;
                if (raw_ == Raw::Active) raw_ = Raw::Off;
                plain_line(c);
                continue;
            }
            const bool tagged = !marked_controls_ && tag_byte(c);
            if (was_excluded || excluded_) {
                if (tools_ && excluded_ == 2) tool_ = {};
                if (raw_ == Raw::Active) raw_ = Raw::Off;
                plain_line(c);
                body = false;
                continue;
            }
            fence_byte(c);
            if (!fence_width_ && line_ != Line::Markers && line_ != Line::Open) raw_byte(c);
            if (!tagged || !tag_mask_) body = body && in_code();
        }
        return !control && body && in_code();
    }

private:
    enum class Line : uint8_t { Indent, Markers, Open, Close, Text };
    enum class Raw : uint8_t { Prefix, Active, Off };
    enum class Language : uint8_t { Hash, Slash, Sql };
    enum class Lex : uint8_t { Text, Quote, LineComment, BlockComment };

    bool tool_byte(char c, bool control) {
        const auto before = excluded_;
        const bool track_tag = marked_controls_ ? control : before != 2 || tool_.text_controls();
        if (track_tag) tag_byte(c);
        if (!(before & 2) && (excluded_ & 2)) tool_ = {};
        if (before != 2 || excluded_ != 2 || control) return false;
        return tool_.consume(c);
    }

    bool tag_byte(char c) {
        uint8_t next = 0;
        const bool possible = tag_mask_ || c == '<';
        if (tag_mask_) {
            for (size_t i = 0; i < kCodeExcludedTags.size(); ++i) {
                const auto tag = kCodeExcludedTags[i];
                if (!(tag_mask_ & (1u << i)) || c != tag[tag_size_]) continue;
                if (tag_size_ + 1u == tag.size()) {
                    const auto bit = (uint8_t) (1u << (i / 2));
                    if (i % 2 == 0) excluded_ |= bit;
                    else excluded_ &= (uint8_t) ~bit;
                } else next |= (uint8_t) (1u << i);
            }
        }
        if (next) ++tag_size_;
        else if (c == '<') { next = 0x0f; tag_size_ = 1; }
        tag_mask_ = next;
        return possible;
    }

    void plain_line(char c) {
        line_ = c == '\n' ? Line::Indent : Line::Text;
        indent_ = 0;
    }
    void fence_byte(char c) {
        const bool newline = c == '\n';
        if (line_ == Line::Indent) {
            if (c == ' ' && indent_ < 3) { ++indent_; return; }
            if ((!fence_width_ && (c == '`' || c == '~')) || (fence_width_ && c == fence_)) {
                if (raw_ == Raw::Prefix) raw_ = Raw::Off;
                marker_ = c;
                markers_ = 1;
                line_ = Line::Markers;
                return;
            }
        } else if (line_ == Line::Markers) {
            if (c == marker_) { ++markers_; return; }
            if (fence_width_ && markers_ >= fence_width_ && (newline || c == ' ' || c == '\t' || c == '\r')) line_ = Line::Close;
            else if (!fence_width_ && markers_ >= 3) line_ = Line::Open;
            else line_ = Line::Text;
        }
        if (line_ == Line::Open && (newline || (marker_ == '`' && c == '`'))) {
            raw_ = Raw::Off;
            if (newline) { fence_ = marker_; fence_width_ = markers_; }
        } else if (line_ == Line::Open) return;
        if (line_ == Line::Close) {
            if (newline) fence_width_ = 0;
            else if (c == ' ' || c == '\t' || c == '\r') return;
        }
        plain_line(c);
    }

    static bool identifier(std::string_view word, bool path = false) {
        if (word.empty()) return false;
        return std::all_of(word.begin(), word.end(), [path](char c) {
            return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || (path && c == '.');
        });
    }
    bool raw_statement(std::string_view line) {
        for (const auto prefix : {"def ", "fn ", "pub fn ", "func ", "function "}) {
            if (!line.starts_with(prefix)) continue;
            language_ = line.starts_with("def ") ? Language::Hash : Language::Slash;
            const auto name = line.substr(std::string_view(prefix).size());
            return name.ends_with('(') && identifier(name.substr(0, name.size() - 1));
        }
        for (const auto prefix : {"class ", "pub struct ", "struct ", "impl ", "CREATE TABLE "}) {
            if (!line.starts_with(prefix)) continue;
            const auto name = line.substr(std::string_view(prefix).size());
            language_ = prefix == std::string_view("CREATE TABLE ") ? Language::Sql : (line.ends_with(':') ? Language::Hash : Language::Slash);
            return name.find_first_of("({:") != std::string_view::npos && identifier(name.substr(0, name.find_first_of(" ({:")));
        }
        if (line.starts_with("SELECT ") || line.starts_with("WITH ")) {
            language_ = Language::Sql;
            return line.starts_with("SELECT ") ? line.ends_with(" FROM") && line.size() > 12 : line.ends_with(" AS (");
        }
        if (line.starts_with("package ") || line.starts_with("import ")) {
            language_ = line.starts_with("import ") ? Language::Hash : Language::Slash;
            return line.ends_with('\n') && identifier(line.substr(line.find(' ') + 1, line.size() - line.find(' ') - 2), true);
        }
        if (line.starts_with("from ")) {
            language_ = Language::Hash;
            return line.size() > 13 && line.ends_with(" import ") && identifier(line.substr(5, line.size() - 13), true);
        }
        if (line.starts_with("#!/") || line.starts_with("#include <") || line.starts_with("#include \"")) {
            language_ = line.starts_with("#!/") ? Language::Hash : Language::Slash;
            return true;
        }
        if (line.starts_with("export ")) line.remove_prefix(7);
        for (const auto prefix : {"const ", "let ", "var "}) {
            if (!line.starts_with(prefix)) continue;
            language_ = Language::Slash;
            const auto name = line.substr(std::string_view(prefix).size());
            return name.ends_with('=') && identifier(name.substr(0, name.find_first_of(" =")));
        }
        return false;
    }
    void raw_byte(char c) {
        if (raw_ == Raw::Off) return;
        if (raw_ == Raw::Prefix) {
            if (!raw_size_ && kCodeWhitespace.find(c) != std::string_view::npos) return;
            if ((unsigned char) c >= 0x80 || raw_size_ == raw_prefix_.size()) { raw_ = Raw::Off; return; }
            raw_prefix_[raw_size_++] = c == '\r' ? '\n' : c;
            if (raw_statement({raw_prefix_.data(), raw_size_})) raw_ = Raw::Active;
            else if (c == '\n' || c == '\r') raw_ = Raw::Off;
            return;
        }
        const char prev = raw_prev_;
        raw_prev_ = c;
        if (lex_ == Lex::LineComment || lex_ == Lex::BlockComment) {
            if ((lex_ == Lex::LineComment && (c == '\n' || c == '\r')) || (lex_ == Lex::BlockComment && prev == '*' && c == '/')) {
                lex_ = Lex::Text;
                raw_prev_ = 0;
            }
            return;
        }
        // Fail closed on non-ASCII outside a recognized comment, including partial UTF-8 tokens.
        if ((unsigned char) c >= 0x80) { raw_ = Raw::Off; return; }
        if (lex_ == Lex::Quote) {
            if (c == quote_ && !escaped_) lex_ = Lex::Text;
            escaped_ = c == '\\' && !escaped_;
            raw_prev_ = 0;
        } else if (c == '\'' || c == '"' || (language_ == Language::Slash && c == '`')) {
            lex_ = Lex::Quote;
            quote_ = c;
            escaped_ = false;
        } else if ((language_ == Language::Hash && c == '#') || (language_ == Language::Slash && prev == '/' && c == '/') ||
                   (language_ == Language::Sql && prev == '-' && c == '-')) lex_ = Lex::LineComment;
        else if (language_ != Language::Hash && prev == '/' && c == '*') { lex_ = Lex::BlockComment; raw_prev_ = 0; }
    }

    std::array<char, 96> raw_prefix_{};
    size_t raw_size_ = 0;
    uint32_t fence_width_ = 0, markers_ = 0;
    Line line_ = Line::Indent;
    Raw raw_ = Raw::Prefix;
    Language language_ = Language::Slash;
    Lex lex_ = Lex::Text;
    char fence_ = 0, marker_ = 0, quote_ = 0, raw_prev_ = 0;
    uint8_t excluded_ = 0, tag_mask_ = 0, tag_size_ = 0, indent_ = 0;
    bool escaped_ = false;
    bool tools_, marked_controls_;
    ToolCodeScope tool_;
};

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
