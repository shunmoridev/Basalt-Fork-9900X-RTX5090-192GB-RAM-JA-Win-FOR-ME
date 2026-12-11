#include "basalt/program/answer_bias.hpp"
#include "../../src/models/qwen4exp/load/ja_guard.hpp"

#include <array>
#include <cstdio>

int main() {
    using namespace basalt::program;
    using basalt::models::qwen4exp::standing_ja_token;
    auto check = [](bool ok, const char* what) {
        if (!ok) std::fprintf(stdout, "failed: %s\n", what);
        return ok;
    };
    for (const char* bad : {"", " lower", "lower ", "lower2", "LOW", "Title", "a-b", "a_b", "\xc3\xa9"})
        if (!check(!unspaced_lowercase(bad), bad)) return 1;
    if (!check(unspaced_lowercase("therefore") && unspaced_lowercase("a"), "lowercase")) return 1;
    for (const char* hit : {"x\xed\x95\x9c", "\xe3\x84\xb1", "\xff\xd0\x96", "\xea\x99\x80", "\xd1\x8f!"})
        if (!check(standing_ja_token(hit), "standing script")) return 1;
    for (const char* miss : {"Latin", "\xed\x95", "\xe3\x81\x82", "\xe8\xa9\x95", "\xf0\x80\x90\x90"})
        if (!check(!standing_ja_token(miss), "allowed script")) return 1;

    enum { open, close, tick, two, fence, word, kana, space, capital, whole, newline };
    grammar::Vocab vocab({"", "", "`", "``", "```", "word", "\xe3\x81\x82", " ", "S", "`abc`", "\n"}, {});
    AnswerBias slot;
    if (!check(!slot.applies(), "disabled")) return 1;
    slot.start(vocab, open, close, std::array<int64_t, 1>{open}, {});
    slot.commit(fence);
    if (!check(!slot.applies(), "thinking ignores fences")) return 1;
    slot.commit(close);
    auto other = slot;
    const std::array<int32_t, 3> draft{kana, tick, word};
    if (!check(slot.window_rows(draft.data(), 3) == 2 && slot.applies(), "uncommitted draft boundary")) return 1;
    slot.commit(tick);
    slot.commit(two);
    slot.commit(word);
    slot.commit(tick);
    if (!check(!slot.applies() && other.applies(), "split fence stays local")) return 1;
    slot.commit(two);
    slot.commit(kana);
    if (!check(!slot.applies(), "backticks inside a fenced line")) return 1;
    slot.commit(newline);
    slot.commit(tick);
    slot.commit(two);
    slot.commit(newline);
    slot.commit(kana);
    if (!check(slot.applies(), "split closing fence")) return 1;
    slot.commit(kana);
    slot.commit(whole);
    if (!check(slot.applies(), "inline span within one token")) return 1;
    slot.commit(kana);
    slot.commit(tick);
    slot.commit(word);
    if (!check(!slot.applies(), "inline body")) return 1;
    slot.commit(tick);
    if (!check(slot.applies(), "inline close")) return 1;
    for (int id : {space, capital, word}) {
        slot.commit(id);
        if (!check(!slot.applies(), "space or word continuation")) return 1;
        slot.commit(kana);
        if (!check(slot.applies(), "unspaced Japanese prose")) return 1;
    }
    const std::array<int32_t, 16> tokens{kana, space, word, kana, open, fence, close, newline,
                                         fence, newline, word, newline, fence, newline, kana, word};
    for (int width = 1; width <= 8; ++width) {
        AnswerBias scalar, speculative;
        scalar.start(vocab, open, close, {}, {});
        speculative = scalar;
        for (size_t pos = 0; pos < tokens.size();) {
            const int available = std::min(width, (int) (tokens.size() - pos));
            const int rows = speculative.window_rows(tokens.data() + pos, available - 1);
            const bool draft_bias = speculative.applies();
            for (int i = 0; i < rows; ++i) {
                if (!check(draft_bias == scalar.applies(), "draft and target positions")) return 1;
                scalar.commit(tokens[pos]);
                speculative.commit(tokens[pos++]);
            }
        }
    }
    AnswerBias resumed;
    resumed.start(vocab, open, close, std::array<int64_t, 3>{fence, close, open},
                  std::array<int64_t, 4>{word, close, tick, word});
    if (!check(!resumed.applies(), "resumed code span")) return 1;
    resumed.commit(tick);
    return check(resumed.applies(), "resumed answer") ? 0 : 1;
}
