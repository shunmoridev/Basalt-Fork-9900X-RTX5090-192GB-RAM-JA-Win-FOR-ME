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
    for (const char* bad : {"", " ", "  lower", "\tlower", "lower ", "lower2", "LOW", "Title", "a-b", "a_b", "\xc3\xa9"})
        if (!check(!lowercase_word_token(bad), bad)) return 1;
    if (!check(lowercase_word_token("therefore") && lowercase_word_token("a") && lowercase_word_token(" timeframe"), "lowercase")) return 1;
    for (const char* hit : {"x\xed\x95\x9c", "\xe3\x84\xb1", "\xff\xd0\x96", "\xea\x99\x80", "\xd1\x8f!"})
        if (!check(standing_ja_token(hit), "standing script")) return 1;
    for (const char* miss : {"Latin", "\xed\x95", "\xe3\x81\x82", "\xe8\xa9\x95", "\xf0\x80\x90\x90"})
        if (!check(!standing_ja_token(miss), "allowed script")) return 1;

    enum { open, close, tick, two, fence, word, kana, space, capital, whole, newline, digit, underscore, spaced, quote };
    grammar::Vocab vocab({"", "", "`", "``", "```", "word", "\xe3\x81\x82", " ", "S", "`abc`", "\n", "2", "_", " timeframe", "\""},
                         {});
    AnswerBias slot;
    if (!check(!slot.applies(), "disabled")) return 1;
    slot.start(vocab, open, close, std::array<int64_t, 1>{open}, {});
    slot.commit(fence);
    if (!check(!slot.applies(), "thinking ignores fences")) return 1;
    slot.commit(close);
    if (!check(!slot.applies(), "answer start")) return 1;
    slot.commit(kana);
    slot.commit(newline);
    auto other = slot;
    const std::array<int32_t, 3> draft{kana, tick, word};
    if (!check(slot.window_rows(draft.data(), 3) == 2 && slot.applies(), "uncommitted draft boundary")) return 1;
    const std::array<int32_t, 5> prose{kana, space, newline, kana, spaced};
    if (!check(slot.window_rows(prose.data(), 4) == 5 && slot.window_rows(prose.data(), 5) == 5,
               "full Japanese window through whitespace until the English word")) return 1;
    auto english = slot;
    english.commit(spaced);
    const std::array<int32_t, 5> run{space, spaced, word, digit, kana};
    if (!check(english.window_rows(run.data(), 5) == 5, "English run ends at Japanese")) return 1;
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
    if (!check(!slot.applies(), "inline span within one token")) return 1;
    slot.commit(kana);
    slot.commit(tick);
    slot.commit(word);
    if (!check(!slot.applies(), "inline body")) return 1;
    slot.commit(tick);
    if (!check(!slot.applies(), "inline close")) return 1;
    slot.commit(kana);
    slot.commit(space);
    if (!check(slot.applies(), "space after Japanese")) return 1;
    for (int id : {digit, capital, word, spaced}) {
        slot.commit(id);
        slot.commit(space);
        slot.commit(newline);
        if (!check(!slot.applies(), "space or word continuation")) return 1;
        slot.commit(kana);
        if (!check(slot.applies(), "unspaced Japanese prose")) return 1;
    }
    slot.commit(spaced);
    slot.commit(underscore);
    if (!check(!slot.applies(), "punctuation after ASCII")) return 1;
    slot.commit(kana);
    slot.commit(quote);
    if (!check(!slot.applies(), "ASCII symbol after Japanese")) return 1;
    const std::array<int32_t, 18> tokens{kana, space, spaced, word, digit, kana, open, fence, close, newline,
                                         fence, newline, word, newline, fence, newline, kana, word};
    std::vector<int8_t> endings;
    for (int32_t i = 0; (size_t) i < vocab.size(); ++i) endings.push_back(answer_word_start(vocab.bytes(i)));
    for (int width = 1; width <= 8; ++width) {
        AnswerBias scalar, speculative;
        scalar.start(vocab, open, close, {}, {});
        speculative.start(vocab, open, close, {}, {}, endings);
        for (size_t pos = 0; pos < tokens.size();) {
            const int available = std::min(width, (int) (tokens.size() - pos));
            const int rows = speculative.window_rows(tokens.data() + pos, available - 1);
            const bool draft_bias = speculative.applies();
            for (int i = 0; i < rows; ++i) {
                if (!check(draft_bias == scalar.applies(), "draft and target positions")) return 1;
                if (!check(speculative.applies() == scalar.applies(), "cached token transition")) return 1;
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
    resumed.commit(kana);
    return check(resumed.applies(), "resumed answer") ? 0 : 1;
}
