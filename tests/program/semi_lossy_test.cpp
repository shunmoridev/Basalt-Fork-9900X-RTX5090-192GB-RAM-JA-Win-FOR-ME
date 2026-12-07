#include "basalt/program/options.hpp"
#include "basalt/program/semi_lossy.hpp"

#include <array>
#include <cstdio>
#include <limits>

using namespace basalt::program;

int main() {
    int failures = 0;
    const auto check = [&](bool ok, const char* name) {
        if (!ok) { std::printf("FAIL: %s\n", name); ++failures; }
    };
    const CommonOptions defaults;
    check(defaults.semi_lossy_target == 0 && defaults.semi_lossy_conf == 0 &&
          defaults.semi_lossy_max_skip == 0 && defaults.semi_lossy_scope == SemiLossyScope::All, "disabled defaults");
    auto scope = defaults.semi_lossy_scope;
    check(parse_semi_lossy_scope("all", scope) && scope == SemiLossyScope::All, "all scope");
    check(parse_semi_lossy_scope("code", scope) && scope == SemiLossyScope::Code, "code scope");
    check(parse_semi_lossy_scope("code-safe", scope) && scope == SemiLossyScope::CodeSafe, "code-safe scope");
    for (const auto bad : {"", "CODE", "code_safe", "code-safe "})
        check(!parse_semi_lossy_scope(bad, scope) && scope == SemiLossyScope::CodeSafe, bad);
    float p = -1;
    for (const char* bad : {"", "nan", "inf", "-0.01", "1.01", "0.5x"})
        check(!parse_semi_lossy(bad, 1.0f, p) && p == -1, bad);
    check(parse_semi_lossy("0", 1.0f, p) && p == 0, "probability lower bound");
    check(parse_semi_lossy("1", 1.0f, p) && p == 1, "probability upper bound");
    int m = -1;
    for (const char* bad : {"", "-1", "9", "1.5", "4x", "999999999999999"})
        check(!parse_semi_lossy(bad, kSemiLossyMaxSkip, m) && m == -1, bad);
    check(parse_semi_lossy("8", kSemiLossyMaxSkip, m) && m == 8, "skip upper bound");

    check(semi_lossy_ratio(-2, -1, -1), "target ratio includes equality");
    check(!semi_lossy_ratio(-3, -1, -1), "target ratio rejects the weaker draft");
    check(!semi_lossy_ratio(-std::numeric_limits<float>::infinity(), -1, -1), "target ratio needs a scored draft");
    constexpr std::array<int64_t, 2> eos = {8, 9};
    const auto safe = [&](int32_t id) { return semi_lossy_token(id, id == 7, eos); };
    check(safe(1) && !safe(-1) && !safe(7) && !safe(8) && !safe(9), "ordinary, invalid, control and EOS IDs");
    const std::array<float, 2> high = {0.99f, 0.95f};
    const std::array<float, 2> bad_conf = {1.5f, std::numeric_limits<float>::quiet_NaN()};
    check(semi_lossy_prefix(std::array<int32_t, 2>{1, 2}, high, 0.95f, safe) == 2, "block includes equality");
    check(semi_lossy_prefix(std::array<int32_t, 2>{1, 2}, high, 0.96f, safe) == 1, "low confidence ends the prefix");
    check(semi_lossy_prefix(std::array<int32_t, 2>{1, 2}, high, 0, safe) == 0, "disabled gate");
    check(semi_lossy_prefix(std::array<int32_t, 2>{1, 2}, bad_conf, 0.95f, safe) == 0, "invalid confidence");
    check(semi_lossy_prefix(std::array<int32_t, 2>{1, 7}, high, 0.95f, safe) == 1, "control ends the prefix");
    check(semi_lossy_prefix(std::array<int32_t, 2>{1, 8}, high, 0.95f, safe) == 1, "EOS ends the prefix");

    for (auto [header, close] : {std::pair{"```python\n", "```\n"}, {"~~~rust\n", "~~~~\t\n"},
                                {"   ```py\r\n", "   ```\r\n"}, {"````py\n", "````\n"}}) {
        CodeScopeTracker tracker;
        check(!tracker.consume(header) && tracker.in_code(), "fence header is excluded");
        check(tracker.consume("contents\n"), "fenced code body");
        auto window = tracker;
        check(!window.consume(close) && !window.consume("Following prose."), "mid-window close blocks prose");
        check(tracker.in_code(), "window probe leaves committed state unchanged");
    }
    CodeScopeTracker split;
    check(!split.consume("``") && !split.consume("`py") && !split.consume("thon") && !split.in_code(), "split info string");
    check(!split.consume("\nfirst") && split.in_code(), "token spanning the header remains exact");
    check(split.consume(" value\n"), "split fence body");
    check(!split.consume("``") && !split.consume("`\nprose") && !split.in_code(), "split close and prose in one token");
    CodeScopeTracker ending;
    ending.consume("```python\nbody\n");
    bool consumed_after_eos = false;
    const auto ending_text = [&](int32_t id) -> std::string_view {
        if (id == 1) return "```";
        consumed_after_eos = true;
        return "<|im_end|>";
    };
    check(!ending.advance_verified_prefix(std::array<int32_t, 3>{1, 8, 2}, eos, ending_text) &&
          !consumed_after_eos && !ending.in_code(), "an exact EOS in the verified prefix ends relaxation");
    for (const auto prose : {"Use `foo` inline.\n", "`def foo():` Explain it.\n", "``fn main()`` is an example.\n",
                             "    ```python\n", "```py`thon\n", "```py\r"}) {
        CodeScopeTracker tracker;
        check(!tracker.consume(prose) && !tracker.in_code(), prose);
    }
    CodeScopeTracker width;
    width.consume("````py\n");
    width.consume("```\n~~~~\n```` trailing text\n");
    check(width.in_code() && width.consume("inside\n"), "short, different and nonempty closing runs keep the fence open");
    check(!width.consume("`````\n") && !width.in_code(), "longer closing marker closes the fence");

    CodeScopeTracker excluded;
    excluded.prompt("<thi");
    excluded.prompt("nk>\n");
    check(!excluded.consume("```python\nx = 2\n```\n") && !excluded.in_code(), "prompt think tail suppresses fences");
    check(!excluded.consume("</think>\n"), "close tag itself is excluded");
    excluded.consume("<tool_");
    excluded.consume("call>\n");
    check(!excluded.consume("~~~\na\n~~~\n") && !excluded.in_code(), "split tool tag suppresses fences");
    excluded.consume("</tool_call>\n```python\n");
    check(excluded.consume("result"), "separate visible code after tool call");
    check(!excluded.consume("<think>more</think>"), "a token containing a whole reasoning region is protected");
    check(excluded.consume(" <= value"), "an operator with no tag prefix stays in the fence");

    constexpr auto ja = "\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e";
    for (auto [word, flag] : {std::pair{ja, kNonAscii}, {" 42", kDigit}, {" +=", kOperator}, {"\n", kStruct},
                             {" \t", kStruct}, {"['x']", kStruct}, {"  RETurn ", kLogicKw}}) {
        const auto flags = token_guard_flags(word);
        check((flags & flag) != 0, word);
        check(scoped_guard_blocks(SemiLossyScope::CodeSafe, flags, 0) &&
              scoped_guard_blocks(SemiLossyScope::CodeSafe, 0, flags), "code-safe protects both sides");
        check(scoped_guard_blocks(SemiLossyScope::Code, flags, 0) == (flag == kNonAscii), "code guards non-ASCII");
    }
    check(token_guard_flags(" field_name") == 0 && token_guard_flags(" forfeit") == 0, "ordinary ASCII words");

    for (auto raw : {"def foo():\n", "\tfn main() {\n", "package main\n", "SELECT id FROM", "const count = "}) {
        CodeScopeTracker tracker;
        for (const char& c : std::string_view(raw)) tracker.consume(std::string_view(&c, 1));
        check(tracker.in_code() && tracker.consume(" item"), raw);
    }
    for (auto prose : {"Here are a few ideas for your day.\n", "from our conversation, I think\n", "let me explain.\n",
                       "<think>\ndef foo():\n2 plus 2 is 4.</think>\nThe answer is 4.", "{\"key\": 42}", ja}) {
        CodeScopeTracker tracker;
        check(!tracker.consume(prose) && !tracker.in_code(), prose);
    }
    CodeScopeTracker raw;
    raw.consume("def foo():\n    # ");
    raw.consume(ja);
    check(raw.consume("\n    value"), "raw Python comment retains scope");
    check(!raw.consume(ja) && !raw.consume(" more text"), "non-ASCII outside a raw comment disarms scope");
    return failures ? 1 : 0;
}
