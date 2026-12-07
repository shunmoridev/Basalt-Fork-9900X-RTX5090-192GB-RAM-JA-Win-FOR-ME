#include "basalt/program/options.hpp"
#include "basalt/program/semi_lossy.hpp"

#include <array>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using namespace basalt::program;

int main() {
    int failures = 0;
    const auto check = [&](bool ok, const char* name) {
        if (!ok) { std::printf("FAIL: %s\n", name); ++failures; }
    };
    const CommonOptions defaults;
    check(defaults.semi_lossy_target == 0 && defaults.semi_lossy_conf == 0 && defaults.dflash2_chain_conf == 0 &&
          defaults.semi_lossy_max_skip == 0 && defaults.semi_lossy_scope == SemiLossyScope::All, "disabled defaults");
    auto scope = defaults.semi_lossy_scope;
    check(parse_semi_lossy_scope("all", scope) && scope == SemiLossyScope::All, "all scope");
    check(parse_semi_lossy_scope("code", scope) && scope == SemiLossyScope::Code, "code scope");
    check(parse_semi_lossy_scope("code-safe", scope) && scope == SemiLossyScope::CodeSafe, "code-safe scope");
    for (const auto bad : {"", "CODE", "code_safe", "code-safe "})
        check(!parse_semi_lossy_scope(bad, scope) && scope == SemiLossyScope::CodeSafe, bad);
    check(parse_semi_lossy_scope("code-tools", scope) && scope == SemiLossyScope::CodeTools, "code-tools scope");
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

    std::vector<int32_t> tail;
    for (int i = 0; i < 32; ++i) tail.push_back(100 + i % 16);
    check(!semi_lossy_loop_detected(std::span<const int32_t>(tail).first(31)), "incomplete second RLE span");
    check(semi_lossy_loop_detected(tail), "synthetic repeated 16-token RLE span");
    tail.push_back(99);
    check(!semi_lossy_loop_detected(tail), "the guard clears when the emitted tail changes");
    constexpr std::array<int32_t, 16> rle_loop = {
        18412, 18412, 18412, 18412, 18412, 18412, 18412, 18412,
        18412, 18412, 18412, 18412, 18412, 18412, 18412, 18412,
    };
    tail.assign(rle_loop.begin(), rle_loop.end());
    tail.insert(tail.end(), rle_loop.begin(), rle_loop.end());
    check(semi_lossy_loop_detected(tail), "write_rs_rle repeated token trace");
    for (int period : {4, 17, 24}) {
        tail.clear();
        for (int i = 0; i < 3 * period; ++i) tail.push_back(i % period);
        check(!semi_lossy_loop_detected(std::span<const int32_t>(tail).first(2 * period)), "longer run needed");
        check(semi_lossy_loop_detected(tail), "three consecutive periods");
    }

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

    const auto tools = SemiLossyScope::CodeTools;
    check(scoped_guard_blocks(tools, kNonAscii, 0) && scoped_guard_blocks(tools, 0, kNonAscii) &&
          !scoped_guard_blocks(tools, kDigit | kOperator, kStruct), "code-tools protects non-ASCII on both sides");
    for (auto [path, code] : {std::pair{"app.py", true}, {"src/main.GO", true}, {"build/Makefile", true},
                             {"CMakeLists.txt", true}, {"docs/notes.md", false}, {"README.txt", false},
                             {"src.py/readme", false}, {"src.py/", false}, {"", false}}) {
        CodeScopeTracker call(tools);
        check(!call.consume("<tool_call><function=write_file><parameter=path>\n"), "XML tool framing");
        check(!call.consume(path) && !call.consume("\n</parameter><parameter=content>"), "XML path and key");
        check(call.consume("const char* s = \"hello\\n\"; a < b && b > c;\n") == code, path);
        check(!call.consume(ja), "Japanese XML body token is exact");
        check(call.consume("next") == code, "ASCII after Japanese XML body token");
        auto draft = call;
        check(!draft.consume("last</para") && !draft.consume("meter></function></tool_call>"), "split XML parameter close");
        check(!draft.consume("text after call"), "XML close leaves the tool body");
        check(call.consume("still inside") == code, "rejected draft does not advance emitted scope");
        check(!call.consume("value</tool_call>plain text"), "XML tool close mixed into a code token");
    }
    for (auto [path, code] : {std::pair{"a.ts", true}, {"a.rs", true}, {"a.cpp", true}, {"a.md", false}}) {
        CodeScopeTracker edit(tools);
        edit.consume("<tool_call><function=edit_file><parameter=File_Path>");
        edit.consume(path);
        edit.consume("</parameter><parameter=old_string>");
        check(!edit.consume("exact old line"), "XML old_string");
        edit.consume("</parameter><parameter=Target>");
        check(!edit.consume("exact target line"), "XML Target");
        edit.consume("</parameter><parameter=new_string>");
        check(edit.consume("a revised line") == code, "XML new_string");
        edit.consume("</parameter><parameter=Replacement>");
        check(edit.consume("another line") == code, "XML Replacement");
    }
    CodeScopeTracker ordered(tools);
    ordered.consume("<tool_call><function=write_file><parameter=content>");
    check(!ordered.consume("before a path"), "missing prior path");
    ordered.consume("</parameter><parameter=path>a.py</parameter><parameter=content>");
    check(ordered.consume("after the path"), "prior path unlocks the next parameter");
    ordered.consume("</parameter><parameter=file>a.md</parameter><parameter=content>");
    check(!ordered.consume("new non-code path"), "new path replaces the preceding code path");
    ordered.consume("</parameter></function></tool_call><tool_call><function=write_file><parameter=content>");
    check(!ordered.consume("other call"), "path state is local to a call");

    CodeScopeTracker json(tools);
    json.consume(R"(<tool_call>{"name":"write_file","other":[{"path":"fake.py"}],"arguments":{"path":")");
    check(!json.consume(R"(dir\\main.rs)"), "JSON path remains exact");
    json.consume(R"(","content":")");
    check(json.consume("fn main() {"), "JSON body");
    check(!json.consume(R"(\")") && !json.consume(R"(\\)") && !json.consume(R"(\n\t\r)"), "JSON escapes remain exact");
    check(!json.consume(R"(\u)") && !json.consume("00") && !json.consume("41") && json.consume("rest"), "split Unicode escape");
    check(!json.consume(ja) && json.consume("(); }"), "JSON Japanese body and following ASCII");
    check(!json.consume(R"(end","body":")") && json.consume("more"), "JSON boundary inside a token");
    check(!json.consume(R"("}}</tool_call>)") && !json.consume("outside"), "JSON close leaves the tool body");
    json.consume(R"(<tool_call>{"name":"edit_file","arguments":{"path":"a.md","old_string":")");
    check(!json.consume("exact old"), "JSON old_string");
    json.consume(R"(","new_string":")");
    check(!json.consume("Markdown"), "JSON non-code path");

    CodeScopeTracker patch(tools);
    patch.consume("<tool_call><function=apply_patch><parameter=content>\n*** Begin Patch\n");
    for (auto [path, code] : {std::pair{"src/main.py", true}, {"src/main.go", true}, {"notes.md", false}}) {
        check(!patch.consume(std::string("*** Update File: ") + path + "\n"), "apply_patch header");
        check(!patch.consume("@@\n") && !patch.consume("-old line\n") && !patch.consume(" context\n"), "patch hunk framing and old lines");
        check(!patch.consume("+a") && patch.consume("dded line") == code, "only code addition payload can relax");
        check(!patch.consume("\n"), "patch line ending is protected");
    }
    check(!patch.consume("*** End Patch\n</parameter>"), "patch end stays exact");
    CodeScopeTracker diff(tools);
    diff.consume(R"(<tool_call>{"name":"apply_patch","arguments":{"diff":"--- a/code.py\n+++ b/code.py\n@@ -1 +1 @@\n-old\n+f)");
    check(diff.consume("resh"), "unified diff recognizes JSON-escaped line endings");
    check(!diff.consume(R"(\u000a context\n+++ b/notes.md\n@@\n+a)") && !diff.consume("dd"), "unified diff resets the file class");
    check(!diff.consume(R"("}}</tool_call>)"), "unified diff tool close");
    CodeScopeTracker multi(tools);
    multi.consume("<tool_call><function=apply_patch><parameter=patch>--- a/notes.md\n+++ b/notes.md\n"
                  "@@ -1 +1 @@\n--- a/fake.py\n+++ b/fake.py\n@@ -4 +4 @@\n-old\n+a");
    check(!multi.consume("dded Markdown\n"), "a header-shaped addition cannot change its hunk's file type");
    multi.consume("--- a/real.go\n+++ b/real.go\n@@ -1 +1 @@\n-old\n+a");
    check(multi.consume("dded Go"), "a subsequent unified diff file uses its own path");

    CodeScopeTracker thought(tools, true);
    thought.prompt("<think>", true);
    thought.consume("</think>");  // ordinary text does not end reasoning in a marked stream
    thought.consume("<tool_call>", true);
    thought.consume("<function=write_file><parameter=path>a.py</parameter><parameter=content>");
    check(!thought.consume("reasoning"), "reasoning excludes even a marked tool call");
    thought.consume("</tool_call>", true);
    thought.consume("</think>", true);
    thought.consume("<tool_call><function=write_file><parameter=path>a.py</parameter><parameter=content>");
    check(!thought.consume("quoted tool"), "unmarked tool framing does not open a Qwen4 tool");
    thought.consume("<tool_call>", true);
    thought.consume("<function=write_file><parameter=path>a.py</parameter><parameter=content>");
    check(thought.consume("real content"), "marked tool call activates after reasoning");
    check(!thought.consume("ending <") && !thought.consume("/para") && !thought.consume("meter>"), "XML tag across token boundaries");
    check(!thought.consume("after parameter"), "closed parameter cannot relax");
    thought.consume("</tool_call>", true);
    thought.consume("\n```py\n");
    check(thought.consume("print('visible code')\n"), "tools scope also accepts fenced code");
    CodeScopeTracker raw_tools(tools);
    raw_tools.consume("def example():\n");
    check(raw_tools.consume("    return 1"), "tools scope also accepts raw code");
    return failures ? 1 : 0;
}
