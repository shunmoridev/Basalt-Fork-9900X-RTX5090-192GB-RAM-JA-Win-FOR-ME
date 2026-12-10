#include "../../src/models/qwen4exp/serve/dual_drafter.hpp"
#include "../../src/models/qwen4exp/load/ja_guard.hpp"

int main() {
    using basalt::models::qwen4exp::DualDraftOptions;
    using namespace basalt::models::qwen4exp::serve;
    const DualDraftOptions options;
    DualDrafter story, code, tool, speculative;
    const auto run = [&](DualDrafter& gear, int windows, int kept, const DualDraftOptions& opts = DualDraftOptions{}) {
        for (int i = 0; i < windows; ++i) {
            gear.proposed();
            gear.verified(kept, true, opts);
        }
    };
    run(story, 80, 1);
    run(tool, 30, 4);
    if (story.block() || tool.block() || story.mtp_steps != 80 || tool.mtp_steps != 30) return 1;
    run(code, 5, 3);
    if (code.block()) return 2;
    run(code, 1, 3);
    if (!code.block() || code.gear_switches != 1) return 3;
    run(code, 20, 4);
    if (!code.block() || code.df2_steps != 20) return 4;
    run(code, 15, 1);
    if (code.block() || code.gear_switches != 2) return 5;
    for (int i = 0; i < 100; ++i) {
        speculative.proposed();
        speculative.verified(1, false, options);
    }
    if (speculative.block() || speculative.gear_switches) return 6;
    using basalt::models::qwen4exp::non_japanese_kanji;
    if (!non_japanese_kanji("\xe5\xaf\xb9\xe8\xb1\xa1") ||
        non_japanese_kanji("\xe8\xa9\x95\xe4\xbe\xa1") || non_japanese_kanji("\xe9\xa0\xb0") ||
        non_japanese_kanji("print(42)") || non_japanese_kanji("\xe5\xaf")) return 7;

    if (!(classify_dual_token("\n```") & CLASS_CODE_FENCE) || classify_dual_token("``") != 0 ||
        classify_dual_token("    ") != CLASS_CODE_STRUCT || classify_dual_token(" return") != CLASS_CODE_STRUCT ||
        classify_dual_token("\xe3\x81\x82\xe3\x82\xab") != CLASS_KANA || classify_dual_token("ordinary") != 0)
        return 8;

    DualDraftOptions context;
    context.context = true;
    DualDrafter fenced, structured, kana, fast_mtp;
    fenced.committed(CLASS_CODE_FENCE | CLASS_CODE_STRUCT);
    for (int i = 0; i < 16; ++i) {
        structured.committed(i < 5 ? 0 : CLASS_CODE_STRUCT);
        kana.committed(i < 6 ? CLASS_KANA : 0);
    }
    if (!fenced.in_code_fence() || structured.code_ratio() != 11.f / 16 || kana.kana_ratio() != 6.f / 16) return 9;
    run(fenced, 1, 2, context);
    run(structured, 1, 3, context);
    if (fenced.block() || structured.block()) return 10;
    run(fenced, 1, 2, context);
    run(structured, 1, 3, context);
    if (!fenced.block() || !structured.block()) return 11;
    fast_mtp.committed(CLASS_CODE_FENCE | CLASS_CODE_STRUCT);
    run(fast_mtp, 50, 4, context);
    if (fast_mtp.block() || fast_mtp.gear_switches != 0) return 12;

    for (int i = 0; i < 47; ++i) run(kana, 1, 2 + i % 2, context);
    if (kana.block()) return 13;
    run(kana, 1, 3, context);
    if (!kana.block()) return 14;
    kana.committed(0);
    if (kana.kana_ratio() != 5.f / 16) return 15;

    for (uint8_t boundary : {CLASS_CODE_FENCE, CLASS_THINK_CLOSE}) {
        DualDrafter reevaluate;
        if (boundary == CLASS_THINK_CLOSE) reevaluate.committed(CLASS_THINK_OPEN);
        if (reevaluate.in_thinking() != (boundary == CLASS_THINK_CLOSE)) return 16;
        run(reevaluate, 2, 3, context);
        if (reevaluate.block()) return 17;
        reevaluate.committed(boundary);
        run(reevaluate, 1, 3, context);
        if (!reevaluate.block() || reevaluate.in_thinking()) return 18;
    }
    DualDrafter closing;
    closing.committed(CLASS_CODE_FENCE, false);
    run(closing, 2, 3, context);
    run(closing, 12, 1, context);
    if (closing.block() || closing.gear_switches != 2) return 19;
    run(closing, 1, 3, context);
    closing.committed(CLASS_CODE_FENCE);
    if (closing.in_code_fence()) return 20;
    run(closing, 1, 3, context);
    if (!closing.block()) return 20;

    const float confidence[] = {0.75f, 0.25f};
    DualDrafter unchanged, fed_context, confidence_test;
    for (int i = 0; i < 120; ++i) {
        const int kept = i % 31 < 15 ? 3 : 1;
        fed_context.committed(i % 2 == 0 ? CLASS_CODE_FENCE : CLASS_KANA);
        run(unchanged, 1, kept);
        fed_context.proposed();
        fed_context.verified(kept, true, options, confidence, 2);
        if (fed_context.block() != unchanged.block() || fed_context.gear_switches != unchanged.gear_switches ||
            fed_context.mtp_steps != unchanged.mtp_steps || fed_context.df2_steps != unchanged.df2_steps ||
            fed_context.conf_ema() != 0) return 21;
    }
    confidence_test.committed(CLASS_THINK_OPEN);
    confidence_test.committed(CLASS_CODE_STRUCT | CLASS_KANA);
    confidence_test.proposed();
    confidence_test.verified(1, true, context, confidence, 2);
    if (confidence_test.conf_ema() != 0.0625f) return 22;
    confidence_test.reset_context();
    if (confidence_test.conf_ema() || confidence_test.code_ratio() || confidence_test.kana_ratio() ||
        confidence_test.in_thinking() || confidence_test.in_code_fence()) return 23;

    DualWindowRule rule;
    const float chances[] = {0.99f, 0.99f, 0.99f, 0.99f};
    if (rule.window(chances, 4, 3, 5) != 0) return 24;
    for (int i = 0; i < 12; ++i) {
        rule.propose(true, i);
        rule.proposed = 4;
        if (rule.matches(i + 1, 2, true) || rule.matches(i, 2, false) || rule.matches(i, 6, true)) return 25;
        const int rows = i % 2 + 1;
        if (!rule.matches(i, rows, rows > 1)) return 26;
        rule.observe(rows, 1, rows == 1 ? 1.0 : 10.0);
        rule.finish();
        if (rule.matches(i, 1, false)) return 27;
    }
    rule.propose(false, 12);
    rule.proposed = 4;
    if (rule.window(chances, 4, 3, 5) != 3) return 28;
    rule.propose(true, 13);
    rule.proposed = 4;
    if (rule.window(chances, 4, 3, 5) != 1) return 29;
    DualWindowRule cold;
    cold.propose(true, 0);
    cold.proposed = 4;
    if (cold.window(chances, 4, 3, 5) != 5) return 30;
    cold.proposed = 1;
    if (cold.window(chances, 4, 3, 5) != 2) return 31;
}
