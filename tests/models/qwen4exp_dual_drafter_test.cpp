#include "../../src/models/qwen4exp/serve/dual_drafter.hpp"
#include "../../src/models/qwen4exp/load/ja_guard.hpp"

int main() {
    const basalt::models::qwen4exp::DualDraftOptions options;
    basalt::models::qwen4exp::serve::DualDrafter story, code, tool, speculative;
    const auto run = [&](auto& gear, int windows, int kept) {
        for (int i = 0; i < windows; ++i) {
            gear.proposed();
            gear.verified(kept, true, options);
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
}
