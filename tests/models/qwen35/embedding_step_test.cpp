// Requires a 35B Qwen35MoE pack.
#include "basalt/core/model_file.hpp"
#include "basalt/model/adapter.hpp"
#include "models/qwen35/adapter.hpp"
#include "models/qwen35/meta.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

using namespace basalt;

namespace {
void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}

void checked(const model::Result& result) { require(result.ok(), result.message); }

struct Output {
    std::vector<float> hidden, logits;
};

bool same(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

std::vector<Output> run(const std::string& path, int card_copies) {
    model::LoadRequest req;
    req.paths = {path};
    req.max_context = 128;
    req.sessions = 1;
    req.draft = false;
    req.spec = 0;
    if (card_copies > 0) {
        req.diag_tier_vram = card_copies;
        req.diag_tier_ram = 256;
    }
    const auto adapter = models::qwen35::make_moe_adapter();
    model::Started start;
    checked(adapter->start(req, start));
    auto& slot = *start.sessions.at(0);
    const auto& desc = start.model->desc();
    const std::string info = slot.info_words();
    std::printf("%s\n", info.c_str());
    require(info.find(" host_weight_bytes=") != std::string::npos &&
            (info.find(" host_weight_bytes=0 ") == std::string::npos) == (card_copies > 0), "incorrect placement");
    require(info.find("spill_experts=0 ") != std::string::npos, "experts spilled to disk");
    const std::vector<int32_t> ids{37, 11, 87, 56};
    const int32_t next[] = {32};
    const size_t H = (size_t) desc.n_embd, V = (size_t) desc.n_vocab;
    auto frame = [&](int pos, std::span<const int32_t> tokens, std::span<const float> extra) {
        Output out{std::vector<float>(H), std::vector<float>(V)};
        checked(slot.embedding_step(pos, tokens, extra, out.hidden, out.logits, {}, {}));
        require(std::all_of(out.hidden.begin(), out.hidden.end(), [](float x) { return std::isfinite(x); }) &&
                std::all_of(out.logits.begin(), out.logits.end(), [](float x) { return std::isfinite(x); }), "nonfinite frame");
        return out;
    };
    model::PrefillRequest prompt;
    prompt.tokens = ids.data();
    prompt.n_tokens = (int) ids.size() - 1;
    checked(slot.prefill_chunk(prompt));
    std::vector<float> ordinary(V);
    model::DecodeRequest decode;
    decode.pos = prompt.n_tokens;
    decode.tokens = &ids.back();
    decode.n_tokens = 1;
    decode.logits = ordinary.data();
    checked(slot.decode_window(decode));
    const Output text = frame(0, ids, {});
    require(same(text.logits, ordinary), "text prefill and ordinary decode logits differ");
    std::vector<float> extra(ids.size() * H);
    const Output zero = frame(0, ids, extra);
    require(same(zero.hidden, text.hidden) && same(zero.logits, text.logits), "zero extra changes output");
    for (size_t j = 0; j < H; ++j) extra[j] = (j & 1) ? 0.25f : -0.25f;
    const Output mixed = frame(0, ids, extra);
    require(!same(mixed.hidden, zero.hidden), "earlier audio row had no effect");
    const Output follow = frame((int) ids.size(), next, {});
    return {text, mixed, follow};
}
}  // namespace

int main(int argc, char** argv) {
    const char* path = argc >= 2 ? argv[1] : std::getenv("BASALT_TEST_QWEN35MOE_PACK");
    if (!path || !*path) {
        std::puts("SKIP set BASALT_TEST_QWEN35MOE_PACK to a 35B Qwen35MoE pack");
        return 77;
    }
    try {
        core::ModelFile file;
        std::string err;
        require(file.open(path, err) && file.load_meta(err) && file.register_gguf_view(err), err);
        const GgufFile gg(path);
        using namespace models::qwen35;
        require(is_moe(gg) && key_u(gg, "embedding_length") == 2048 && key_u(gg, "expert_count") == 256,
                "expected a 35B qwen35moe pack");
        const auto top_k = key_u(gg, "expert_used_count");
        require(top_k > 0 && top_k < 256, "invalid router top-k for the tier comparison");
        const auto gpu = run(path, 0), ram = run(path, (int) top_k);
        for (size_t i = 0; i < gpu.size(); ++i)
            require(same(gpu[i].hidden, ram[i].hidden) && same(gpu[i].logits, ram[i].logits), "tier outputs differ");
    } catch (const std::exception& e) {
        std::printf("FAIL %s\n", e.what());
        return 1;
    }
    std::puts("PASS");
    return 0;
}
