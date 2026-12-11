// Replay one token per step for comparison with an independent reference.
//   haru_replay PACK TOKENS.txt EXTRA.f32|- OUT.bin [max_context] [vram_reserve_mib] [repeat]
// OUT.bin: int32 T, int32 H, int32 V, then f32 hidden[T][H] (final norm), f32 control[T][2] (exact PAD, EOP logits), f32 logits_last[V],
// f32 ms_per_position[T], f32 nll[T] (next-token negative log-probability, 0 at the last position).
#include "basalt/core/model_file.hpp"
#include "basalt/model/adapter.hpp"
#include "models/qwen35/adapter.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace basalt;

namespace {
void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 5) return 77;
    try {
        std::vector<int32_t> tokens;
        {
            std::ifstream f(argv[2]);
            std::stringstream ss;
            ss << f.rdbuf();
            std::string s = ss.str();
            for (char& c : s) if (c == ',') c = ' ';
            std::istringstream is(s);
            while (is >> std::ws && !is.eof()) {
                int32_t token;
                require(bool(is >> token), "invalid token id");
                tokens.push_back(token);
            }
        }
        require(!tokens.empty(), "no tokens");
        core::ModelFile file;
        std::string err;
        require(file.open(argv[1], err) && file.load_meta(err) && file.register_gguf_view(err), err);
        model::LoadRequest req;
        req.paths = {argv[1]};
        req.max_context = argc > 5 ? std::atoi(argv[5]) : 2048;
        req.sessions = 1;
        req.draft = false;
        req.spec = 0;
        if (argc > 6) {
            req.vram_reserve_given = true;
            req.vram_reserve_mib = std::atoi(argv[6]);
        }
        const auto adapter = models::qwen35::make_moe_adapter();
        model::Started start;
        model::Result r = adapter->start(req, start);
        require(r.ok(), r.message);
        auto& slot = *start.sessions.at(0);
        const auto& desc = start.model->desc();
        const size_t H = (size_t) desc.n_embd, V = (size_t) desc.n_vocab, T = tokens.size();
        for (int32_t token : tokens)
            require(token >= 0 && (size_t) token < V, "token id outside vocabulary");
        std::printf("%s\n", slot.info_words().c_str());
        std::vector<float> extra;
        if (std::string(argv[3]) != "-") {
            std::ifstream f(argv[3], std::ios::binary);
            extra.resize(T * H);
            f.read((char*) extra.data(), (std::streamsize) (extra.size() * sizeof(float)));
            require((size_t) f.gcount() == extra.size() * sizeof(float), "extra rows file is not T x H fp32");
        }
        const int32_t ids[2] = {248076, 248071};
        std::vector<float> hidden(T * H), control(T * 2), logits(V), step_logits(V), ms(T), nll(T, 0.0f);
        for (size_t t = 0; t < T; ++t) {
            const auto t0 = std::chrono::steady_clock::now();
            std::span<const float> row;
            if (!extra.empty()) row = std::span<const float>(extra.data() + t * H, H);
            r = slot.embedding_step((int64_t) t, std::span<const int32_t>(&tokens[t], 1), row,
                                    std::span<float>(hidden.data() + t * H, H),
                                    t + 1 == T ? std::span<float>(logits) : std::span<float>(step_logits),
                                    std::span<const int32_t>(ids, 2), std::span<float>(control.data() + t * 2, 2));
            require(r.ok(), r.message);
            ms[t] = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (t + 1 < T) {
                double mx = -1e300, sum = 0.0;
                for (float v : step_logits) mx = std::max(mx, (double) v);
                for (float v : step_logits) sum += std::exp((double) v - mx);
                nll[t] = (float) (mx + std::log(sum) - (double) step_logits[(size_t) tokens[t + 1]]);
            }
        }
        std::ofstream o(argv[4], std::ios::binary);
        const int32_t head[3] = {(int32_t) T, (int32_t) H, (int32_t) V};
        o.write((const char*) head, sizeof head);
        o.write((const char*) hidden.data(), (std::streamsize) (hidden.size() * 4));
        o.write((const char*) control.data(), (std::streamsize) (control.size() * 4));
        o.write((const char*) logits.data(), (std::streamsize) (logits.size() * 4));
        o.write((const char*) ms.data(), (std::streamsize) (ms.size() * 4));
        o.write((const char*) nll.data(), (std::streamsize) (nll.size() * 4));
        std::printf("wrote %zu positions; last PAD %.5f EOP %.5f\n", T, control[(T - 1) * 2], control[(T - 1) * 2 + 1]);
    } catch (const std::exception& e) {
        std::printf("FAIL %s\n", e.what());
        return 1;
    }
    return 0;
}
