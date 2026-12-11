// One Haru Qwen35MoE conversation per pipe. serve/haru owns the codec, audio head, prompt and sampling.
//
//   start   -> "HARU", int32 hidden, int32 vocab, int32 pad id, int32 eop id, int32 max context
//   'F'     <- int32 n, int32 tokens[n], uint8 has_extra, [f32 extra[n][hidden]], uint8 want_logits
//           -> uint8 0, f32 hidden[hidden], f32 control[2] (PAD, EOP from the original head rows in FP32),
//              [f32 logits[vocab] with the PAD and EOP entries replaced by control]
//   'R'     <- (the next frame starts the conversation again at position 0) -> uint8 0
//   'Q'     <- quit
//   refused 'F' (context, token or engine error) -> uint8 1, int32 message length, message bytes
//   Refusal consumes the whole frame and resets the position to 0.
//
// Frames append in order and return the last row's outputs. All values are little-endian.
// stdout carries only replies. Other output goes to stderr.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"
#include "models/qwen35/adapter.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace basalt;

namespace {
std::FILE* g_out = nullptr;
constexpr int32_t kMaxRows = 1 << 20;

bool read_all(void* p, size_t n) { return n == 0 || std::fread(p, 1, n, stdin) == n; }
bool drain(size_t n) {
    char buffer[8192];
    while (n) {
        const size_t chunk = std::min(n, sizeof buffer);
        if (!read_all(buffer, chunk)) return false;
        n -= chunk;
    }
    return true;
}
void write_all(const void* p, size_t n) {
    if (n && std::fwrite(p, 1, n, g_out) != n) std::exit(3);
}
template<class T> bool get(T& v) { return read_all(&v, sizeof v); }

void refuse(const std::string& why) {
    const uint8_t status = 1;
    const int32_t len = (int32_t) why.size();
    write_all(&status, 1);
    write_all(&len, 4);
    write_all(why.data(), why.size());
    std::fflush(g_out);
}

int usage() {
    log::error("basalt-haru", "usage: basalt-haru --model PACK.basalt [--max-context N] [--vram-reserve-mib N]");
    return 2;
}
}  // namespace

int main(int argc, char** argv) {
    std::string pack;
    int max_context = 8192, reserve = -1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (i + 1 >= argc) return usage();
        if (a == "--model") pack = argv[++i];
        else if (a == "--max-context") max_context = std::atoi(argv[++i]);
        else if (a == "--vram-reserve-mib") reserve = std::atoi(argv[++i]);
        else return usage();
    }
    if (pack.empty() || max_context < 16) return usage();
    g_out = platform::take_stdout_for_replies();
    if (!g_out) {
        log::error("basalt-haru", "cannot keep the standard output for the replies");
        return 4;
    }

    core::ModelFile file;
    std::string err;
    if (!file.open(pack, err) || !file.load_meta(err) || !file.register_gguf_view(err)) {
        log::error("basalt-haru", "%s", err.c_str());
        return 1;
    }
    int32_t ids[2] = {-1, -1};
    {
        const GgufFile gg(pack);
        if (!gg.find("haru.output_control.weight")) {
            log::error("basalt-haru", "pack lacks the PAD and EOP rows in haru.output_control.weight");
            return 1;
        }
        const char* keys[2] = {"haru.pad_token_id", "haru.eop_token_id"};
        for (int k = 0; k < 2; ++k)
            if (const auto* v = gg.get(keys[k]); v && v->type == MetaType::U64) ids[k] = (int32_t) v->u;
    }
    if (ids[0] < 0 || ids[1] < 0) {
        log::error("basalt-haru", "%s is not a Haru pack (no haru.pad_token_id / haru.eop_token_id)", pack.c_str());
        return 1;
    }
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = max_context;
    req.sessions = 1;
    req.draft = false;
    req.spec = 0;
    if (reserve >= 0) {
        req.vram_reserve_given = true;
        req.vram_reserve_mib = reserve;
    }
    const auto adapter = models::qwen35::make_moe_adapter();
    model::Started start;
    platform::start_memory_watchdog(1ull << 30);
    const model::Result loaded = adapter->start(req, start);
    platform::stop_memory_watchdog();
    if (!loaded.ok()) {
        log::error("basalt-haru", "%s", loaded.message.c_str());
        return 1;
    }
    auto& slot = *start.sessions.at(0);
    const int32_t H = (int32_t) start.model->desc().n_embd, V = (int32_t) start.model->desc().n_vocab;
    write_all("HARU", 4);
    const int32_t hello[5] = {H, V, ids[0], ids[1], max_context};
    write_all(hello, sizeof hello);
    std::fflush(g_out);

    std::vector<int32_t> tokens;
    std::vector<float> extra, hidden((size_t) H), logits((size_t) V);
    float control[2];
    int64_t pos = 0;
    for (char op; get(op);) {
        if (op == 'Q') break;
        if (op == 'R') {
            pos = 0;
            const uint8_t ok = 0;
            write_all(&ok, 1);
            std::fflush(g_out);
            continue;
        }
        if (op != 'F') {
            log::error("basalt-haru", "unknown request %d", (int) op);
            return 5;
        }
        int32_t n = 0;
        uint8_t has_extra = 0, want_logits = 0;
        if (!get(n) || n <= 0 || n > kMaxRows) {
            log::error("basalt-haru", "a frame of %d rows", (int) n);
            return 5;
        }
        if (pos + n > max_context) {
            if (!drain((size_t) n * sizeof(int32_t)) || !get(has_extra)) return 5;
            if (has_extra && !drain((size_t) n * H * sizeof(float))) return 5;
            if (!get(want_logits)) return 5;
            const std::string why = "the frame passes the context: " + std::to_string(pos + n) + " of " + std::to_string(max_context) + " positions";
            pos = 0;
            refuse(why);
            continue;
        }
        tokens.resize((size_t) n);
        if (!read_all(tokens.data(), (size_t) n * 4) || !get(has_extra)) return 5;
        extra.resize(has_extra ? (size_t) n * H : 0);
        if (!read_all(extra.data(), extra.size() * 4) || !get(want_logits)) return 5;
        const model::Result r = slot.embedding_step(pos, tokens, extra, hidden, want_logits ? std::span<float>(logits) : std::span<float>(),
                                                    std::span<const int32_t>(ids, 2), std::span<float>(control, 2));
        if (!r.ok()) {
            pos = 0;
            refuse(r.message);
            continue;
        }
        pos += n;
        const uint8_t ok = 0;
        write_all(&ok, 1);
        write_all(hidden.data(), hidden.size() * 4);
        write_all(control, sizeof control);
        if (want_logits) {
            logits[(size_t) ids[0]] = control[0];
            logits[(size_t) ids[1]] = control[1];
            write_all(logits.data(), logits.size() * 4);
        }
        std::fflush(g_out);
    }
    return 0;
}
