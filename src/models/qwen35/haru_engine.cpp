// basalt-haru: one Haru conversation's backbone behind a binary pipe, for serve/haru (the Python side owns the codec, the
// audio head, the prompt and the sampling). It loads a qwen35moe pack with Haru's tensors and answers frames in order:
//
//   start   -> "HARU", int32 hidden, int32 vocab, int32 pad id, int32 eop id
//   'F'     <- int32 n, int32 tokens[n], uint8 has_extra, [f32 extra[n][hidden]], uint8 want_logits
//           -> uint8 0, f32 hidden[hidden], f32 control[2] (PAD, EOP from the original head rows in FP32),
//              [f32 logits[vocab] with the PAD and EOP entries replaced by control]
//   'R'     <- (the next frame starts the conversation again at position 0) -> uint8 0
//   'Q'     <- quit
//   a refused request -> uint8 1, int32 length, the message; the conversation is then reset.
//
// The rows of a frame are appended at the conversation's position; their outputs are the last row's. All values are
// little-endian. Everything the engine logs goes to stderr: stdout carries only the replies.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/model/adapter.hpp"
#include "models/qwen35/adapter.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#define dup _dup
#define dup2 _dup2
#define fileno _fileno
#else
#include <unistd.h>
#endif

using namespace basalt;

namespace {
FILE* g_out = nullptr;

bool read_all(void* p, size_t n) { return n == 0 || std::fread(p, 1, n, stdin) == n; }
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
    std::fprintf(stderr, "basalt-haru --model PACK.basalt [--max-context N] [--vram-reserve-mib N]\n");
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
    // the replies keep their own handle; anything else printed on stdout goes to stderr
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
#endif
    const int reply_fd = dup(fileno(stdout));
#ifdef _WIN32
    _setmode(reply_fd, _O_BINARY);   // a duplicate keeps stdout's text mode, which would turn each 0x0A into 0x0D 0x0A
#endif
    std::fflush(stdout);
    dup2(fileno(stderr), fileno(stdout));
    g_out = fdopen(reply_fd, "wb");
    if (!g_out) return 4;

    core::ModelFile file;
    std::string err;
    if (!file.open(pack, err) || !file.load_meta(err) || !file.register_gguf_view(err)) {
        std::fprintf(stderr, "basalt-haru: %s\n", err.c_str());
        return 1;
    }
    int32_t ids_found[2] = {-1, -1};
    {
        const GgufFile gg(pack);   // the speech control ids the converter wrote
        const char* keys[2] = {"haru.pad_token_id", "haru.eop_token_id"};
        for (int k = 0; k < 2; ++k)
            if (const auto* v = gg.get(keys[k]); v && v->type == MetaType::U64) ids_found[k] = (int32_t) v->u;
    }
    const int32_t ids[2] = {ids_found[0], ids_found[1]};
    if (ids[0] < 0 || ids[1] < 0) {
        std::fprintf(stderr, "basalt-haru: %s is not a Haru pack (no haru.pad_token_id / haru.eop_token_id)\n", pack.c_str());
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
    if (model::Result r = adapter->start(req, start); !r.ok()) {
        std::fprintf(stderr, "basalt-haru: %s\n", r.message.c_str());
        return 1;
    }
    auto& slot = *start.sessions.at(0);
    const int32_t H = (int32_t) start.model->desc().n_embd, V = (int32_t) start.model->desc().n_vocab;
    write_all("HARU", 4);
    const int32_t hello[4] = {H, V, ids[0], ids[1]};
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
            std::fprintf(stderr, "basalt-haru: unknown request %d\n", (int) op);
            return 5;
        }
        int32_t n = 0;
        uint8_t has_extra = 0, want_logits = 0;
        if (!get(n) || n <= 0 || n > max_context) return 5;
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
