#include "common.hpp"

namespace basalt::core {

using namespace mtp_detail;

const float* MtpDrafter::f32(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "f32") return (const float*) (dense_ + t.off);
    return nullptr;
}
const uint16_t* MtpDrafter::bf16(const char* name) const {
    for (const auto& t : tensors_)
        if (t.name == name && t.kind == "bf16") return t.dev ? (const uint16_t*) t.dev : (const uint16_t*) (dense_ + t.off);
    return nullptr;
}
const uint16_t* MtpDrafter::hc(const char* name) const {
    for (const auto& t : tensors_)
        if (t.name == name && t.kind == "fp8") return (const uint16_t*) t.dev;
    return bf16(name);
}
const void* MtpDrafter::q8(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "q8_0") return dense_ + t.off;
    return nullptr;
}

bool MtpDrafter::parse_index(const FileRange& index, std::vector<Tensor>& out, std::string& err) {
    std::vector<uint8_t> idx_text;
    if (!read_file(index, idx_text)) { err = "mtp: cannot open " + index.path; return false; }
    std::istringstream idx(std::string(idx_text.begin(), idx_text.end()));
    std::string line;
    while (std::getline(idx, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream is(line);
        Tensor t;
        is >> t.name >> t.kind >> t.rows >> t.cols >> t.off >> t.bytes;
        if (!is) { err = "mtp: malformed dense index line: " + line; return false; }
        out.push_back(t);
    }
    return true;
}

bool MtpDrafter::is_hc8_matrix(const Tensor& t) {
    return t.kind == "bf16" && t.name.find("hyper_connection") != std::string::npos &&
           t.name.find("input_mix_weight_") != std::string::npos && (uint64_t) t.rows * (uint64_t) t.cols * 2 == t.bytes;
}

namespace {
basalt::kernels::NativeExpertLayout q8_expert_layout(const ModelGeometry& g) {
    using namespace basalt::kernels;
    if (g.n_ff > 640 || !dec_moe_formats_ok(GGML_Q8_0, GGML_Q8_0, g.n_embd, g.n_ff, GGML_Q8_0, false)) return {};
    return native_expert_layout(GGML_Q8_0, GGML_Q8_0, g.n_embd, g.n_ff);
}
}  // namespace

bool mtp_detail::expert_bytes(const FileRange& section, const ModelGeometry& g, uint64_t& bytes,
                             basalt::kernels::NativeExpertLayout& q8, std::string& err) {
    using namespace basalt::kernels;
    bytes = section.size();
    const uint64_t q2 = cpu::q2_blob_bytes(g.n_embd, g.n_ff);
    if (g.n_expert > 0 && q2 > 0 && bytes == (uint64_t) g.n_expert * q2) return true;
    const auto native = q8_expert_layout(g);
    if (g.n_expert > 0 && native.bytes > 0 && bytes == (uint64_t) g.n_expert * native.bytes) {
        q8 = native;
        return true;
    }
    err = "mtp: " + section.path + " has an unexpected expert section size (" + std::to_string(bytes) + " bytes)";
    return false;
}

bool MtpDrafter::plan_bytes(const MtpFiles& files, const ModelGeometry& g, uint64_t& out, std::string& err) {
    uint64_t experts = 0;
    basalt::kernels::NativeExpertLayout q8;
    if (!expert_bytes(files.experts, g, experts, q8, err)) return false;
    uint64_t dense = files.dense.size();
    if (hc_fp8_loaded()) {   // the 2048-wide shape: the blob holds no down or up matrix; their FP8 rows beside it
        for (const auto& [name, c] : hc_fp8_all())
            if (name.rfind("mtp.", 0) == 0)
                dense += (((uint64_t) c.rows * c.cols + 255) & ~255ull) + (((uint64_t) c.rows * 2 + 255) & ~255ull);
    } else if (basalt::kernels::hc8_only()) {   // the dense blob without the matrices that are held as 8-bit copies only
        std::vector<Tensor> tensors;
        if (!parse_index(files.index, tensors, err)) return false;
        uint64_t kept = 0;
        for (const Tensor& t : tensors) {
            if (is_hc8_matrix(t)) continue;
            kept = ((kept + 255) & ~(uint64_t) 255) + t.bytes;
        }
        dense = kept;
    }
    out = dense + experts;
    return true;
}

ModelGeometry MtpDrafter::draft_geometry(const MtpFiles& files, const ModelGeometry& g) {
    using namespace basalt::kernels;
    ModelGeometry d = g;
    const uint64_t size = files.experts.size();
    const uint64_t q2 = cpu::q2_blob_bytes(g.n_embd, g.n_ff);
    const auto q8 = q8_expert_layout(g);
    if (q8.bytes > 0 && size >= q8.bytes && size % q8.bytes == 0) {
        // A Q8_0 blob is larger, and some expert counts give a size divisible by both blob sizes.
        std::vector<Tensor> tensors;
        std::string err;
        if (parse_index(files.index, tensors, err)) {
            for (const auto& t : tensors)
                if (t.name == "mlp.gate.weight" && t.rows > 0 && t.cols == g.n_embd) {
                    d.n_expert = t.rows;
                    return d;
                }
        }
    }
    if (q2 > 0 && size >= q2 && size % q2 == 0) d.n_expert = (int64_t) (size / q2);
    return d;
}

}
