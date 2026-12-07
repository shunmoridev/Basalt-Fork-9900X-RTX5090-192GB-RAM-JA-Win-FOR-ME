#include "models/qwen4exp/decode/mtp/common.hpp"

#include <cuda_fp16.h>

#include <cmath>
#include <fstream>
#include <random>

namespace K = basalt::kernels;
namespace {
constexpr int Width = 2048, Ff = 512, Top = 8, Experts = 12, Rows = 8;

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(2);
    }
}

template<class T> class Device {
public:
    explicit Device(size_t count) { check(cudaMalloc((void**) &p, count * sizeof(T))); }
    ~Device() { cudaFree(p); }
    T* p = nullptr;
};

double dot(const uint8_t* w, const float* x, int cols) {
    double sum = 0;
    for (int i = 0; i < cols; i += 32, w += 34) {
        __half_raw scale;
        std::memcpy(&scale.x, w, 2);
        double part = 0;
        for (int j = 0; j < 32; ++j) part += (double) (int8_t) w[2 + j] * x[i + j];
        sum += (double) __half2float(__half(scale)) * part;
    }
    return sum;
}

double comparison(const std::vector<float>& actual, const std::vector<float>& reference, const char* name) {
    double peak = 0, max_abs = 0, sq_error = 0, sq_ref = 0;
    size_t bits = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double diff = std::abs((double) actual[i] - reference[i]);
        if (!std::isfinite(diff)) std::exit(1);
        peak = std::max(peak, (double) std::abs(reference[i]));
        max_abs = std::max(max_abs, diff);
        sq_error += diff * diff;
        sq_ref += (double) reference[i] * reference[i];
        bits += std::memcmp(&actual[i], &reference[i], sizeof(float)) != 0;
    }
    const double relative = std::sqrt(sq_error / sq_ref);
    std::printf("%s: %zu/%zu bit differences, max abs %.8g, peak relative %.8g, relative L2 %.8g\n",
                name, bits, actual.size(), max_abs, max_abs / peak, relative);
    return relative;
}
}

int main(int argc, char** argv) {
    const auto layout = K::native_expert_layout(8, 8, Width, Ff);
    if (layout.up_off != 1114112 || layout.down_off != 2228224 || layout.bytes != 3342336) return 1;
    std::mt19937 rng(4);
    std::vector<uint8_t> weights(Experts * layout.bytes);
    if (argc > 1) {
        std::ifstream trained(argv[1], std::ios::binary);
        if (!trained.read((char*) weights.data(), (std::streamsize) weights.size())) return 2;
    } else {
        std::uniform_int_distribution<int> codes(-127, 127);
        std::uniform_real_distribution<float> scales(0.0001f, 0.0006f);
        for (size_t off = 0; off < weights.size(); off += 34) {
            const __half_raw scale = __float2half(scales(rng));
            std::memcpy(weights.data() + off, &scale.x, 2);
            for (int j = 0; j < 32; ++j) weights[off + 2 + j] = (uint8_t) codes(rng);
        }
    }
    std::uniform_real_distribution<float> inputs(-1.0f, 1.0f);
    std::vector<float> x(Rows * Width);
    for (float& value : x) value = inputs(rng);
    std::vector<int32_t> ids(Rows * Top);
    for (int t = 0; t < Rows; ++t)
        for (int k = 0; k < Top; ++k) ids[t * Top + k] = (2 * t + k) % Experts;
    std::vector<float> cpu(Rows * Top * Width);
    for (int i = 0; i < Rows * Top; ++i) {
        const uint8_t* w = weights.data() + ids[i] * layout.bytes;
        const float* input = x.data() + (i / Top) * Width;
        float hidden[Ff];
        for (int j = 0; j < Ff; ++j) {
            const double g = dot(w + j * layout.gu_row, input, Width);
            const double u = dot(w + layout.up_off + j * layout.up_row, input, Width);
            hidden[j] = (float) (g * u / (1 + std::exp(-g)));
        }
        for (int j = 0; j < Width; ++j)
            cpu[i * Width + j] = (float) dot(w + layout.down_off + j * layout.d_row, hidden, Ff);
    }

    Device<uint8_t> w(weights.size()), xq(K::native_q8_1_bytes(Width, Rows));
    Device<float> input(x.size()), result(cpu.size());
    Device<int32_t> routes(ids.size());
    Device<K::DmPlan> plan(1);
    Device<unsigned int> sync(K::kDmCap + 1);
    Device<uint8_t> scratch(std::max(K::dec_moe_vram_scratch_bytes(Ff), K::native_expert_scratch_bytes(layout, Rows * Top)));
    check(cudaMemcpy(w.p, weights.data(), weights.size(), cudaMemcpyHostToDevice));
    check(cudaMemcpy(input.p, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(routes.p, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    check(cudaMemset(sync.p, 0, (K::kDmCap + 1) * sizeof(unsigned int)));
    check(cudaMemset(plan.p, 0, sizeof(K::DmPlan)));
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaDeviceSynchronize());
    auto launch = [&](int rows, int i = 0) {
        basalt::core::mtp_detail::q8_routed_experts(layout, w.p, routes.p + i * Top, input.p + i * Width, rows, Top,
                                                  plan.p, sync.p, xq.p, scratch.p, result.p + i * Top * Width, stream);
    };
    auto read = [&](int rows) {
        check(cudaStreamSynchronize(stream));
        std::vector<float> out(rows * Top * Width);
        check(cudaMemcpy(out.data(), result.p, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        return out;
    };
    bool good = true;
    for (int rows : {1, 3, Rows}) {
        const int entries = rows * Top;
        check(cudaMemsetAsync(result.p, 0xff, cpu.size() * sizeof(float), stream));
        launch(rows);
        const auto direct = read(rows);
        K::native_expert_grouped(layout, plan.p->ptr, plan.p->start, plan.p->counts, plan.p->dst, plan.p->tok,
                                 entries, entries, xq.p, scratch.p, result.p, stream);
        const auto grouped = read(rows);
        for (int t = 0; t < rows; ++t) launch(1, t);
        const auto single = read(rows);
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        launch(rows);
        check(cudaStreamEndCapture(stream, &graph));
        check(cudaGraphInstantiate(&exec, graph, 0));
        check(cudaMemsetAsync(result.p, 0xff, cpu.size() * sizeof(float), stream));
        check(cudaGraphLaunch(exec, stream));
        const auto captured = read(rows);
        const size_t bytes = captured.size() * sizeof(float);
        std::printf("T=%d, top-%d\n", rows, Top);
        const bool graph_match = std::memcmp(captured.data(), direct.data(), bytes) == 0;
        const bool width_match = std::memcmp(single.data(), direct.data(), bytes) == 0;
        std::printf("graph vs direct: %s, batch vs individual rows: %s\n", graph_match ? "exact" : "DIFFERENT",
                    width_match ? "exact" : "DIFFERENT");
        const double gpu_err = comparison(direct, grouped, "GPU grouped reference");
        const double cpu_err = comparison(direct, {cpu.begin(), cpu.begin() + entries * Width}, "CPU dequant reference");
        good &= graph_match && width_match && gpu_err < 1e-5 && cpu_err < 0.025;
        cudaEvent_t start, stop;
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&stop));
        check(cudaEventRecord(start, stream));
        constexpr int repeats = 100;
        for (int j = 0; j < repeats; ++j) check(cudaGraphLaunch(exec, stream));
        check(cudaEventRecord(stop, stream));
        check(cudaEventSynchronize(stop));
        float ms = 0;
        check(cudaEventElapsedTime(&ms, start, stop));
        const auto distinct = std::min(Top + 2 * (rows - 1), Experts);
        const double us = 1000.0 * ms / repeats;
        std::printf("capture mean %.2f us, %.2f effective GB/s (%d distinct blobs)\n", us,
                    distinct * layout.bytes / (us * 1000.0), distinct);
        check(cudaEventDestroy(start));
        check(cudaEventDestroy(stop));
        check(cudaGraphExecDestroy(exec));
        check(cudaGraphDestroy(graph));
    }
    check(cudaStreamDestroy(stream));
    return good ? 0 : 1;
}
