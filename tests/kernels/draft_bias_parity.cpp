#include "basalt/kernels/head_topk.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/sampler.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

namespace {

using namespace basalt::kernels;

void check(cudaError_t status) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(1);
}

template <class T>
struct Device {
    T* p = nullptr;
    explicit Device(size_t n) { check(cudaMalloc(&p, n * sizeof(T))); }
    explicit Device(const std::vector<T>& data) : Device(data.size()) {
        check(cudaMemcpy(p, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~Device() { cudaFree(p); }
};

template <class Launch>
double call_us(const Launch& launch) {
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    check(cudaEventRecord(start));
    constexpr int runs = 20;
    for (int i = 0; i < runs; ++i) launch();
    check(cudaEventRecord(stop));
    check(cudaEventSynchronize(stop));
    float ms = 0;
    check(cudaEventElapsedTime(&ms, start, stop));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    return ms * 1000.0 / runs;
}

bool check_add(const std::vector<float>& bias, const std::vector<int32_t>& ids, int rows, std::mt19937& rng) {
    const int width = (int) ids.size();
    std::vector<float> input((size_t) rows * width), got(input.size());
    for (float& x : input) x = (float) (int(rng() % 4096) - 2048) / 32.0f;
    Device<float> dev(input), db(bias);
    Device<int32_t> dm(ids);
    const auto valid = std::count_if(ids.begin(), ids.end(), [](int id) { return id >= 0; });
    Device<const float*> selected(std::vector<const float*>{db.p});
    for (int mode = 0; mode < 4; ++mode) {
        const bool mapped = mode & 1;
        const bool indirect = mode & 2;
        const int32_t* map = mapped ? dm.p : nullptr;
        const auto launch = [&] { add_vocab_bias(dev.p, rows, width, indirect ? nullptr : db.p, map, nullptr, indirect ? selected.p : nullptr); };
        check(cudaMemcpy(dev.p, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
        launch();
        check(cudaMemcpy(got.data(), dev.p, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < got.size(); ++i) {
            const int column = (int) (i % width);
            const int id = map ? ids[(size_t) column] : column;
            const double cpu = (double) input[i] + (id < 0 ? 0.0 : (double) bias[(size_t) id]);
            if (got[i] != (float) cpu) return false;
        }
        const double us = call_us(launch);
        const size_t bytes = rows * ((mapped ? valid : width) * (3 * sizeof(float)) +
                                      (mapped ? width * sizeof(int32_t) : 0));
        std::printf("add_vocab_bias %d x %d mapped=%d: %.1f us, %.1f GB/s, max absolute and relative error 0\n",
                    rows, width, mapped, us, bytes / (us * 1000));
    }
    return true;
}

bool check_head(int n_real, int width, int rows, std::mt19937& rng) {
    constexpr int hidden = head_topk::kHidden, stride = kLogprobStride;
    std::vector<uint16_t> x((size_t) rows * hidden);
    for (int j = 0; j < hidden; ++j) {
        const float value = (float) (int(rng() % 9) - 4) / 4.0f;
        x[(size_t) j] = (uint16_t) (std::bit_cast<uint32_t>(value) >> 16);
    }
    for (int t = 1; t < rows; ++t) std::copy_n(x.begin(), hidden, x.begin() + (size_t) t * hidden);
    std::vector<int8_t> weights((size_t) n_real * hidden);
    std::vector<float> scales((size_t) n_real), bias((size_t) width);
    std::vector<double> ref((size_t) n_real);
    std::vector<int32_t> map((size_t) width, -1), rank((size_t) n_real);
    std::iota(rank.begin(), rank.end(), 0);
    for (int id = 0; id < n_real; ++id) {
        scales[(size_t) id] = (float) (1 + rng() % 8) / 128.0f;
        bias[(size_t) id] = id % 3 ? 0.0f : -8.0f;
        map[(size_t) id] = n_real - 1 - id;
        double dot = 0;
        for (int j = 0; j < hidden; ++j) {
            auto& w = weights[(size_t) id * hidden + j];
            w = (int8_t) (int(rng() % 63) - 31);
            dot += std::bit_cast<float>((uint32_t) x[(size_t) j] << 16) * (double) w;
        }
        ref[(size_t) id] = dot * scales[(size_t) id];
    }
    if (!check_add(bias, map, std::min(rows, 8), rng)) return false;
    Device<uint16_t> dx(x);
    Device<int8_t> dw(weights);
    Device<float> ds(scales), db(bias), out((size_t) rows * stride);
    Device<int32_t> dm(map);
    Device<uint8_t> scratch(head_topk::scratch_bytes(width, rows));
    std::vector<float> scores((size_t) rows * stride);
    Device<const float*> selected(1);
    for (int mode = 0; mode < 4; ++mode) {
        const bool guarded = mode & 1;
        const bool indirect = mode & 2;
        const float* row_bias = guarded ? db.p : nullptr;
        check(cudaMemcpy(selected.p, &row_bias, sizeof(row_bias), cudaMemcpyHostToDevice));
        const auto score = [&](int id) { return ref[(size_t) id] + (guarded ? bias[(size_t) id] : 0.0f); };
        std::partial_sort(rank.begin(), rank.begin() + head_topk::kTop, rank.end(), [&](int a, int b) {
            const double sa = score(a), sb = score(b);
            return sa == sb ? a < b : sa > sb;
        });
        const auto launch = [&] {
            head_topk::run(dx.p, rows, rows, rows, dw.p, ds.p, dm.p, width, out.p, stride, scratch.p, nullptr,
                           indirect ? nullptr : row_bias, indirect ? selected.p : nullptr);
        };
        launch();
        check(cudaMemcpy(scores.data(), out.p, scores.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int t = 0; t < rows; ++t) {
            const float* row = scores.data() + (size_t) t * stride;
            for (int i = 0; i < head_topk::kTop; ++i) {
                const int id = std::bit_cast<int32_t>(row[2 + 2 * i]);
                if (id != rank[(size_t) i] || row[3 + 2 * i] != (float) score(id)) return false;
            }
        }
        const double us = call_us(launch);
        std::printf("head_topk %d rows %d vocabulary bias=%d: %.1f us, %.1f GB/s, max absolute and relative error 0\n",
                    rows, n_real, guarded, us, (double) n_real * hidden / (us * 1000));
    }
    return true;
}

}  // namespace

int main() {
    std::mt19937 rng(19037);
    return check_head(128, 128, 5, rng) && check_head(74919, 75008, 7, rng) &&
           check_head(74919, 75008, 25, rng) ? 0 : 1;
}
