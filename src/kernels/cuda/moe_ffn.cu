// src/kernels/cuda/moe_ffn.cu - the routed-expert FFN steps of moe_ffn.hpp (the decode experts' products: moe_tile.cu).
#include "basalt/kernels/moe_ffn.hpp"

#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>

namespace basalt::kernels::moe {
namespace {

constexpr int kMaxExperts = 512;       // top_k's shared probabilities
constexpr int kMaxUsed = 16;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// softmax and the n_used largest of a token's logits (a block of 256 threads per token)
__global__ void top_k_kernel(const float* __restrict__ logits, int ld, int n_expert, int n_used, int32_t* __restrict__ idx,
                             float* __restrict__ wgt) {
    __shared__ float p[kMaxExperts];
    __shared__ float red[32];
    __shared__ float top_v[kMaxUsed];
    __shared__ int top_i[kMaxUsed];
    pdl_wait();
    pdl_launch_dependents();
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nwarps = blockDim.x >> 5;
    const float* l = logits + (size_t) t * ld;
    float m = -INFINITY;
    for (int i = tid; i < n_expert; i += blockDim.x) m = fmaxf(m, l[i]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    m = red[0];
    for (int w = 1; w < nwarps; ++w) m = fmaxf(m, red[w]);
    __syncthreads();
    float z = 0.0f;
    for (int i = tid; i < n_expert; i += blockDim.x) {
        const float v = __expf(l[i] - m);
        p[i] = v;
        z += v;
    }
    z = warp_sum(z);
    if (lane == 0) red[warp] = z;
    __syncthreads();
    z = 0.0f;
    for (int w = 0; w < nwarps; ++w) z += red[w];
    __syncthreads();
    for (int i = tid; i < n_expert; i += blockDim.x) p[i] /= z;
    __syncthreads();
    if (tid < 32) {   // n_used rounds of arg-max over the warp's slice of the probabilities, ties to the lower expert
        float sum = 0.0f;
        for (int k = 0; k < n_used; ++k) {
            float bv = -1.0f;
            int bi = 0x7FFFFFFF;
            for (int i = lane; i < n_expert; i += 32)
                if (p[i] > bv) { bv = p[i]; bi = i; }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { top_v[k] = bv; top_i[k] = bi; p[bi] = -2.0f; }
            sum += bv;
            __syncwarp();
        }
        if (lane == 0) {
            const float inv = 1.0f / fmaxf(sum, 6.103515625e-5f);
            for (int k = 0; k < n_used; ++k) {
                idx[(size_t) t * n_used + k] = top_i[k];
                wgt[(size_t) t * n_used + k] = top_v[k] * inv;
            }
        }
    }
}

// One warp selects on corrected logits and normalizes only the selected original values.
__global__ void biased_top_k(const float* logits, const float* bias, int ld, int experts, int used, int32_t* ids, float* weights) {
    __shared__ float scores[kMaxExperts];
    const int lane = threadIdx.x;
    const float* row = logits + (size_t) blockIdx.x * ld;
    for (int e = lane; e < experts; e += 32) scores[e] = fmaxf(-INFINITY, row[e] + bias[e]);
    __syncwarp();
    int selected[kMaxUsed];
    float maximum = -INFINITY;
    for (int k = 0; k < used; ++k) {
        float best = -INFINITY;
        int id = INT_MAX;
        for (int e = lane; e < experts; e += 32)
            if (scores[e] > best || (scores[e] == best && e < id)) { best = scores[e]; id = e; }
        for (int d = 16; d; d >>= 1) {
            const float v = __shfl_xor_sync(0xffffffffu, best, d);
            const int i = __shfl_xor_sync(0xffffffffu, id, d);
            if (v > best || (v == best && i < id)) { best = v; id = i; }
        }
        selected[k] = id;
        maximum = fmaxf(maximum, row[id]);
        if (lane == 0) scores[id] = NAN;   // excluded even when the remaining scores are all -infinity
        __syncwarp();
    }
    const float value = lane < used ? expf(row[selected[lane]] - maximum) : 0.0f;
    const float sum = warp_sum(value);
    if (lane < used) {
        const size_t i = (size_t) blockIdx.x * used + lane;
        ids[i] = selected[lane];
        weights[i] = value / sum;
    }
}

// the pairs grouped by expert (one block: a prompt chunk's pairs are few)
__global__ void __launch_bounds__(1024) group_kernel(const int32_t* __restrict__ idx, int pairs, int n_used, int n_expert,
                                                     int32_t* __restrict__ bounds, int32_t* __restrict__ tok,
                                                     int32_t* __restrict__ dst, int32_t* __restrict__ exp) {
    __shared__ int32_t cnt[kMaxExperts], cur[kMaxExperts];
    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) cnt[e] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < pairs; i += blockDim.x) atomicAdd(&cnt[idx[i]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int run = 0;
        for (int e = 0; e < n_expert; ++e) {
            bounds[e] = run;
            cur[e] = run;
            run += cnt[e];
        }
        bounds[n_expert] = run;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < pairs; i += blockDim.x) {
        const int e = idx[i], at = atomicAdd(&cur[e], 1);
        tok[at] = i / n_used;
        dst[at] = i;
        exp[at] = e;
    }
}

// logits[t][r] = x_t . w_r for the router's rows: a warp a row, its weights in registers while it walks the tokens
template <int NC>
__global__ void __launch_bounds__(256) router_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w, int T, int rows,
                                                     float* __restrict__ logits, int ld) {
    const int lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= rows) return;
    constexpr int K = NC * 256;
    float wr[NC * 8];
#pragma unroll
    for (int i = 0; i < NC; ++i) {
        const uint4 u = reinterpret_cast<const uint4*>(w + (size_t) r * K)[i * 32 + lane];
        const uint32_t v[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wr[8 * i + 2 * j] = __uint_as_float(v[j] << 16);
            wr[8 * i + 2 * j + 1] = __uint_as_float(v[j] & 0xFFFF0000u);
        }
    }
    pdl_wait();
    pdl_launch_dependents();
    // block row y takes tokens y, y + gridDim.y, ...: a token's sum is the same whatever the split
    for (int t = blockIdx.y; t < T; t += gridDim.y) {
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < NC; ++i) {
            const float4* xp = reinterpret_cast<const float4*>(x + (size_t) t * K) + (size_t) (i * 32 + lane) * 2;
            const float4 a = xp[0], b = xp[1];
            acc += wr[8 * i] * a.x + wr[8 * i + 1] * a.y + wr[8 * i + 2] * a.z + wr[8 * i + 3] * a.w;
            acc += wr[8 * i + 4] * b.x + wr[8 * i + 5] * b.y + wr[8 * i + 6] * b.z + wr[8 * i + 7] * b.w;
        }
        acc = warp_sum(acc);
        if (lane == 0) logits[(size_t) t * ld + r] = acc;
    }
}

__device__ __forceinline__ float load_y(const float* y, size_t i) { return y[i]; }
__device__ __forceinline__ float load_y(const __half* y, size_t i) { return __half2float(y[i]); }

template <typename Y>
__global__ void combine_kernel(uint16_t* __restrict__ resid, const Y* __restrict__ y, const float* __restrict__ wgt,
                               const float* __restrict__ sgate, int ld, const float* __restrict__ shared, int n_used, int hidden) {
    const int t = blockIdx.x;
    const float sg = 1.0f / (1.0f + __expf(-sgate[(size_t) t * ld]));
    for (int c = threadIdx.x; c < hidden; c += blockDim.x) {
        float routed = 0.0f;
        for (int k = 0; k < n_used; ++k) routed += wgt[(size_t) t * n_used + k] * load_y(y, ((size_t) t * n_used + k) * hidden + c);
        const size_t at = (size_t) t * hidden + c;
        const float r = __uint_as_float((uint32_t) resid[at] << 16);
        resid[at] = __bfloat16_as_ushort(__float2bfloat16_rn((r + routed) + sg * shared[at]));
    }
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}


// NVFP4 activation quantization as quantization-aware training applies it (ModelOpt's per-expert input scale s): a block of
// 16 values gets the scale e4m3(min(amax / (6 s), 448)) * s, its values the nearest-even E2M1 code times that scale. The
// arithmetic is correctly rounded FP32 in the reference's order (the file may build with fast math).
__device__ __forceinline__ float e2m1_magnitude(float m) {
    const int i = (m > 0.25f) + (m >= 0.75f) + (m > 1.25f) + (m >= 1.75f) + (m > 2.5f) + (m >= 3.5f) + (m > 5.0f);
    constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return kMag[i];
}
__device__ __forceinline__ void fake_quant16(float (&v)[16], float s) {
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) amax = fmaxf(amax, fabsf(v[j]));
    const float local = fminf(__fdiv_rn(amax, __fmul_rn(6.0f, s)), 448.0f);
    const float step = __fmul_rn(float(__nv_fp8_e4m3(local)), s);
    const float div = step == 0.0f ? 1.0f : step;
#pragma unroll
    for (int j = 0; j < 16; ++j) v[j] = __fmul_rn(copysignf(e2m1_magnitude(fabsf(__fdiv_rn(v[j], div))), v[j]), step);
}

// one thread a 16-value block: pair p's row of x[p / k], its expert's scale
__global__ void fake_quant_pairs_kernel(const float* x, const int32_t* ids, int pairs, int k, int hidden, const float* scale,
                                        float* out) {
    const int blocks = hidden / 16;
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long) pairs * blocks) return;
    const int p = (int) (i / blocks), b = (int) (i % blocks);
    const float4* src = reinterpret_cast<const float4*>(x + (size_t) (p / k) * hidden + 16 * b);
    float v[16];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float4 f = src[q];
        v[4 * q] = f.x, v[4 * q + 1] = f.y, v[4 * q + 2] = f.z, v[4 * q + 3] = f.w;
    }
    fake_quant16(v, scale[ids[p]]);
    float4* d = reinterpret_cast<float4*>(out + (size_t) p * hidden + 16 * b);
#pragma unroll
    for (int q = 0; q < 4; ++q) d[q] = make_float4(v[4 * q], v[4 * q + 1], v[4 * q + 2], v[4 * q + 3]);
}

// in place on f16 rows of entries; an aligned 16 of the xh_pos layout is one logical block, so the block's set is the same
__global__ void fake_quant_h_kernel(__half* h, const int32_t* dst, const int32_t* ids, int entries, int ff, const float* scale) {
    const int blocks = ff / 16;
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long) entries * blocks) return;
    const int e = (int) (i / blocks), b = (int) (i % blocks);
    __half* row = h + (size_t) e * ff + 16 * b;
    float v[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) v[j] = __half2float(row[j]);
    fake_quant16(v, scale[ids[dst[e]]]);
#pragma unroll
    for (int j = 0; j < 16; ++j) row[j] = __float2half_rn(v[j]);
}

}  // namespace

size_t tail_offset(int hidden, int ff) {
    return 2 * (size_t) ff * (size_t) (hidden / 64) * 36 + (size_t) hidden * (size_t) (ff / 64) * 36;
}

size_t blob_bytes(int hidden, int ff) { return (tail_offset(hidden, ff) + 16 + 143) / 144 * 144; }

void router(const float* x, const uint16_t* w, int T, int hidden, int rows, float* logits, int ld, void* stream) {
    if (T <= 0) return;
    if (hidden != 2048 && hidden != 3072) {
        basalt::log::error("basalt", "moe router: unsupported hidden width %d", hidden);
        std::abort();
    }
    // a window's tokens over block rows of about four each, so many rows do not walk one block's tokens in turn
    if (hidden == 3072)
        launch_pdl(router_kernel<12>, dim3((unsigned) ((rows + 7) / 8), (unsigned) ((T + 3) / 4)), dim3(256), 0,
                   (cudaStream_t) stream, x, w, T, rows, logits, ld);
    else launch_pdl(router_kernel<8>, dim3((unsigned) ((rows + 7) / 8), (unsigned) ((T + 3) / 4)), dim3(256), 0, (cudaStream_t) stream, x, w, T,
               rows, logits, ld);
    check("moe router");
}

void top_k(const float* logits, int ld, int T, int n_expert, int n_used, int32_t* idx, float* wgt, void* stream, const float* bias) {
    if (T <= 0) return;
    if (n_expert > kMaxExperts || n_used > kMaxUsed || n_used > n_expert) {
        basalt::log::error("basalt", "moe top_k: %d experts, %d used", n_expert, n_used);
        std::abort();
    }
    if (bias) biased_top_k<<<T, 32, 0, (cudaStream_t) stream>>>(logits, bias, ld, n_expert, n_used, idx, wgt);
    else launch_pdl(top_k_kernel, dim3(T), dim3(256), 0, (cudaStream_t) stream, logits, ld, n_expert, n_used, idx, wgt);
    check("moe top_k");
}

void group(const int32_t* idx, int T, int n_used, int n_expert, int32_t* bounds, int32_t* tok, int32_t* dst, int32_t* exp, void* stream) {
    if (T <= 0) return;
    if (n_expert > kMaxExperts || (size_t) T * n_used > 32768) {
        basalt::log::error("basalt", "moe group: %d experts, %d pairs", n_expert, T * n_used);
        std::abort();
    }
    group_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(idx, T * n_used, n_used, n_expert, bounds, tok, dst, exp);
    check("moe group");
}

void combine(uint16_t* resid, const float* y, const float* wgt, const float* sgate, int ld, const float* shared, int T, int n_used,
             int hidden, void* stream) {
    if (T <= 0) return;
    combine_kernel<float><<<T, 256, 0, (cudaStream_t) stream>>>(resid, y, wgt, sgate, ld, shared, n_used, hidden);
    check("moe combine");
}

void combine_f16(uint16_t* resid, const uint16_t* y, const float* wgt, const float* sgate, int ld, const float* shared, int T,
                 int n_used, int hidden, void* stream) {
    if (T <= 0) return;
    combine_kernel<__half><<<T, 256, 0, (cudaStream_t) stream>>>(resid, reinterpret_cast<const __half*>(y), wgt, sgate, ld, shared, n_used, hidden);
    check("moe combine");
}

void fake_quant_pairs(const float* x, const int32_t* ids, int pairs, int n_used, int hidden, const float* scale, float* out,
                      void* stream) {
    if (pairs <= 0) return;
    if (hidden % 16) {
        basalt::log::error("basalt", "moe fake_quant_pairs: width %d", hidden);
        std::abort();
    }
    const long long n = (long long) pairs * (hidden / 16);
    fake_quant_pairs_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x, ids, pairs, n_used, hidden, scale, out);
    check("moe fake_quant_pairs");
}

void fake_quant_h(uint16_t* h, const int32_t* dst, const int32_t* ids, int entries, int ff, const float* scale, void* stream) {
    if (entries <= 0) return;
    if (ff % 16) {
        basalt::log::error("basalt", "moe fake_quant_h: width %d", ff);
        std::abort();
    }
    const long long n = (long long) entries * (ff / 16);
    fake_quant_h_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(reinterpret_cast<__half*>(h), dst, ids, entries,
                                                                                       ff, scale);
    check("moe fake_quant_h");
}

}  // namespace basalt::kernels::moe
