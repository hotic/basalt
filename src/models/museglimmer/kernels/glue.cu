// src/models/museglimmer/kernels/glue.cu - the glue between the products (basalt/models/museglimmer/kernels.hpp): a block
// per row, its sums in a fixed order, so a row's bits do not depend on the rows beside it.
#include "basalt/models/museglimmer/kernels.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/throw.hpp"

#include <cuda_fp8.h>
#include <cuda_runtime.h>


namespace basalt::models::museglimmer {
namespace {

namespace bk = basalt::kernels;

constexpr int kThreads = 256;
constexpr int kEndThreads = 1024;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        basalt::throw_runtime("museglimmer %s: %s", what, cudaGetErrorString(e));
}

// The block's sum of v (every thread gets it), in a fixed order.
template <int T = kThreads>
__device__ float block_sum(float v) {
    __shared__ float part[T / 32];
    __shared__ float total;
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < T / 32; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    // The next call cannot write total until its first barrier, by which
    // time every thread has read this result. The warp sums are separate.
    return total;
}

// 1 / rms of a row of `width` values.
template <int T = kThreads>
__device__ float inv_rms(const float* __restrict__ x, int width, float eps) {
    float ss = 0.f;
    for (int i = threadIdx.x; i < width; i += T) ss += x[i] * x[i];
    return 1.0f / sqrtf(block_sum<T>(ss) / (float) width + eps);
}

__device__ __forceinline__ float e2m1(int c) {
    constexpr float v[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    return c & 8 ? -v[c & 7] : v[c & 7];
}

// One row: its NVFP4 values (code x group scale x tensor scale) into shared memory, then the weightless norm.
constexpr int kEmbHeld = 16;   // code bytes a thread holds: rows up to 2 * 16 * kThreads values
__global__ void __launch_bounds__(kThreads) embed_kernel(const uint8_t* __restrict__ table, const float* __restrict__ scale,
                                                          int64_t n_rows, const int32_t* __restrict__ tokens, int width, float eps,
                                                          bool norm, float* __restrict__ out) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    extern __shared__ float row[];
    const int r = blockIdx.x;
    const int64_t tok = tokens[r];
    const uint8_t* codes = table + tok * (width / 2);
    const uint8_t* scales = table + bk::nvfp4p::scale_offset(n_rows, width);
    const float s2 = *scale;
    // the thread's codes and their scales all loaded first (the row is cold: one wait, not one a step), then the values
    // and the sum in the loop's order
    uint8_t cv[kEmbHeld], sv[kEmbHeld];
#pragma unroll
    for (int j = 0; j < kEmbHeld; ++j) {
        const int b = threadIdx.x + j * kThreads;
        if (b < width / 2) cv[j] = codes[b], sv[j] = scales[bk::nvfp4p::scale_index(tok, b / 8, width)];
    }
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kEmbHeld; ++j) {
        const int b = threadIdx.x + j * kThreads;
        if (b >= width / 2) break;
        const uint8_t c = cv[j];
        const float gs = float(*reinterpret_cast<const __nv_fp8_e4m3*>(&sv[j])) * s2;
        const float lo = e2m1(c & 15) * gs, hi = e2m1(c >> 4) * gs;
        row[2 * b] = lo;
        row[2 * b + 1] = hi;
        ss += lo * lo + hi * hi;
    }
    const float total = block_sum(ss);
    const float inv = norm ? 1.0f / sqrtf(total / (float) width + eps) : 1.0f;
    for (int i = threadIdx.x; i < width; i += kThreads) out[(size_t) r * width + i] = row[i] * inv;
}

// embed_kernel over an MXFP8 table: a row's values (E4M3 code x the UE8M0 scale of its 32) into shared memory, then the
// weightless norm. Thread t holds values t, t + kThreads, ...
constexpr int kEmbHeld8 = 32;   // values a thread holds: rows up to 32 * kThreads values
__global__ void __launch_bounds__(kThreads) embed_mx8_kernel(const uint8_t* __restrict__ table, const int32_t* __restrict__ tokens,
                                                              int width, float eps, bool norm, float* __restrict__ out) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    extern __shared__ float row[];
    const int r = blockIdx.x;
    const uint8_t* src = table + (int64_t) tokens[r] * (width / 128 * 132);
    uint8_t cv[kEmbHeld8], sv[kEmbHeld8];
#pragma unroll
    for (int j = 0; j < kEmbHeld8; ++j) {
        const int i = threadIdx.x + j * kThreads;
        if (i >= width) break;
        const uint8_t* blk = src + (i >> 7) * 132;
        cv[j] = blk[4 + (i & 127)], sv[j] = blk[(i & 127) >> 5];
    }
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kEmbHeld8; ++j) {
        const int i = threadIdx.x + j * kThreads;
        if (i >= width) break;
        const float v = ldexpf(float(*reinterpret_cast<const __nv_fp8_e4m3*>(&cv[j])), (int) sv[j] - 127);
        row[i] = v;
        ss += v * v;
    }
    const float total = block_sum(ss);
    const float inv = norm ? 1.0f / sqrtf(total / (float) width + eps) : 1.0f;
    for (int i = threadIdx.x; i < width; i += kThreads) out[(size_t) r * width + i] = row[i] * inv;
}

// The rows' kernels below hold a thread's values in registers (thread t: values t, t + T, ...), read their weights before
// the wait and every row value in one pass after it; the sums and products are the plain loops' (inv_rms, block_sum) in
// their order, so the bits are those of a thread per value walking the row.
constexpr int kHeld = 32;        // values a thread holds at kThreads: rows up to 8192
constexpr int kEndHeld = 8;      // at kEndThreads
constexpr int kPackThreads = 512;   // add_norm_pack: window_gemm's norm_pack order
constexpr int kPackHeld = 16;

__global__ void __launch_bounds__(kThreads) add_norm_kernel(float* __restrict__ x, const float* __restrict__ y,
                                                             const float* __restrict__ w, float eps, int width) {
    const int tid = threadIdx.x, n = (width - tid + kThreads - 1) / kThreads;
    float wv[kHeld];
#pragma unroll
    for (int j = 0; j < kHeld; ++j) wv[j] = j < n ? w[tid + j * kThreads] : 0.f;
    bk::pdl_launch_dependents();   // the product after it stages its weights meanwhile
    bk::pdl_wait();
    const int r = blockIdx.x;
    const float* yr = y + (size_t) r * width;
    float* xr = x + (size_t) r * width;
    float yv[kHeld], xv[kHeld];
#pragma unroll
    for (int j = 0; j < kHeld; ++j) {
        yv[j] = j < n ? yr[tid + j * kThreads] : 0.f;
        xv[j] = j < n ? xr[tid + j * kThreads] : 0.f;
    }
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kHeld; ++j)
        if (j < n) ss = __fmaf_rn(yv[j], yv[j], ss);   // the ops spelled out: add_norm_pack repeats them bit for bit
    const float inv = 1.0f / sqrtf(block_sum(ss) / (float) width + eps);
#pragma unroll
    for (int j = 0; j < kHeld; ++j)
        if (j < n) xr[tid + j * kThreads] = __fmaf_rn(__fmul_rn(yv[j], inv), wv[j], xv[j]);
}

// add_norm, then the next product's input rms(x) * w_next as bf16 rows, in norm_pack's order (window_gemm.cu: 512 threads,
// thread t's values t, t + 512, ..., the warps' sums added in order by every thread, rsqrtf): the bits of add_norm then
// norm_pack, one kernel.  The add's norm runs on the first kThreads threads in add_norm's order.
__global__ void __launch_bounds__(kPackThreads) add_norm_pack_kernel(float* __restrict__ x, const float* __restrict__ y,
                                                                      const float* __restrict__ w, float eps,
                                                                      const float* __restrict__ w_next, float eps_next,
                                                                      uint16_t* __restrict__ act, int width) {
    __shared__ float part[kPackThreads / 32];
    __shared__ float total;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int n = (width - tid + kPackThreads - 1) / kPackThreads;
    float wv[kPackHeld], nv[kPackHeld];
#pragma unroll
    for (int j = 0; j < kPackHeld; ++j) {
        wv[j] = j < n ? w[tid + j * kPackThreads] : 0.f;
        nv[j] = j < n ? w_next[tid + j * kPackThreads] : 0.f;
    }
    bk::pdl_launch_dependents();   // the product after it stages its weights meanwhile
    bk::pdl_wait();
    const int r = blockIdx.x;
    const float* yr = y + (size_t) r * width;
    float* xr = x + (size_t) r * width;
    // add_norm's sum of squares: kThreads threads, thread t's values t, t + kThreads, ...
    const int n1 = tid < kThreads ? (width - tid + kThreads - 1) / kThreads : 0;
    float y1[kHeld];
#pragma unroll
    for (int j = 0; j < kHeld; ++j) y1[j] = j < n1 ? yr[tid + j * kThreads] : 0.f;
    float yv[kPackHeld], xv[kPackHeld];
#pragma unroll
    for (int j = 0; j < kPackHeld; ++j) {
        yv[j] = j < n ? yr[tid + j * kPackThreads] : 0.f;
        xv[j] = j < n ? xr[tid + j * kPackThreads] : 0.f;
    }
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kHeld; ++j)
        if (j < n1) ss = __fmaf_rn(y1[j], y1[j], ss);   // add_norm's ops, not left to contraction
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0 && warp < kThreads / 32) part[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float s = 0.f;
        for (int i = 0; i < kThreads / 32; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(total / (float) width + eps);
    __syncthreads();   // part is reused
    // the new residual, its sum of squares in norm_pack's order
    float s2 = 0.f;
#pragma unroll
    for (int j = 0; j < kPackHeld; ++j)
        if (j < n) {
            xv[j] = __fmaf_rn(__fmul_rn(yv[j], inv), wv[j], xv[j]);
            xr[tid + j * kPackThreads] = xv[j];
            s2 = fmaf(xv[j], xv[j], s2);
        }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, o);
    if (lane == 0) part[warp] = s2;
    __syncthreads();
    float t = 0.0f;
    for (int i = 0; i < kPackThreads / 32; ++i) t += part[i];
    const float in = rsqrtf(t / (float) width + eps_next);
    uint16_t* o = act + (size_t) r * width;
#pragma unroll
    for (int j = 0; j < kPackHeld; ++j)
        if (j < n) o[tid + j * kPackThreads] = __bfloat16_as_ushort(__float2bfloat16_rn(xv[j] * in * nv[j]));
}

__global__ void __launch_bounds__(kEndThreads) ffn_end_kernel(FfnEnd f, int width) {
    const int tid = threadIdx.x, n = (width - tid + kEndThreads - 1) / kEndThreads;
    float pv[kEndHeld], nw[kEndHeld];
#pragma unroll
    for (int j = 0; j < kEndHeld; ++j) {
        pv[j] = j < n ? f.n_post[tid + j * kEndThreads] : 0.f;
        nw[j] = j < n && f.next_w ? f.next_w[tid + j * kEndThreads] : 0.f;
    }
    bk::pdl_launch_dependents();   // the product after it stages its weights meanwhile
    bk::pdl_wait();
    const int r = blockIdx.x;
    const float* mlp = f.mlp + (size_t) r * width;
    float* x = f.x + (size_t) r * width;
    float mv[kEndHeld], xv[kEndHeld];
#pragma unroll
    for (int j = 0; j < kEndHeld; ++j) {
        mv[j] = j < n ? mlp[tid + j * kEndThreads] : 0.f;
        xv[j] = j < n ? x[tid + j * kEndThreads] : 0.f;
    }
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kEndHeld; ++j)
        if (j < n) ss += mv[j] * mv[j];
    const float ip = 1.0f / sqrtf(block_sum<kEndThreads>(ss) / (float) width + f.eps_post);
    ss = 0.f;
#pragma unroll
    for (int j = 0; j < kEndHeld; ++j)
        if (j < n) {
            const float v = xv[j] + mv[j] * ip * pv[j];
            xv[j] = v;
            x[tid + j * kEndThreads] = v;
            ss += v * v;
        }
    if (!f.next_w) return;
    const float in = 1.0f / sqrtf(block_sum<kEndThreads>(ss) / (float) width + f.eps);
#pragma unroll
    for (int j = 0; j < kEndHeld; ++j)
        if (j < n) {
            const float v = xv[j] * in * nw[j];
            if (f.act) static_cast<uint16_t*>(f.act)[(size_t) r * width + tid + j * kEndThreads] = bk::bf16_from_f32(v);
            if (f.xn) f.xn[(size_t) r * width + tid + j * kEndThreads] = v;
        }
}

__global__ void softcap_kernel(const float* __restrict__ in, int64_t ld_in, int64_t n, float mult, float cap, float* __restrict__ out) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int r = blockIdx.y;
    const float inv = 1.0f / cap;
    const int64_t row = r * ld_in, dst = r * n;
    if (((row | dst | n) & 3) == 0 && (((uintptr_t) in | (uintptr_t) out) & 15) == 0) {
        for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n / 4; i += (int64_t) gridDim.x * blockDim.x) {
            float4 v = reinterpret_cast<const float4*>(in + row)[i];
            v.x = cap * tanhf(v.x * mult * inv);
            v.y = cap * tanhf(v.y * mult * inv);
            v.z = cap * tanhf(v.z * mult * inv);
            v.w = cap * tanhf(v.w * mult * inv);
            reinterpret_cast<float4*>(out + dst)[i] = v;
        }
        return;
    }
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        out[r * n + i] = cap * tanhf(in[r * ld_in + i] * mult * inv);
}

}  // namespace

void embed_rows(const uint8_t* table, const float* scale, int64_t n_rows, const int32_t* tokens, int rows, int width, float eps,
                float* out, void* stream, bool norm) {
    if (rows <= 0) return;
    if (width % 64) basalt::throw_invalid("museglimmer embed_rows: a width not a multiple of 64");
    if (width > 2 * kEmbHeld * kThreads) basalt::throw_invalid("museglimmer embed_rows: a row wider than 8192");
    const size_t smem = (size_t) width * sizeof(float);
    cudaFuncSetAttribute(embed_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
    bk::launch_pdl(embed_kernel, dim3((unsigned) rows), dim3(kThreads), smem, (cudaStream_t) stream, table, scale, n_rows, tokens,
                   width, eps, norm, out);
    check("embed_rows");
}

void embed_rows_mx8(const uint8_t* table, const int32_t* tokens, int rows, int width, float eps, float* out, void* stream,
                    bool norm) {
    if (rows <= 0) return;
    if (width % 128) basalt::throw_invalid("museglimmer embed_rows_mx8: a width not a multiple of 128");
    if (width > kEmbHeld8 * kThreads) basalt::throw_invalid("museglimmer embed_rows_mx8: a row wider than 8192");
    const size_t smem = (size_t) width * sizeof(float);
    cudaFuncSetAttribute(embed_mx8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
    bk::launch_pdl(embed_mx8_kernel, dim3((unsigned) rows), dim3(kThreads), smem, (cudaStream_t) stream, table, tokens, width, eps,
                   norm, out);
    check("embed_rows_mx8");
}

void add_norm(float* x, const float* y, const float* w, float eps, int rows, int width, void* stream) {
    if (rows <= 0) return;
    if (width > kHeld * kThreads) basalt::throw_invalid("museglimmer add_norm: a row wider than 8192");
    bk::launch_pdl(add_norm_kernel, dim3((unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, x, y, w, eps, width);
    check("add_norm");
}

__global__ void __launch_bounds__(kThreads) post_norm_attn_copy_kernel(const float* __restrict__ y, const float* __restrict__ w,
                                                                       float eps, float* __restrict__ out, int width) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int tid = threadIdx.x, n = (width - tid + kThreads - 1) / kThreads;
    const int r = blockIdx.x;
    const float* yr = y + (size_t) r * width;
    float* orow = out + (size_t) r * width;
    float yv[kHeld];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kHeld; ++j) {
        yv[j] = j < n ? yr[tid + j * kThreads] : 0.f;
        if (j < n) ss = __fmaf_rn(yv[j], yv[j], ss);
    }
    const float inv = 1.0f / sqrtf(block_sum(ss) / (float) width + eps);
#pragma unroll
    for (int j = 0; j < kHeld; ++j)
        if (j < n) orow[tid + j * kThreads] = __fmul_rn(__fmul_rn(yv[j], inv), w[tid + j * kThreads]);
}

__global__ void __launch_bounds__(kEndThreads) post_norm_ffn_copy_kernel(const float* __restrict__ y, const float* __restrict__ w,
                                                                         float eps, float* __restrict__ out, int width) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int tid = threadIdx.x, n = (width - tid + kEndThreads - 1) / kEndThreads;
    const int r = blockIdx.x;
    const float* yr = y + (size_t) r * width;
    float* orow = out + (size_t) r * width;
    float mv[kEndHeld];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kEndHeld; ++j) {
        mv[j] = j < n ? yr[tid + j * kEndThreads] : 0.f;
        if (j < n) ss += mv[j] * mv[j];
    }
    const float ip = 1.0f / sqrtf(block_sum<kEndThreads>(ss) / (float) width + eps);
#pragma unroll
    for (int j = 0; j < kEndHeld; ++j)
        if (j < n) orow[tid + j * kEndThreads] = __fmul_rn(__fmul_rn(mv[j], ip), w[tid + j * kEndThreads]);
}

__global__ void __launch_bounds__(kThreads) add_norm_attn_bga_kernel(float* __restrict__ x, const float* __restrict__ raw_y,
                                                                     const float* __restrict__ bo, const float* __restrict__ w,
                                                                     float eps, int width) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int tid = threadIdx.x, n = (width - tid + kThreads - 1) / kThreads;
    const int r = blockIdx.x;
    float* xr = x + (size_t) r * width;
    const float* yr = raw_y + (size_t) r * width;
    const float* br = bo + (size_t) r * width;
    float yv[kHeld], ss = 0.f;
#pragma unroll
    for (int j = 0; j < kHeld; ++j) {
        yv[j] = j < n ? yr[tid + j * kThreads] : 0.f;
        if (j < n) ss = __fmaf_rn(yv[j], yv[j], ss);
    }
    const float inv = 1.0f / sqrtf(block_sum(ss) / (float) width + eps);
#pragma unroll
    for (int j = 0; j < kHeld; ++j) {
        if (j < n) {
            const int idx = tid + j * kThreads;
            const float wj = w[idx];
            const float orig = __fmul_rn(__fmul_rn(yv[j], inv), wj);
            const float bj = br[idx];
            xr[idx] = (bj == orig) ? __fmaf_rn(__fmul_rn(yv[j], inv), wj, xr[idx]) : (xr[idx] + bj);
        }
    }
}

__global__ void __launch_bounds__(kEndThreads) add_norm_ffn_bga_kernel(float* __restrict__ x, const float* __restrict__ raw_y,
                                                                       const float* __restrict__ bo, const float* __restrict__ w,
                                                                       float eps_post, const float* __restrict__ next_w,
                                                                       float eps_next, void* act, float* xn, int width) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int tid = threadIdx.x, n = (width - tid + kEndThreads - 1) / kEndThreads;
    const int r = blockIdx.x;
    float* xr = x + (size_t) r * width;
    const float* mr = raw_y + (size_t) r * width;
    const float* br = bo + (size_t) r * width;
    float mv[kEndHeld], xv[kEndHeld], pv[kEndHeld], nw[kEndHeld];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kEndHeld; ++j) {
        const int idx = tid + j * kEndThreads;
        mv[j] = j < n ? mr[idx] : 0.f;
        xv[j] = j < n ? xr[idx] : 0.f;
        pv[j] = j < n ? w[idx] : 0.f;
        nw[j] = (j < n && next_w) ? next_w[idx] : 0.f;
        if (j < n) ss += mv[j] * mv[j];
    }
    const float ip = 1.0f / sqrtf(block_sum<kEndThreads>(ss) / (float) width + eps_post);
    ss = 0.f;
#pragma unroll
    for (int j = 0; j < kEndHeld; ++j) {
        if (j < n) {
            const int idx = tid + j * kEndThreads;
            const float orig = __fmul_rn(__fmul_rn(mv[j], ip), pv[j]);
            const float bj = br[idx];
            const float v = (bj == orig) ? __fmaf_rn(__fmul_rn(mv[j], ip), pv[j], xv[j]) : (xv[j] + bj);
            xv[j] = v;
            xr[idx] = v;
            ss += v * v;
        }
    }
    if (!next_w) return;
    const float in = 1.0f / sqrtf(block_sum<kEndThreads>(ss) / (float) width + eps_next);
#pragma unroll
    for (int j = 0; j < kEndHeld; ++j) {
        if (j < n) {
            const int idx = tid + j * kEndThreads;
            const float v = xv[j] * in * nw[j];
            if (act) static_cast<uint16_t*>(act)[(size_t) r * width + idx] = bk::bf16_from_f32(v);
            if (xn) xn[(size_t) r * width + idx] = v;
        }
    }
}

void add_norm_pack(float* x, const float* y, const float* w, float eps, const float* w_next, float eps_next, void* act, int rows,
                   int width, void* stream) {
    if (rows <= 0) return;
    if (width > kPackHeld * kPackThreads) basalt::throw_invalid("museglimmer add_norm_pack: a row wider than 8192");
    bk::launch_pdl(add_norm_pack_kernel, dim3((unsigned) rows), dim3(kPackThreads), 0, (cudaStream_t) stream, x, y, w, eps, w_next,
                   eps_next, static_cast<uint16_t*>(act), width);
    check("add_norm_pack");
}

void post_norm_copy(const float* y, const float* w, float eps, float* out, int rows, int width, bool ffn, void* stream) {
    if (rows <= 0) return;
    if (ffn) {
        bk::launch_pdl(post_norm_ffn_copy_kernel, dim3((unsigned) rows), dim3(kEndThreads), 0, (cudaStream_t) stream, y, w, eps, out, width);
    } else {
        bk::launch_pdl(post_norm_attn_copy_kernel, dim3((unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, y, w, eps, out, width);
    }
    check("post_norm_copy");
}

// ---- Fused single-kernel Beryl (BGA1/BGA2/BGA3 linear) post-norm + gated ablation + 0-ULP residual (+ next norm) ----
// Optimized fast path:
//   - For the standard 2-axis detector case, evaluates both axes in ONE pass over y/w with ONE __syncthreads().
//   - No bo[]/rv[] register arrays kept live on the benign fast path (zero local-memory spill, lower register footprint).
//   - On benign rows (neither axis fires), dir is never touched and the residual add runs exact stock FMA bit-for-bit.

template <int T>
__device__ __forceinline__ void block_sum2_inline(float v0, float v1, float* __restrict__ sm0, float* __restrict__ sm1,
                                                  float& out0, float& out1) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        v0 += __shfl_xor_sync(0xffffffffu, v0, o);
        v1 += __shfl_xor_sync(0xffffffffu, v1, o);
    }
    if (lane == 0) {
        sm0[warp] = v0;
        sm1[warp] = v1;
    }
    __syncthreads();
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int i = 0; i < T / 32; ++i) {
        s0 += sm0[i];
        s1 += sm1[i];
    }
    out0 = s0;
    out1 = s1;
}

template <int T>
__device__ __forceinline__ float block_sum_1sync(float v, float* __restrict__ sm) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) sm[warp] = v;
    __syncthreads();
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < T / 32; ++i) s += sm[i];
    return s;
}

__global__ void __launch_bounds__(kThreads) add_norm_bga_fused_kernel(float* __restrict__ x, const float* __restrict__ y,
                                                                      const float* __restrict__ w, float eps,
                                                                      FusedBga bga, int width) {
    __shared__ float sm0[kThreads / 32];
    __shared__ float sm1[kThreads / 32];
    const int tid = threadIdx.x, n = (width - tid + kThreads - 1) / kThreads;
    float wv[kHeld];
#pragma unroll
    for (int j = 0; j < kHeld; ++j) wv[j] = j < n ? w[tid + j * kThreads] : 0.f;
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int r = blockIdx.x;
    const float* yr = y + (size_t) r * width;
    float* xr = x + (size_t) r * width;
    float yv[kHeld], xv[kHeld];
#pragma unroll
    for (int j = 0; j < kHeld; ++j) {
        yv[j] = j < n ? yr[tid + j * kThreads] : 0.f;
        xv[j] = j < n ? xr[tid + j * kThreads] : 0.f;
    }
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kHeld; ++j)
        if (j < n) ss = __fmaf_rn(yv[j], yv[j], ss);
    const float inv = 1.0f / sqrtf(block_sum(ss) / (float) width + eps);

    const int st = bga.state[0];
    const int n_axes = (st >> 8) & 0xff;
    bool any_fire = false;
    if ((st & 1) != 0 && n_axes > 0 && (bga.token_gate == nullptr || (bga.token_gate[r] & 1u) != 0u)) {
        const bool has_det = (st & 2) != 0 && bga.det != nullptr;
        const float4* params = static_cast<const float4*>(bga.params);
        const int base_idx = bga.site * n_axes;
        if (has_det && n_axes == 2) {
            const float4 ap0 = params[base_idx], ap1 = params[base_idx + 1];
            const float* d0 = bga.det + (size_t) base_idx * width;
            const float* d1 = bga.det + (size_t) (base_idx + 1) * width;
            float dd0 = 0.f, dd1 = 0.f;
            if (ap0.x != 0.f || ap1.x != 0.f) {
#pragma unroll
                for (int j = 0; j < kHeld; ++j) {
                    if (j < n) {
                        const int idx = tid + j * kThreads;
                        const float bj = __fmul_rn(__fmul_rn(yv[j], inv), wv[j]);
                        if (ap0.x != 0.f) dd0 = fmaf(bj, __ldg(d0 + idx), dd0);
                        if (ap1.x != 0.f) dd1 = fmaf(bj, __ldg(d1 + idx), dd1);
                    }
                }
                float t0, t1;
                block_sum2_inline<kThreads>(dd0, dd1, sm0, sm1, t0, t1);
                any_fire = (ap0.x != 0.f && t0 > ap0.w) || (ap1.x != 0.f && t1 > ap1.w);
            }
        } else {
            any_fire = true;
        }
    }

    if (!any_fire) {
#pragma unroll
        for (int j = 0; j < kHeld; ++j)
            if (j < n) xr[tid + j * kThreads] = __fmaf_rn(__fmul_rn(yv[j], inv), wv[j], xv[j]);
        return;
    }

    // Cold path: sequential multi-axis ablation (re-evaluates detector after each axis modifies bo)
    bool modified = false;
    float bo[kHeld];
#pragma unroll
    for (int j = 0; j < kHeld; ++j) bo[j] = j < n ? __fmul_rn(__fmul_rn(yv[j], inv), wv[j]) : 0.f;
    const bool has_det = (st & 2) != 0 && bga.det != nullptr;
    const float4* params = static_cast<const float4*>(bga.params);
    const int base_idx = bga.site * n_axes;
    for (int a = 0; a < n_axes; ++a) {
        const int idx = base_idx + a;
        const float4 ap = params[idx];
        if (ap.x == 0.0f) continue;
        if (has_det) {
            const float* da = bga.det + (size_t) idx * width;
            float dd = 0.0f;
#pragma unroll
            for (int j = 0; j < kHeld; ++j)
                if (j < n) dd = fmaf(bo[j], __ldg(da + tid + j * kThreads), dd);
            if (!(block_sum(dd) > ap.w)) continue;
        }
        const float* ra = bga.dir + (size_t) idx * width;
        float dr = 0.0f;
#pragma unroll
        for (int j = 0; j < kHeld; ++j)
            if (j < n) dr = fmaf(bo[j], __ldg(ra + tid + j * kThreads), dr);
        const float coeff = ap.x * fmaxf(block_sum(dr) - ap.y, ap.z);
        if (coeff != 0.0f) {
            modified = true;
#pragma unroll
            for (int j = 0; j < kHeld; ++j)
                if (j < n) bo[j] = fmaf(-coeff, __ldg(ra + tid + j * kThreads), bo[j]);
        }
    }
    if (!modified) {
#pragma unroll
        for (int j = 0; j < kHeld; ++j)
            if (j < n) xr[tid + j * kThreads] = __fmaf_rn(__fmul_rn(yv[j], inv), wv[j], xv[j]);
    } else {
#pragma unroll
        for (int j = 0; j < kHeld; ++j)
            if (j < n) xr[tid + j * kThreads] = xv[j] + bo[j];
    }
}

__global__ void __launch_bounds__(kPackThreads)
add_norm_pack_bga_fused_kernel(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ w, float eps,
                               const float* __restrict__ w_next, float eps_next, uint16_t* __restrict__ act,
                               FusedBga bga, int width) {
    __shared__ float part[kPackThreads / 32];
    __shared__ float part1[kPackThreads / 32];
    __shared__ float total;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int n = (width - tid + kPackThreads - 1) / kPackThreads;
    float wv[kPackHeld], nv[kPackHeld];
#pragma unroll
    for (int j = 0; j < kPackHeld; ++j) {
        wv[j] = j < n ? w[tid + j * kPackThreads] : 0.f;
        nv[j] = j < n ? w_next[tid + j * kPackThreads] : 0.f;
    }
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int r = blockIdx.x;
    const float* yr = y + (size_t) r * width;
    float* xr = x + (size_t) r * width;

    // Exact stock add_norm sum-of-squares on first kThreads threads
    {
        const int n1 = tid < kThreads ? (width - tid + kThreads - 1) / kThreads : 0;
        float ss = 0.f;
#pragma unroll
        for (int j = 0; j < kHeld; ++j)
            if (j < n1) {
                const float v1 = yr[tid + j * kThreads];
                ss = __fmaf_rn(v1, v1, ss);
            }
#pragma unroll
        for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0 && warp < kThreads / 32) part[warp] = ss;
        __syncthreads();
        if (tid == 0) {
            float s = 0.f;
            for (int i = 0; i < kThreads / 32; ++i) s += part[i];
            total = s;
        }
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf(total / (float) width + eps);

    float yv[kPackHeld], xv[kPackHeld];
#pragma unroll
    for (int j = 0; j < kPackHeld; ++j) {
        yv[j] = j < n ? yr[tid + j * kPackThreads] : 0.f;
        xv[j] = j < n ? xr[tid + j * kPackThreads] : 0.f;
    }

    // Fast 1-sync dual-axis detector check (no extra bo[]/rv[] registers on benign path)
    const int st = bga.state[0];
    const int n_axes = (st >> 8) & 0xff;
    bool any_fire = false;
    if ((st & 1) != 0 && n_axes > 0 && (bga.token_gate == nullptr || (bga.token_gate[r] & 1u) != 0u)) {
        const bool has_det = (st & 2) != 0 && bga.det != nullptr;
        const float4* params = static_cast<const float4*>(bga.params);
        const int base_idx = bga.site * n_axes;
        if (has_det && n_axes == 2) {
            const float4 ap0 = params[base_idx], ap1 = params[base_idx + 1];
            const float* d0 = bga.det + (size_t) base_idx * width;
            const float* d1 = bga.det + (size_t) (base_idx + 1) * width;
            if (ap0.x != 0.f || ap1.x != 0.f) {
                float dd0 = 0.f, dd1 = 0.f;
#pragma unroll
                for (int j = 0; j < kPackHeld; ++j) {
                    if (j < n) {
                        const int idx = tid + j * kPackThreads;
                        const float bj = __fmul_rn(__fmul_rn(yv[j], inv), wv[j]);
                        if (ap0.x != 0.f) dd0 = fmaf(bj, __ldg(d0 + idx), dd0);
                        if (ap1.x != 0.f) dd1 = fmaf(bj, __ldg(d1 + idx), dd1);
                    }
                }
                __syncthreads();   // ensure tid==0 finished reading part[] from inv_rms
                float t0, t1;
                block_sum2_inline<kPackThreads>(dd0, dd1, part, part1, t0, t1);
                any_fire = (ap0.x != 0.f && t0 > ap0.w) || (ap1.x != 0.f && t1 > ap1.w);
            }
        } else {
            any_fire = true;
        }
    }

    float s2 = 0.f;
    if (!any_fire) {
#pragma unroll
        for (int j = 0; j < kPackHeld; ++j)
            if (j < n) {
                xv[j] = __fmaf_rn(__fmul_rn(yv[j], inv), wv[j], xv[j]);
                xr[tid + j * kPackThreads] = xv[j];
                s2 = fmaf(xv[j], xv[j], s2);
            }
    } else {
        // Cold path: sequential multi-axis ablation (uses yv[] in-place for bo to avoid extra register array)
        bool modified = false;
        float bo[kPackHeld];
#pragma unroll
        for (int j = 0; j < kPackHeld; ++j) bo[j] = j < n ? __fmul_rn(__fmul_rn(yv[j], inv), wv[j]) : 0.f;
        const bool has_det = (st & 2) != 0 && bga.det != nullptr;
        const float4* params = static_cast<const float4*>(bga.params);
        const int base_idx = bga.site * n_axes;
        for (int a = 0; a < n_axes; ++a) {
            const int idx = base_idx + a;
            const float4 ap = params[idx];
            if (ap.x == 0.0f) continue;
            if (has_det) {
                const float* da = bga.det + (size_t) idx * width;
                float dd = 0.0f;
#pragma unroll
                for (int j = 0; j < kPackHeld; ++j)
                    if (j < n) dd = fmaf(bo[j], __ldg(da + tid + j * kPackThreads), dd);
                __syncthreads();
                const float tot_d = block_sum_1sync<kPackThreads>(dd, part);
                if (!(tot_d > ap.w)) continue;
            }
            const float* ra = bga.dir + (size_t) idx * width;
            float dr = 0.0f;
#pragma unroll
            for (int j = 0; j < kPackHeld; ++j)
                if (j < n) dr = fmaf(bo[j], __ldg(ra + tid + j * kPackThreads), dr);
            __syncthreads();
            const float tot_r = block_sum_1sync<kPackThreads>(dr, part);
            const float coeff = ap.x * fmaxf(tot_r - ap.y, ap.z);
            if (coeff != 0.0f) {
                modified = true;
#pragma unroll
                for (int j = 0; j < kPackHeld; ++j)
                    if (j < n) bo[j] = fmaf(-coeff, __ldg(ra + tid + j * kPackThreads), bo[j]);
            }
        }
        if (!modified) {
#pragma unroll
            for (int j = 0; j < kPackHeld; ++j)
                if (j < n) {
                    xv[j] = __fmaf_rn(__fmul_rn(yv[j], inv), wv[j], xv[j]);
                    xr[tid + j * kPackThreads] = xv[j];
                    s2 = fmaf(xv[j], xv[j], s2);
                }
        } else {
#pragma unroll
            for (int j = 0; j < kPackHeld; ++j)
                if (j < n) {
                    xv[j] = xv[j] + bo[j];
                    xr[tid + j * kPackThreads] = xv[j];
                    s2 = fmaf(xv[j], xv[j], s2);
                }
        }
    }

    __syncthreads();   // ensure part[] is free for norm_pack reduction
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, o);
    if (lane == 0) part[warp] = s2;
    __syncthreads();
    float t = 0.0f;
    for (int i = 0; i < kPackThreads / 32; ++i) t += part[i];
    const float in = rsqrtf(t / (float) width + eps_next);
    uint16_t* o = act + (size_t) r * width;
#pragma unroll
    for (int j = 0; j < kPackHeld; ++j)
        if (j < n) o[tid + j * kPackThreads] = __bfloat16_as_ushort(__float2bfloat16_rn(xv[j] * in * nv[j]));
}

__global__ void __launch_bounds__(kEndThreads) ffn_end_bga_fused_kernel(FfnEnd f, FusedBga bga, int width) {
    __shared__ float sm0[kEndThreads / 32];
    __shared__ float sm1[kEndThreads / 32];
    const int tid = threadIdx.x, n = (width - tid + kEndThreads - 1) / kEndThreads;
    float pv[kEndHeld], nw[kEndHeld];
#pragma unroll
    for (int j = 0; j < kEndHeld; ++j) {
        pv[j] = j < n ? f.n_post[tid + j * kEndThreads] : 0.f;
        nw[j] = j < n && f.next_w ? f.next_w[tid + j * kEndThreads] : 0.f;
    }
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int r = blockIdx.x;
    const float* mlp = f.mlp + (size_t) r * width;
    float* x = f.x + (size_t) r * width;
    float mv[kEndHeld], xv[kEndHeld];
#pragma unroll
    for (int j = 0; j < kEndHeld; ++j) {
        mv[j] = j < n ? mlp[tid + j * kEndThreads] : 0.f;
        xv[j] = j < n ? x[tid + j * kEndThreads] : 0.f;
    }
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kEndHeld; ++j)
        if (j < n) ss += mv[j] * mv[j];
    const float ip = 1.0f / sqrtf(block_sum<kEndThreads>(ss) / (float) width + f.eps_post);

    // Fast 1-sync dual-axis detector check (0 spill!)
    const int st = bga.state[0];
    const int n_axes = (st >> 8) & 0xff;
    bool any_fire = false;
    if ((st & 1) != 0 && n_axes > 0 && (bga.token_gate == nullptr || (bga.token_gate[r] & 1u) != 0u)) {
        const bool has_det = (st & 2) != 0 && bga.det != nullptr;
        const float4* params = static_cast<const float4*>(bga.params);
        const int base_idx = bga.site * n_axes;
        if (has_det && n_axes == 2) {
            const float4 ap0 = params[base_idx], ap1 = params[base_idx + 1];
            const float* d0 = bga.det + (size_t) base_idx * width;
            const float* d1 = bga.det + (size_t) (base_idx + 1) * width;
            if (ap0.x != 0.f || ap1.x != 0.f) {
                float dd0 = 0.f, dd1 = 0.f;
#pragma unroll
                for (int j = 0; j < kEndHeld; ++j) {
                    if (j < n) {
                        const int idx = tid + j * kEndThreads;
                        const float bj = __fmul_rn(__fmul_rn(mv[j], ip), pv[j]);
                        if (ap0.x != 0.f) dd0 = fmaf(bj, __ldg(d0 + idx), dd0);
                        if (ap1.x != 0.f) dd1 = fmaf(bj, __ldg(d1 + idx), dd1);
                    }
                }
                float t0, t1;
                block_sum2_inline<kEndThreads>(dd0, dd1, sm0, sm1, t0, t1);
                any_fire = (ap0.x != 0.f && t0 > ap0.w) || (ap1.x != 0.f && t1 > ap1.w);
            }
        } else {
            any_fire = true;
        }
    }

    ss = 0.f;
    if (!any_fire) {
#pragma unroll
        for (int j = 0; j < kEndHeld; ++j)
            if (j < n) {
                const float v = __fmaf_rn(__fmul_rn(mv[j], ip), pv[j], xv[j]);
                xv[j] = v;
                x[tid + j * kEndThreads] = v;
                ss += v * v;
            }
    } else {
        // Cold path: reuse mv[] in place as bo[] so register count stays <= 64 (0 spill!)
        bool modified = false;
        const bool has_det = (st & 2) != 0 && bga.det != nullptr;
        const float4* params = static_cast<const float4*>(bga.params);
        const int base_idx = bga.site * n_axes;
        float bo[kEndHeld];
#pragma unroll
        for (int j = 0; j < kEndHeld; ++j) bo[j] = j < n ? __fmul_rn(__fmul_rn(mv[j], ip), pv[j]) : 0.f;
        for (int a = 0; a < n_axes; ++a) {
            const int idx = base_idx + a;
            const float4 ap = params[idx];
            if (ap.x == 0.0f) continue;
            if (has_det) {
                const float* da = bga.det + (size_t) idx * width;
                float dd = 0.0f;
#pragma unroll
                for (int j = 0; j < kEndHeld; ++j)
                    if (j < n) dd = fmaf(bo[j], __ldg(da + tid + j * kEndThreads), dd);
                if (!(block_sum<kEndThreads>(dd) > ap.w)) continue;
            }
            const float* ra = bga.dir + (size_t) idx * width;
            float dr = 0.0f;
#pragma unroll
            for (int j = 0; j < kEndHeld; ++j)
                if (j < n) dr = fmaf(bo[j], __ldg(ra + tid + j * kEndThreads), dr);
            const float coeff = ap.x * fmaxf(block_sum<kEndThreads>(dr) - ap.y, ap.z);
            if (coeff != 0.0f) {
                modified = true;
#pragma unroll
                for (int j = 0; j < kEndHeld; ++j)
                    if (j < n) bo[j] = fmaf(-coeff, __ldg(ra + tid + j * kEndThreads), bo[j]);
            }
        }
        if (!modified) {
#pragma unroll
            for (int j = 0; j < kEndHeld; ++j)
                if (j < n) {
                    const float v = __fmaf_rn(__fmul_rn(mv[j], ip), pv[j], xv[j]);
                    xv[j] = v;
                    x[tid + j * kEndThreads] = v;
                    ss += v * v;
                }
        } else {
#pragma unroll
            for (int j = 0; j < kEndHeld; ++j)
                if (j < n) {
                    const float v = xv[j] + bo[j];
                    xv[j] = v;
                    x[tid + j * kEndThreads] = v;
                    ss += v * v;
                }
        }
    }
    if (!f.next_w) return;
    const float in = 1.0f / sqrtf(block_sum<kEndThreads>(ss) / (float) width + f.eps);
#pragma unroll
    for (int j = 0; j < kEndHeld; ++j)
        if (j < n) {
            const float v = xv[j] * in * nw[j];
            if (f.act) static_cast<uint16_t*>(f.act)[(size_t) r * width + tid + j * kEndThreads] = bk::bf16_from_f32(v);
            if (f.xn) f.xn[(size_t) r * width + tid + j * kEndThreads] = v;
        }
}

void add_norm_bga(float* x, const float* raw_y, const float* bo_after, const float* w, float eps, const float* next_w,
                  float eps_next, void* act, float* xn, int rows, int width, bool ffn, void* stream) {
    if (rows <= 0) return;
    if (ffn) {
        bk::launch_pdl(add_norm_ffn_bga_kernel, dim3((unsigned) rows), dim3(kEndThreads), 0, (cudaStream_t) stream, x, raw_y,
                       bo_after, w, eps, next_w, eps_next, act, xn, width);
    } else {
        bk::launch_pdl(add_norm_attn_bga_kernel, dim3((unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, x, raw_y,
                       bo_after, w, eps, width);
    }
    check("add_norm_bga");
}

void add_norm_bga_fused(float* x, const float* y, const float* w, float eps, const FusedBga& bga, int rows, int width,
                        void* stream) {
    if (rows <= 0) return;
    if (width > kHeld * kThreads) basalt::throw_invalid("museglimmer add_norm_bga_fused: a row wider than 8192");
    bk::launch_pdl(add_norm_bga_fused_kernel, dim3((unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, x, y, w, eps,
                   bga, width);
    check("add_norm_bga_fused");
}

void add_norm_pack_bga_fused(float* x, const float* y, const float* w, float eps, const float* w_next, float eps_next,
                             void* act, const FusedBga& bga, int rows, int width, void* stream) {
    if (rows <= 0) return;
    if (width > kPackHeld * kPackThreads) basalt::throw_invalid("museglimmer add_norm_pack_bga_fused: a row wider than 8192");
    bk::launch_pdl(add_norm_pack_bga_fused_kernel, dim3((unsigned) rows), dim3(kPackThreads), 0, (cudaStream_t) stream, x, y, w,
                   eps, w_next, eps_next, static_cast<uint16_t*>(act), bga, width);
    check("add_norm_pack_bga_fused");
}

void ffn_end_bga_fused(const FfnEnd& f, const FusedBga& bga, int rows, int width, void* stream) {
    if (rows <= 0) return;
    if (width > kEndHeld * kEndThreads) basalt::throw_invalid("museglimmer ffn_end_bga_fused: a row wider than 8192");
    bk::launch_pdl(ffn_end_bga_fused_kernel, dim3((unsigned) rows), dim3(kEndThreads), 0, (cudaStream_t) stream, f, bga, width);
    check("ffn_end_bga_fused");
}

void ffn_end(const FfnEnd& f, int rows, int width, void* stream) {
    if (rows <= 0) return;
    if (width > kEndHeld * kEndThreads) basalt::throw_invalid("museglimmer ffn_end: a row wider than 8192");
    bk::launch_pdl(ffn_end_kernel, dim3((unsigned) rows), dim3(kEndThreads), 0, (cudaStream_t) stream, f, width);
    check("ffn_end");
}

void softcap_rows(const float* in, int64_t ld_in, int rows, int64_t n, float mult, float cap, float* out, void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(softcap_kernel, dim3(64, (unsigned) rows), dim3(256), 0, (cudaStream_t) stream, in, ld_in, n, mult, cap, out);
    check("softcap_rows");
}

}  // namespace basalt::models::museglimmer
