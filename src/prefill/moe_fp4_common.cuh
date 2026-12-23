// src/prefill/moe_fp4_common.cuh - what every part of moe_fp4.cu shares: the tile constants, the error check, the
// shared-memory address, ldmatrix, the block-scaled MMA wrapper, cp.async and the tile swizzle.
#pragma once

#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_fp4.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::prefill::fp4 {
namespace {

constexpr int kRowsPerBlock = 128;
constexpr int kKTile = 128;                         // values per pipeline stage
constexpr int kStages = 4;
constexpr int kACodeBytes = kTileTokens * kKTile / 2;   // 4096
constexpr int kAScaleBytes = kTileTokens * kKTile / 16; // 512
constexpr int kAStage = kACodeBytes + kAScaleBytes;     // 4608
constexpr int kBRowBytes = kKTile / 64 * 36;            // 72
constexpr int kBRowStride = 80;                         // 16B-aligned row stride in smem (allows 8B alignment shift, conflict-free)
constexpr int kBStage = kRowsPerBlock * kBRowStride;    // 10240
constexpr int kBlockTiles = 2;                          // 64-token tiles per GEMM block
// TWO: a stage holds both activation terms of its 128 columns and the weights once, three stages (99 KB a block at most)
template <int TM> __host__ __device__ constexpr int stages() { return TM == 1 ? kStages : 3; }
template <int TM> __host__ __device__ constexpr int smem_bytes() { return stages<TM>() * (TM * kBlockTiles * kAStage + kBStage); }
constexpr int kThreads = 256;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill fp4: %s: %s", what, cudaGetErrorString(e));
        core::end_engine(1);
    }
}

__device__ __forceinline__ uint32_t smem_addr(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

// c += A (16 tokens x 64 values, E2M1 with a UE4M3 scale per 16) * B (64 x 8 weight rows, same format)
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1200 || defined(BASALT_FORCE_SM103_MMA))
__device__ __forceinline__ unsigned e2m1x2_to_f16x2_sm103(unsigned byte_val) {
    unsigned r;
    unsigned short b = (unsigned short) (byte_val & 0xffu);
    asm("{ .reg .b8 t; cvt.u8.u16 t, %1; cvt.rn.f16x2.e2m1x2 %0, t; }" : "=r"(r) : "h"(b));
    return r;
}
__device__ __forceinline__ float ue4m3_to_f32_sm103(unsigned u) {
    u &= 0x7fu;
    if (u == 0u || u == 0x7fu) return 0.0f;
    const unsigned e = u >> 3;
    const unsigned m = u & 7u;
    if (e == 0u) return (float) m * (1.0f / 512.0f);
    return __uint_as_float(((e + 120u) << 23) | (m << 20));
}
#endif

__device__ __forceinline__ void mma_fp4(float* c, const unsigned* a, unsigned b0, unsigned b1, unsigned sfa,
                                        unsigned sfb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1200 || defined(BASALT_FORCE_SM103_MMA))
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const unsigned sfa_lo = __shfl_sync(0xffffffffu, sfa, g * 4 + 0);
    const unsigned sfa_hi = __shfl_sync(0xffffffffu, sfa, g * 4 + 1);
    const unsigned sfb_e  = __shfl_sync(0xffffffffu, sfb, (2 * t) * 4);
    const unsigned sfb_o  = __shfl_sync(0xffffffffu, sfb, (2 * t + 1) * 4);
    const int sh = 8 * t;
#pragma unroll
    for (int sb = 0; sb < 4; ++sb) {
        const unsigned a_lo_src = (sb < 2) ? a[0] : a[2];
        const unsigned a_hi_src = (sb < 2) ? a[1] : a[3];
        const unsigned b_src    = (sb < 2) ? b0 : b1;
        const int src0 = g * 4 + ((sb & 1) << 1);
        const int src1 = src0 + 1;
        const unsigned ha0 = e2m1x2_to_f16x2_sm103(__shfl_sync(0xffffffffu, a_lo_src, src0) >> sh);
        const unsigned ha1 = e2m1x2_to_f16x2_sm103(__shfl_sync(0xffffffffu, a_hi_src, src0) >> sh);
        const unsigned ha2 = e2m1x2_to_f16x2_sm103(__shfl_sync(0xffffffffu, a_lo_src, src1) >> sh);
        const unsigned ha3 = e2m1x2_to_f16x2_sm103(__shfl_sync(0xffffffffu, a_hi_src, src1) >> sh);
        const unsigned hb0 = e2m1x2_to_f16x2_sm103(__shfl_sync(0xffffffffu, b_src, src0) >> sh);
        const unsigned hb1 = e2m1x2_to_f16x2_sm103(__shfl_sync(0xffffffffu, b_src, src1) >> sh);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                     : "r"(ha0), "r"(ha1), "r"(ha2), "r"(ha3), "r"(hb0), "r"(hb1));
        const int sbs = 8 * sb;
        const float sa_lo = ue4m3_to_f32_sm103(sfa_lo >> sbs);
        const float sa_hi = ue4m3_to_f32_sm103(sfa_hi >> sbs);
        const float sb_e  = ue4m3_to_f32_sm103(sfb_e >> sbs);
        const float sb_o  = ue4m3_to_f32_sm103(sfb_o >> sbs);
        c[0] = fmaf(d0, sa_lo * sb_e, c[0]);
        c[1] = fmaf(d1, sa_lo * sb_o, c[1]);
        c[2] = fmaf(d2, sa_hi * sb_e, c[2]);
        c[3] = fmaf(d3, sa_hi * sb_o, c[3]);
    }
#else
    constexpr unsigned short kId = 0;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(kId), "h"(kId),
                   "r"(sfb), "h"(kId), "h"(kId));
#endif
}

__device__ __forceinline__ void cp_async8(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// the byte of a 64-byte tile row holding logical byte lb of row rr: the four 16-byte chunks rotate with the row so
// that eight rows of an ldmatrix read different banks
__device__ __forceinline__ int swz(int rr, int lb) { return (((lb >> 4) ^ ((rr >> 1) & 3)) << 4) + (lb & 15); }

}  // namespace
}  // namespace basalt::prefill::fp4
