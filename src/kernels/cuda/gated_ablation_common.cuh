// src/kernels/cuda/gated_ablation_common.cuh - shared device helpers and launchers for gated ablation kernels.
#pragma once

#include "basalt/kernels/gated_ablation.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace basalt::kernels {
namespace detail {

constexpr int kBgaThreads = 256;
constexpr int kBgaWarps = kBgaThreads / 32;
constexpr int kBgaMaxV4 = 6;  // up to 6144 floats per row in registers (6 * 256 * 4)

void launch_gated_ablation_bo(float* bo, const float4* params, const float* dir, const float* det,
                              const int* state, const uint8_t* token_gate, const float4* agg_cfg,
                              float* agg_accum, int site, int64_t T, int64_t n_embd, cudaStream_t stream);

void launch_gated_ablation_bo_bf16(uint16_t* bo, const float4* params, const float* dir, const float* det,
                                   const int* state, const uint8_t* token_gate, const float4* agg_cfg,
                                   float* agg_accum, int site, int64_t T, int64_t n_embd, cudaStream_t stream);

void launch_gated_ablation_add_bf16(uint16_t* x, float* bo, const float4* params, const float* dir, const float* det,
                                    const int* state, const uint8_t* token_gate, const float4* agg_cfg,
                                    float* agg_accum, int site, int64_t T, int64_t n_embd, cudaStream_t stream);

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float f4_dot(float4 a, float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

// Compute exact norm-preserving spherical rotation coefficients (alpha, gamma) such that:
//   y' = alpha * y + gamma * r,  ||y'||_2 == ||y||_2,
// rotating y inside span(y, r) by angle raw_theta (positive toward +r, negative away from +r),
// clamped safely away from the poles to avoid division by zero or overshoot.
__device__ __forceinline__ bool spherical_coeffs(float tot_r, float tot_y2, float raw_theta,
                                                 float& out_alpha, float& out_gamma) {
    if (!(fabsf(raw_theta) > 1e-8f) || !(tot_y2 > 1e-24f)) return false;
    const float R = sqrtf(tot_y2);
    const float s_perp = sqrtf(fmaxf(tot_y2 - tot_r * tot_r, 0.0f));
    if (!(s_perp > 1e-6f * R)) return false;
    const float cos_phi = fminf(1.0f, fmaxf(-1.0f, tot_r / R));
    const float phi = acosf(cos_phi);
    constexpr float kHalfPi = 1.5707963267948966f;
    constexpr float kPi = 3.1415926535897932f;
    float theta = fminf(kHalfPi, fmaxf(-kHalfPi, raw_theta));
    if (theta > 0.0f) {
        const float lim = fmaxf(0.0f, phi - 1e-4f);
        if (theta > lim) theta = lim;
    } else {
        const float lim = fmaxf(0.0f, kPi - phi - 1e-4f);
        if (-theta > lim) theta = -lim;
    }
    if (!(fabsf(theta) > 1e-8f)) return false;
    float sn = 0.0f, cs = 1.0f;
    sincosf(theta, &sn, &cs);
    out_alpha = cs - (tot_r / s_perp) * sn;
    out_gamma = (tot_y2 / s_perp) * sn;
    return true;
}

__device__ __forceinline__ bool bga_stage_allowed(uint8_t tg, int mode, uint32_t stage_masks, int a) {
    if ((tg & kBgaGateEnable) == 0u) return false;
    if ((mode & 2) != 0 && (tg & kBgaGateInThink) == 0u) return false;
    const uint32_t smask = (stage_masks >> (4u * (uint32_t) a)) & 7u;
    if (smask != kBgaStageAll) {
        const bool in_prefill = (tg & kBgaGateInPrefill) != 0u;
        const bool in_think = (tg & kBgaGateInThink) != 0u;
        const bool in_answer = ((tg & kBgaGateInAnswer) != 0u) || (!in_prefill && !in_think);
        const bool ok = (in_prefill && ((smask & kBgaStagePrefill) != 0u)) ||
                        (in_think && ((smask & kBgaStageThink) != 0u)) ||
                        (in_answer && ((smask & kBgaStageAnswer) != 0u));
        if (!ok) return false;
    }
    return true;
}

// Single-thread (lane == 0) cross-layer consensus update + firing decision.
// Returns 1 if steering should proceed on this (row, site, axis), else 0 (0-ULP skip).
__device__ __forceinline__ int bga_eval_agg(const float4* agg_cfg, float* agg_accum, int idx, int a, int n_axes,
                                            unsigned row, float tot_d, bool has_det, float thresh, float w) {
    const int af = (agg_cfg != nullptr) ? (int) agg_cfg[idx].x : 0;
    const bool is_tap = (af & 1) != 0;
    const bool req_cons = (af & 4) != 0;
    float acc = 0.0f;
    const bool row_ok = (agg_accum != nullptr) && (row < (unsigned) kBgaMaxAggTokens);
    const size_t acc_i = (size_t) row * (size_t) n_axes + (size_t) a;
    if (is_tap && row_ok) {
        const bool is_first = (af & 2) != 0;
        const float prev = is_first ? 0.0f : agg_accum[acc_i];
        const float mu = agg_cfg[idx].y;
        const float inv_sd = agg_cfg[idx].z;
        const float delta = (inv_sd < 0.0f) ? ((tot_d > mu) ? 1.0f : 0.0f) : ((tot_d - mu) * inv_sd);
        acc = prev + delta;
        agg_accum[acc_i] = acc;
    } else if (req_cons && row_ok) {
        acc = agg_accum[acc_i];
    }
    if (w == 0.0f) return 0;
    if (has_det && !(tot_d > thresh)) return 0;
    if (req_cons && !(acc > agg_cfg[idx].w)) return 0;
    return 1;
}


}  // namespace detail
}  // namespace basalt::kernels
