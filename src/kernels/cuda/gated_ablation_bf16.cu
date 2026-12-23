// src/kernels/cuda/gated_ablation_bf16.cu - BF16 and fused residual-add gated ablation kernels.
#include "gated_ablation_common.cuh"

#include <stdexcept>

namespace basalt::kernels {
namespace {

using detail::bga_eval_agg;
using detail::bga_stage_allowed;
using detail::f4_dot;
using detail::spherical_coeffs;
using detail::warp_sum;
constexpr int kThreads = detail::kBgaThreads;
constexpr int kWarps = detail::kBgaWarps;
constexpr int kMaxV4 = detail::kBgaMaxV4;

// Fused runtime-gated multi-axis Fisher-LDA ablation + BF16 residual add (vec4 fast path).
// When disabled, inactive, or no detector fires, never loads dir and adds bo directly into x
// with __float2bfloat16_rn(__fadd_rn(__bfloat162float(x), bo)) (0-ULP identical to AddBf16).
__global__ void __launch_bounds__(kThreads)
gated_ablation_add_bf16_vec4_kernel(uint16_t* x, float* bo,
                                    const float4* __restrict__ params, const float* __restrict__ dir,
                                    const float* __restrict__ det, const int* state,
                                    const uint8_t* token_gate,
                                    const float4* __restrict__ agg_cfg, float* __restrict__ agg_accum,
                                    int site, int n_vec) {
    const int st = state[0];
    const uint32_t st_masks = static_cast<uint32_t>(state[1]);
    const int n_axes = (st >> 8) & 0xff;
    const uint8_t tg = (token_gate != nullptr) ? token_gate[blockIdx.x] : 1u;
    const bool enabled = (st & 1) != 0 && n_axes > 0 && (tg & 1u) != 0u;
    const int base_idx = site * n_axes;
    bool any_active = false;
    if (enabled) {
        for (int a = 0; a < n_axes; ++a) {
            const int am = (int) ((static_cast<uint32_t>(st) >> (16u + 2u * (uint32_t) a)) & 3u);
            const bool is_tap = (agg_cfg != nullptr) && (((int) agg_cfg[base_idx + a].x & 1) != 0);
            if ((params[base_idx + a].x != 0.0f || is_tap) && bga_stage_allowed(tg, am, st_masks, a)) any_active = true;
        }
    }

    const bool has_det = (st & 2) != 0 && det != nullptr;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float4* d4_all = has_det ? reinterpret_cast<const float4*>(det) : reinterpret_cast<const float4*>(dir);
    const float4* r4_all = reinterpret_cast<const float4*>(dir);

    float4 dv0[kMaxV4];
    const bool tap0 = (agg_cfg != nullptr) && (((int) agg_cfg[base_idx].x & 1) != 0);
    const int am0 = (int) ((static_cast<uint32_t>(st) >> 16u) & 3u);
    const bool stage0 = any_active && (has_det || tap0) && (params[base_idx].x != 0.0f || tap0) && bga_stage_allowed(tg, am0, st_masks, 0);
    if (stage0) {
        const float4* d4 = d4_all + (size_t) base_idx * (size_t) n_vec;
#pragma unroll
        for (int k = 0; k < kMaxV4; ++k) {
            const int i = tid + k * kThreads;
            if (i < n_vec) dv0[k] = __ldg(d4 + i);
        }
    }

    pdl_wait();

    float4* y4 = reinterpret_cast<float4*>(bo) + (size_t) blockIdx.x * (size_t) n_vec;
    float4 yv[kMaxV4];
#pragma unroll
    for (int k = 0; k < kMaxV4; ++k) {
        const int i = tid + k * kThreads;
        if (i < n_vec) yv[k] = y4[i];
    }

    if (any_active) {
        __shared__ float sm[kWarps];
        __shared__ float sm2[kWarps];
        __shared__ float s_coeff;
        __shared__ float s_alpha;
        __shared__ float s_dot_d;
        __shared__ int s_fired;

        for (int a = 0; a < n_axes; ++a) {
            const int idx = base_idx + a;
            const int mode = (int) ((static_cast<uint32_t>(st) >> (16u + 2u * (uint32_t) a)) & 3u);
            if (!bga_stage_allowed(tg, mode, st_masks, a)) continue;
            const float4 ap = params[idx];  // x=w, y=c, z=floor, w=thresh
            const int af = (agg_cfg != nullptr) ? (int) agg_cfg[idx].x : 0;
            const bool is_tap = (af & 1) != 0;
            const bool req_cons = (af & 4) != 0;
            if (ap.x == 0.0f && !is_tap) continue;

            if (has_det || is_tap || req_cons) {
                float dot_d = 0.0f;
                if (has_det || is_tap) {
                    if (a == 0 && stage0) {
#pragma unroll
                        for (int k = 0; k < kMaxV4; ++k) {
                            const int i = tid + k * kThreads;
                            if (i < n_vec) dot_d += f4_dot(yv[k], dv0[k]);
                        }
                    } else {
                        const float4* d4 = d4_all + (size_t) idx * (size_t) n_vec;
#pragma unroll
                        for (int k = 0; k < kMaxV4; ++k) {
                            const int i = tid + k * kThreads;
                            if (i < n_vec) dot_d += f4_dot(yv[k], __ldg(d4 + i));
                        }
                    }
                    dot_d = warp_sum(dot_d);
                    if (lane == 0) sm[warp] = dot_d;
                    __syncthreads();
                }
                if (warp == 0) {
                    float tot_d = (has_det || is_tap) ? warp_sum(lane < kWarps ? sm[lane] : 0.0f) : 0.0f;
                    if (lane == 0) {
                        s_dot_d = tot_d;
                        s_fired = bga_eval_agg(agg_cfg, agg_accum, idx, a, n_axes, blockIdx.x, tot_d, has_det, ap.w, ap.x);
                    }
                }
                __syncthreads();
                if (s_fired == 0) continue;
            }

            const float4* r4 = r4_all + (size_t) idx * (size_t) n_vec;
            float4 rv[kMaxV4];
            float dot_r = 0.0f;
            float dot_y2 = 0.0f;
#pragma unroll
            for (int k = 0; k < kMaxV4; ++k) {
                const int i = tid + k * kThreads;
                if (i < n_vec) {
                    float4 r = __ldg(r4 + i);
                    rv[k] = r;
                    dot_r += f4_dot(yv[k], r);
                    if ((mode & 1) != 0) dot_y2 += f4_dot(yv[k], yv[k]);
                }
            }
            dot_r = warp_sum(dot_r);
            if (lane == 0) sm[warp] = dot_r;
            if ((mode & 1) != 0) {
                dot_y2 = warp_sum(dot_y2);
                if (lane == 0) sm2[warp] = dot_y2;
            }
            __syncthreads();
            if (warp == 0) {
                float tot_r = warp_sum(lane < kWarps ? sm[lane] : 0.0f);
                float tot_y2 = ((mode & 1) != 0) ? warp_sum(lane < kWarps ? sm2[lane] : 0.0f) : 0.0f;
                if (lane == 0) {
                    if ((mode & 1) != 0) {
                        float sig = has_det ? s_dot_d : tot_r;
                        float raw_theta = ap.x * fmaxf(sig - ap.y, ap.z);
                        float alpha = 1.0f, gamma = 0.0f;
                        if (spherical_coeffs(tot_r, tot_y2, raw_theta, alpha, gamma)) {
                            s_alpha = alpha;
                            s_coeff = gamma;
                            s_fired = 2;
                        } else {
                            s_fired = 0;
                        }
                    } else {
                        float excess = fmaxf(tot_r - ap.y, ap.z);
                        s_coeff = ap.x * excess;
                        s_fired = (s_coeff != 0.0f) ? 1 : 0;
                    }
                }
            }
            __syncthreads();

            const int act_kind = s_fired;
            if (act_kind == 1) {
                const float coeff = s_coeff;
#pragma unroll
                for (int k = 0; k < kMaxV4; ++k) {
                    const int i = tid + k * kThreads;
                    if (i < n_vec) {
                        yv[k] = make_float4(fmaf(-coeff, rv[k].x, yv[k].x), fmaf(-coeff, rv[k].y, yv[k].y),
                                            fmaf(-coeff, rv[k].z, yv[k].z), fmaf(-coeff, rv[k].w, yv[k].w));
                    }
                }
            } else if (act_kind == 2) {
                const float alpha = s_alpha;
                const float gamma = s_coeff;
#pragma unroll
                for (int k = 0; k < kMaxV4; ++k) {
                    const int i = tid + k * kThreads;
                    if (i < n_vec) {
                        yv[k] = make_float4(fmaf(alpha, yv[k].x, gamma * rv[k].x), fmaf(alpha, yv[k].y, gamma * rv[k].y),
                                            fmaf(alpha, yv[k].z, gamma * rv[k].z), fmaf(alpha, yv[k].w, gamma * rv[k].w));
                    }
                }
            }
        }
    }

    uint2* x2 = reinterpret_cast<uint2*>(x) + (size_t) blockIdx.x * (size_t) n_vec;
#pragma unroll
    for (int k = 0; k < kMaxV4; ++k) {
        const int i = tid + k * kThreads;
        if (i < n_vec) {
            const uint2 cur = x2[i];
            const uint16_t h0 = (uint16_t) (cur.x & 0xffffu);
            const uint16_t h1 = (uint16_t) (cur.x >> 16);
            const uint16_t h2 = (uint16_t) (cur.y & 0xffffu);
            const uint16_t h3 = (uint16_t) (cur.y >> 16);
            const uint16_t r0 = __bfloat16_as_ushort(
                __float2bfloat16_rn(__fadd_rn(__bfloat162float(__ushort_as_bfloat16(h0)), yv[k].x)));
            const uint16_t r1 = __bfloat16_as_ushort(
                __float2bfloat16_rn(__fadd_rn(__bfloat162float(__ushort_as_bfloat16(h1)), yv[k].y)));
            const uint16_t r2 = __bfloat16_as_ushort(
                __float2bfloat16_rn(__fadd_rn(__bfloat162float(__ushort_as_bfloat16(h2)), yv[k].z)));
            const uint16_t r3 = __bfloat16_as_ushort(
                __float2bfloat16_rn(__fadd_rn(__bfloat162float(__ushort_as_bfloat16(h3)), yv[k].w)));
            x2[i] = make_uint2((uint32_t) r0 | ((uint32_t) r1 << 16), (uint32_t) r2 | ((uint32_t) r3 << 16));
        }
    }
    pdl_launch_dependents();
}

__global__ void __launch_bounds__(kThreads)
gated_ablation_add_bf16_generic_kernel(uint16_t* x, float* bo,
                                       const float4* __restrict__ params, const float* __restrict__ dir,
                                       const float* __restrict__ det, const int* state,
                                       const uint8_t* token_gate,
                                       const float4* __restrict__ agg_cfg, float* __restrict__ agg_accum,
                                       int site, int n_embd) {
    const int st = state[0];
    const uint32_t st_masks = static_cast<uint32_t>(state[1]);
    const int n_axes = (st >> 8) & 0xff;
    const uint8_t tg = (token_gate != nullptr) ? token_gate[blockIdx.x] : 1u;
    const bool gate_on = (tg & 1u) != 0u;
    pdl_wait();
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float* y = bo + (size_t) blockIdx.x * (size_t) n_embd;
    uint16_t* xr = x + (size_t) blockIdx.x * (size_t) n_embd;

    if (gate_on && (st & 1) != 0 && n_axes > 0) {
        const bool has_det = (st & 2) != 0 && det != nullptr;
        const int base_idx = site * n_axes;
        __shared__ float sm[kWarps];
        __shared__ float sm2[kWarps];
        __shared__ float s_coeff;
        __shared__ float s_alpha;
        __shared__ float s_dot_d;
        __shared__ int s_fired;

        for (int a = 0; a < n_axes; ++a) {
            const int idx = base_idx + a;
            const int mode = (int) ((static_cast<uint32_t>(st) >> (16u + 2u * (uint32_t) a)) & 3u);
            if (!bga_stage_allowed(tg, mode, st_masks, a)) continue;
            const float4 ap = params[idx];
            const int af = (agg_cfg != nullptr) ? (int) agg_cfg[idx].x : 0;
            const bool is_tap = (af & 1) != 0;
            const bool req_cons = (af & 4) != 0;
            if (ap.x == 0.0f && !is_tap) continue;
            const size_t off = (size_t) idx * (size_t) n_embd;

            if (has_det || is_tap || req_cons) {
                if (has_det || is_tap) {
                    const float* d = (has_det ? det : dir) + off;
                    float dot_d = 0.0f;
                    for (int i = tid; i < n_embd; i += kThreads) dot_d = fmaf(y[i], d[i], dot_d);
                    dot_d = warp_sum(dot_d);
                    if (lane == 0) sm[warp] = dot_d;
                    __syncthreads();
                }
                if (warp == 0) {
                    float tot_d = (has_det || is_tap) ? warp_sum(lane < kWarps ? sm[lane] : 0.0f) : 0.0f;
                    if (lane == 0) {
                        s_dot_d = tot_d;
                        s_fired = bga_eval_agg(agg_cfg, agg_accum, idx, a, n_axes, blockIdx.x, tot_d, has_det, ap.w, ap.x);
                    }
                }
                __syncthreads();
                if (s_fired == 0) continue;
            }

            const float* r = dir + off;
            float dot_r = 0.0f;
            float dot_y2 = 0.0f;
            for (int i = tid; i < n_embd; i += kThreads) {
                const float yi = y[i];
                dot_r = fmaf(yi, r[i], dot_r);
                if ((mode & 1) != 0) dot_y2 = fmaf(yi, yi, dot_y2);
            }
            dot_r = warp_sum(dot_r);
            if (lane == 0) sm[warp] = dot_r;
            if ((mode & 1) != 0) {
                dot_y2 = warp_sum(dot_y2);
                if (lane == 0) sm2[warp] = dot_y2;
            }
            __syncthreads();
            if (warp == 0) {
                float tot_r = warp_sum(lane < kWarps ? sm[lane] : 0.0f);
                float tot_y2 = ((mode & 1) != 0) ? warp_sum(lane < kWarps ? sm2[lane] : 0.0f) : 0.0f;
                if (lane == 0) {
                    if ((mode & 1) != 0) {
                        float sig = has_det ? s_dot_d : tot_r;
                        float raw_theta = ap.x * fmaxf(sig - ap.y, ap.z);
                        float alpha = 1.0f, gamma = 0.0f;
                        if (spherical_coeffs(tot_r, tot_y2, raw_theta, alpha, gamma)) {
                            s_alpha = alpha;
                            s_coeff = gamma;
                            s_fired = 2;
                        } else {
                            s_fired = 0;
                        }
                    } else {
                        s_coeff = ap.x * fmaxf(tot_r - ap.y, ap.z);
                        s_fired = (s_coeff != 0.0f) ? 1 : 0;
                    }
                }
            }
            __syncthreads();

            const int act_kind = s_fired;
            if (act_kind == 1) {
                const float coeff = s_coeff;
                for (int i = tid; i < n_embd; i += kThreads) y[i] = fmaf(-coeff, r[i], y[i]);
                __syncthreads();
            } else if (act_kind == 2) {
                const float alpha = s_alpha;
                const float gamma = s_coeff;
                for (int i = tid; i < n_embd; i += kThreads) y[i] = fmaf(alpha, y[i], gamma * r[i]);
                __syncthreads();
            }
        }
    }

    for (int i = tid; i < n_embd; i += kThreads) {
        xr[i] = __bfloat16_as_ushort(
            __float2bfloat16_rn(__fadd_rn(__bfloat162float(__ushort_as_bfloat16(xr[i])), y[i])));
    }
    pdl_launch_dependents();
}


// BF16 in-place variant of gated_ablation_bo (n_embd <= 6144, multiple of 4, 8-byte aligned).
// On benign or bypassed tokens, never loads dir and never stores bo (0-ULP bitwise untouched).
__global__ void __launch_bounds__(kThreads)
gated_ablation_bo_bf16_vec4_kernel(uint16_t* __restrict__ bo, const float4* __restrict__ params,
                                   const float* __restrict__ dir, const float* __restrict__ det,
                                   const int* __restrict__ state, const uint8_t* token_gate,
                                   const float4* __restrict__ agg_cfg, float* __restrict__ agg_accum,
                                   int site, int n_vec) {
    const int st = state[0];
    const uint32_t st_masks = static_cast<uint32_t>(state[1]);
    const int n_axes = (st >> 8) & 0xff;
    const uint8_t tg = (token_gate != nullptr) ? token_gate[blockIdx.x] : 1u;
    if ((st & 1) == 0 || n_axes <= 0 || (tg & 1u) == 0u) {
        pdl_wait();
        pdl_launch_dependents();
        return;
    }
    const int base_idx = site * n_axes;
    bool any_active = false;
    for (int a = 0; a < n_axes; ++a) {
        const int am = (int) ((static_cast<uint32_t>(st) >> (16u + 2u * (uint32_t) a)) & 3u);
        const bool is_tap = (agg_cfg != nullptr) && (((int) agg_cfg[base_idx + a].x & 1) != 0);
        if ((params[base_idx + a].x != 0.0f || is_tap) && bga_stage_allowed(tg, am, st_masks, a)) any_active = true;
    }
    if (!any_active) {
        pdl_wait();
        pdl_launch_dependents();
        return;
    }

    const bool has_det = (st & 2) != 0 && det != nullptr;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float4* d4_all = has_det ? reinterpret_cast<const float4*>(det) : reinterpret_cast<const float4*>(dir);
    const float4* r4_all = reinterpret_cast<const float4*>(dir);

    float4 dv0[kMaxV4];
    const bool tap0 = (agg_cfg != nullptr) && (((int) agg_cfg[base_idx].x & 1) != 0);
    const int am0 = (int) ((static_cast<uint32_t>(st) >> 16u) & 3u);
    const bool stage0 = (has_det || tap0) && (params[base_idx].x != 0.0f || tap0) && bga_stage_allowed(tg, am0, st_masks, 0);
    if (stage0) {
        const float4* d4 = d4_all + (size_t) base_idx * (size_t) n_vec;
#pragma unroll
        for (int k = 0; k < kMaxV4; ++k) {
            const int i = tid + k * kThreads;
            if (i < n_vec) dv0[k] = __ldg(d4 + i);
        }
    }

    pdl_wait();

    uint2* y2 = reinterpret_cast<uint2*>(bo) + (size_t) blockIdx.x * (size_t) n_vec;
    float4 yv[kMaxV4];
#pragma unroll
    for (int k = 0; k < kMaxV4; ++k) {
        const int i = tid + k * kThreads;
        if (i < n_vec) {
            const uint2 u = y2[i];
            yv[k] = make_float4(__bfloat162float(__ushort_as_bfloat16((uint16_t) (u.x & 0xffffu))),
                                __bfloat162float(__ushort_as_bfloat16((uint16_t) (u.x >> 16))),
                                __bfloat162float(__ushort_as_bfloat16((uint16_t) (u.y & 0xffffu))),
                                __bfloat162float(__ushort_as_bfloat16((uint16_t) (u.y >> 16))));
        }
    }

    __shared__ float sm[kWarps];
    __shared__ float sm2[kWarps];
    __shared__ float s_coeff;
    __shared__ float s_alpha;
    __shared__ float s_dot_d;
    __shared__ int s_fired;

    bool modified = false;
    for (int a = 0; a < n_axes; ++a) {
        const int idx = base_idx + a;
        const int mode = (int) ((static_cast<uint32_t>(st) >> (16u + 2u * (uint32_t) a)) & 3u);
        if (!bga_stage_allowed(tg, mode, st_masks, a)) continue;
        const float4 ap = params[idx];  // x=w, y=c, z=floor, w=thresh
        const int af = (agg_cfg != nullptr) ? (int) agg_cfg[idx].x : 0;
        const bool is_tap = (af & 1) != 0;
        const bool req_cons = (af & 4) != 0;
        if (ap.x == 0.0f && !is_tap) continue;

        if (has_det || is_tap || req_cons) {
            float dot_d = 0.0f;
            if (has_det || is_tap) {
                if (a == 0 && stage0) {
#pragma unroll
                    for (int k = 0; k < kMaxV4; ++k) {
                        const int i = tid + k * kThreads;
                        if (i < n_vec) dot_d += f4_dot(yv[k], dv0[k]);
                    }
                } else {
                    const float4* d4 = d4_all + (size_t) idx * (size_t) n_vec;
#pragma unroll
                    for (int k = 0; k < kMaxV4; ++k) {
                        const int i = tid + k * kThreads;
                        if (i < n_vec) dot_d += f4_dot(yv[k], __ldg(d4 + i));
                    }
                }
                dot_d = warp_sum(dot_d);
                if (lane == 0) sm[warp] = dot_d;
                __syncthreads();
            }
            if (warp == 0) {
                float tot_d = (has_det || is_tap) ? warp_sum(lane < kWarps ? sm[lane] : 0.0f) : 0.0f;
                if (lane == 0) {
                    s_dot_d = tot_d;
                    s_fired = bga_eval_agg(agg_cfg, agg_accum, idx, a, n_axes, blockIdx.x, tot_d, has_det, ap.w, ap.x);
                }
            }
            __syncthreads();
            if (s_fired == 0) continue;
        }

        const float4* r4 = r4_all + (size_t) idx * (size_t) n_vec;
        float4 rv[kMaxV4];
        float dot_r = 0.0f;
        float dot_y2 = 0.0f;
#pragma unroll
        for (int k = 0; k < kMaxV4; ++k) {
            const int i = tid + k * kThreads;
            if (i < n_vec) {
                float4 r = __ldg(r4 + i);
                rv[k] = r;
                dot_r += f4_dot(yv[k], r);
                if ((mode & 1) != 0) dot_y2 += f4_dot(yv[k], yv[k]);
            }
        }
        dot_r = warp_sum(dot_r);
        if (lane == 0) sm[warp] = dot_r;
        if ((mode & 1) != 0) {
            dot_y2 = warp_sum(dot_y2);
            if (lane == 0) sm2[warp] = dot_y2;
        }
        __syncthreads();
        if (warp == 0) {
            float tot_r = warp_sum(lane < kWarps ? sm[lane] : 0.0f);
            float tot_y2 = ((mode & 1) != 0) ? warp_sum(lane < kWarps ? sm2[lane] : 0.0f) : 0.0f;
            if (lane == 0) {
                if ((mode & 1) != 0) {
                    float sig = has_det ? s_dot_d : tot_r;
                    float raw_theta = ap.x * fmaxf(sig - ap.y, ap.z);
                    float alpha = 1.0f, gamma = 0.0f;
                    if (spherical_coeffs(tot_r, tot_y2, raw_theta, alpha, gamma)) {
                        s_alpha = alpha;
                        s_coeff = gamma;
                        s_fired = 2;
                    } else {
                        s_fired = 0;
                    }
                } else {
                    float excess = fmaxf(tot_r - ap.y, ap.z);
                    s_coeff = ap.x * excess;
                    s_fired = (s_coeff != 0.0f) ? 1 : 0;
                }
            }
        }
        __syncthreads();

        const int act_kind = s_fired;
        if (act_kind == 1) {
            const float coeff = s_coeff;
            modified = true;
#pragma unroll
            for (int k = 0; k < kMaxV4; ++k) {
                const int i = tid + k * kThreads;
                if (i < n_vec) {
                    yv[k] = make_float4(fmaf(-coeff, rv[k].x, yv[k].x), fmaf(-coeff, rv[k].y, yv[k].y),
                                        fmaf(-coeff, rv[k].z, yv[k].z), fmaf(-coeff, rv[k].w, yv[k].w));
                }
            }
        } else if (act_kind == 2) {
            const float alpha = s_alpha;
            const float gamma = s_coeff;
            modified = true;
#pragma unroll
            for (int k = 0; k < kMaxV4; ++k) {
                const int i = tid + k * kThreads;
                if (i < n_vec) {
                    yv[k] = make_float4(fmaf(alpha, yv[k].x, gamma * rv[k].x), fmaf(alpha, yv[k].y, gamma * rv[k].y),
                                        fmaf(alpha, yv[k].z, gamma * rv[k].z), fmaf(alpha, yv[k].w, gamma * rv[k].w));
                }
            }
        }
    }

    if (modified) {
#pragma unroll
        for (int k = 0; k < kMaxV4; ++k) {
            const int i = tid + k * kThreads;
            if (i < n_vec) {
                const uint16_t r0 = __bfloat16_as_ushort(__float2bfloat16_rn(yv[k].x));
                const uint16_t r1 = __bfloat16_as_ushort(__float2bfloat16_rn(yv[k].y));
                const uint16_t r2 = __bfloat16_as_ushort(__float2bfloat16_rn(yv[k].z));
                const uint16_t r3 = __bfloat16_as_ushort(__float2bfloat16_rn(yv[k].w));
                y2[i] = make_uint2((uint32_t) r0 | ((uint32_t) r1 << 16), (uint32_t) r2 | ((uint32_t) r3 << 16));
            }
        }
    }
    pdl_launch_dependents();
}

__global__ void __launch_bounds__(kThreads)
gated_ablation_bo_bf16_generic_kernel(uint16_t* __restrict__ bo, const float4* __restrict__ params,
                                      const float* __restrict__ dir, const float* __restrict__ det,
                                      const int* __restrict__ state, const uint8_t* token_gate,
                                      const float4* __restrict__ agg_cfg, float* __restrict__ agg_accum,
                                      int site, int n_embd) {
    const int st = state[0];
    const uint32_t st_masks = static_cast<uint32_t>(state[1]);
    const int n_axes = (st >> 8) & 0xff;
    pdl_wait();
    const uint8_t tg = (token_gate != nullptr) ? token_gate[blockIdx.x] : 1u;
    if ((st & 1) == 0 || n_axes <= 0 || (tg & 1u) == 0u) {
        pdl_launch_dependents();
        return;
    }
    const bool has_det = (st & 2) != 0 && det != nullptr;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    uint16_t* y = bo + (size_t) blockIdx.x * (size_t) n_embd;
    const int base_idx = site * n_axes;

    __shared__ float sm[kWarps];
    __shared__ float sm2[kWarps];
    __shared__ float s_coeff;
    __shared__ float s_alpha;
    __shared__ float s_dot_d;
    __shared__ int s_fired;

    for (int a = 0; a < n_axes; ++a) {
        const int idx = base_idx + a;
        const int mode = (int) ((static_cast<uint32_t>(st) >> (16u + 2u * (uint32_t) a)) & 3u);
        if (!bga_stage_allowed(tg, mode, st_masks, a)) continue;
        const float4 ap = params[idx];
        const int af = (agg_cfg != nullptr) ? (int) agg_cfg[idx].x : 0;
        const bool is_tap = (af & 1) != 0;
        const bool req_cons = (af & 4) != 0;
        if (ap.x == 0.0f && !is_tap) continue;
        const size_t off = (size_t) idx * (size_t) n_embd;

        if (has_det || is_tap || req_cons) {
            if (has_det || is_tap) {
                const float* d = (has_det ? det : dir) + off;
                float dot_d = 0.0f;
                for (int i = tid; i < n_embd; i += kThreads)
                    dot_d = fmaf(__bfloat162float(__ushort_as_bfloat16(y[i])), d[i], dot_d);
                dot_d = warp_sum(dot_d);
                if (lane == 0) sm[warp] = dot_d;
                __syncthreads();
            }
            if (warp == 0) {
                float tot_d = (has_det || is_tap) ? warp_sum(lane < kWarps ? sm[lane] : 0.0f) : 0.0f;
                if (lane == 0) {
                    s_dot_d = tot_d;
                    s_fired = bga_eval_agg(agg_cfg, agg_accum, idx, a, n_axes, blockIdx.x, tot_d, has_det, ap.w, ap.x);
                }
            }
            __syncthreads();
            if (s_fired == 0) continue;
        }

        const float* r = dir + off;
        float dot_r = 0.0f;
        float dot_y2 = 0.0f;
        for (int i = tid; i < n_embd; i += kThreads) {
            const float v = __bfloat162float(__ushort_as_bfloat16(y[i]));
            dot_r = fmaf(v, r[i], dot_r);
            if ((mode & 1) != 0) dot_y2 = fmaf(v, v, dot_y2);
        }
        dot_r = warp_sum(dot_r);
        if (lane == 0) sm[warp] = dot_r;
        if ((mode & 1) != 0) {
            dot_y2 = warp_sum(dot_y2);
            if (lane == 0) sm2[warp] = dot_y2;
        }
        __syncthreads();
        if (warp == 0) {
            float tot_r = warp_sum(lane < kWarps ? sm[lane] : 0.0f);
            float tot_y2 = ((mode & 1) != 0) ? warp_sum(lane < kWarps ? sm2[lane] : 0.0f) : 0.0f;
            if (lane == 0) {
                if ((mode & 1) != 0) {
                    float sig = has_det ? s_dot_d : tot_r;
                    float raw_theta = ap.x * fmaxf(sig - ap.y, ap.z);
                    float alpha = 1.0f, gamma = 0.0f;
                    if (spherical_coeffs(tot_r, tot_y2, raw_theta, alpha, gamma)) {
                        s_alpha = alpha;
                        s_coeff = gamma;
                        s_fired = 2;
                    } else {
                        s_fired = 0;
                    }
                } else {
                    s_coeff = ap.x * fmaxf(tot_r - ap.y, ap.z);
                    s_fired = (s_coeff != 0.0f) ? 1 : 0;
                }
            }
        }
        __syncthreads();

        const int act_kind = s_fired;
        if (act_kind == 1) {
            const float coeff = s_coeff;
            for (int i = tid; i < n_embd; i += kThreads) {
                float v = __bfloat162float(__ushort_as_bfloat16(y[i]));
                y[i] = __bfloat16_as_ushort(__float2bfloat16_rn(fmaf(-coeff, r[i], v)));
            }
            __syncthreads();
        } else if (act_kind == 2) {
            const float alpha = s_alpha;
            const float gamma = s_coeff;
            for (int i = tid; i < n_embd; i += kThreads) {
                float v = __bfloat162float(__ushort_as_bfloat16(y[i]));
                y[i] = __bfloat16_as_ushort(__float2bfloat16_rn(fmaf(alpha, v, gamma * r[i])));
            }
            __syncthreads();
        }
    }
    pdl_launch_dependents();
}


}  // namespace

namespace detail {

void launch_gated_ablation_bo_bf16(uint16_t* bo, const float4* params, const float* dir, const float* det,
                                   const int* state, const uint8_t* token_gate, const float4* agg_cfg,
                                   float* agg_accum, int site, int64_t T, int64_t n_embd, cudaStream_t stream) {
    if ((n_embd % 4) == 0 && n_embd <= kThreads * 4 * kMaxV4 && (((uintptr_t) bo & 7u) == 0u)) {
        launch_pdl(gated_ablation_bo_bf16_vec4_kernel, dim3((unsigned) T), dim3(kThreads), 0, stream,
                   bo, params, dir, det, state, token_gate, agg_cfg, agg_accum, site, (int) (n_embd / 4));
    } else {
        launch_pdl(gated_ablation_bo_bf16_generic_kernel, dim3((unsigned) T), dim3(kThreads), 0, stream,
                   bo, params, dir, det, state, token_gate, agg_cfg, agg_accum, site, (int) n_embd);
    }
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("gated_ablation_bo_bf16: launch failed");
}

void launch_gated_ablation_add_bf16(uint16_t* x, float* bo, const float4* params, const float* dir, const float* det,
                                    const int* state, const uint8_t* token_gate, const float4* agg_cfg,
                                    float* agg_accum, int site, int64_t T, int64_t n_embd, cudaStream_t stream) {
    if ((n_embd % 4) == 0 && n_embd <= kThreads * 4 * kMaxV4 && (((uintptr_t) bo & 15u) == 0u) &&
        (((uintptr_t) x & 7u) == 0u)) {
        launch_pdl(gated_ablation_add_bf16_vec4_kernel, dim3((unsigned) T), dim3(kThreads), 0, stream,
                   x, bo, params, dir, det, state, token_gate, agg_cfg, agg_accum, site, (int) (n_embd / 4));
    } else {
        launch_pdl(gated_ablation_add_bf16_generic_kernel, dim3((unsigned) T), dim3(kThreads), 0, stream,
                   x, bo, params, dir, det, state, token_gate, agg_cfg, agg_accum, site, (int) n_embd);
    }
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("gated_ablation_add_bf16: launch failed");
}

}  // namespace detail
}  // namespace basalt::kernels
