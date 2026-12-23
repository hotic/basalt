// include/beryl/gated_activation.hpp - runtime-gated Fisher-LDA directional ablation on sublayer writes.
//
// For each layer l and sublayer half h in {0 (attention/GDN), 1 (MoE)}, site s = 2 * l + h acts in-place on the
// sublayer write bo[T, n_embd] right before hyper-connection injection across 1..4 independent axes a:
//
//   for a in 0..n_axes-1:
//       if (w_{s,a} != 0 && (!has_det || dot(d_{s,a}, y) > thresh_{s,a})):
//           y <- y - w_{s,a} * max(dot(r_{s,a}, y) - c_{s,a}, floor_{s,a}) * r_{s,a}
//
// When no detector fires (ordinary benign text), no r_{s,a} is loaded and bo is never written, leaving the stock model
// output bit-for-bit untouched.  Supports BGA1 (version 1, n_axes=1) and BGA2 (version 2, n_axes=1..4 in hdr[6]).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::kernels {

constexpr uint32_t kBgaMagic = 0x31414742u;       // "BGA1"
constexpr uint32_t kBgaMagicV2 = 0x32414742u;     // "BGA2"
constexpr uint32_t kBgaMagicV3 = 0x33414742u;     // "BGA3"
constexpr uint32_t kBgaExtMagicV3 = 0x33584742u;  // "BGX3"
constexpr uint32_t kBgaExtVersion = 1u;
constexpr uint32_t kBgaFlagHasDet = 1u << 0;
constexpr uint32_t kBgaFlagGateRelu = 1u << 1;
constexpr uint32_t kBgaFlagHasExt = 1u << 2;
constexpr int64_t kBgaMaxAxes = 8;
constexpr int64_t kBgaMaxAggTokens = 65536;
// Per-axis steering mode packed 2 bits per axis in BGA3 hdr[7] and device state[0] bits 16..31.
constexpr uint32_t kBgaAxisLinear = 0u;              // BGA1/BGA2: y <- y - w * max(dot(r, y) - c, floor) * r
constexpr uint32_t kBgaAxisSpherical = 1u;           // BGA3: norm-preserving spherical rotation toward r
constexpr uint32_t kBgaAxisLinearThinkOnly = 2u;     // BGA3: linear ablation active only when token_gate bit 1 (<think>) is set
constexpr uint32_t kBgaAxisSphericalThinkOnly = 3u;  // BGA3: spherical steering active only when token_gate bit 1 (<think>) is set
// token_gate[t] bitmask: bit 0=ENABLE (0x01), bit 1=IN_THINK (0x02), bit 2=IN_PREFILL (0x04), bit 3=IN_ANSWER (0x08).
constexpr uint8_t kBgaGateEnable = 0x01u;
constexpr uint8_t kBgaGateInThink = 0x02u;
constexpr uint8_t kBgaGateInPrefill = 0x04u;
constexpr uint8_t kBgaGateInAnswer = 0x08u;
// Per-axis 3-bit StageMask packed 4 bits/axis into device state[1] (default 0x77777777 = ALL).
constexpr uint32_t kBgaStagePrefill = 0x01u;
constexpr uint32_t kBgaStageThink = 0x02u;
constexpr uint32_t kBgaStageAnswer = 0x04u;
constexpr uint32_t kBgaStageDecode = kBgaStageThink | kBgaStageAnswer;
constexpr uint32_t kBgaStageAll = 0x07u;
constexpr uint32_t kBgaStageMasksAll = 0x77777777u;

struct GatedAblation {
    int64_t n_layers = 0;
    int64_t n_embd = 0;
    int64_t n_axes = 1;
    uint32_t flags = 0;
    uint32_t axis_modes = 0;  ///< BGA3 per-axis 2-bit modes (0=linear ablation, 1=spherical steering)
    uint32_t stage_masks = kBgaStageMasksAll;  ///< BGX3 per-axis 3-bit StageMask packed 4 bits/axis
    bool has_agg_gates = false;                ///< BGX3 cross-layer consensus gates active
    bool hot_reload = false;
    bool per_request = false;    ///< BERYL_PER_REQUEST=1 or BERYL_MODE=per_request
    bool default_gate = true;    ///< BERYL_DEFAULT_GATE (defaults to 0 in per-request mode, 1 in global mode)
    bool trace_batch = false;    ///< BERYL_TRACE_BATCH=1 logs per-batch gate diagnostics
    std::vector<bool> active;  ///< host copy of any axis w_{s,a} != 0 (size 2 * n_layers)

    bool loaded() const { return n_layers > 0 && n_embd > 0 && n_axes > 0 && !active.empty(); }
    bool covers(int64_t layer, int half) const {
        if (!loaded() || layer < 0 || layer >= n_layers || (half != 0 && half != 1)) return false;
        if (hot_reload) return true;
        return active[(size_t) (2 * layer + half)];
    }
};

const GatedAblation& gated_ablation();

/// Upload tables directly (used by loader and unit tests).
/// params4: [2*L*n_axes*4] packed as {w, c, floor, thresh}; dir: [2*L*n_axes*N];
/// det: [2*L*n_axes*N] (may be empty if !(flags & kBgaFlagHasDet) && !hot_reload).
bool gated_ablation_upload(const std::vector<float>& params4, const std::vector<float>& dir,
                           const std::vector<float>& det, int64_t n_layers, int64_t n_embd, uint32_t flags,
                           bool hot_reload, std::string& err, int64_t n_axes = 1, uint32_t axis_modes = 0u,
                           uint32_t stage_masks = kBgaStageMasksAll,
                           const std::vector<float>& agg_cfg = {});

/// Load a BGA1/BGA2 binary file from disk and upload to the current device.
bool gated_ablation_load_file(const std::string& path, int64_t expected_layers, int64_t expected_embd,
                              bool hot_reload, std::string& err);

/// If BERYL_BGA_PATH is set, load the file (with BERYL_BGA_HOT_RELOAD=1 optional). No-op returning true when unset.
bool gated_ablation_load_env(int64_t n_layers, int64_t n_embd, std::string& err);

/// Replicate loaded tables onto the CURRENT CUDA device (for layer split / prompt split).
bool gated_ablation_replicate(std::string& err);

/// In hot-reload mode, check file modification time and update device buffers in place (graph-safe).
void gated_ablation_maybe_reload();

/// Toggle the global device flag across every device holding the tables.
void gated_ablation_set_enabled(bool on);
bool gated_ablation_enabled();
/// True if a multi-GPU hot-reload rollback failed and the instance must stop launching captured ablation graphs.
bool gated_ablation_poisoned();
/// Acquire/release an active-window lease synchronized with hot-reload:
/// begin() blocks while a reload is writing device tables and returns false if poisoned;
/// end() releases the lease after the window stream finishes so pending reloads can proceed.
bool gated_ablation_window_begin();
void gated_ablation_window_end(bool drained = true);

/// Per-request soft-gate mode, default gate, and batch diagnostic trace flags.
bool gated_ablation_per_request();
bool gated_ablation_default_gate();
bool gated_ablation_trace_batch();
void gated_ablation_set_mode(bool per_request, bool default_gate);

struct GatedAblationDeviceTables {
    const void* params = nullptr;   // const float4* [2*L*n_axes] = {w, c, floor, thresh}
    const float* dir = nullptr;     // [2*L*n_axes*N]
    const float* det = nullptr;     // [2*L*n_axes*N] (nullable)
    const int* state = nullptr;     // [2]: [0]=flags/axes/modes, [1]=packed BGX3 stage_masks
    const void* agg_cfg = nullptr;  // const float4* [2*L*n_axes] = {flags_f, mu, inv_sd, agg_thresh} (nullable)
    float* agg_accum = nullptr;     // [kBgaMaxAggTokens * cap_axes] cross-layer accumulator (nullable)
};
/// Device pointers on the current CUDA device for fused sublayer kernels.
GatedAblationDeviceTables gated_ablation_device_tables();

/// Apply site (layer, half) in-place to bo[T, n_embd] (row stride == n_embd) on `stream`.
/// Optional device buffer `token_gate[T]` (0 = bypass 0-ULP, non-zero = run gated ablation).
void gated_ablation_bo(float* bo, int64_t layer, int half, int64_t T, int64_t n_embd, void* stream,
                       const uint8_t* token_gate = nullptr);

/// BF16 variant of gated_ablation_bo: operates in-place on BF16 bo[T, n_embd] (row stride == n_embd).
/// Unfired / bypassed tokens are never written back (0-ULP bitwise untouched).
void gated_ablation_bo_bf16(uint16_t* bo, int64_t layer, int half, int64_t T, int64_t n_embd, void* stream,
                            const uint8_t* token_gate = nullptr);

/// Fused site (layer, half) runtime-gated ablation + BF16 residual add:
///   x[t, c] = bf16(float(x[t, c]) + ablate(bo[t, c]))
/// When disabled, token_gate[t] == 0, or no axis fires, adds bo untouched (0-ULP bitwise identical to AddBf16 epilogue).
void gated_ablation_add_bf16(uint16_t* x, float* bo, int64_t layer, int half, int64_t T, int64_t n_embd, void* stream,
                             const uint8_t* token_gate = nullptr);

/// Release all device allocations and reset state (unit tests).
void gated_ablation_reset();

}  // namespace basalt::kernels
