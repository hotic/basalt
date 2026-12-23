// src/gated_activation.cu - runtime-gated multi-axis Fisher-LDA directional ablation on sublayer writes.
#include "basalt/kernels/gated_ablation.hpp"
#include "gated_ablation_common.cuh"
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <stdexcept>

namespace basalt::kernels {
namespace {

constexpr int kDevices = 64;

struct DevTables {
    float4* params = nullptr;    // [2 * L * n_axes] = {w, c, floor, thresh}
    float* dir = nullptr;        // [2 * L * n_axes * N]
    float* det = nullptr;        // [2 * L * n_axes * N] (nullable when !has_det && !hot_reload)
    int* state = nullptr;        // [2]: [0]=enabled/has_det/n_axes/axis_modes, [1]=BGX3 stage_masks
    float4* agg_cfg = nullptr;   // [2 * L * n_axes] = {flags_f, mu, inv_sd, agg_thresh} (nullable)
    float* agg_accum = nullptr;  // [kBgaMaxAggTokens * cap_axes] (nullable)
    int64_t cap_axes = 0;
};

GatedAblation g_abl;
DevTables g_dev[kDevices];
std::atomic<bool> g_on_host{true};
std::atomic<bool> g_reload_poisoned{false};
std::mutex g_win_mu;
std::condition_variable g_win_cv;
int g_active_windows = 0;
bool g_reloading = false;
std::vector<float> g_params_host;

struct ReloadGate {
    ReloadGate() {
        std::unique_lock<std::mutex> lk(g_win_mu);
        g_win_cv.wait(lk, [] { return !g_reloading; });
        g_reloading = true;
        g_win_cv.wait(lk, [] { return g_active_windows == 0; });
    }
    ~ReloadGate() {
        {
            std::lock_guard<std::mutex> lk(g_win_mu);
            g_reloading = false;
        }
        g_win_cv.notify_all();
    }
};
std::vector<float> g_dir_host;
std::vector<float> g_det_host;
std::vector<float> g_agg_cfg_host;
std::string g_file_path;
std::filesystem::file_time_type g_file_mtime{};
uintmax_t g_file_size = 0;
uint32_t g_file_gen = 0;
std::mutex g_bga_mu;

int cur_device() {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= kDevices) d = 0;
    return d;
}

int host_state_word() {
    int v = g_on_host.load(std::memory_order_acquire) ? 1 : 0;
    if ((g_abl.flags & kBgaFlagHasDet) != 0u && !g_det_host.empty()) v |= 2;
    v |= ((int) g_abl.n_axes & 0xff) << 8;
    v = static_cast<int>(static_cast<uint32_t>(v) | ((g_abl.axis_modes & 0xffffu) << 16u));
    return v;
}

bool free_dev(DevTables& t) noexcept {
    bool ok = true;
    if (t.params) { if (cudaFree(t.params) != cudaSuccess) ok = false; }
    if (t.dir) { if (cudaFree(t.dir) != cudaSuccess) ok = false; }
    if (t.det) { if (cudaFree(t.det) != cudaSuccess) ok = false; }
    if (t.state) { if (cudaFree(t.state) != cudaSuccess) ok = false; }
    if (t.agg_cfg) { if (cudaFree(t.agg_cfg) != cudaSuccess) ok = false; }
    if (t.agg_accum) { if (cudaFree(t.agg_accum) != cudaSuccess) ok = false; }
    t = DevTables{};
    return ok;
}

bool upload_or_update_here(std::string& err, bool allow_realloc = true) {
    DevTables& t = g_dev[cur_device()];
    const size_t p_bytes = g_params_host.size() * sizeof(float);
    const size_t v_bytes = g_dir_host.size() * sizeof(float);
    const bool need_det = g_abl.hot_reload || ((g_abl.flags & kBgaFlagHasDet) != 0u && !g_det_host.empty());
    const bool need_agg = g_abl.hot_reload || (!g_agg_cfg_host.empty());
    const int st_words[2] = {host_state_word(), static_cast<int>(g_abl.stage_masks)};

    if (t.params != nullptr &&
        (t.cap_axes < g_abl.n_axes || (need_det && t.det == nullptr) || (need_agg && t.agg_cfg == nullptr))) {
        if (!allow_realloc) {
            err = "gated ablation: hot-reload requires larger device buffers (would invalidate captured CUDA graphs)";
            return false;
        }
        free_dev(t);
    }
    if (t.params == nullptr) {
        // Reserve max axes when hot_reload is enabled so reloading 1..kBgaMaxAxes updates device buffers in-place
        // without ever freeing pointers baked into captured CUDA graphs.
        const int64_t alloc_axes = g_abl.hot_reload ? kBgaMaxAxes : g_abl.n_axes;
        const size_t alloc_entries = (size_t) (2 * g_abl.n_layers * alloc_axes);
        const size_t alloc_p_bytes = alloc_entries * 4 * sizeof(float);
        const size_t alloc_v_bytes = alloc_entries * (size_t) g_abl.n_embd * sizeof(float);
        const size_t alloc_acc_bytes = (size_t) kBgaMaxAggTokens * (size_t) alloc_axes * sizeof(float);
        if (cudaMalloc(&t.params, alloc_p_bytes) != cudaSuccess ||
            cudaMalloc(&t.dir, alloc_v_bytes) != cudaSuccess ||
            (need_det && cudaMalloc(&t.det, alloc_v_bytes) != cudaSuccess) ||
            cudaMalloc(&t.state, 2 * sizeof(int)) != cudaSuccess ||
            (need_agg && cudaMalloc(&t.agg_cfg, alloc_p_bytes) != cudaSuccess) ||
            (need_agg && cudaMalloc(&t.agg_accum, alloc_acc_bytes) != cudaSuccess)) {
            free_dev(t);
            err = "gated ablation: device allocation failed";
            return false;
        }
        if (t.agg_cfg != nullptr && cudaMemset(t.agg_cfg, 0, alloc_p_bytes) != cudaSuccess) {
            free_dev(t);
            err = "gated ablation: agg_cfg zero-init failed";
            return false;
        }
        if (t.agg_accum != nullptr && cudaMemset(t.agg_accum, 0, alloc_acc_bytes) != cudaSuccess) {
            free_dev(t);
            err = "gated ablation: agg_accum zero-init failed";
            return false;
        }
        t.cap_axes = alloc_axes;
    }
    if (cudaMemcpy(t.params, g_params_host.data(), p_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(t.dir, g_dir_host.data(), v_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        (t.det != nullptr && !g_det_host.empty() &&
         cudaMemcpy(t.det, g_det_host.data(), v_bytes, cudaMemcpyHostToDevice) != cudaSuccess) ||
        (t.agg_cfg != nullptr && !g_agg_cfg_host.empty() &&
         cudaMemcpy(t.agg_cfg, g_agg_cfg_host.data(), g_agg_cfg_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) ||
        cudaMemcpy(t.state, st_words, 2 * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "gated ablation: host-to-device copy failed";
        return false;
    }
    return true;
}

bool parse_bga_file(const std::string& path, int64_t expected_layers, int64_t expected_embd,
                    std::vector<float>& params4, std::vector<float>& dir, std::vector<float>& det,
                    int64_t& n_layers, int64_t& n_embd, int64_t& n_axes, uint32_t& flags, uint32_t& axis_modes,
                    uint32_t& stage_masks, std::vector<float>& agg_cfg, std::string& err) {
    stage_masks = kBgaStageMasksAll;
    agg_cfg.clear();
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        err = "gated ablation: cannot open " + path;
        return false;
    }
    uint32_t hdr[8] = {};
    if (!in.read(reinterpret_cast<char*>(hdr), sizeof(hdr))) {
        err = "gated ablation: short header in " + path;
        return false;
    }
    if ((hdr[0] != kBgaMagic && hdr[0] != kBgaMagicV2 && hdr[0] != kBgaMagicV3) || (hdr[1] != 1u && hdr[1] != 2u && hdr[1] != 3u)) {
        err = "gated ablation: bad magic/version in " + path;
        return false;
    }
    n_layers = (int64_t) hdr[2];
    n_embd = (int64_t) hdr[3];
    flags = hdr[4];
    n_axes = hdr[1] >= 2u ? (int64_t) hdr[6] : 1;
    axis_modes = hdr[1] >= 3u ? (hdr[7] & 0xffffu) : 0u;
    for (int64_t a = 0; a < n_axes && a < kBgaMaxAxes; ++a) {
        const uint32_t m = (axis_modes >> (2 * a)) & 3u;
        if (m > kBgaAxisSphericalThinkOnly) {
            err = "gated ablation: unsupported axis mode in " + path;
            return false;
        }
    }
    if (n_layers <= 0 || n_embd <= 0 || n_axes <= 0 || n_axes > kBgaMaxAxes) {
        err = "gated ablation: invalid dimensions in " + path;
        return false;
    }
    if ((expected_layers > 0 && n_layers != expected_layers) ||
        (expected_embd > 0 && n_embd != expected_embd)) {
        err = "gated ablation: shape mismatch in " + path;
        return false;
    }
    const size_t n_sites = (size_t) (2 * n_layers);
    const size_t entries = n_sites * (size_t) n_axes;
    params4.resize(entries * 4);
    dir.resize(entries * (size_t) n_embd);
    if (!in.read(reinterpret_cast<char*>(params4.data()), (std::streamsize) (params4.size() * sizeof(float))) ||
        !in.read(reinterpret_cast<char*>(dir.data()), (std::streamsize) (dir.size() * sizeof(float)))) {
        err = "gated ablation: truncated params/dir in " + path;
        return false;
    }
    if ((flags & kBgaFlagHasDet) != 0u) {
        det.resize(entries * (size_t) n_embd);
        if (!in.read(reinterpret_cast<char*>(det.data()), (std::streamsize) (det.size() * sizeof(float)))) {
            err = "gated ablation: truncated det in " + path;
            return false;
        }
    } else {
        det.clear();
    }
    // Optional BGX3 extension block: per-axis stage masks and cross-layer consensus gates.
    if (hdr[1] >= 3u && (flags & kBgaFlagHasExt) != 0u && in.peek() != std::ifstream::traits_type::eof()) {
        uint32_t ext_hdr[2] = {};
        uint8_t raw_masks[8] = {};
        uint32_t n_agg = 0u;
        if (!in.read(reinterpret_cast<char*>(ext_hdr), sizeof(ext_hdr)) ||
            ext_hdr[0] != kBgaExtMagicV3 || ext_hdr[1] != kBgaExtVersion ||
            !in.read(reinterpret_cast<char*>(raw_masks), sizeof(raw_masks)) ||
            !in.read(reinterpret_cast<char*>(&n_agg), sizeof(n_agg)) ||
            n_agg > (uint32_t) n_axes) {
            err = "gated ablation: malformed BGX3 extension header in " + path;
            return false;
        }
        uint32_t packed = 0u;
        for (int64_t a = 0; a < kBgaMaxAxes; ++a) {
            const uint32_t m = (a < n_axes) ? ((uint32_t) raw_masks[a] & 7u) : kBgaStageAll;
            packed |= (m << (4u * (uint32_t) a));
        }
        stage_masks = packed;
        if (n_agg > 0u) {
            agg_cfg.assign(entries * 4, 0.0f);
            for (uint32_t g = 0u; g < n_agg; ++g) {
                uint32_t axis_id = 0u, n_taps = 0u, k_consec = 0u, decay = 0u;
                float ema_alpha = 0.0f, agg_thresh = 0.0f;
                if (!in.read(reinterpret_cast<char*>(&axis_id), 4) ||
                    !in.read(reinterpret_cast<char*>(&n_taps), 4) ||
                    !in.read(reinterpret_cast<char*>(&ema_alpha), 4) ||
                    !in.read(reinterpret_cast<char*>(&agg_thresh), 4) ||
                    !in.read(reinterpret_cast<char*>(&k_consec), 4) ||
                    !in.read(reinterpret_cast<char*>(&decay), 4) ||
                    axis_id >= (uint32_t) n_axes || n_taps == 0u) {
                    err = "gated ablation: malformed BGX3 AggGateSpec in " + path;
                    return false;
                }
                std::vector<uint32_t> taps(n_taps);
                std::vector<float> mus(n_taps), inv_sds(n_taps);
                if (!in.read(reinterpret_cast<char*>(taps.data()), (std::streamsize) (n_taps * 4u)) ||
                    !in.read(reinterpret_cast<char*>(mus.data()), (std::streamsize) (n_taps * 4u)) ||
                    !in.read(reinterpret_cast<char*>(inv_sds.data()), (std::streamsize) (n_taps * 4u))) {
                    err = "gated ablation: truncated BGX3 tap arrays in " + path;
                    return false;
                }
                uint32_t first_tap = (uint32_t) n_sites;
                for (uint32_t s : taps) {
                    if (s >= (uint32_t) n_sites) {
                        err = "gated ablation: BGX3 tap site out of range in " + path;
                        return false;
                    }
                    if (s < first_tap) first_tap = s;
                }
                for (uint32_t i = 0u; i < n_taps; ++i) {
                    const size_t base = ((size_t) taps[i] * (size_t) n_axes + (size_t) axis_id) * 4u;
                    const uint32_t f = 1u | (taps[i] == first_tap ? 2u : 0u);
                    agg_cfg[base + 0] = (float) f;
                    agg_cfg[base + 1] = mus[i];
                    agg_cfg[base + 2] = inv_sds[i];
                }
                for (size_t s = (size_t) first_tap; s < n_sites; ++s) {
                    const size_t base = (s * (size_t) n_axes + (size_t) axis_id) * 4u;
                    const uint32_t f_prev = (uint32_t) agg_cfg[base + 0];
                    agg_cfg[base + 0] = (float) (f_prev | 4u);
                    agg_cfg[base + 3] = agg_thresh;
                }
            }
        }
    }
    return true;
}

}  // namespace

const GatedAblation& gated_ablation() { return g_abl; }

bool gated_ablation_upload(const std::vector<float>& params4, const std::vector<float>& dir,
                           const std::vector<float>& det, int64_t n_layers, int64_t n_embd, uint32_t flags,
                           bool hot_reload, std::string& err, int64_t n_axes, uint32_t axis_modes,
                           uint32_t stage_masks, const std::vector<float>& agg_cfg) {
    if (n_layers <= 0 || n_embd <= 0 || n_axes <= 0 || n_axes > kBgaMaxAxes) {
        err = "gated ablation: invalid upload dimensions";
        return false;
    }
    const size_t sites = (size_t) (2 * n_layers);
    const size_t entries = sites * (size_t) n_axes;
    if (params4.size() != entries * 4 || dir.size() != entries * (size_t) n_embd) {
        err = "gated ablation: invalid upload buffer sizes";
        return false;
    }
    if ((flags & kBgaFlagHasDet) != 0u && det.size() != entries * (size_t) n_embd) {
        err = "gated ablation: detector buffer size mismatch";
        return false;
    }
    if (!agg_cfg.empty() && agg_cfg.size() != entries * 4) {
        err = "gated ablation: agg_cfg buffer size mismatch";
        return false;
    }
    std::vector<bool> new_active(sites, false);
    for (size_t s = 0; s < sites; ++s) {
        bool act = false;
        for (int64_t a = 0; a < n_axes; ++a) {
            const size_t base = (s * (size_t) n_axes + (size_t) a) * 4;
            if (params4[base] != 0.0f) act = true;
            if (!agg_cfg.empty() && (((int) agg_cfg[base] & 1) != 0)) act = true;
        }
        new_active[s] = act;
    }
    // Prepare all host copies BEFORE acquiring locks or touching devices so commit is noexcept move-only.
    std::vector<float> new_params = params4;
    std::vector<float> new_dir = dir;
    std::vector<float> new_det;
    if (!det.empty()) {
        new_det = det;
    } else if (hot_reload) {
        new_det.assign(entries * (size_t) n_embd, 0.0f);
    }
    std::vector<float> new_agg_cfg;
    if (!agg_cfg.empty()) {
        new_agg_cfg = agg_cfg;
    } else if (hot_reload) {
        new_agg_cfg.assign(entries * 4, 0.0f);
    }
    const bool need_det = hot_reload || ((flags & kBgaFlagHasDet) != 0u && !new_det.empty());
    const bool need_agg = hot_reload || !new_agg_cfg.empty();
    int new_st = 1;
    if ((flags & kBgaFlagHasDet) != 0u && !new_det.empty()) new_st |= 2;
    new_st |= ((int) n_axes & 0xff) << 8;
    new_st = static_cast<int>(static_cast<uint32_t>(new_st) | ((axis_modes & 0xffffu) << 16u));
    const int new_st2[2] = {new_st, static_cast<int>(stage_masks)};

    std::lock_guard<std::mutex> lk(g_bga_mu);
    ReloadGate reload_gate;

    // Never free/reallocate live device buffers (which may be baked into captured CUDA graphs); require reset() to resize.
    std::vector<int> existing_devs;
    existing_devs.reserve(kDevices);
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].params == nullptr) continue;
        if (g_abl.n_layers != n_layers || g_abl.n_embd != n_embd ||
            g_dev[d].cap_axes < n_axes || (need_det && g_dev[d].det == nullptr) ||
            (need_agg && g_dev[d].agg_cfg == nullptr) || g_dev[d].state == nullptr) {
            err = "gated ablation: upload would reallocate live device buffers (call gated_ablation_reset first)";
            return false;
        }
        existing_devs.push_back(d);
    }

    int prev = 0;
    if (cudaGetDevice(&prev) != cudaSuccess || prev < 0 || prev >= kDevices) {
        err = "gated ablation: cudaGetDevice failed";
        return false;
    }

    std::vector<int> targets = existing_devs;
    if (std::find(targets.begin(), targets.end(), prev) == targets.end()) targets.insert(targets.begin(), prev);

    // If instance is poisoned (e.g. a previous window failed to drain), confirm every target device is drained BEFORE writing.
    if (g_reload_poisoned.load(std::memory_order_acquire)) {
        bool drained_all = true;
        for (int d : targets) {
            if (cudaSetDevice(d) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
                drained_all = false;
                break;
            }
        }
        if (cudaSetDevice(prev) != cudaSuccess) drained_all = false;
        if (!drained_all) {
            err = "gated ablation: target device failed to drain while poisoned; upload refused";
            return false;
        }
    }

    // Noexcept POD error codes during device allocation/write/rollback (no std::string allocation can throw and skip rollback).
    enum UploadErr : int { kErrNone = 0, kErrSetDev = 1, kErrAlloc = 2, kErrCopySync = 3, kErrRestoreDev = 4 };
    auto copy_dev = [&](int d, const std::vector<float>& p, const std::vector<float>& dv,
                        const std::vector<float>& dt, const std::vector<float>& acfg,
                        const int st2[2], int& ec) noexcept -> bool {
        if (cudaSetDevice(d) != cudaSuccess) { ec = kErrSetDev; return false; }
        DevTables& t = g_dev[d];
        if (t.params == nullptr) {
            const int64_t alloc_axes = hot_reload ? kBgaMaxAxes : n_axes;
            const size_t alloc_entries = sites * (size_t) alloc_axes;
            const size_t alloc_acc_bytes = (size_t) kBgaMaxAggTokens * (size_t) alloc_axes * sizeof(float);
            if (cudaMalloc(&t.params, alloc_entries * 4 * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&t.dir, alloc_entries * (size_t) n_embd * sizeof(float)) != cudaSuccess ||
                (need_det && cudaMalloc(&t.det, alloc_entries * (size_t) n_embd * sizeof(float)) != cudaSuccess) ||
                cudaMalloc(&t.state, 2 * sizeof(int)) != cudaSuccess ||
                (need_agg && cudaMalloc(&t.agg_cfg, alloc_entries * 4 * sizeof(float)) != cudaSuccess) ||
                (need_agg && cudaMalloc(&t.agg_accum, alloc_acc_bytes) != cudaSuccess)) {
                ec = kErrAlloc;
                return false;
            }
            if ((t.agg_cfg != nullptr && cudaMemset(t.agg_cfg, 0, alloc_entries * 4 * sizeof(float)) != cudaSuccess) ||
                (t.agg_accum != nullptr && cudaMemset(t.agg_accum, 0, alloc_acc_bytes) != cudaSuccess)) {
                ec = kErrAlloc;
                return false;
            }
            t.cap_axes = alloc_axes;
        }
        if (cudaMemcpy(t.params, p.data(), p.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(t.dir, dv.data(), dv.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            (t.det != nullptr && !dt.empty() &&
             cudaMemcpy(t.det, dt.data(), dt.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) ||
            (t.agg_cfg != nullptr && !acfg.empty() &&
             cudaMemcpy(t.agg_cfg, acfg.data(), acfg.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) ||
            cudaMemcpy(t.state, st2, 2 * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaDeviceSynchronize() != cudaSuccess) {
            ec = kErrCopySync;
            return false;
        }
        return true;
    };

    std::vector<int> touched;
    std::vector<int> newly_alloc;
    touched.reserve(targets.size());
    newly_alloc.reserve(targets.size());

    bool ok = true;
    int err_code = kErrNone;
    for (int d : targets) {
        if (cudaSetDevice(d) != cudaSuccess) { err_code = kErrSetDev; ok = false; break; }
        const bool was_live = (g_dev[d].params != nullptr);
        if (was_live) touched.push_back(d);
        else newly_alloc.push_back(d);
        if (!copy_dev(d, new_params, new_dir, new_det, new_agg_cfg, new_st2, err_code)) { ok = false; break; }
    }
    if (cudaSetDevice(prev) != cudaSuccess) {
        if (ok) err_code = kErrRestoreDev;
        ok = false;
    }
    if (!ok) {
        bool rb_ok = true;
        for (int d : newly_alloc) {
            if (g_dev[d].params == nullptr && g_dev[d].dir == nullptr && g_dev[d].det == nullptr &&
                g_dev[d].state == nullptr && g_dev[d].agg_cfg == nullptr && g_dev[d].agg_accum == nullptr)
                continue;
            if (cudaSetDevice(d) != cudaSuccess || !free_dev(g_dev[d])) rb_ok = false;
        }
        if (!touched.empty()) {
            if (g_params_host.empty()) {
                rb_ok = false;
            } else {
                const int old_st2[2] = {host_state_word(), static_cast<int>(g_abl.stage_masks)};
                int rb_ec = kErrNone;
                for (int d : touched) {
                    if (!copy_dev(d, g_params_host, g_dir_host, g_det_host, g_agg_cfg_host, old_st2, rb_ec)) rb_ok = false;
                }
            }
        }
        if (cudaSetDevice(prev) != cudaSuccess) rb_ok = false;
        if (!rb_ok) {
            g_reload_poisoned.store(true, std::memory_order_release);
            g_on_host.store(false, std::memory_order_release);
        }
        err = err_code == kErrAlloc ? "gated ablation: device allocation failed"
            : err_code == kErrSetDev ? "gated ablation: cudaSetDevice failed"
            : err_code == kErrRestoreDev ? "gated ablation: failed to restore CUDA device"
            : "gated ablation: host-to-device copy/sync failed";
        return false;
    }

    g_abl.n_layers = n_layers;
    g_abl.n_embd = n_embd;
    g_abl.n_axes = n_axes;
    g_abl.flags = flags;
    g_abl.axis_modes = axis_modes & 0xffffu;
    g_abl.stage_masks = stage_masks;
    g_abl.has_agg_gates = !agg_cfg.empty();
    g_abl.hot_reload = hot_reload;
    g_abl.active = std::move(new_active);
    g_params_host = std::move(new_params);
    g_dir_host = std::move(new_dir);
    g_det_host = std::move(new_det);
    g_agg_cfg_host = std::move(new_agg_cfg);
    g_on_host.store(true, std::memory_order_release);
    g_reload_poisoned.store(false, std::memory_order_release);
    return true;
}

bool gated_ablation_load_file(const std::string& path, int64_t expected_layers, int64_t expected_embd,
                              bool hot_reload, std::string& err) {
    std::vector<float> params4, dir, det, agg_cfg;
    int64_t nl = 0, ne = 0, na = 1;
    uint32_t flags = 0, axis_modes = 0, stage_masks = kBgaStageMasksAll;
    if (!parse_bga_file(path, expected_layers, expected_embd, params4, dir, det, nl, ne, na, flags, axis_modes, stage_masks, agg_cfg, err)) return false;
    if (!gated_ablation_upload(params4, dir, det, nl, ne, flags, hot_reload, err, na, axis_modes, stage_masks, agg_cfg)) return false;
    g_file_path = path;
    std::error_code ec;
    g_file_mtime = std::filesystem::last_write_time(path, ec);
    g_file_size = std::filesystem::file_size(path, ec);
    {
        std::ifstream h(path, std::ios::binary);
        uint32_t hdr[8] = {};
        if (h.read(reinterpret_cast<char*>(hdr), sizeof(hdr))) g_file_gen = hdr[5];
    }
    int n_active = 0;
    for (bool a : g_abl.active) n_active += a ? 1 : 0;
    basalt::log::info("basalt-bga3",
                      "gated ablation loaded: %s (%d/%d active sites, axes=%d, axis_modes=0x%x, det=%d, relu=%d, hot_reload=%d, mode=%s, default_gate=%d)",
                      path.c_str(), n_active, (int) g_abl.active.size(), (int) na, (unsigned) axis_modes,
                      (flags & kBgaFlagHasDet) ? 1 : 0, (flags & kBgaFlagGateRelu) ? 1 : 0, hot_reload ? 1 : 0,
                      g_abl.per_request ? "per_request" : "global", g_abl.default_gate ? 1 : 0);
    return true;
}

namespace {
std::string lower_trim_env(const char* raw) {
    if (raw == nullptr) return {};
    std::string s(raw);
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    std::string out;
    out.reserve(b - a);
    for (size_t i = a; i < b; ++i) {
        char c = s[i];
        if (c >= 'A' && c <= 'Z') c = (char) (c - 'A' + 'a');
        out.push_back(c);
    }
    return out;
}
}  // namespace

bool gated_ablation_load_env(int64_t n_layers, int64_t n_embd, std::string& err) {
    // Accept BERYL_BGA_PATH or BASALT_ABLATION (in priority order).
    const char* epath = std::getenv("BERYL_BGA_PATH");
    const char* bpath = std::getenv("BASALT_ABLATION");
    const char* env = (epath && epath[0]) ? epath : bpath;

    const std::string e_pr = lower_trim_env(std::getenv("BERYL_PER_REQUEST"));
    const std::string e_mode = lower_trim_env(std::getenv("BERYL_MODE"));
    const std::string b_mode = lower_trim_env(std::getenv("BASALT_ABLATION_MODE"));
    const bool per_req = (e_pr == "1" || e_pr == "true" || e_pr == "yes" || e_pr == "on" ||
                          e_mode == "per_request" || e_mode == "per-request" || e_mode == "request" ||
                          b_mode == "per_request" || b_mode == "per-request" || b_mode == "request");

    if (env == nullptr || env[0] == '\0') {
        if (per_req) {
            err = "gated ablation: per-request mode requires BERYL_BGA_PATH";
            return false;
        }
        return true;
    }

    const char* hr = std::getenv("BASALT_ABLATION_HOT_RELOAD");
    const char* bhr = std::getenv("BERYL_BGA_HOT_RELOAD");
    const bool hot = (hr != nullptr && hr[0] == '1') || (bhr != nullptr && bhr[0] == '1');

    const std::string e_def = lower_trim_env(std::getenv("BERYL_DEFAULT_GATE"));
    const std::string b_def = lower_trim_env(std::getenv("BASALT_ABLATION_DEFAULT_GATE"));
    const std::string def_env = !e_def.empty() ? e_def : b_def;
    bool def_gate = !per_req;  // Defaults to 1 in global mode and 0 in per-request mode.
    if (!def_env.empty()) {
        if (def_env == "0" || def_env == "false" || def_env == "off" || def_env == "no" || def_env == "stock") {
            def_gate = false;
        } else if (def_env == "1" || def_env == "true" || def_env == "on" || def_env == "yes" ||
                   def_env == "bga2" || def_env == "beryl") {
            def_gate = true;
        }
    }
    const std::string trace_env = lower_trim_env(std::getenv("BERYL_TRACE_BATCH"));
    const std::string btrace_env = lower_trim_env(std::getenv("BASALT_ABLATION_TRACE"));
    g_abl.per_request = per_req;
    g_abl.default_gate = def_gate;
    g_abl.trace_batch = (trace_env == "1" || trace_env == "true" || btrace_env == "1" || btrace_env == "true");
    return gated_ablation_load_file(env, n_layers, n_embd, hot, err);
}

bool gated_ablation_replicate(std::string& err) {
    if (!g_abl.loaded()) return true;
    return upload_or_update_here(err);
}

void gated_ablation_maybe_reload() {
    std::lock_guard<std::mutex> lk(g_bga_mu);
    if (!g_abl.loaded() || !g_abl.hot_reload || g_reload_poisoned.load(std::memory_order_acquire) || g_file_path.empty()) return;
    std::error_code ec;
    const auto mt = std::filesystem::last_write_time(g_file_path, ec);
    if (ec) return;
    const auto sz = std::filesystem::file_size(g_file_path, ec);
    if (ec) return;
    uint32_t gen = g_file_gen;
    {
        std::ifstream h(g_file_path, std::ios::binary);
        uint32_t hdr[8] = {};
        if (h.read(reinterpret_cast<char*>(hdr), sizeof(hdr))) gen = hdr[5];
    }
    if (mt == g_file_mtime && sz == g_file_size && gen == g_file_gen) return;

    std::vector<float> params4, dir, det, agg_cfg;
    int64_t nl = 0, ne = 0, na = 1;
    uint32_t flags = 0, axis_modes = 0, stage_masks = kBgaStageMasksAll;
    std::string err;
    if (!parse_bga_file(g_file_path, g_abl.n_layers, g_abl.n_embd, params4, dir, det, nl, ne, na, flags, axis_modes, stage_masks, agg_cfg, err)) {
        basalt::log::warn("basalt-bga3", "gated ablation hot-reload skipped: %s", err.c_str());
        return;
    }
    // Check in-place capacity on every already-replicated device BEFORE mutating any host or device state.
    std::vector<int> active_devs;
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].params == nullptr) continue;
        if (g_dev[d].cap_axes < na || g_dev[d].det == nullptr || g_dev[d].state == nullptr ||
            (!agg_cfg.empty() && g_dev[d].agg_cfg == nullptr)) {
            basalt::log::warn("basalt-bga3", "gated ablation hot-reload skipped: axes=%lld exceeds allocated cap=%lld on device %d",
                              (long long) na, (long long) g_dev[d].cap_axes, d);
            return;
        }
        active_devs.push_back(d);
    }
    const size_t sites = (size_t) (2 * nl);
    std::vector<bool> new_active(sites, false);
    for (size_t si = 0; si < sites; ++si) {
        bool act = false;
        for (int64_t a = 0; a < na; ++a) {
            const size_t base = (si * (size_t) na + (size_t) a) * 4;
            if (params4[base] != 0.0f) act = true;
            if (!agg_cfg.empty() && (((int) agg_cfg[base] & 1) != 0)) act = true;
        }
        new_active[si] = act;
    }
    std::vector<float> new_det = det.empty() ? std::vector<float>(sites * (size_t) na * (size_t) ne, 0.0f) : std::move(det);
    std::vector<float> new_agg_cfg = agg_cfg.empty() ? std::vector<float>(sites * (size_t) na * 4, 0.0f) : std::move(agg_cfg);
    // Pre-reserve rollback list BEFORE acquiring gate / writing devices so bad_alloc cannot skip rollback.
    std::vector<int> touched;
    touched.reserve(active_devs.size());
    // Block new CUDA graph launches and drain all in-flight windows before reading g_on_host or mutating any device table.
    ReloadGate reload_gate;
    if (g_reload_poisoned.load(std::memory_order_acquire)) return;
    int new_st = g_on_host.load(std::memory_order_acquire) ? 1 : 0;
    if ((flags & kBgaFlagHasDet) != 0u && !new_det.empty()) new_st |= 2;
    new_st |= ((int) na & 0xff) << 8;
    new_st = static_cast<int>(static_cast<uint32_t>(new_st) | ((axis_modes & 0xffffu) << 16u));
    const int new_st2[2] = {new_st, static_cast<int>(stage_masks)};
    const int old_st2[2] = {host_state_word(), static_cast<int>(g_abl.stage_masks)};

    // Noexcept POD error codes during write/rollback (never construct std::string before rollback/poison completes).
    enum ReloadErr : int { kRelNone = 0, kRelSetDev = 1, kRelCopySync = 2, kRelRestoreDev = 3 };
    auto write_dev = [](int d, const std::vector<float>& p, const std::vector<float>& dv,
                        const std::vector<float>& dt, const std::vector<float>& acfg,
                        const int st2[2], int& ec, int& edev) noexcept -> bool {
        if (cudaSetDevice(d) != cudaSuccess) { ec = kRelSetDev; edev = d; return false; }
        DevTables& t = g_dev[d];
        if (cudaMemcpy(t.params, p.data(), p.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(t.dir, dv.data(), dv.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            (!dt.empty() && cudaMemcpy(t.det, dt.data(), dt.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) ||
            (t.agg_cfg != nullptr && !acfg.empty() &&
             cudaMemcpy(t.agg_cfg, acfg.data(), acfg.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) ||
            cudaMemcpy(t.state, st2, 2 * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaDeviceSynchronize() != cudaSuccess) {
            ec = kRelCopySync;
            edev = d;
            return false;
        }
        return true;
    };

    int prev = 0;
    if (cudaGetDevice(&prev) != cudaSuccess) {
        basalt::log::warn("basalt-bga3", "gated ablation hot-reload skipped: cudaGetDevice failed");
        return;
    }
    bool ok = true;
    int fail_ec = kRelNone, fail_dev = -1;
    for (int d : active_devs) {
        if (cudaSetDevice(d) != cudaSuccess) {
            fail_ec = kRelSetDev;
            fail_dev = d;
            ok = false;
            break;
        }
        // Record device BEFORE first copy so a partial write (e.g. params copied, dir failed) is always rolled back.
        touched.push_back(d);
        if (!write_dev(d, params4, dir, new_det, new_agg_cfg, new_st2, fail_ec, fail_dev)) {
            ok = false;
            break;
        }
    }
    if (ok && cudaSetDevice(prev) != cudaSuccess) {
        fail_ec = kRelRestoreDev;
        fail_dev = prev;
        ok = false;
    }
    if (!ok) {
        // Transactional noexcept rollback: restore every touched device from untouched previous host tables.
        bool rb_ok = true;
        int rb_ec = kRelNone, rb_dev = -1;
        for (int d : touched) {
            if (!write_dev(d, g_params_host, g_dir_host, g_det_host, g_agg_cfg_host, old_st2, rb_ec, rb_dev)) rb_ok = false;
        }
        if (cudaSetDevice(prev) != cudaSuccess) {
            rb_ok = false;
            if (rb_ec == kRelNone) { rb_ec = kRelRestoreDev; rb_dev = prev; }
        }
        if (!rb_ok) {
            // Rollback failed: mark instance poisoned so callers refuse further CUDA graph launches,
            // and best-effort zero device state words across every active device.
            g_reload_poisoned.store(true, std::memory_order_release);
            g_on_host.store(false, std::memory_order_release);
            const int zero_st = 0;
            bool all_disabled = true;
            for (int d : active_devs) {
                if (cudaSetDevice(d) != cudaSuccess || g_dev[d].state == nullptr ||
                    cudaMemcpy(g_dev[d].state, &zero_st, sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess ||
                    cudaDeviceSynchronize() != cudaSuccess) {
                    all_disabled = false;
                }
            }
            const bool prev_ok = (cudaSetDevice(prev) == cudaSuccess);
            basalt::log::error("basalt-bga3",
                               "gated ablation hot-reload rollback failed (ec=%d dev=%d; device_disable=%s; restore_dev=%s); instance poisoned",
                               rb_ec, rb_dev, all_disabled ? "ok" : "incomplete", prev_ok ? "ok" : "failed");
        } else {
            basalt::log::warn("basalt-bga3", "gated ablation hot-reload rolled back cleanly (ec=%d dev=%d)", fail_ec, fail_dev);
        }
        return;
    }

    // Commit host metadata only after every device has copied and synchronized cleanly.
    g_abl.n_axes = na;
    g_abl.flags = flags;
    g_abl.axis_modes = axis_modes & 0xffffu;
    g_abl.stage_masks = stage_masks;
    g_abl.has_agg_gates = !agg_cfg.empty();
    g_abl.active = std::move(new_active);
    g_params_host = std::move(params4);
    g_dir_host = std::move(dir);
    g_det_host = std::move(new_det);
    g_agg_cfg_host = std::move(new_agg_cfg);
    g_file_mtime = mt;
    g_file_size = sz;
    g_file_gen = gen;
}

void gated_ablation_set_enabled(bool on) {
    std::lock_guard<std::mutex> lk(g_bga_mu);
    if (!g_abl.loaded() || g_reload_poisoned.load(std::memory_order_acquire) ||
        on == g_on_host.load(std::memory_order_acquire)) return;
    g_on_host.store(on, std::memory_order_release);
    const int st_word = host_state_word();
    int prev = 0;
    cudaGetDevice(&prev);
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].state == nullptr) continue;
        if (cudaSetDevice(d) == cudaSuccess) {
            cudaMemcpy(g_dev[d].state, &st_word, sizeof(int), cudaMemcpyHostToDevice);
        }
    }
    cudaSetDevice(prev);
}

bool gated_ablation_enabled() { return g_abl.loaded() && g_on_host.load(std::memory_order_acquire) && !g_reload_poisoned.load(std::memory_order_acquire); }
bool gated_ablation_poisoned() { return g_reload_poisoned.load(std::memory_order_acquire); }

bool gated_ablation_window_begin() {
    std::unique_lock<std::mutex> lk(g_win_mu);
    g_win_cv.wait(lk, [] { return !g_reloading; });
    if (g_reload_poisoned.load(std::memory_order_acquire)) return false;
    ++g_active_windows;
    return true;
}

void gated_ablation_window_end(bool drained) {
    bool notify = false;
    {
        std::lock_guard<std::mutex> lk(g_win_mu);
        if (!drained) {
            g_reload_poisoned.store(true, std::memory_order_release);
            g_on_host.store(false, std::memory_order_release);
        }
        if (g_active_windows > 0 && --g_active_windows == 0) notify = true;
    }
    if (notify) g_win_cv.notify_all();
}
bool gated_ablation_per_request() { return g_abl.loaded() && g_abl.per_request; }
bool gated_ablation_default_gate() { return g_abl.loaded() && g_abl.default_gate; }
bool gated_ablation_trace_batch() { return g_abl.loaded() && g_abl.trace_batch; }
void gated_ablation_set_mode(bool per_request, bool default_gate) {
    g_abl.per_request = per_request;
    g_abl.default_gate = default_gate;
}

GatedAblationDeviceTables gated_ablation_device_tables() {
    const DevTables& t = g_dev[cur_device()];
    return {t.params, t.dir, t.det, t.state, t.agg_cfg, t.agg_accum};
}

void gated_ablation_bo(float* bo, int64_t layer, int half, int64_t T, int64_t n_embd, void* stream,
                       const uint8_t* token_gate) {
    if (T <= 0 || g_reload_poisoned.load(std::memory_order_acquire) || !g_abl.covers(layer, half)) return;
    const DevTables& t = g_dev[cur_device()];
    if (t.params == nullptr || t.dir == nullptr || t.state == nullptr) {
        throw std::runtime_error("gated_ablation_bo: tables not replicated on this device");
    }
    const int site = (int) (2 * layer + half);
    detail::launch_gated_ablation_bo(bo, t.params, t.dir, t.det, t.state, token_gate, t.agg_cfg, t.agg_accum,
                                     site, T, n_embd, (cudaStream_t) stream);
}


void gated_ablation_bo_bf16(uint16_t* bo, int64_t layer, int half, int64_t T, int64_t n_embd, void* stream,
                            const uint8_t* token_gate) {
    if (T <= 0 || g_reload_poisoned.load(std::memory_order_acquire) || !g_abl.covers(layer, half)) return;
    const DevTables& t = g_dev[cur_device()];
    if (t.params == nullptr || t.dir == nullptr || t.state == nullptr) {
        throw std::runtime_error("gated_ablation_bo_bf16: tables not replicated on this device");
    }
    const int site = (int) (2 * layer + half);
    detail::launch_gated_ablation_bo_bf16(bo, t.params, t.dir, t.det, t.state, token_gate, t.agg_cfg, t.agg_accum,
                                          site, T, n_embd, (cudaStream_t) stream);
}

void gated_ablation_add_bf16(uint16_t* x, float* bo, int64_t layer, int half, int64_t T, int64_t n_embd, void* stream,
                             const uint8_t* token_gate) {
    if (T <= 0) return;
    const DevTables& t = g_dev[cur_device()];
    if (t.params == nullptr || t.dir == nullptr || t.state == nullptr) {
        throw std::runtime_error("gated_ablation_add_bf16: tables not replicated on this device");
    }
    const int site = (int) (2 * layer + half);
    detail::launch_gated_ablation_add_bf16(x, bo, t.params, t.dir, t.det, t.state, token_gate, t.agg_cfg, t.agg_accum,
                                           site, T, n_embd, (cudaStream_t) stream);
}

void gated_ablation_reset() {
    std::lock_guard<std::mutex> lk(g_bga_mu);
    ReloadGate reload_gate;
    int prev = 0;
    cudaGetDevice(&prev);
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].params != nullptr || g_dev[d].state != nullptr) {
            if (cudaSetDevice(d) == cudaSuccess) free_dev(g_dev[d]);
        }
    }
    cudaSetDevice(prev);
    g_abl = GatedAblation{};
    g_on_host.store(true, std::memory_order_release);
    g_reload_poisoned.store(false, std::memory_order_release);
    g_params_host.clear();
    g_dir_host.clear();
    g_det_host.clear();
    g_agg_cfg_host.clear();
    g_file_path.clear();
    g_file_mtime = {};
    g_file_size = 0;
    g_file_gen = 0;
}

}  // namespace basalt::kernels
