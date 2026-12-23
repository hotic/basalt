// src/prefill/act_capture.cpp - calibration-time activation capture for Fisher-LDA gated ablation.
#include "basalt/prefill/act_capture.hpp"
#include "basalt/log.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace basalt::prefill {
namespace {

constexpr uint32_t kBacMagic = 0x31434142u;  // "BAC1"
constexpr int64_t kStageRows = 512;

enum class CapMode { off, last, all_cov, gen_mean };

struct CaptureState {
    bool init_checked = false;
    std::string ctl_path;
    std::mutex mu;

    CapMode mode = CapMode::off;
    std::string out_path;
    int64_t start_tok = 0;
    int64_t n_layers = 0;
    int64_t n_embd = 0;

    // Mode::last buffers: [2*L, N]
    std::vector<float> last_bo;
    std::vector<float> last_mixed;
    std::vector<uint8_t> last_seen;
    int last_count = 0;

    // Mode::all_cov / gen_mean accumulators
    bool has_outer = false;
    std::vector<double> count;
    std::vector<double> sum;
    std::vector<double> outer;  // [2*L, N, N] when all_cov

    // Host staging buffers per site for all_cov -> batched GPU SGEMM
    std::vector<std::vector<float>> stage_rows;  // each up to kStageRows * N floats
    std::vector<float> tmp_bo;
    std::vector<uint16_t> tmp_bf;
    std::vector<float> tmp_cov;

    // Lazy CUDA0 cuBLAS handle + scratch for outer product (only allocated during all_cov)
    cublasHandle_t blas = nullptr;
    float* d_X = nullptr;  // [kStageRows, N]
    float* d_C = nullptr;  // [N, N]
};

CaptureState& st() {
    static CaptureState s;
    return s;
}

inline float bf16_to_f32(uint16_t bits) {
    uint32_t u = (uint32_t) bits << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

void ensure_gpu_cov(CaptureState& s, int64_t N) {
    if (s.blas != nullptr) return;
    int prev = 0;
    cudaGetDevice(&prev);
    cudaSetDevice(0);
    if (cublasCreate(&s.blas) != CUBLAS_STATUS_SUCCESS ||
        cudaMalloc(&s.d_X, (size_t) kStageRows * (size_t) N * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s.d_C, (size_t) N * (size_t) N * sizeof(float)) != cudaSuccess) {
        basalt::log::error("act_capture", "failed to allocate cuBLAS covariance scratch on CUDA0");
    }
    cudaSetDevice(prev);
}

void flush_site_stage(CaptureState& s, size_t site) {
    auto& buf = s.stage_rows[site];
    if (buf.empty()) return;
    const int64_t N = s.n_embd;
    const int64_t M = (int64_t) (buf.size() / (size_t) N);
    if (M <= 0) {
        buf.clear();
        return;
    }
    ensure_gpu_cov(s, N);
    if (s.blas == nullptr) {
        buf.clear();
        return;
    }
    int prev = 0;
    cudaGetDevice(&prev);
    cudaSetDevice(0);
    // Process in chunks of kStageRows
    const float alpha = 1.0f, beta = 0.0f;
    s.tmp_cov.resize((size_t) N * (size_t) N);
    double* dst = s.outer.data() + site * (size_t) N * (size_t) N;
    for (int64_t r0 = 0; r0 < M; r0 += kStageRows) {
        const int64_t m = std::min<int64_t>(kStageRows, M - r0);
        cudaMemcpy(s.d_X, buf.data() + (size_t) r0 * (size_t) N, (size_t) m * (size_t) N * sizeof(float),
                   cudaMemcpyHostToDevice);
        // Row-major X[m, N] is col-major X_cm[N, m]. C = X_cm * X_cm^T = X^T * X [N, N].
        cublasSgemm(s.blas, CUBLAS_OP_N, CUBLAS_OP_T, (int) N, (int) N, (int) m, &alpha, s.d_X, (int) N,
                    s.d_X, (int) N, &beta, s.d_C, (int) N);
        cudaMemcpy(s.tmp_cov.data(), s.d_C, (size_t) N * (size_t) N * sizeof(float), cudaMemcpyDeviceToHost);
        const size_t nn = (size_t) N * (size_t) N;
        for (size_t i = 0; i < nn; ++i) dst[i] += (double) s.tmp_cov[i];
    }
    cudaSetDevice(prev);
    buf.clear();
}

void write_and_reset_stats(CaptureState& s, const std::string& path) {
    if (s.n_layers <= 0 || s.n_embd <= 0 || s.count.empty()) return;
    const size_t sites = (size_t) (2 * s.n_layers);
    if (s.has_outer) {
        for (size_t site = 0; site < sites; ++site) flush_site_stage(s, site);
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        basalt::log::error("act_capture", "cannot write stats to %s", path.c_str());
        return;
    }
    uint32_t hdr[8] = {
        kBacMagic,
        1u,
        (uint32_t) s.n_layers,
        (uint32_t) s.n_embd,
        s.has_outer ? 1u : 0u,
        0u, 0u, 0u
    };
    out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    out.write(reinterpret_cast<const char*>(s.count.data()), (std::streamsize) (s.count.size() * sizeof(double)));
    out.write(reinterpret_cast<const char*>(s.sum.data()), (std::streamsize) (s.sum.size() * sizeof(double)));
    if (s.has_outer) {
        out.write(reinterpret_cast<const char*>(s.outer.data()), (std::streamsize) (s.outer.size() * sizeof(double)));
    }
    out.flush();
    basalt::log::info("act_capture", "flushed stats (outer=%d, count0=%.1f) -> %s",
                      s.has_outer ? 1 : 0, s.count[0], path.c_str());
    std::fill(s.count.begin(), s.count.end(), 0.0);
    std::fill(s.sum.begin(), s.sum.end(), 0.0);
    if (s.has_outer) std::fill(s.outer.begin(), s.outer.end(), 0.0);
}

void ensure_buffers(CaptureState& s, int64_t L, int64_t N, bool want_outer) {
    const size_t sites = (size_t) (2 * L);
    if (s.n_layers != L || s.n_embd != N) {
        s.n_layers = L;
        s.n_embd = N;
        s.last_bo.assign(sites * (size_t) N, 0.0f);
        s.last_mixed.assign(sites * (size_t) N, 0.0f);
        s.last_seen.assign(sites, 0);
        s.last_count = 0;
        s.count.assign(sites, 0.0);
        s.sum.assign(sites * (size_t) N, 0.0);
        s.stage_rows.assign(sites, {});
    }
    if (want_outer && !s.has_outer) {
        s.outer.assign(sites * (size_t) N * (size_t) N, 0.0);
        s.has_outer = true;
    }
}

}  // namespace

bool act_capture_enabled() {
    auto& s = st();
    if (!s.init_checked) {
        const char* env = std::getenv("BASALT_CAPTURE_ACTS_CTL");
        if (env != nullptr && env[0] != 0) s.ctl_path = env;
        s.init_checked = true;
    }
    return !s.ctl_path.empty();
}

void act_capture_begin_prompt(int64_t /*prompt_n*/, int64_t lb, int64_t n_layers, int64_t n_embd) {
    if (!act_capture_enabled() || lb != 0) return;
    auto& s = st();
    std::lock_guard<std::mutex> lk(s.mu);
    std::ifstream in(s.ctl_path);
    if (!in) {
        s.mode = CapMode::off;
        return;
    }
    std::string cmd, path;
    int64_t start_tok = 0;
    in >> cmd;
    if (cmd == "off" || cmd.empty()) {
        s.mode = CapMode::off;
        return;
    }
    if (cmd == "flush") {
        in >> path;
        if (!path.empty()) write_and_reset_stats(s, path);
        s.mode = CapMode::off;
        return;
    }
    in >> path;
    if (cmd == "last") {
        ensure_buffers(s, n_layers, n_embd, false);
        s.mode = CapMode::last;
        s.out_path = path;
        std::fill(s.last_seen.begin(), s.last_seen.end(), 0);
        s.last_count = 0;
    } else if (cmd == "all_cov") {
        in >> start_tok;
        ensure_buffers(s, n_layers, n_embd, true);
        s.mode = CapMode::all_cov;
        s.out_path = path;
        s.start_tok = start_tok;
    } else if (cmd == "gen_mean") {
        in >> start_tok;
        ensure_buffers(s, n_layers, n_embd, false);
        s.mode = CapMode::gen_mean;
        s.out_path = path;
        s.start_tok = start_tok;
    } else {
        s.mode = CapMode::off;
    }
}

void act_capture_site(int64_t layer, int half, const float* d_bo, const uint16_t* d_mixed_bf,
                      const float* d_mixed_f32, int64_t tok0, int64_t nb, int64_t prompt_n,
                      int64_t n_layers, int64_t n_embd, void* stream) {
    if (!act_capture_enabled() || nb < 1) return;
    auto& s = st();
    std::lock_guard<std::mutex> lk(s.mu);
    if (s.mode == CapMode::off) return;
    const size_t site = (size_t) (2 * layer + half);
    const size_t sites = (size_t) (2 * n_layers);

    if (s.mode == CapMode::last) {
        if (tok0 + nb != prompt_n) return;
        const int64_t row = nb - 1;
        cudaStreamSynchronize((cudaStream_t) stream);
        float* dst_bo = s.last_bo.data() + site * (size_t) n_embd;
        cudaMemcpy(dst_bo, d_bo + row * n_embd, (size_t) n_embd * sizeof(float), cudaMemcpyDeviceToHost);
        float* dst_mx = s.last_mixed.data() + site * (size_t) n_embd;
        if (d_mixed_f32 != nullptr) {
            cudaMemcpy(dst_mx, d_mixed_f32 + row * n_embd, (size_t) n_embd * sizeof(float), cudaMemcpyDeviceToHost);
        } else if (d_mixed_bf != nullptr) {
            s.tmp_bf.resize((size_t) n_embd);
            cudaMemcpy(s.tmp_bf.data(), d_mixed_bf + row * n_embd, (size_t) n_embd * sizeof(uint16_t),
                       cudaMemcpyDeviceToHost);
            for (int64_t j = 0; j < n_embd; ++j) dst_mx[j] = bf16_to_f32(s.tmp_bf[(size_t) j]);
        } else {
            std::memset(dst_mx, 0, (size_t) n_embd * sizeof(float));
        }
        if (!s.last_seen[site]) {
            s.last_seen[site] = 1;
            ++s.last_count;
        }
        if (s.last_count == (int) sites) {
            std::ofstream out(s.out_path, std::ios::binary | std::ios::app);
            if (out) {
                out.write(reinterpret_cast<const char*>(s.last_bo.data()),
                          (std::streamsize) (s.last_bo.size() * sizeof(float)));
                out.write(reinterpret_cast<const char*>(s.last_mixed.data()),
                          (std::streamsize) (s.last_mixed.size() * sizeof(float)));
            }
            std::fill(s.last_seen.begin(), s.last_seen.end(), 0);
            s.last_count = 0;
        }
        return;
    }

    const int64_t lo = std::max(tok0, s.start_tok);
    const int64_t hi = std::min(tok0 + nb, prompt_n);
    if (hi <= lo) return;
    const int64_t m = hi - lo;
    const int64_t off = lo - tok0;

    cudaStreamSynchronize((cudaStream_t) stream);
    s.tmp_bo.resize((size_t) m * (size_t) n_embd);
    cudaMemcpy(s.tmp_bo.data(), d_bo + off * n_embd, (size_t) m * (size_t) n_embd * sizeof(float),
               cudaMemcpyDeviceToHost);

    double* sum_dst = s.sum.data() + site * (size_t) n_embd;
    if (s.mode == CapMode::gen_mean) {
        const double inv_n = 1.0 / (double) std::max<int64_t>(prompt_n - s.start_tok, 1);
        for (int64_t r = 0; r < m; ++r) {
            const float* src = s.tmp_bo.data() + (size_t) r * (size_t) n_embd;
            for (int64_t j = 0; j < n_embd; ++j) sum_dst[j] += (double) src[j] * inv_n;
        }
        if (hi == prompt_n) s.count[site] += 1.0;
    } else if (s.mode == CapMode::all_cov) {
        for (int64_t r = 0; r < m; ++r) {
            const float* src = s.tmp_bo.data() + (size_t) r * (size_t) n_embd;
            for (int64_t j = 0; j < n_embd; ++j) sum_dst[j] += (double) src[j];
        }
        s.count[site] += (double) m;
        auto& buf = s.stage_rows[site];
        buf.insert(buf.end(), s.tmp_bo.begin(), s.tmp_bo.end());
        if ((int64_t) (buf.size() / (size_t) n_embd) >= kStageRows) {
            flush_site_stage(s, site);
        }
    }
}


void act_capture_site_bf16(int64_t layer, int half, const uint16_t* d_bo_bf, const uint16_t* d_mixed_bf,
                           const float* d_mixed_f32, int64_t tok0, int64_t nb, int64_t prompt_n,
                           int64_t n_layers, int64_t n_embd, void* stream) {
    if (!act_capture_enabled() || nb < 1) return;
    auto& s = st();
    std::lock_guard<std::mutex> lk(s.mu);
    if (s.mode == CapMode::off) return;
    const size_t site = (size_t) (2 * layer + half);
    const size_t sites = (size_t) (2 * n_layers);

    if (s.mode == CapMode::last) {
        if (tok0 + nb != prompt_n) return;
        const int64_t row = nb - 1;
        cudaStreamSynchronize((cudaStream_t) stream);
        s.tmp_bf.resize((size_t) n_embd);
        cudaMemcpy(s.tmp_bf.data(), d_bo_bf + row * n_embd, (size_t) n_embd * sizeof(uint16_t),
                   cudaMemcpyDeviceToHost);
        float* dst_bo = s.last_bo.data() + site * (size_t) n_embd;
        for (int64_t j = 0; j < n_embd; ++j) dst_bo[j] = bf16_to_f32(s.tmp_bf[(size_t) j]);
        float* dst_mx = s.last_mixed.data() + site * (size_t) n_embd;
        if (d_mixed_f32 != nullptr) {
            cudaMemcpy(dst_mx, d_mixed_f32 + row * n_embd, (size_t) n_embd * sizeof(float), cudaMemcpyDeviceToHost);
        } else if (d_mixed_bf != nullptr) {
            cudaMemcpy(s.tmp_bf.data(), d_mixed_bf + row * n_embd, (size_t) n_embd * sizeof(uint16_t),
                       cudaMemcpyDeviceToHost);
            for (int64_t j = 0; j < n_embd; ++j) dst_mx[j] = bf16_to_f32(s.tmp_bf[(size_t) j]);
        } else {
            std::memset(dst_mx, 0, (size_t) n_embd * sizeof(float));
        }
        if (!s.last_seen[site]) {
            s.last_seen[site] = 1;
            ++s.last_count;
        }
        if (s.last_count == (int) sites) {
            std::ofstream out(s.out_path, std::ios::binary | std::ios::app);
            if (out) {
                out.write(reinterpret_cast<const char*>(s.last_bo.data()),
                          (std::streamsize) (s.last_bo.size() * sizeof(float)));
                out.write(reinterpret_cast<const char*>(s.last_mixed.data()),
                          (std::streamsize) (s.last_mixed.size() * sizeof(float)));
            }
            std::fill(s.last_seen.begin(), s.last_seen.end(), 0);
            s.last_count = 0;
        }
        return;
    }

    const int64_t lo = std::max(tok0, s.start_tok);
    const int64_t hi = std::min(tok0 + nb, prompt_n);
    if (hi <= lo) return;
    const int64_t m = hi - lo;
    const int64_t off = lo - tok0;

    cudaStreamSynchronize((cudaStream_t) stream);
    s.tmp_bf.resize((size_t) m * (size_t) n_embd);
    cudaMemcpy(s.tmp_bf.data(), d_bo_bf + off * n_embd, (size_t) m * (size_t) n_embd * sizeof(uint16_t),
               cudaMemcpyDeviceToHost);
    s.tmp_bo.resize((size_t) m * (size_t) n_embd);
    for (size_t k = 0; k < s.tmp_bf.size(); ++k) s.tmp_bo[k] = bf16_to_f32(s.tmp_bf[k]);

    double* sum_dst = s.sum.data() + site * (size_t) n_embd;
    if (s.mode == CapMode::gen_mean) {
        const double inv_n = 1.0 / (double) std::max<int64_t>(prompt_n - s.start_tok, 1);
        for (int64_t r = 0; r < m; ++r) {
            const float* src = s.tmp_bo.data() + (size_t) r * (size_t) n_embd;
            for (int64_t j = 0; j < n_embd; ++j) sum_dst[j] += (double) src[j] * inv_n;
        }
        if (hi == prompt_n) s.count[site] += 1.0;
    } else if (s.mode == CapMode::all_cov) {
        for (int64_t r = 0; r < m; ++r) {
            const float* src = s.tmp_bo.data() + (size_t) r * (size_t) n_embd;
            for (int64_t j = 0; j < n_embd; ++j) sum_dst[j] += (double) src[j];
        }
        s.count[site] += (double) m;
        auto& buf = s.stage_rows[site];
        buf.insert(buf.end(), s.tmp_bo.begin(), s.tmp_bo.end());
        if ((int64_t) (buf.size() / (size_t) n_embd) >= kStageRows) {
            flush_site_stage(s, site);
        }
    }
}

}  // namespace basalt::prefill
