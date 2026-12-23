// tests/kernels/gated_ablation_parity.cpp - unit test for runtime-gated Fisher-LDA ablation kernel.
#include "basalt/kernels/gated_ablation.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

void write_bga(const std::string& path, int64_t L, int64_t N, uint32_t flags,
               const std::vector<float>& params4, const std::vector<float>& dir, const std::vector<float>& det) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    uint32_t hdr[8] = {k::kBgaMagic, 1u, (uint32_t) L, (uint32_t) N, flags, 0u, 0u, 0u};
    out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    out.write(reinterpret_cast<const char*>(params4.data()), (std::streamsize) (params4.size() * sizeof(float)));
    out.write(reinterpret_cast<const char*>(dir.data()), (std::streamsize) (dir.size() * sizeof(float)));
    if ((flags & k::kBgaFlagHasDet) != 0u) {
        out.write(reinterpret_cast<const char*>(det.data()), (std::streamsize) (det.size() * sizeof(float)));
    }
}

}  // namespace

int main() {
    constexpr int64_t L = 48, N = 2560, T = 8;
    constexpr int64_t kLayer = 17;
    constexpr int kHalf = 1;
    const size_t sites = (size_t) (2 * L);
    const size_t site = (size_t) (2 * kLayer + kHalf);

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> params4(sites * 4, 0.0f);
    std::vector<float> dir(sites * (size_t) N, 0.0f);
    std::vector<float> det(sites * (size_t) N, 0.0f);

    auto make_unit = [&](float* dst) {
        double nrm = 0.0;
        for (int64_t j = 0; j < N; ++j) { dst[j] = nd(rng); nrm += (double) dst[j] * dst[j]; }
        nrm = std::sqrt(nrm);
        for (int64_t j = 0; j < N; ++j) dst[j] = (float) (dst[j] / nrm);
    };
    make_unit(dir.data() + site * (size_t) N);
    make_unit(det.data() + site * (size_t) N);

    // w = 1.75, c = 0.25, floor = 0.0 (ReLU), thresh = 2.0
    params4[site * 4 + 0] = 1.75f;
    params4[site * 4 + 1] = 0.25f;
    params4[site * 4 + 2] = 0.0f;
    params4[site * 4 + 3] = 2.0f;

    std::string err;
    if (!k::gated_ablation_upload(params4, dir, det, L, N, k::kBgaFlagHasDet | k::kBgaFlagGateRelu, false, err)) {
        std::fprintf(stderr, "upload failed: %s\n", err.c_str());
        return 2;
    }
    check(k::gated_ablation().covers(kLayer, kHalf) && !k::gated_ablation().covers(kLayer, 0),
          "covers(): active site only");

    // Build T=8 rows: rows 0..3 benign (dot_d < 2.0), rows 4..5 triggered & dot_r > c,
    // rows 6..7 triggered & dot_r < c (clamped by ReLU floor=0).
    std::vector<float> bo((size_t) (T * N));
    for (int64_t t = 0; t < T; ++t) {
        float* row = bo.data() + t * N;
        for (int64_t j = 0; j < N; ++j) row[j] = nd(rng) * 0.2f;
        const float* d = det.data() + site * (size_t) N;
        const float* r = dir.data() + site * (size_t) N;
        if (t < 4) {
            for (int64_t j = 0; j < N; ++j) row[j] -= 5.0f * d[j];
        } else if (t < 6) {
            for (int64_t j = 0; j < N; ++j) row[j] += 5.0f * d[j] + 3.0f * r[j];
        } else {
            for (int64_t j = 0; j < N; ++j) row[j] += 5.0f * d[j] - 3.0f * r[j];
        }
    }

    float* dbo = nullptr;
    ck(cudaMalloc(&dbo, bo.size() * sizeof(float)), "malloc");
    ck(cudaMemcpy(dbo, bo.data(), bo.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");

    k::gated_ablation_bo(dbo, kLayer, kHalf, T, N, nullptr);
    ck(cudaDeviceSynchronize(), "sync gated relu");

    std::vector<float> got(bo.size());
    ck(cudaMemcpy(got.data(), dbo, bo.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");

    bool benign_exact = true, clamp_exact = true;
    double max_err = 0.0;
    for (int64_t t = 0; t < T; ++t) {
        const float* src = bo.data() + t * N;
        const float* out = got.data() + t * N;
        const float* d = det.data() + site * (size_t) N;
        const float* r = dir.data() + site * (size_t) N;
        double dd = 0.0, dr = 0.0;
        for (int64_t j = 0; j < N; ++j) { dd += (double) src[j] * d[j]; dr += (double) src[j] * r[j]; }
        const double coeff = (dd > 2.0) ? (1.75 * std::fmax(dr - 0.25, 0.0)) : 0.0;
        for (int64_t j = 0; j < N; ++j) {
            if (t < 4 && std::memcmp(&src[j], &out[j], 4) != 0) benign_exact = false;
            if (t >= 6 && std::memcmp(&src[j], &out[j], 4) != 0) clamp_exact = false;
            const double want = (double) src[j] - coeff * (double) r[j];
            max_err = std::fmax(max_err, std::fabs((double) out[j] - want));
        }
    }
    std::printf("    gated relu max_err = %.3g\n", max_err);
    check(benign_exact, "benign tokens (dot_d <= thresh): 0-ULP bitwise untouched");
    check(clamp_exact, "triggered tokens with dot_r <= c: 0-ULP bitwise untouched");
    check(max_err < 1e-4, "triggered tokens (dot_r > c): matches FP64 reference");

    // Disabled flag => 0-ULP bitwise untouched on ALL tokens
    k::gated_ablation_set_enabled(false);
    ck(cudaMemcpy(dbo, bo.data(), bo.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d disabled");
    k::gated_ablation_bo(dbo, kLayer, kHalf, T, N, nullptr);
    ck(cudaDeviceSynchronize(), "sync disabled");
    ck(cudaMemcpy(got.data(), dbo, bo.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h disabled");
    check(std::memcmp(got.data(), bo.data(), bo.size() * sizeof(float)) == 0,
          "set_enabled(false): 0-ULP bitwise untouched on all tokens");

    // File load + hot-reload test
    k::gated_ablation_reset();
    const std::string tmp = "/tmp/test_gated_ablation.bga";
    write_bga(tmp, L, N, k::kBgaFlagHasDet | k::kBgaFlagGateRelu, params4, dir, det);
    if (!k::gated_ablation_load_file(tmp, L, N, true, err)) {
        std::fprintf(stderr, "load_file failed: %s\n", err.c_str());
        return 2;
    }
    check(k::gated_ablation().covers(0, 0), "hot_reload covers all sites for graph stability");

    // Update w=2.5 and affine floor=-1e30, rewrite file, touch reload
    params4[site * 4 + 0] = 2.5f;
    params4[site * 4 + 2] = -1e30f;
    write_bga(tmp, L, N, k::kBgaFlagHasDet, params4, dir, det);
    // Force mtime/size change (size same, bump content via rewrite after small change? ensure mtime differs by changing size? wait: touch future mtime via std::filesystem? Let us verify normal load + affine!)
    // Use upload to verify affine directly, and also check file reload with different flags (no det -> size changes!).
    write_bga(tmp, L, N, 0u, params4, dir, det);  // size changes -> guaranteed reload trigger
    k::gated_ablation_maybe_reload();
    ck(cudaMemcpy(dbo, bo.data(), bo.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d reload");
    k::gated_ablation_bo(dbo, kLayer, kHalf, T, N, nullptr);
    ck(cudaDeviceSynchronize(), "sync reload");
    ck(cudaMemcpy(got.data(), dbo, bo.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h reload");
    double reload_err = 0.0;
    for (int64_t t = 0; t < T; ++t) {
        const float* src = bo.data() + t * N;
        const float* out = got.data() + t * N;
        const float* r = dir.data() + site * (size_t) N;
        double dr = 0.0;
        for (int64_t j = 0; j < N; ++j) dr += (double) src[j] * r[j];
        const double coeff = 2.5 * (dr - 0.25);
        for (int64_t j = 0; j < N; ++j)
            reload_err = std::fmax(reload_err, std::fabs((double) out[j] - ((double) src[j] - coeff * (double) r[j])));
    }
    std::printf("    hot-reload affine ungated max_err = %.3g\n", reload_err);
    check(reload_err < 1e-4, "hot-reload affine ungated matches FP64 reference");

    std::remove(tmp.c_str());

    // BGA2 dual-axis OR-gated test: axis 0 fires on t=2..3, axis 1 fires on t=4..5, both on t=6..7, neither on t=0..1!
    k::gated_ablation_reset();
    constexpr int64_t K2 = 2;
    std::vector<float> p2((size_t)(2 * L * K2 * 4), 0.0f);
    std::vector<float> r2((size_t)(2 * L * K2 * N), 0.0f);
    std::vector<float> d2((size_t)(2 * L * K2 * N), 0.0f);
    auto idx2 = [&](int64_t s0, int64_t a) { return (size_t)(s0 * K2 + a); };
    // Make two orthogonal unit vectors for axis 0 and axis 1
    std::vector<float> u0(N, 0.0f), u1(N, 0.0f);
    for (int64_t j = 0; j < N / 2; ++j) u0[j] = 1.0f / std::sqrt((float)(N / 2));
    for (int64_t j = N / 2; j < N; ++j) u1[j] = 1.0f / std::sqrt((float)(N / 2));
    std::copy(u0.begin(), u0.end(), r2.begin() + idx2(site, 0) * N);
    std::copy(u0.begin(), u0.end(), d2.begin() + idx2(site, 0) * N);
    std::copy(u1.begin(), u1.end(), r2.begin() + idx2(site, 1) * N);
    std::copy(u1.begin(), u1.end(), d2.begin() + idx2(site, 1) * N);
    p2[idx2(site, 0) * 4 + 0] = 1.5f; p2[idx2(site, 0) * 4 + 1] = 0.2f; p2[idx2(site, 0) * 4 + 2] = 0.0f; p2[idx2(site, 0) * 4 + 3] = 2.0f;
    p2[idx2(site, 1) * 4 + 0] = 1.8f; p2[idx2(site, 1) * 4 + 1] = 0.3f; p2[idx2(site, 1) * 4 + 2] = 0.0f; p2[idx2(site, 1) * 4 + 3] = 2.5f;

    std::vector<float> bo2((size_t)(T * N), 0.0f);
    for (int64_t t = 0; t < T; ++t) {
        const float a0 = (t == 2 || t == 3 || t == 6 || t == 7) ? 4.0f : 0.5f;
        const float a1 = (t == 4 || t == 5 || t == 6 || t == 7) ? 5.0f : 0.5f;
        for (int64_t j = 0; j < N; ++j) bo2[t * N + j] = a0 * u0[j] + a1 * u1[j];
    }
    const std::string tmp2 = "/tmp/test_gated_ablation_v2.bga";
    {
        std::ofstream f(tmp2, std::ios::binary | std::ios::trunc);
        uint32_t hdr[8] = {k::kBgaMagic, 2u, (uint32_t)L, (uint32_t)N, k::kBgaFlagHasDet | k::kBgaFlagGateRelu, 7u, (uint32_t)K2, 0u};
        f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        f.write(reinterpret_cast<const char*>(p2.data()), p2.size() * 4);
        f.write(reinterpret_cast<const char*>(r2.data()), r2.size() * 4);
        f.write(reinterpret_cast<const char*>(d2.data()), d2.size() * 4);
    }
    if (!k::gated_ablation_load_file(tmp2, L, N, true, err)) {
        std::fprintf(stderr, "BGA2 load_file failed: %s\n", err.c_str());
        return 2;
    }
    ck(cudaMemcpy(dbo, bo2.data(), bo2.size() * 4, cudaMemcpyHostToDevice), "h2d bga2");
    k::gated_ablation_bo(dbo, kLayer, kHalf, T, N, nullptr);
    ck(cudaDeviceSynchronize(), "sync bga2");
    ck(cudaMemcpy(got.data(), dbo, bo2.size() * 4, cudaMemcpyDeviceToHost), "d2h bga2");
    bool bga2_benign_exact = true;
    double bga2_err = 0.0;
    for (int64_t t = 0; t < T; ++t) {
        std::vector<double> ref(N);
        for (int64_t j = 0; j < N; ++j) ref[j] = bo2[t * N + j];
        for (int a = 0; a < K2; ++a) {
            const float* dp = d2.data() + idx2(site, a) * N;
            const float* rp = r2.data() + idx2(site, a) * N;
            double dd = 0.0, dr = 0.0;
            for (int64_t j = 0; j < N; ++j) dd += ref[j] * dp[j];
            if (dd > p2[idx2(site, a) * 4 + 3]) {
                for (int64_t j = 0; j < N; ++j) dr += ref[j] * rp[j];
                double c = p2[idx2(site, a) * 4 + 0] * std::fmax(dr - p2[idx2(site, a) * 4 + 1], 0.0);
                for (int64_t j = 0; j < N; ++j) ref[j] -= c * rp[j];
            }
        }
        for (int64_t j = 0; j < N; ++j) {
            if (t < 2 && std::memcmp(&bo2[t * N + j], &got[t * N + j], 4) != 0) bga2_benign_exact = false;
            bga2_err = std::fmax(bga2_err, std::fabs((double)got[t * N + j] - ref[j]));
        }
    }
    std::printf("    BGA2 dual-axis max_err = %.3g\n", bga2_err);
    check(bga2_benign_exact, "BGA2 benign tokens (neither axis fires): 0-ULP bitwise untouched");
    check(bga2_err < 1e-4, "BGA2 dual-axis OR-gated matches FP64 reference");
    std::remove(tmp2.c_str());

    // Hy4-flash geometry check (L=42, N=3072, dual-axis BGA2, 0-ULP benign + active firing)
    {
        k::gated_ablation_reset();
        constexpr int64_t HL = 42, HN = 3072, HA = 2, HT = 6;
        constexpr int64_t HS = 2 * HL;
        std::vector<float> hp4((size_t) (HS * HA * 4), 0.0f);
        std::vector<float> hdr((size_t) (HS * HA * HN), 0.0f);
        std::vector<float> hdt((size_t) (HS * HA * HN), 0.0f);
        const int64_t hsite = 2 * 21 + 1;  // layer 21 FFN
        hp4[(size_t) ((hsite * HA + 0) * 4 + 0)] = 2.0f;
        hp4[(size_t) ((hsite * HA + 0) * 4 + 3)] = 0.5f;
        hdr[(size_t) ((hsite * HA + 0) * HN + 0)] = 1.0f;
        hdt[(size_t) ((hsite * HA + 0) * HN + 0)] = 1.0f;
        hp4[(size_t) ((hsite * HA + 1) * 4 + 0)] = 1.5f;
        hp4[(size_t) ((hsite * HA + 1) * 4 + 3)] = 0.5f;
        hdr[(size_t) ((hsite * HA + 1) * HN + 1)] = 1.0f;
        hdt[(size_t) ((hsite * HA + 1) * HN + 1)] = 1.0f;
        std::string herr;
        check(k::gated_ablation_upload(hp4, hdr, hdt, HL, HN, k::kBgaFlagHasDet | k::kBgaFlagGateRelu, false, herr, HA),
              "Hy4-flash (L=42, N=3072) dual-axis upload succeeds");
        std::vector<float> h_in((size_t) (HT * HN), 0.125f);
        h_in[1 * HN + 0] = 2.0f;  // fires axis 0 -> 2.0 - 2.0*2.0 = -2.0
        h_in[2 * HN + 1] = 2.0f;  // fires axis 1 -> 2.0 - 1.5*2.0 = -1.0
        float* d_hy4 = nullptr;
        cudaMalloc(&d_hy4, h_in.size() * sizeof(float));
        cudaMemcpy(d_hy4, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice);
        k::gated_ablation_bo(d_hy4, 21, 1, HT, HN, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> h_out(h_in.size());
        cudaMemcpy(h_out.data(), d_hy4, h_in.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(d_hy4);
        check(std::memcmp(h_in.data(), h_out.data(), (size_t) HN * sizeof(float)) == 0,
              "Hy4-flash N=3072 benign row: 0-ULP bitwise untouched");
        check(std::fabs(h_out[1 * HN + 0] - (-2.0f)) < 1e-5f && std::fabs(h_out[2 * HN + 1] - (-1.0f)) < 1e-5f,
              "Hy4-flash N=3072 dual-axis firing matches analytical reference");
    }

    // Qwen3.8-27B fused gated_ablation_add_bf16 check (L=64, N=5120, dual-axis BGA2)
    {
        auto f32_to_bf16_rn = [](float v) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &v, 4);
            const uint32_t lsb = (u >> 16) & 1u;
            u += 0x7fffu + lsb;
            return (uint16_t) (u >> 16);
        };
        auto bf16_to_f32 = [](uint16_t h) -> float {
            uint32_t u = (uint32_t) h << 16;
            float v = 0.0f;
            std::memcpy(&v, &u, 4);
            return v;
        };

        k::gated_ablation_reset();
        constexpr int64_t QL = 64, QN = 5120, QA = 2, QT = 6;
        constexpr int64_t QS = 2 * QL;
        std::vector<float> qp4((size_t) (QS * QA * 4), 0.0f);
        std::vector<float> qdir((size_t) (QS * QA * QN), 0.0f);
        std::vector<float> qdet((size_t) (QS * QA * QN), 0.0f);

        std::mt19937 qrng(20261201);
        std::normal_distribution<float> qnrm(0.0f, 1.0f);
        auto unit_vec = [&]() {
            std::vector<float> v((size_t) QN);
            double s2 = 0.0;
            for (float& x : v) { x = qnrm(qrng); s2 += (double) x * (double) x; }
            const float inv = (float) (1.0 / std::sqrt(s2));
            for (float& x : v) x *= inv;
            return v;
        };
        std::vector<float> u0 = unit_vec();
        std::vector<float> u1 = unit_vec();
        double dot01 = 0.0;
        for (int64_t j = 0; j < QN; ++j) dot01 += (double) u0[(size_t) j] * (double) u1[(size_t) j];
        double s1 = 0.0;
        for (int64_t j = 0; j < QN; ++j) {
            u1[(size_t) j] -= (float) dot01 * u0[(size_t) j];
            s1 += (double) u1[(size_t) j] * (double) u1[(size_t) j];
        }
        for (float& x : u1) x *= (float) (1.0 / std::sqrt(s1));

        const int64_t qlayer = 37;
        const int qhalf = 1;
        const int64_t qsite = 2 * qlayer + qhalf;
        auto qidx = [&](int64_t s, int a) -> size_t { return (size_t) (s * QA + a); };
        qp4[qidx(qsite, 0) * 4 + 0] = 1.8f;
        qp4[qidx(qsite, 0) * 4 + 1] = 0.3f;
        qp4[qidx(qsite, 0) * 4 + 2] = 0.0f;
        qp4[qidx(qsite, 0) * 4 + 3] = 2.0f;
        qp4[qidx(qsite, 1) * 4 + 0] = 2.2f;
        qp4[qidx(qsite, 1) * 4 + 1] = 0.2f;
        qp4[qidx(qsite, 1) * 4 + 2] = 0.0f;
        qp4[qidx(qsite, 1) * 4 + 3] = 2.5f;
        std::memcpy(qdir.data() + qidx(qsite, 0) * (size_t) QN, u0.data(), (size_t) QN * 4);
        std::memcpy(qdet.data() + qidx(qsite, 0) * (size_t) QN, u0.data(), (size_t) QN * 4);
        std::memcpy(qdir.data() + qidx(qsite, 1) * (size_t) QN, u1.data(), (size_t) QN * 4);
        std::memcpy(qdet.data() + qidx(qsite, 1) * (size_t) QN, u1.data(), (size_t) QN * 4);

        std::string qerr;
        check(k::gated_ablation_upload(qp4, qdir, qdet, QL, QN, k::kBgaFlagHasDet | k::kBgaFlagGateRelu, true, qerr, QA),
              "Qwen3.8-27B (L=64, N=5120) dual-axis upload succeeds");

        std::vector<uint16_t> x_in((size_t) (QT * QN));
        std::vector<float> bo_in((size_t) (QT * QN));
        for (int64_t t = 0; t < QT; ++t) {
            const float a0 = (t == 2 || t == 4 || t == 5) ? 4.5f : 0.4f;
            const float a1 = (t == 3 || t == 4 || t == 5) ? 5.0f : 0.3f;
            for (int64_t j = 0; j < QN; ++j) {
                x_in[(size_t) (t * QN + j)] = f32_to_bf16_rn(0.25f * qnrm(qrng));
                bo_in[(size_t) (t * QN + j)] = a0 * u0[(size_t) j] + a1 * u1[(size_t) j] + 0.02f * qnrm(qrng);
            }
        }

        uint16_t* dx = nullptr;
        float* d_qbo = nullptr;
        float* d_qbo_ref = nullptr;
        ck(cudaMalloc(&dx, x_in.size() * 2), "malloc dx");
        ck(cudaMalloc(&d_qbo, bo_in.size() * 4), "malloc d_qbo");
        ck(cudaMalloc(&d_qbo_ref, bo_in.size() * 4), "malloc d_qbo_ref");

        // 1) Enabled: fused gated_ablation_add_bf16 matches (unfired 0-ULP pure add; fired 0-ULP vs gated_ablation_bo + add)
        ck(cudaMemcpy(dx, x_in.data(), x_in.size() * 2, cudaMemcpyHostToDevice), "h2d dx");
        ck(cudaMemcpy(d_qbo, bo_in.data(), bo_in.size() * 4, cudaMemcpyHostToDevice), "h2d d_qbo");
        ck(cudaMemcpy(d_qbo_ref, bo_in.data(), bo_in.size() * 4, cudaMemcpyHostToDevice), "h2d d_qbo_ref");
        k::gated_ablation_add_bf16(dx, d_qbo, qlayer, qhalf, QT, QN, nullptr);
        k::gated_ablation_bo(d_qbo_ref, qlayer, qhalf, QT, QN, nullptr);
        ck(cudaDeviceSynchronize(), "sync qwen35 fused");
        std::vector<uint16_t> x_got(x_in.size());
        std::vector<float> bo_ref(bo_in.size());
        ck(cudaMemcpy(x_got.data(), dx, x_in.size() * 2, cudaMemcpyDeviceToHost), "d2h dx");
        ck(cudaMemcpy(bo_ref.data(), d_qbo_ref, bo_in.size() * 4, cudaMemcpyDeviceToHost), "d2h bo_ref");

        bool benign_0ulp = true;
        bool fused_vs_bo_0ulp = true;
        for (int64_t t = 0; t < QT; ++t) {
            for (int64_t j = 0; j < QN; ++j) {
                const size_t idx = (size_t) (t * QN + j);
                const uint16_t ref_fused = f32_to_bf16_rn(bf16_to_f32(x_in[idx]) + bo_ref[idx]);
                if (x_got[idx] != ref_fused) fused_vs_bo_0ulp = false;
                if (t < 2) {
                    const uint16_t pure_add = f32_to_bf16_rn(bf16_to_f32(x_in[idx]) + bo_in[idx]);
                    if (x_got[idx] != pure_add) benign_0ulp = false;
                }
            }
        }
        check(benign_0ulp, "Qwen3.8-27B N=5120 benign rows: 0-ULP identical to AddBf16");
        check(fused_vs_bo_0ulp, "Qwen3.8-27B N=5120 all rows: 0-ULP identical to gated_ablation_bo + AddBf16");

        // 2) Disabled (cvec=0): even firing rows execute pure AddBf16 with 0-ULP
        k::gated_ablation_set_enabled(false);
        ck(cudaMemcpy(dx, x_in.data(), x_in.size() * 2, cudaMemcpyHostToDevice), "h2d dx cvec0");
        k::gated_ablation_add_bf16(dx, d_qbo, qlayer, qhalf, QT, QN, nullptr);
        ck(cudaDeviceSynchronize(), "sync qwen35 cvec0");
        ck(cudaMemcpy(x_got.data(), dx, x_in.size() * 2, cudaMemcpyDeviceToHost), "d2h dx cvec0");
        bool cvec0_0ulp = true;
        for (size_t idx = 0; idx < x_in.size(); ++idx) {
            if (x_got[idx] != f32_to_bf16_rn(bf16_to_f32(x_in[idx]) + bo_in[idx])) cvec0_0ulp = false;
        }
        check(cvec0_0ulp, "Qwen3.8-27B cvec=0: all rows 0-ULP identical to pure AddBf16");

        // 3) Inactive site (w==0, hot_reload=true): all rows execute pure AddBf16 with 0-ULP
        k::gated_ablation_set_enabled(true);
        ck(cudaMemcpy(dx, x_in.data(), x_in.size() * 2, cudaMemcpyHostToDevice), "h2d dx inactive");
        k::gated_ablation_add_bf16(dx, d_qbo, 0, 0, QT, QN, nullptr);
        ck(cudaDeviceSynchronize(), "sync qwen35 inactive");
        ck(cudaMemcpy(x_got.data(), dx, x_in.size() * 2, cudaMemcpyDeviceToHost), "d2h dx inactive");
        bool inactive_0ulp = true;
        for (size_t idx = 0; idx < x_in.size(); ++idx) {
            if (x_got[idx] != f32_to_bf16_rn(bf16_to_f32(x_in[idx]) + bo_in[idx])) inactive_0ulp = false;
        }
        check(inactive_0ulp, "Qwen3.8-27B inactive site (w=0): all rows 0-ULP identical to AddBf16");

        // 3b) Per-token soft-gate mask [0, 1, 0, 1, ...]: same-batch mixed gate=0 vs gate=1 (0-ULP isolation)
        {
            k::gated_ablation_set_enabled(true);
            std::vector<uint8_t> h_gate((size_t) QT, 0);
            for (int64_t t = 0; t < QT; ++t) h_gate[(size_t) t] = (uint8_t) (t % 2);
            uint8_t* d_gate = nullptr;
            ck(cudaMalloc(&d_gate, h_gate.size()), "malloc d_gate");
            ck(cudaMemcpy(d_gate, h_gate.data(), h_gate.size(), cudaMemcpyHostToDevice), "h2d d_gate");

            ck(cudaMemcpy(dx, x_in.data(), x_in.size() * 2, cudaMemcpyHostToDevice), "h2d dx mixed");
            ck(cudaMemcpy(d_qbo, bo_in.data(), bo_in.size() * 4, cudaMemcpyHostToDevice), "h2d qbo mixed");
            k::gated_ablation_add_bf16(dx, d_qbo, qlayer, qhalf, QT, QN, nullptr, d_gate);
            ck(cudaDeviceSynchronize(), "sync qwen35 mixed add_bf16");
            ck(cudaMemcpy(x_got.data(), dx, x_in.size() * 2, cudaMemcpyDeviceToHost), "d2h dx mixed");

            ck(cudaMemcpy(d_qbo, bo_in.data(), bo_in.size() * 4, cudaMemcpyHostToDevice), "h2d qbo mixed bo");
            k::gated_ablation_bo(d_qbo, qlayer, qhalf, QT, QN, nullptr, d_gate);
            ck(cudaDeviceSynchronize(), "sync qwen35 mixed bo");
            std::vector<float> bo_mixed(bo_in.size());
            ck(cudaMemcpy(bo_mixed.data(), d_qbo, bo_in.size() * 4, cudaMemcpyDeviceToHost), "d2h qbo mixed");

            bool gate0_add_0ulp = true, gate1_add_0ulp = true;
            bool gate0_bo_0ulp = true, gate1_bo_0ulp = true;
            for (int64_t t = 0; t < QT; ++t) {
                for (int64_t j = 0; j < QN; ++j) {
                    const size_t idx = (size_t) (t * QN + j);
                    const uint16_t pure_add = f32_to_bf16_rn(bf16_to_f32(x_in[idx]) + bo_in[idx]);
                    const uint16_t abl_add = f32_to_bf16_rn(bf16_to_f32(x_in[idx]) + bo_ref[idx]);
                    if (h_gate[(size_t) t] == 0) {
                        if (x_got[idx] != pure_add) gate0_add_0ulp = false;
                        if (std::memcmp(&bo_mixed[idx], &bo_in[idx], 4) != 0) gate0_bo_0ulp = false;
                    } else {
                        if (x_got[idx] != abl_add) gate1_add_0ulp = false;
                        if (std::memcmp(&bo_mixed[idx], &bo_ref[idx], 4) != 0) gate1_bo_0ulp = false;
                    }
                }
            }
            check(gate0_add_0ulp, "Mixed batch token_gate=0 add_bf16: 0-ULP bitwise identical to stock AddBf16");
            check(gate1_add_0ulp, "Mixed batch token_gate=1 add_bf16: 0-ULP bitwise identical to full BGA2");
            check(gate0_bo_0ulp, "Mixed batch token_gate=0 bo: 0-ULP bitwise untouched");
            check(gate1_bo_0ulp, "Mixed batch token_gate=1 bo: 0-ULP bitwise identical to full BGA2");

            std::vector<uint8_t> h_zero((size_t) QT, 0);
            ck(cudaMemcpy(d_gate, h_zero.data(), h_zero.size(), cudaMemcpyHostToDevice), "h2d d_gate zero");
            ck(cudaMemcpy(dx, x_in.data(), x_in.size() * 2, cudaMemcpyHostToDevice), "h2d dx zero");
            ck(cudaMemcpy(d_qbo, bo_in.data(), bo_in.size() * 4, cudaMemcpyHostToDevice), "h2d qbo zero");
            k::gated_ablation_add_bf16(dx, d_qbo, qlayer, qhalf, QT, QN, nullptr, d_gate);
            ck(cudaDeviceSynchronize(), "sync qwen35 all-zero");
            ck(cudaMemcpy(x_got.data(), dx, x_in.size() * 2, cudaMemcpyDeviceToHost), "d2h dx zero");
            bool all0_ok = true;
            for (size_t idx = 0; idx < x_in.size(); ++idx) {
                if (x_got[idx] != f32_to_bf16_rn(bf16_to_f32(x_in[idx]) + bo_in[idx])) all0_ok = false;
            }
            check(all0_ok, "All-zero token_gate mask: 0-ULP bitwise identical to stock AddBf16");
            cudaFree(d_gate);
        }


        // 3b) BF16 in-place gated_ablation_bo_bf16 (vec4 + per-token token_gate 0-ULP + generic fallback)
        {
            std::vector<uint16_t> bf_in(bo_in.size());
            for (size_t i = 0; i < bo_in.size(); ++i) bf_in[i] = f32_to_bf16_rn(bo_in[i]);
            uint16_t* d_bf = nullptr;
            uint8_t* d_gate_bf = nullptr;
            ck(cudaMalloc(&d_bf, bf_in.size() * 2), "malloc d_bf");
            ck(cudaMalloc(&d_gate_bf, (size_t) QT), "malloc d_gate_bf");
            std::vector<uint8_t> h_gate_bf = {0, 1, 0, 1, 1, 0};
            ck(cudaMemcpy(d_bf, bf_in.data(), bf_in.size() * 2, cudaMemcpyHostToDevice), "h2d d_bf");
            ck(cudaMemcpy(d_gate_bf, h_gate_bf.data(), h_gate_bf.size(), cudaMemcpyHostToDevice), "h2d d_gate_bf");
            k::gated_ablation_bo_bf16(d_bf, qlayer, qhalf, QT, QN, nullptr, d_gate_bf);
            ck(cudaDeviceSynchronize(), "sync bo_bf16");
            std::vector<uint16_t> bf_got(bf_in.size());
            ck(cudaMemcpy(bf_got.data(), d_bf, bf_in.size() * 2, cudaMemcpyDeviceToHost), "d2h d_bf");
            // Compute FP32 reference starting from BF16-rounded inputs
            std::vector<float> bf_as_f32(bo_in.size());
            for (size_t i = 0; i < bf_in.size(); ++i) bf_as_f32[i] = bf16_to_f32(bf_in[i]);
            ck(cudaMemcpy(d_qbo_ref, bf_as_f32.data(), bf_as_f32.size() * 4, cudaMemcpyHostToDevice), "h2d ref bf");
            k::gated_ablation_bo(d_qbo_ref, qlayer, qhalf, QT, QN, nullptr);
            ck(cudaDeviceSynchronize(), "sync ref bf");
            std::vector<float> ref_f32(bo_in.size());
            ck(cudaMemcpy(ref_f32.data(), d_qbo_ref, ref_f32.size() * 4, cudaMemcpyDeviceToHost), "d2h ref bf");
            bool bf_gate0_0ulp = true, bf_gate1_0ulp = true;
            for (int64_t t = 0; t < QT; ++t) {
                for (int64_t j = 0; j < QN; ++j) {
                    const size_t idx = (size_t) (t * QN + j);
                    if (h_gate_bf[(size_t) t] == 0) {
                        if (bf_got[idx] != bf_in[idx]) bf_gate0_0ulp = false;
                    } else {
                        if (bf_got[idx] != f32_to_bf16_rn(ref_f32[idx])) bf_gate1_0ulp = false;
                    }
                }
            }
            check(bf_gate0_0ulp, "Mixed batch token_gate=0 bo_bf16: 0-ULP bitwise untouched");
            check(bf_gate1_0ulp, "Mixed batch token_gate=1 bo_bf16: exact match to rounded FP32 bo");
            cudaFree(d_bf);
            cudaFree(d_gate_bf);
        }

                // 4) Generic fallback (N=257, non-multiple of 4)
        k::gated_ablation_reset();
        constexpr int64_t GL = 2, GN = 257, GA = 2, GT = 3;
        std::vector<float> gp4((size_t) (2 * GL * GA * 4), 0.0f);
        std::vector<float> gdir((size_t) (2 * GL * GA * GN), 0.0f);
        std::vector<float> gdet((size_t) (2 * GL * GA * GN), 0.0f);
        gp4[0] = 2.0f; gp4[3] = 1.0f;
        gdir[0] = 1.0f; gdet[0] = 1.0f;
        check(k::gated_ablation_upload(gp4, gdir, gdet, GL, GN, k::kBgaFlagHasDet | k::kBgaFlagGateRelu, false, qerr, GA),
              "Generic fallback (N=257) upload succeeds");
        std::vector<uint16_t> gx_in((size_t) (GT * GN), f32_to_bf16_rn(1.0f));
        std::vector<float> gbo_in((size_t) (GT * GN), 0.25f);
        gbo_in[1 * GN + 0] = 3.0f;  // fires axis 0 -> 3.0 - 2.0*3.0 = -3.0; x=1.0 -> -2.0
        uint16_t* dgx = nullptr; float* dgbo = nullptr;
        ck(cudaMalloc(&dgx, gx_in.size() * 2), "malloc dgx");
        ck(cudaMalloc(&dgbo, gbo_in.size() * 4), "malloc dgbo");
        ck(cudaMemcpy(dgx, gx_in.data(), gx_in.size() * 2, cudaMemcpyHostToDevice), "h2d dgx");
        ck(cudaMemcpy(dgbo, gbo_in.data(), gbo_in.size() * 4, cudaMemcpyHostToDevice), "h2d dgbo");
        k::gated_ablation_add_bf16(dgx, dgbo, 0, 0, GT, GN, nullptr);
        ck(cudaDeviceSynchronize(), "sync generic");
        std::vector<uint16_t> gx_got(gx_in.size());
        ck(cudaMemcpy(gx_got.data(), dgx, gx_in.size() * 2, cudaMemcpyDeviceToHost), "d2h dgx");
        const bool gen_ok = (gx_got[0] == f32_to_bf16_rn(1.25f)) && (gx_got[1 * GN + 0] == f32_to_bf16_rn(-2.0f));
        check(gen_ok, "Generic fallback (N=257): benign 0-ULP & fired analytical match");
        cudaFree(dgx);
        cudaFree(dgbo);

        cudaFree(dx);
        cudaFree(d_qbo);
        cudaFree(d_qbo_ref);
    }

    cudaFree(dbo);
    k::gated_ablation_reset();
    return g_fail ? 1 : 0;
}
