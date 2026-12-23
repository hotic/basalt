// include/basalt/prefill/act_capture.hpp - optional calibration-time activation capture in prefill.
//
// Active only when BASALT_CAPTURE_ACTS_CTL points to a control file. Zero cost when unset.
// Control file commands (single line, read at the start of each prefill on stage 0):
//   off
//   last <out_path>
//   all_cov <out_path> <start_tok>
//   gen_mean <out_path> <start_tok>
//   flush <out_path>
#pragma once

#include <cstdint>

namespace basalt::prefill {

bool act_capture_enabled();

void act_capture_begin_prompt(int64_t prompt_n, int64_t lb, int64_t n_layers, int64_t n_embd);

void act_capture_site(int64_t layer, int half, const float* d_bo, const uint16_t* d_mixed_bf,
                      const float* d_mixed_f32, int64_t tok0, int64_t nb, int64_t prompt_n,
                      int64_t n_layers, int64_t n_embd, void* stream);

/// BF16 variant of act_capture_site when d_bo is stored as BF16 on device.
void act_capture_site_bf16(int64_t layer, int half, const uint16_t* d_bo_bf, const uint16_t* d_mixed_bf,
                           const float* d_mixed_f32, int64_t tok0, int64_t nb, int64_t prompt_n,
                           int64_t n_layers, int64_t n_embd, void* stream);

}  // namespace basalt::prefill
