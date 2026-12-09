#pragma once

#include "core/types.h"

namespace q4 {
class ThreadPool;
} // namespace q4

namespace q4::cpu {

struct BlockQ8_K;

// Compiled with /arch:AVX512. Callers must verify cpu_has_avx512f() before calling directly.
void quantize_row_q8_k_avx512(const float* x, BlockQ8_K* out, int cols);

float dot_row_avx512(GGMLType type, const void* w_row, const float* x, int cols);
float dot_row_avx512_vnni(GGMLType type, const void* w_row, const float* x, int cols);

void gemv_f32_avx512(GGMLType type, const void* W, int rows, int cols, const float* x, float* y,
                     ThreadPool* pool = nullptr);

void gemv_dual_f32_avx512(GGMLType t_gate, const void* W_gate,
                          GGMLType t_up, const void* W_up,
                          int rows, int cols, const float* x, float* y_swiglu,
                          ThreadPool* pool = nullptr);

void gemm_f32_avx512(GGMLType type, const void* W, int rows, int cols,
                     const float* X, int n_tokens, float* Y,
                     ThreadPool* pool = nullptr);

void gemm_dual_f32_avx512(GGMLType t_gate, const void* W_gate,
                          GGMLType t_up, const void* W_up,
                          int rows, int cols, const float* X, int n_tokens,
                          float* Y_swiglu, ThreadPool* pool = nullptr);

void gemv_rows_range_avx512(GGMLType type, const void* W, int row0, int row1, int cols,
                            const float* x, float* y_out);

void gemv_dual_rows_range_avx512(GGMLType t_gate, const void* W_gate,
                                 GGMLType t_up, const void* W_up,
                                 int row0, int row1, int cols,
                                 const float* x, float* y_swiglu_out);

void gemm_rows_range_avx512(GGMLType type, const void* W, int row0, int row1, int cols,
                            const float* X, int n_tokens, float* Y_out, int y_stride);

void gemm_dual_rows_range_avx512(GGMLType t_gate, const void* W_gate,
                                 GGMLType t_up, const void* W_up,
                                 int row0, int row1, int cols,
                                 const float* X, int n_tokens,
                                 float* Y_swiglu_out, int y_stride);

// Explicit FP32-activation AVX-512F entry points (bypass Q8_K VNNI quantization).
void gemm_f32_avx512_fp32(GGMLType type, const void* W, int rows, int cols,
                          const float* X, int n_tokens, float* Y,
                          ThreadPool* pool = nullptr);

void gemm_dual_f32_avx512_fp32(GGMLType t_gate, const void* W_gate,
                               GGMLType t_up, const void* W_up,
                               int rows, int cols, const float* X, int n_tokens,
                               float* Y_swiglu, ThreadPool* pool = nullptr);

void gemv_fp32_rows_range_avx512(GGMLType type, const void* W, int row0, int row1, int cols,
                                 const float* x, float* y_out);

void gemv_dual_fp32_rows_range_avx512(GGMLType t_gate, const void* W_gate,
                                      GGMLType t_up, const void* W_up,
                                      int row0, int row1, int cols,
                                      const float* x, float* y_swiglu_out);

void gemm_fp32_rows_range_avx512(GGMLType type, const void* W, int row0, int row1, int cols,
                                 const float* X, int n_tokens, float* Y_out, int y_stride);

void gemm_dual_fp32_rows_range_avx512(GGMLType t_gate, const void* W_gate,
                                      GGMLType t_up, const void* W_up,
                                      int row0, int row1, int cols,
                                      const float* X, int n_tokens,
                                      float* Y_swiglu_out, int y_stride);

} // namespace q4::cpu
