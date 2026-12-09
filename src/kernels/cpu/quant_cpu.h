#pragma once

#include "core/types.h"

#include <cmath>
#include <cstdint>
#include <functional>

namespace q4 {
class ThreadPool;
} // namespace q4

namespace q4::cpu {

enum class SimdBackend {
    Scalar = 0,
    AVX2   = 1,
    AVX512 = 2,
};

// Pre-quantized 256-element activation block for AVX-512 VNNI integer dot products.
struct BlockQ8_K {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
};
static_assert(sizeof(BlockQ8_K) == 292, "BlockQ8_K must be 292 bytes");

// Quantizes `cols` FP32 activations into `(cols + 255) / 256` BlockQ8_K blocks.
// If `cols % 256 != 0`, trailing elements in the final block are zero-padded.
void quantize_row_q8_k(const float* x, BlockQ8_K* out, int cols);

// Exact GGML golden reference dequantization for all 13 supported types:
// F32, BF16, F16, Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS.
void dequant_row(GGMLType type, const void* src, float* dst, int cols);

// Exact scalar golden dot product against FP32 x.
float dot_row_scalar(GGMLType type, const void* w_row, const float* x, int cols);

// Runtime CPUID-dispatched GEMV: y = W @ x (rows x cols).
// Dispatch order: AVX-512 VNNI (Q8_K) -> AVX-512F -> AVX2 -> scalar.
void gemv_f32(GGMLType type, const void* W, int rows, int cols, const float* x, float* y,
              ThreadPool* pool = nullptr);

// Runtime CPUID-dispatched fused SwiGLU GEMV: y_swiglu = silu(W_gate @ x) * (W_up @ x).
void gemv_dual_f32(GGMLType t_gate, const void* W_gate,
                   GGMLType t_up, const void* W_up,
                   int rows, int cols, const float* x, float* y_swiglu,
                   ThreadPool* pool = nullptr);

// Runtime CPUID-dispatched multi-token batched GEMM: Y = X @ W^T.
// X: [n_tokens, cols] row-major, Y: [n_tokens, rows] row-major.
void gemm_f32(GGMLType type, const void* W, int rows, int cols,
              const float* X, int n_tokens, float* Y,
              ThreadPool* pool = nullptr);

// Runtime CPUID-dispatched multi-token batched fused SwiGLU GEMM.
// X: [n_tokens, cols] row-major, Y_swiglu: [n_tokens, rows] row-major.
void gemm_dual_f32(GGMLType t_gate, const void* W_gate,
                   GGMLType t_up, const void* W_up,
                   int rows, int cols, const float* X, int n_tokens,
                   float* Y_swiglu, ThreadPool* pool = nullptr);

// Caller-sliced row-range entry points (execute rows [row0, row1) on the calling thread,
// zero thread-pool barriers, zero heap alloc for cols <= 4096 and M <= 4).
// Writes directly to y_out[r] or Y_out[tok * y_stride + r] for r in [row0, row1).
void gemv_rows_range(GGMLType type, const void* W, int row0, int row1, int cols,
                     const float* x, float* y_out);

void gemv_dual_rows_range(GGMLType t_gate, const void* W_gate,
                          GGMLType t_up, const void* W_up,
                          int row0, int row1, int cols,
                          const float* x, float* y_swiglu_out);

void gemm_rows_range(GGMLType type, const void* W, int row0, int row1, int cols,
                     const float* X, int n_tokens, float* Y_out, int y_stride);

void gemm_dual_rows_range(GGMLType t_gate, const void* W_gate,
                          GGMLType t_up, const void* W_up,
                          int row0, int row1, int cols,
                          const float* X, int n_tokens,
                          float* Y_swiglu_out, int y_stride);

// Explicit FP32-activation batched & row-range entry points (AVX-512F -> AVX2 -> scalar,
// NO Q8_K activation quantization: guarantees < 1e-4f parity with GPU Tier-1 FP32 kernels).
void gemm_f32_fp32(GGMLType type, const void* W, int rows, int cols,
                   const float* X, int n_tokens, float* Y,
                   ThreadPool* pool = nullptr);

void gemm_dual_f32_fp32(GGMLType t_gate, const void* W_gate,
                        GGMLType t_up, const void* W_up,
                        int rows, int cols, const float* X, int n_tokens,
                        float* Y_swiglu, ThreadPool* pool = nullptr);

void gemv_rows_range_fp32(GGMLType type, const void* W, int row0, int row1, int cols,
                          const float* x, float* y_out);

void gemv_dual_rows_range_fp32(GGMLType t_gate, const void* W_gate,
                               GGMLType t_up, const void* W_up,
                               int row0, int row1, int cols,
                               const float* x, float* y_swiglu_out);

void gemm_rows_range_fp32(GGMLType type, const void* W, int row0, int row1, int cols,
                          const float* X, int n_tokens, float* Y_out, int y_stride);

void gemm_dual_rows_range_fp32(GGMLType t_gate, const void* W_gate,
                               GGMLType t_up, const void* W_up,
                               int row0, int row1, int cols,
                               const float* X, int n_tokens,
                               float* Y_swiglu_out, int y_stride);

// Runtime CPUID detection & explicit backend entry points (for tests & diagnostics).
SimdBackend active_simd_backend();
bool cpu_has_avx2();
bool cpu_has_avx512f();
bool cpu_has_avx512_vnni();

float dot_row_avx2(GGMLType type, const void* w_row, const float* x, int cols);

void gemv_f32_scalar(GGMLType type, const void* W, int rows, int cols, const float* x, float* y,
                     ThreadPool* pool = nullptr);
void gemv_f32_avx2(GGMLType type, const void* W, int rows, int cols, const float* x, float* y,
                   ThreadPool* pool = nullptr);

void gemv_dual_f32_scalar(GGMLType t_gate, const void* W_gate,
                          GGMLType t_up, const void* W_up,
                          int rows, int cols, const float* x, float* y_swiglu,
                          ThreadPool* pool = nullptr);
void gemv_dual_f32_avx2(GGMLType t_gate, const void* W_gate,
                        GGMLType t_up, const void* W_up,
                        int rows, int cols, const float* x, float* y_swiglu,
                        ThreadPool* pool = nullptr);

void gemm_f32_scalar(GGMLType type, const void* W, int rows, int cols,
                     const float* X, int n_tokens, float* Y,
                     ThreadPool* pool = nullptr);
void gemm_f32_avx2(GGMLType type, const void* W, int rows, int cols,
                   const float* X, int n_tokens, float* Y,
                   ThreadPool* pool = nullptr);

void gemm_dual_f32_scalar(GGMLType t_gate, const void* W_gate,
                          GGMLType t_up, const void* W_up,
                          int rows, int cols, const float* X, int n_tokens,
                          float* Y_swiglu, ThreadPool* pool = nullptr);
void gemm_dual_f32_avx2(GGMLType t_gate, const void* W_gate,
                        GGMLType t_up, const void* W_up,
                        int rows, int cols, const float* X, int n_tokens,
                        float* Y_swiglu, ThreadPool* pool = nullptr);

namespace detail {
// Shared row-tile scheduler across scalar, AVX2, and AVX-512 GEMV implementations.
void run_row_tiles(int rows, ThreadPool* pool, const std::function<void(int r_begin, int r_end)>& fn);

inline float silu_f32(float v) {
    if (v < -88.0f) {
        return 0.0f;
    }
    const double dv = static_cast<double>(v);
    return static_cast<float>(dv / (1.0 + std::exp(-dv)));
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = static_cast<uint8_t>(q[j] & 63u);
        m = static_cast<uint8_t>(q[j + 4] & 63u);
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}
} // namespace detail

} // namespace q4::cpu
