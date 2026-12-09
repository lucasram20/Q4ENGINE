#include "test_framework.h"
#include "core/iq_tables.h"
#include "core/profiler.h"
#include "core/status.h"
#include "core/thread_pool.h"
#include "core/types.h"
#include "gguf/gguf_reader.h"
#include "gguf/qwen4_config.h"
#include "kernels/cpu/moe_cpu.h"
#include "kernels/cpu/quant_cpu.h"
#include "kernels/cuda/cuda_utils.cuh"
#include "kernels/cuda/moe_cuda.cuh"
#include "kernels/cuda/quant_cuda.cuh"
#include "memory/expert_cache.h"
#include "memory/nvme_store.h"

#include <cuda_runtime.h>
#include <windows.h>
#include <winioctl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

constexpr int kDim = 2048;
constexpr int kFfExp = 512;
constexpr int kFfSh = 512;
constexpr int kNumExperts = 16;
constexpr int kTopK = 8;

struct TempFileGuard {
    std::filesystem::path path;
    explicit TempFileGuard(const std::wstring& filename)
        : path(std::filesystem::temp_directory_path() / filename) {}
    ~TempFileGuard() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

struct DeviceBuffer {
    void* ptr = nullptr;
    size_t bytes = 0;

    DeviceBuffer() = default;
    ~DeviceBuffer() { reset(); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void reset() {
        if (ptr != nullptr) {
            cudaFree(ptr);
            ptr = nullptr;
        }
        bytes = 0;
    }

    bool alloc(size_t n_bytes) {
        reset();
        if (n_bytes == 0) {
            return true;
        }
        if (cudaMalloc(&ptr, n_bytes) != cudaSuccess) {
            ptr = nullptr;
            return false;
        }
        bytes = n_bytes;
        return true;
    }

    template <typename T>
    T* as() { return static_cast<T*>(ptr); }

    template <typename T>
    const T* as() const { return static_cast<const T*>(ptr); }
};

struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed) {}

    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    uint32_t next_u32() { return static_cast<uint32_t>(next_u64()); }

    float next_uniform(float lo, float hi) {
        const float u = static_cast<float>(next_u64() >> 40) * (1.0f / 16777216.0f);
        return lo + (hi - lo) * u;
    }
};

uint16_t fp32_to_fp16_round(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits >= 0x7F800000u) {
        return static_cast<uint16_t>(sign | 0x7C00u | ((abs_bits > 0x7F800000u) ? 0x0200u : 0u));
    }
    const int exp = static_cast<int>(abs_bits >> 23) - 127 + 15;
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<uint16_t>(sign);
        }
        const uint32_t mant = (abs_bits & 0x007FFFFFu) | 0x00800000u;
        const int shift = 14 - exp;
        uint32_t sub = mant >> shift;
        if ((mant >> (shift - 1)) & 1u) {
            sub += 1u;
        }
        return static_cast<uint16_t>(sign | sub);
    }
    const uint32_t mant = (abs_bits >> 13) & 0x03FFu;
    const uint32_t round_bit = (abs_bits >> 12) & 1u;
    uint32_t h = sign | (static_cast<uint32_t>(exp) << 10) | mant;
    h += round_bit;
    return static_cast<uint16_t>(h);
}

void fill_random_bytes(Rng& rng, uint8_t* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        dst[i] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
    }
}

std::vector<uint8_t> make_random_matrix(q4::GGMLType type, int rows, int cols, uint64_t seed, float scale = 0.25f) {
    Rng rng(seed);
    const size_t rb = q4::row_bytes(type, cols);
    std::vector<uint8_t> buf(static_cast<size_t>(rows) * rb, 0);

    for (int r = 0; r < rows; ++r) {
        uint8_t* row = buf.data() + static_cast<size_t>(r) * rb;
        switch (type) {
            case q4::GGMLType::F32: {
                auto* p = reinterpret_cast<float*>(row);
                for (int c = 0; c < cols; ++c) {
                    p[c] = rng.next_uniform(-scale, scale);
                }
                break;
            }
            case q4::GGMLType::Q8_0: {
                const int nb = cols / 32;
                auto* b = reinterpret_cast<q4::BlockQ8_0*>(row);
                for (int i = 0; i < nb; ++i) {
                    b[i].d = fp32_to_fp16_round(rng.next_uniform(0.001f, 0.008f) * scale);
                    fill_random_bytes(rng, reinterpret_cast<uint8_t*>(b[i].qs), sizeof(b[i].qs));
                }
                break;
            }
            case q4::GGMLType::Q4_K: {
                const int nb = cols / 256;
                auto* b = reinterpret_cast<q4::BlockQ4_K*>(row);
                for (int i = 0; i < nb; ++i) {
                    b[i].d = fp32_to_fp16_round(rng.next_uniform(0.0005f, 0.002f) * scale);
                    b[i].dmin = fp32_to_fp16_round(rng.next_uniform(0.0005f, 0.002f) * scale);
                    fill_random_bytes(rng, b[i].scales, sizeof(b[i].scales));
                    fill_random_bytes(rng, b[i].qs, sizeof(b[i].qs));
                }
                break;
            }
            case q4::GGMLType::IQ3_S: {
                const int nb = cols / 256;
                auto* b = reinterpret_cast<q4::BlockIQ3_S*>(row);
                for (int i = 0; i < nb; ++i) {
                    b[i].d = fp32_to_fp16_round(rng.next_uniform(0.0005f, 0.002f) * scale);
                    fill_random_bytes(rng, b[i].qs, sizeof(b[i].qs));
                    fill_random_bytes(rng, b[i].qh, sizeof(b[i].qh));
                    fill_random_bytes(rng, b[i].signs, sizeof(b[i].signs));
                    fill_random_bytes(rng, b[i].scales, sizeof(b[i].scales));
                }
                break;
            }
            case q4::GGMLType::IQ4_XS: {
                const int nb = cols / 256;
                auto* b = reinterpret_cast<q4::BlockIQ4_XS*>(row);
                for (int i = 0; i < nb; ++i) {
                    b[i].d = fp32_to_fp16_round(rng.next_uniform(0.0001f, 0.0005f) * scale);
                    b[i].scales_h = static_cast<uint16_t>(rng.next_u32() & 0xFFFFu);
                    fill_random_bytes(rng, b[i].scales_l, sizeof(b[i].scales_l));
                    fill_random_bytes(rng, b[i].qs, sizeof(b[i].qs));
                }
                break;
            }
            default:
                break;
        }
    }
    return buf;
}

std::vector<float> make_random_vec(int n, uint64_t seed, float scale = 1.0f) {
    Rng rng(seed);
    std::vector<float> v(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        v[static_cast<size_t>(i)] = rng.next_uniform(-scale, scale);
    }
    return v;
}

float silu_ref(float x) {
    if (x < -88.0f) {
        return 0.0f;
    }
    const double dx = static_cast<double>(x);
    return static_cast<float>(dx / (1.0 + std::exp(-dx)));
}

float sigmoid_ref(float x) {
    if (x < -88.0f) {
        return 0.0f;
    }
    if (x > 88.0f) {
        return 1.0f;
    }
    const double dx = static_cast<double>(x);
    return static_cast<float>(1.0 / (1.0 + std::exp(-dx)));
}

void scalar_expert_add(q4::GGMLType t_gate, const void* gate,
                       q4::GGMLType t_up, const void* up,
                       q4::GGMLType t_down, const void* down,
                       const float* h_in, int D, int ff,
                       float weight, float* out_accum) {
    const size_t rb_g = q4::row_bytes(t_gate, D);
    const size_t rb_u = q4::row_bytes(t_up, D);
    const size_t rb_d = q4::row_bytes(t_down, ff);
    const auto* pg = static_cast<const uint8_t*>(gate);
    const auto* pu = static_cast<const uint8_t*>(up);
    const auto* pd = static_cast<const uint8_t*>(down);

    std::vector<float> hidden(static_cast<size_t>(ff), 0.0f);
    for (int r = 0; r < ff; ++r) {
        const float g = q4::cpu::dot_row_scalar(t_gate, pg + static_cast<size_t>(r) * rb_g, h_in, D);
        const float u = q4::cpu::dot_row_scalar(t_up, pu + static_cast<size_t>(r) * rb_u, h_in, D);
        hidden[static_cast<size_t>(r)] = silu_ref(g) * u;
    }
    for (int r = 0; r < D; ++r) {
        const float d = q4::cpu::dot_row_scalar(t_down, pd + static_cast<size_t>(r) * rb_d, hidden.data(), ff);
        out_accum[r] += weight * d;
    }
}

void scalar_shared_expert(const float* h_in, const float* gate_inp_shexp,
                          q4::GGMLType t_sh, const void* gate, const void* up, const void* down,
                          int D, int ff_sh, float* out) {
    double dot = 0.0;
    for (int i = 0; i < D; ++i) {
        dot += static_cast<double>(gate_inp_shexp[i]) * static_cast<double>(h_in[i]);
    }
    const float g = sigmoid_ref(static_cast<float>(dot));
    std::fill(out, out + D, 0.0f);
    scalar_expert_add(t_sh, gate, t_sh, up, t_sh, down, h_in, D, ff_sh, g, out);
}

void scalar_router_top8(const float* h_in, const float* gate_inp_f32,
                        int D, int n_experts, int top_k,
                        uint16_t* out_ids, float* out_weights) {
    std::vector<double> logits(static_cast<size_t>(n_experts), 0.0);
    double max_l = -1e300;
    for (int e = 0; e < n_experts; ++e) {
        const float* row = gate_inp_f32 + static_cast<size_t>(e) * static_cast<size_t>(D);
        double sum = 0.0;
        for (int i = 0; i < D; ++i) {
            sum += static_cast<double>(row[i]) * static_cast<double>(h_in[i]);
        }
        logits[static_cast<size_t>(e)] = sum;
        max_l = std::max(max_l, sum);
    }
    std::vector<double> probs(static_cast<size_t>(n_experts), 0.0);
    double sum_exp = 0.0;
    for (int e = 0; e < n_experts; ++e) {
        probs[static_cast<size_t>(e)] = std::exp(logits[static_cast<size_t>(e)] - max_l);
        sum_exp += probs[static_cast<size_t>(e)];
    }
    for (int e = 0; e < n_experts; ++e) {
        probs[static_cast<size_t>(e)] /= sum_exp;
    }

    std::vector<int> order(static_cast<size_t>(n_experts));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (probs[static_cast<size_t>(a)] != probs[static_cast<size_t>(b)]) {
            return probs[static_cast<size_t>(a)] > probs[static_cast<size_t>(b)];
        }
        return a < b;
    });

    const int eff_k = std::min(top_k, n_experts);
    double top_sum = 0.0;
    for (int k = 0; k < eff_k; ++k) {
        top_sum += probs[static_cast<size_t>(order[static_cast<size_t>(k)])];
    }
    for (int k = 0; k < top_k; ++k) {
        if (k < eff_k) {
            const int id = order[static_cast<size_t>(k)];
            out_ids[k] = static_cast<uint16_t>(id);
            out_weights[k] = static_cast<float>(probs[static_cast<size_t>(id)] / top_sum);
        } else {
            out_ids[k] = 0;
            out_weights[k] = 0.0f;
        }
    }
}

void verify_parity(const std::vector<float>& got, const std::vector<float>& ref,
                   float max_abs_tol, float min_cos_sim, const char* label) {
    Q4_EXPECT_EQ(got.size(), ref.size());
    float max_abs = 0.0f;
    double dot = 0.0;
    double n_got = 0.0;
    double n_ref = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        Q4_EXPECT_TRUE(std::isfinite(got[i]));
        const float diff = std::fabs(got[i] - ref[i]);
        if (diff > max_abs) {
            max_abs = diff;
        }
        dot += static_cast<double>(got[i]) * static_cast<double>(ref[i]);
        n_got += static_cast<double>(got[i]) * static_cast<double>(got[i]);
        n_ref += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    const double denom = std::sqrt(n_got) * std::sqrt(n_ref);
    const double cos_sim = (denom > 0.0) ? (dot / denom) : 1.0;
    if (max_abs > max_abs_tol || cos_sim < static_cast<double>(min_cos_sim)) {
        std::fprintf(stderr, "  [%s] max_abs=%.6f (tol=%.6f), cos=%.7f (min=%.7f)\n",
                     label, max_abs, max_abs_tol, cos_sim, min_cos_sim);
    }
    Q4_EXPECT_TRUE(max_abs < max_abs_tol);
    Q4_EXPECT_TRUE(cos_sim > static_cast<double>(min_cos_sim));
}

class GgufBuilder {
public:
    void write_bytes(const void* data, size_t n) {
        const auto* p = static_cast<const uint8_t*>(data);
        buf_.insert(buf_.end(), p, p + n);
    }

    template <typename T>
    void write_val(T v) {
        write_bytes(&v, sizeof(T));
    }

    void write_str(const std::string& s) {
        write_val<uint64_t>(static_cast<uint64_t>(s.size()));
        if (!s.empty()) {
            write_bytes(s.data(), s.size());
        }
    }

    void write_header(uint32_t version, uint64_t n_tensors, uint64_t n_kvs) {
        write_bytes("GGUF", 4);
        write_val<uint32_t>(version);
        write_val<uint64_t>(n_tensors);
        write_val<uint64_t>(n_kvs);
    }

    void write_kv_u32(const std::string& k, uint32_t v) {
        write_str(k);
        write_val<uint32_t>(4);
        write_val<uint32_t>(v);
    }

    void write_kv_f32(const std::string& k, float v) {
        write_str(k);
        write_val<uint32_t>(6);
        write_val<float>(v);
    }

    void write_kv_str(const std::string& k, const std::string& v) {
        write_str(k);
        write_val<uint32_t>(8);
        write_str(v);
    }

    void write_kv_i32_array(const std::string& k, const std::vector<int32_t>& vals) {
        write_str(k);
        write_val<uint32_t>(9);
        write_val<uint32_t>(5);
        write_val<uint64_t>(vals.size());
        for (int32_t v : vals) write_val<int32_t>(v);
    }

    void write_kv_u64_array(const std::string& k, const std::vector<uint64_t>& vals) {
        write_str(k);
        write_val<uint32_t>(9);
        write_val<uint32_t>(10);
        write_val<uint64_t>(vals.size());
        for (uint64_t v : vals) write_val<uint64_t>(v);
    }

    void write_kv_bool_array(const std::string& k, const std::vector<bool>& vals) {
        write_str(k);
        write_val<uint32_t>(9);
        write_val<uint32_t>(7);
        write_val<uint64_t>(vals.size());
        for (bool v : vals) write_val<uint8_t>(v ? 1u : 0u);
    }

    void write_kv_str_array(const std::string& k, const std::vector<std::string>& vals) {
        write_str(k);
        write_val<uint32_t>(9);
        write_val<uint32_t>(8);
        write_val<uint64_t>(vals.size());
        for (const auto& s : vals) write_str(s);
    }

    void write_tensor_info(const std::string& name, const std::vector<uint64_t>& dims,
                           uint32_t ggml_type, uint64_t rel_offset) {
        write_str(name);
        write_val<uint32_t>(static_cast<uint32_t>(dims.size()));
        for (uint64_t d : dims) write_val<uint64_t>(d);
        write_val<uint32_t>(ggml_type);
        write_val<uint64_t>(rel_offset);
    }

    void pad_to(uint64_t alignment) {
        const size_t rem = buf_.size() % static_cast<size_t>(alignment);
        if (rem != 0) {
            buf_.resize(buf_.size() + (static_cast<size_t>(alignment) - rem), 0);
        }
    }

    const std::vector<uint8_t>& bytes() const { return buf_; }

private:
    std::vector<uint8_t> buf_;
};

struct TensorSpec {
    std::string name;
    std::vector<uint64_t> dims;
    q4::GGMLType type;
    uint64_t rel_offset = 0;
    uint64_t n_bytes = 0;
};

uint64_t compute_tensor_bytes(q4::GGMLType t, const std::vector<uint64_t>& dims) {
    uint64_t nb = q4::row_bytes(t, static_cast<int64_t>(dims[0]));
    for (size_t i = 1; i < dims.size(); ++i) {
        nb *= dims[i];
    }
    return nb;
}

bool write_at(HANDLE h, uint64_t offset, const void* data, size_t n_bytes) {
    LARGE_INTEGER li{};
    li.QuadPart = static_cast<LONGLONG>(offset);
    if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN)) {
        return false;
    }
    size_t done = 0;
    const auto* p = static_cast<const uint8_t*>(data);
    while (done < n_bytes) {
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(n_bytes - done, 1u << 20));
        DWORD written = 0;
        if (!WriteFile(h, p + done, chunk, &written, nullptr) || written != chunk) {
            return false;
        }
        done += written;
    }
    return true;
}

struct MockMoeData {
    q4::GGMLType t_gate = q4::GGMLType::IQ3_S;
    q4::GGMLType t_up = q4::GGMLType::IQ4_XS;
    q4::GGMLType t_down = q4::GGMLType::Q4_K;
    q4::GGMLType t_shared = q4::GGMLType::Q8_0;

    std::vector<float> gate_inp;          // [16, 2048]
    std::vector<float> gate_inp_shexp;    // [2048]
    std::vector<uint8_t> sh_gate;
    std::vector<uint8_t> sh_up;
    std::vector<uint8_t> sh_down;
    std::vector<uint8_t> exp_gate;        // [16 experts]
    std::vector<uint8_t> exp_up;          // [16 experts]
    std::vector<uint8_t> exp_down;        // [16 experts]
    size_t gate_exp_bytes = 0;
    size_t up_exp_bytes = 0;
    size_t down_exp_bytes = 0;
};

MockMoeData build_mock_1layer_gguf(const std::filesystem::path& path,
                                   q4::GGMLType t_gate,
                                   q4::GGMLType t_up,
                                   q4::GGMLType t_down,
                                   q4::GGMLType t_shared,
                                   uint64_t seed,
                                   const std::vector<float>* override_gate_inp = nullptr) {
    MockMoeData data;
    data.t_gate = t_gate;
    data.t_up = t_up;
    data.t_down = t_down;
    data.t_shared = t_shared;

    const uint64_t dim = kDim;
    const uint64_t hc = 4;
    const uint64_t hc_lr = 256;
    const uint64_t n_head = 16;
    const uint64_t n_kv = 2;
    const uint64_t head_dim = 256;
    const uint64_t n_rot = 64;
    const uint64_t idx_heads = 4;
    const uint64_t idx_dim = 128;
    const uint64_t ple_dim = 128;
    const uint64_t ple_rows = 32;
    const uint64_t vocab = 64;

    // Place the MoE tensors first, then dummy global/attention/PLE tensors (sparse zeros).
    std::vector<TensorSpec> specs = {
        {"blk.0.ffn_gate_inp.weight", {dim, kNumExperts}, q4::GGMLType::F32},
        {"blk.0.ffn_gate_exps.weight", {dim, kFfExp, kNumExperts}, t_gate},
        {"blk.0.ffn_up_exps.weight", {dim, kFfExp, kNumExperts}, t_up},
        {"blk.0.ffn_down_exps.weight", {kFfExp, dim, kNumExperts}, t_down},
        {"blk.0.ffn_gate_inp_shexp.weight", {dim}, q4::GGMLType::F32},
        {"blk.0.ffn_gate_shexp.weight", {dim, kFfSh}, t_shared},
        {"blk.0.ffn_up_shexp.weight", {dim, kFfSh}, t_shared},
        {"blk.0.ffn_down_shexp.weight", {kFfSh, dim}, t_shared},

        {"token_embd.weight", {dim, vocab}, q4::GGMLType::Q8_0},
        {"output.weight", {dim, vocab}, q4::GGMLType::Q8_0},
        {"output_hc_norm.weight", {hc * dim}, q4::GGMLType::F32},
        {"output_hc_down.weight", {hc * dim, hc_lr}, q4::GGMLType::Q8_0},
        {"output_hc_up.weight", {hc_lr, hc * dim}, q4::GGMLType::Q8_0},
        {"per_layer_token_embd.weight", {ple_dim, ple_rows}, q4::GGMLType::Q4_0},
        {"blk.0.hc_attn_norm.weight", {hc * dim}, q4::GGMLType::F32},
        {"blk.0.hc_attn_down_inject.weight", {hc * dim, hc_lr + hc}, q4::GGMLType::Q8_0},
        {"blk.0.hc_attn_up.weight", {hc_lr, hc * dim}, q4::GGMLType::Q8_0},
        {"blk.0.hc_ffn_norm.weight", {hc * dim}, q4::GGMLType::F32},
        {"blk.0.hc_ffn_down_inject.weight", {hc * dim, hc_lr + hc}, q4::GGMLType::Q8_0},
        {"blk.0.hc_ffn_up.weight", {hc_lr, hc * dim}, q4::GGMLType::Q8_0},
        {"blk.0.attn_q.weight", {dim, 2 * n_head * head_dim}, q4::GGMLType::Q8_0},
        {"blk.0.attn_k.weight", {dim, n_kv * head_dim}, q4::GGMLType::Q8_0},
        {"blk.0.attn_v.weight", {dim, n_kv * head_dim}, q4::GGMLType::Q8_0},
        {"blk.0.attn_output.weight", {n_head * head_dim, dim}, q4::GGMLType::Q8_0},
        {"blk.0.attn_q_norm.weight", {head_dim}, q4::GGMLType::F32},
        {"blk.0.attn_k_norm.weight", {head_dim}, q4::GGMLType::F32},
        {"blk.0.indexer.q_proj.weight", {dim, idx_heads * idx_dim}, q4::GGMLType::BF16},
        {"blk.0.indexer.k_proj.weight", {dim, idx_dim}, q4::GGMLType::BF16},
        {"blk.0.indexer.q_norm.weight", {idx_dim}, q4::GGMLType::F32},
        {"blk.0.indexer.k_norm.weight", {idx_dim}, q4::GGMLType::F32},
        {"blk.0.ple_key.weight", {dim, hc * dim}, q4::GGMLType::Q8_0},
        {"blk.0.ple_value.weight", {dim, dim}, q4::GGMLType::Q8_0},
        {"blk.0.ple_conv1d.weight", {4, hc * dim}, q4::GGMLType::BF16},
        {"blk.0.ple_norm_key.weight", {hc * dim}, q4::GGMLType::F32},
        {"blk.0.ple_norm_query.weight", {hc * dim}, q4::GGMLType::F32},
        {"blk.0.ple_norm_conv.weight", {hc * dim}, q4::GGMLType::F32},
    };

    std::vector<uint64_t> ple_off(16);
    std::vector<uint64_t> ple_voc(16, 2);
    for (size_t i = 0; i < 16; ++i) ple_off[i] = i * 2;
    std::vector<std::string> tokens(vocab);
    for (size_t i = 0; i < vocab; ++i) tokens[i] = "t" + std::to_string(i);

    GgufBuilder b;
    b.write_header(3, specs.size(), 40);
    b.write_kv_str("general.architecture", "qwen4exp");
    b.write_kv_u32("qwen4exp.block_count", 1);
    b.write_kv_u32("qwen4exp.context_length", 4096);
    b.write_kv_u32("qwen4exp.embedding_length", kDim);
    b.write_kv_u32("qwen4exp.attention.head_count", static_cast<uint32_t>(n_head));
    b.write_kv_u32("qwen4exp.attention.head_count_kv", static_cast<uint32_t>(n_kv));
    b.write_kv_f32("qwen4exp.rope.freq_base", 1e7f);
    b.write_kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    b.write_kv_u32("qwen4exp.expert_count", kNumExperts);
    b.write_kv_u32("qwen4exp.expert_used_count", kTopK);
    b.write_kv_u32("qwen4exp.attention.key_length", static_cast<uint32_t>(head_dim));
    b.write_kv_u32("qwen4exp.attention.value_length", static_cast<uint32_t>(head_dim));
    b.write_kv_u32("qwen4exp.expert_feed_forward_length", kFfExp);
    b.write_kv_u32("qwen4exp.expert_shared_feed_forward_length", kFfSh);
    b.write_kv_u32("qwen4exp.nextn_predict_layers", 0);
    b.write_kv_u32("qwen4exp.ssm.conv_kernel", 4);
    b.write_kv_u32("qwen4exp.ssm.state_size", 128);
    b.write_kv_u32("qwen4exp.ssm.group_count", 16);
    b.write_kv_u32("qwen4exp.ssm.time_step_rank", 32);
    b.write_kv_u32("qwen4exp.ssm.inner_size", 4096);
    b.write_kv_bool_array("qwen4exp.attention.recurrent_layers", {false});
    b.write_kv_u32("qwen4exp.full_attention_interval", 4);
    b.write_kv_u32("qwen4exp.rope.dimension_count", static_cast<uint32_t>(n_rot));
    b.write_kv_u32("qwen4exp.hyper_connection.count", static_cast<uint32_t>(hc));
    b.write_kv_u32("qwen4exp.hyper_connection.low_rank", static_cast<uint32_t>(hc_lr));
    b.write_kv_u32("qwen4exp.attention.indexer.head_count", static_cast<uint32_t>(idx_heads));
    b.write_kv_u32("qwen4exp.attention.indexer.key_length", static_cast<uint32_t>(idx_dim));
    b.write_kv_u32("qwen4exp.attention.indexer.top_k", 2048);
    b.write_kv_i32_array("qwen4exp.attention.compress_ratios", {4});
    b.write_kv_i32_array("qwen4exp.ple.layers", {0});
    b.write_kv_u32("qwen4exp.ple.ngram_size", 3);
    b.write_kv_u32("qwen4exp.ple.heads_per_ngram", 8);
    b.write_kv_u32("qwen4exp.ple.conv_kernel", 4);
    b.write_kv_u32("qwen4exp.ple.eos_token_id", 2);
    b.write_kv_u32("qwen4exp.ple.image_token_id", 3);
    b.write_kv_u32("qwen4exp.embedding_length_per_layer_input", static_cast<uint32_t>(ple_dim));
    b.write_kv_u64_array("qwen4exp.ple.layer_multipliers", {11ULL, 22ULL, 33ULL});
    b.write_kv_u64_array("qwen4exp.ple.head_offsets", ple_off);
    b.write_kv_u64_array("qwen4exp.ple.head_vocab_sizes", ple_voc);
    b.write_kv_str_array("tokenizer.ggml.tokens", tokens);

    uint64_t cur_off = 0;
    for (auto& s : specs) {
        s.n_bytes = compute_tensor_bytes(s.type, s.dims);
        s.rel_offset = cur_off;
        b.write_tensor_info(s.name, s.dims, static_cast<uint32_t>(s.type), cur_off);
        cur_off += ((s.n_bytes + 31ULL) & ~31ULL);
    }
    b.pad_to(32);

    const uint64_t data_start = static_cast<uint64_t>(b.bytes().size());
    const uint64_t total_size = data_start + cur_off;

    if (override_gate_inp != nullptr) {
        data.gate_inp = *override_gate_inp;
    } else {
        data.gate_inp = make_random_vec(kNumExperts * kDim, seed + 1, 0.08f);
    }
    data.gate_inp_shexp = make_random_vec(kDim, seed + 2, 0.08f);
    data.sh_gate = make_random_matrix(t_shared, kFfSh, kDim, seed + 3, 0.25f);
    data.sh_up = make_random_matrix(t_shared, kFfSh, kDim, seed + 4, 0.25f);
    data.sh_down = make_random_matrix(t_shared, kDim, kFfSh, seed + 5, 0.25f);

    data.gate_exp_bytes = q4::row_bytes(t_gate, kDim) * kFfExp;
    data.up_exp_bytes = q4::row_bytes(t_up, kDim) * kFfExp;
    data.down_exp_bytes = q4::row_bytes(t_down, kFfExp) * kDim;
    data.exp_gate = make_random_matrix(t_gate, kNumExperts * kFfExp, kDim, seed + 6, 0.25f);
    data.exp_up = make_random_matrix(t_up, kNumExperts * kFfExp, kDim, seed + 7, 0.25f);
    data.exp_down = make_random_matrix(t_down, kNumExperts * kDim, kFfExp, seed + 8, 0.25f);

    HANDLE h = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    Q4_EXPECT_TRUE(h != INVALID_HANDLE_VALUE);
    if (h != INVALID_HANDLE_VALUE) {
        DWORD bytes_ret = 0;
        DeviceIoControl(h, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &bytes_ret, nullptr);
        Q4_EXPECT_TRUE(write_at(h, 0, b.bytes().data(), b.bytes().size()));
        Q4_EXPECT_TRUE(write_at(h, data_start + specs[0].rel_offset, data.gate_inp.data(),
                                data.gate_inp.size() * sizeof(float)));
        Q4_EXPECT_TRUE(write_at(h, data_start + specs[1].rel_offset, data.exp_gate.data(), data.exp_gate.size()));
        Q4_EXPECT_TRUE(write_at(h, data_start + specs[2].rel_offset, data.exp_up.data(), data.exp_up.size()));
        Q4_EXPECT_TRUE(write_at(h, data_start + specs[3].rel_offset, data.exp_down.data(), data.exp_down.size()));
        Q4_EXPECT_TRUE(write_at(h, data_start + specs[4].rel_offset, data.gate_inp_shexp.data(),
                                data.gate_inp_shexp.size() * sizeof(float)));
        Q4_EXPECT_TRUE(write_at(h, data_start + specs[5].rel_offset, data.sh_gate.data(), data.sh_gate.size()));
        Q4_EXPECT_TRUE(write_at(h, data_start + specs[6].rel_offset, data.sh_up.data(), data.sh_up.size()));
        Q4_EXPECT_TRUE(write_at(h, data_start + specs[7].rel_offset, data.sh_down.data(), data.sh_down.size()));

        LARGE_INTEGER li{};
        li.QuadPart = static_cast<LONGLONG>(total_size);
        Q4_EXPECT_TRUE(SetFilePointerEx(h, li, nullptr, FILE_BEGIN) != 0);
        Q4_EXPECT_TRUE(SetEndOfFile(h) != 0);
        CloseHandle(h);
    }

    return data;
}

void run_hybrid_decode_parity_test(q4::GGMLType t_gate,
                                   q4::GGMLType t_up,
                                   q4::GGMLType t_down,
                                   q4::GGMLType t_shared,
                                   const wchar_t* tmp_name,
                                   uint64_t seed,
                                   const char* label) {
    TempFileGuard tmp(tmp_name);

    // Deterministic h_in with h_in[0] = 1.0f so we can engineer exact top-8 routing.
    std::vector<float> h_in = make_random_vec(kDim, seed + 100, 0.5f);
    h_in[0] = 1.0f;

    // Target top-8 IDs: {2, 5, 7, 1, 9, 12, 4, 15} with descending logits.
    std::vector<float> gate_inp = make_random_vec(kNumExperts * kDim, seed + 101, 0.05f);
    const uint16_t target_top8[8] = {2, 5, 7, 1, 9, 12, 4, 15};
    std::vector<float> target_logits(kNumExperts, -2.0f);
    for (int k = 0; k < 8; ++k) {
        target_logits[target_top8[k]] = 3.0f - 0.25f * static_cast<float>(k);
    }
    for (int e = 0; e < kNumExperts; ++e) {
        double cur = 0.0;
        for (int i = 0; i < kDim; ++i) {
            cur += static_cast<double>(gate_inp[static_cast<size_t>(e) * kDim + i]) *
                   static_cast<double>(h_in[i]);
        }
        gate_inp[static_cast<size_t>(e) * kDim + 0] += static_cast<float>(target_logits[e] - cur);
    }

    const MockMoeData data = build_mock_1layer_gguf(
        tmp.path, t_gate, t_up, t_down, t_shared, seed, &gate_inp);

    q4::GGUFReader reader;
    Q4_EXPECT_TRUE(reader.open(tmp.path.wstring()).is_ok());
    q4::Qwen4Config cfg;
    Q4_EXPECT_TRUE(q4::parse_qwen4_config(reader, cfg).is_ok());
    q4::NvmeStore store;
    Q4_EXPECT_TRUE(store.open(tmp.path.wstring(), true).is_ok());

    const size_t raw_slot =
        data.gate_exp_bytes + 256 + data.up_exp_bytes + 256 + data.down_exp_bytes + 4096;

    // 3 Tier-1 VRAM slots, 6 Tier-2 RAM slots.
    q4::ExpertCache cache;
    Q4_EXPECT_TRUE(cache.init(reader, cfg, &store, 3 * raw_slot, 6 * raw_slot).is_ok());
    Q4_EXPECT_EQ(cache.vram_slot_count(), 3u);
    Q4_EXPECT_EQ(cache.ram_slot_count(), 6u);

    q4::cuda::CudaContext ctx;
    Q4_EXPECT_TRUE(ctx.init(16ULL * 1024ULL * 1024ULL).is_ok());

    // Pre-warm {2, 5, 7} -> Tier-1 VRAM, and {1, 9, 12} -> Tier-2 RAM, leaving {4, 15} cold on NVMe.
    {
        const uint16_t vram_warm[3] = {2, 5, 7};
        q4::ExpertView vv[3];
        for (int iter = 0; iter < 2; ++iter) {
            Q4_EXPECT_TRUE(cache.fetch_ram_batch(0, vram_warm, 3, vv).is_ok());
            cache.release_ram_batch(0, vram_warm, 3);
        }
        cache.maybe_promote_to_vram(ctx.copy_stream, 3);
        Q4_EXPECT_EQ(cudaStreamSynchronize(ctx.copy_stream), cudaSuccess);

        const uint16_t ram_warm[3] = {1, 9, 12};
        q4::ExpertView rv[3];
        Q4_EXPECT_TRUE(cache.fetch_ram_batch(0, ram_warm, 3, rv).is_ok());
        cache.release_ram_batch(0, ram_warm, 3);
    }

    DeviceBuffer d_h, d_gate_inp, d_ids, d_weights;
    DeviceBuffer d_gate_inp_shexp, d_sh_gate, d_sh_up, d_sh_down;
    DeviceBuffer d_out, d_cpu_upload, d_scratch;
    Q4_EXPECT_TRUE(d_h.alloc(kDim * sizeof(float)));
    Q4_EXPECT_TRUE(d_gate_inp.alloc(data.gate_inp.size() * sizeof(float)));
    Q4_EXPECT_TRUE(d_ids.alloc(kTopK * sizeof(uint16_t)));
    Q4_EXPECT_TRUE(d_weights.alloc(kTopK * sizeof(float)));
    Q4_EXPECT_TRUE(d_gate_inp_shexp.alloc(data.gate_inp_shexp.size() * sizeof(float)));
    Q4_EXPECT_TRUE(d_sh_gate.alloc(data.sh_gate.size()));
    Q4_EXPECT_TRUE(d_sh_up.alloc(data.sh_up.size()));
    Q4_EXPECT_TRUE(d_sh_down.alloc(data.sh_down.size()));
    Q4_EXPECT_TRUE(d_out.alloc(kDim * sizeof(float)));
    Q4_EXPECT_TRUE(d_cpu_upload.alloc(kDim * sizeof(float)));
    Q4_EXPECT_TRUE(d_scratch.alloc(2 * std::max(kFfExp, kFfSh) * sizeof(float)));

    Q4_EXPECT_EQ(cudaMemcpy(d_h.ptr, h_in.data(), kDim * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
    Q4_EXPECT_EQ(cudaMemcpy(d_gate_inp.ptr, data.gate_inp.data(),
                            data.gate_inp.size() * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
    Q4_EXPECT_EQ(cudaMemcpy(d_gate_inp_shexp.ptr, data.gate_inp_shexp.data(),
                            data.gate_inp_shexp.size() * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
    Q4_EXPECT_EQ(cudaMemcpy(d_sh_gate.ptr, data.sh_gate.data(), data.sh_gate.size(), cudaMemcpyHostToDevice), cudaSuccess);
    Q4_EXPECT_EQ(cudaMemcpy(d_sh_up.ptr, data.sh_up.data(), data.sh_up.size(), cudaMemcpyHostToDevice), cudaSuccess);
    Q4_EXPECT_EQ(cudaMemcpy(d_sh_down.ptr, data.sh_down.data(), data.sh_down.size(), cudaMemcpyHostToDevice), cudaSuccess);

    q4::ThreadPool pool(8);
    q4::Profiler prof;

    // 1. GPU router top-8 + async copy to pinned mailbox
    q4::cuda::moe_router_top8(d_h.as<float>(), d_gate_inp.as<float>(),
                              d_ids.as<uint16_t>(), d_weights.as<float>(),
                              1, kNumExperts, kTopK, ctx.compute_stream);

    auto* mail = static_cast<q4::RoutingResult*>(ctx.pinned_mailbox);
    Q4_EXPECT_EQ(cudaMemcpyAsync(mail->expert_ids, d_ids.ptr, kTopK * sizeof(uint16_t),
                                 cudaMemcpyDeviceToHost, ctx.compute_stream), cudaSuccess);
    Q4_EXPECT_EQ(cudaMemcpyAsync(mail->weights, d_weights.ptr, kTopK * sizeof(float),
                                 cudaMemcpyDeviceToHost, ctx.compute_stream), cudaSuccess);
    Q4_EXPECT_EQ(cudaEventRecord(ctx.router_done_event, ctx.compute_stream), cudaSuccess);

    // 2. GPU immediately starts shared expert without waiting for CPU
    q4::cuda::moe_shared_expert(d_h.as<float>(), d_gate_inp_shexp.as<float>(),
                                t_shared, d_sh_gate.ptr, d_sh_up.ptr, d_sh_down.ptr,
                                d_out.as<float>(), d_scratch.as<float>(),
                                1, kDim, kFfSh, ctx.compute_stream);

    // 3. CPU waits for router_done_event and partitions top-8 into VRAM hits vs CPU misses
    Q4_EXPECT_EQ(cudaEventSynchronize(ctx.router_done_event), cudaSuccess);

    float w_sum = 0.0f;
    for (int k = 0; k < kTopK; ++k) {
        Q4_EXPECT_EQ(mail->expert_ids[k], target_top8[k]);
        w_sum += mail->weights[k];
    }
    Q4_EXPECT_NEAR(w_sum, 1.0f, 1e-5f);

    q4::ExpertView vram_views[8];
    float vram_weights[8] = {};
    int vram_count = 0;

    uint16_t miss_ids[8] = {};
    float miss_weights[8] = {};
    int miss_count = 0;

    for (int k = 0; k < kTopK; ++k) {
        const uint16_t eid = mail->expert_ids[k];
        const float w = mail->weights[k];
        q4::ExpertView ev;
        if (cache.get_vram_expert(0, eid, ev)) {
            vram_views[vram_count] = ev;
            vram_weights[vram_count] = w;
            ++vram_count;
            prof.record_expert_access(1);
        } else {
            miss_ids[miss_count] = eid;
            miss_weights[miss_count] = w;
            ++miss_count;
        }
    }

    Q4_EXPECT_EQ(vram_count, 3);
    Q4_EXPECT_EQ(miss_count, 5);

    // 4. Non-blocking Tier-1 GPU launch + concurrent CPU Tier-2/Tier-3 execution
    q4::cuda::moe_vram_experts_add(d_h.as<float>(), vram_views, vram_weights, vram_count,
                                   d_out.as<float>(), d_scratch.as<float>(),
                                   kDim, kFfExp, ctx.compute_stream);

    std::vector<float> h_cpu_accum(kDim, 0.0f);
    Q4_EXPECT_TRUE(q4::cpu::moe_run_cpu_experts(
        0, h_in.data(), miss_ids, miss_weights, miss_count,
        cache, pool, &prof, h_cpu_accum.data(), kDim, kFfExp).is_ok());

    Q4_EXPECT_EQ(prof.tier_hits(1), 3ULL);
    Q4_EXPECT_EQ(prof.tier_hits(2), 3ULL);
    Q4_EXPECT_EQ(prof.tier_hits(3), 2ULL);

    // 5. Upload CPU accumulator and merge into GPU d_out
    float* h_stage = reinterpret_cast<float*>(static_cast<uint8_t*>(ctx.pinned_mailbox) + 4096);
    std::memcpy(h_stage, h_cpu_accum.data(), kDim * sizeof(float));
    Q4_EXPECT_EQ(cudaMemcpyAsync(d_cpu_upload.ptr, h_stage, kDim * sizeof(float),
                                 cudaMemcpyHostToDevice, ctx.compute_stream), cudaSuccess);
    q4::cuda::vec_add_f32(d_out.as<float>(), d_cpu_upload.as<float>(), kDim, ctx.compute_stream);
    Q4_EXPECT_EQ(cudaStreamSynchronize(ctx.compute_stream), cudaSuccess);

    std::vector<float> got(kDim, 0.0f);
    Q4_EXPECT_EQ(cudaMemcpy(got.data(), d_out.ptr, kDim * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);

    // 6. Pure scalar reference over shared expert + all 8 routed experts
    std::vector<float> ref(kDim, 0.0f);
    scalar_shared_expert(h_in.data(), data.gate_inp_shexp.data(), t_shared,
                         data.sh_gate.data(), data.sh_up.data(), data.sh_down.data(),
                         kDim, kFfSh, ref.data());
    uint16_t ref_ids[kTopK] = {};
    float ref_weights[kTopK] = {};
    scalar_router_top8(h_in.data(), data.gate_inp.data(), kDim, kNumExperts, kTopK, ref_ids, ref_weights);
    for (int k = 0; k < kTopK; ++k) {
        Q4_EXPECT_EQ(ref_ids[k], mail->expert_ids[k]);
        Q4_EXPECT_NEAR(mail->weights[k], ref_weights[k], 1e-5f);
        const uint16_t eid = ref_ids[k];
        scalar_expert_add(t_gate, data.exp_gate.data() + static_cast<size_t>(eid) * data.gate_exp_bytes,
                          t_up,   data.exp_up.data() + static_cast<size_t>(eid) * data.up_exp_bytes,
                          t_down, data.exp_down.data() + static_cast<size_t>(eid) * data.down_exp_bytes,
                          h_in.data(), kDim, kFfExp, ref_weights[k], ref.data());
    }

    verify_parity(got, ref, 1e-3f, 0.99999f, label);
}

} // namespace

Q4_TEST(router_top8_softmax_and_renorm) {
    Q4_EXPECT_TRUE(q4::cuda::init_device_tables().is_ok());

    for (int n_exp : {16, 256}) {
        const int n_tokens = (n_exp == 16) ? 2 : 5;
        const std::vector<float> h_in = make_random_vec(n_tokens * kDim, 1001ULL + n_exp, 0.7f);
        const std::vector<float> gate_inp = make_random_vec(n_exp * kDim, 2002ULL + n_exp, 0.25f);

        DeviceBuffer d_h, d_gate, d_ids, d_w;
        Q4_EXPECT_TRUE(d_h.alloc(h_in.size() * sizeof(float)));
        Q4_EXPECT_TRUE(d_gate.alloc(gate_inp.size() * sizeof(float)));
        Q4_EXPECT_TRUE(d_ids.alloc(static_cast<size_t>(n_tokens) * kTopK * sizeof(uint16_t)));
        Q4_EXPECT_TRUE(d_w.alloc(static_cast<size_t>(n_tokens) * kTopK * sizeof(float)));

        Q4_EXPECT_EQ(cudaMemcpy(d_h.ptr, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
        Q4_EXPECT_EQ(cudaMemcpy(d_gate.ptr, gate_inp.data(), gate_inp.size() * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);

        q4::cuda::moe_router_top8(d_h.as<float>(), d_gate.as<float>(),
                                  d_ids.as<uint16_t>(), d_w.as<float>(),
                                  n_tokens, n_exp, kTopK, nullptr);
        Q4_EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<uint16_t> got_ids(static_cast<size_t>(n_tokens) * kTopK);
        std::vector<float> got_w(static_cast<size_t>(n_tokens) * kTopK);
        Q4_EXPECT_EQ(cudaMemcpy(got_ids.data(), d_ids.ptr, got_ids.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), cudaSuccess);
        Q4_EXPECT_EQ(cudaMemcpy(got_w.data(), d_w.ptr, got_w.size() * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);

        for (int t = 0; t < n_tokens; ++t) {
            uint16_t ref_ids[kTopK] = {};
            float ref_w[kTopK] = {};
            scalar_router_top8(h_in.data() + static_cast<size_t>(t) * kDim,
                               gate_inp.data(), kDim, n_exp, kTopK, ref_ids, ref_w);
            float wsum = 0.0f;
            std::unordered_set<uint16_t> seen;
            for (int k = 0; k < kTopK; ++k) {
                const uint16_t id = got_ids[static_cast<size_t>(t) * kTopK + k];
                const float w = got_w[static_cast<size_t>(t) * kTopK + k];
                Q4_EXPECT_TRUE(id < static_cast<uint16_t>(n_exp));
                Q4_EXPECT_TRUE(seen.insert(id).second);
                Q4_EXPECT_EQ(id, ref_ids[k]);
                Q4_EXPECT_NEAR(w, ref_w[k], 1e-5f);
                wsum += w;
            }
            Q4_EXPECT_NEAR(wsum, 1.0f, 1e-5f);
        }
    }
}

Q4_TEST(shared_expert_all_formats_parity) {
    Q4_EXPECT_TRUE(q4::cuda::init_device_tables().is_ok());

    const q4::GGMLType types[4] = {
        q4::GGMLType::Q8_0,
        q4::GGMLType::Q4_K,
        q4::GGMLType::IQ4_XS,
        q4::GGMLType::IQ3_S,
    };

    for (int ti = 0; ti < 4; ++ti) {
        const q4::GGMLType t = types[ti];
        const int n_tokens = (ti % 2 == 0) ? 1 : 5;
        const uint64_t seed = 3000ULL + static_cast<uint64_t>(ti) * 17ULL;

        const std::vector<float> h_in = make_random_vec(n_tokens * kDim, seed + 1, 0.75f);
        const std::vector<float> gate_inp = make_random_vec(kDim, seed + 2, 0.1f);
        const std::vector<uint8_t> w_gate = make_random_matrix(t, kFfSh, kDim, seed + 3, 0.25f);
        const std::vector<uint8_t> w_up = make_random_matrix(t, kFfSh, kDim, seed + 4, 0.25f);
        const std::vector<uint8_t> w_down = make_random_matrix(t, kDim, kFfSh, seed + 5, 0.25f);

        DeviceBuffer d_h, d_ginp, d_g, d_u, d_d, d_out, d_scratch;
        Q4_EXPECT_TRUE(d_h.alloc(h_in.size() * sizeof(float)));
        Q4_EXPECT_TRUE(d_ginp.alloc(gate_inp.size() * sizeof(float)));
        Q4_EXPECT_TRUE(d_g.alloc(w_gate.size()));
        Q4_EXPECT_TRUE(d_u.alloc(w_up.size()));
        Q4_EXPECT_TRUE(d_d.alloc(w_down.size()));
        Q4_EXPECT_TRUE(d_out.alloc(static_cast<size_t>(n_tokens) * kDim * sizeof(float)));
        Q4_EXPECT_TRUE(d_scratch.alloc(2ULL * static_cast<size_t>(n_tokens) * kFfSh * sizeof(float)));

        Q4_EXPECT_EQ(cudaMemcpy(d_h.ptr, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
        Q4_EXPECT_EQ(cudaMemcpy(d_ginp.ptr, gate_inp.data(), gate_inp.size() * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
        Q4_EXPECT_EQ(cudaMemcpy(d_g.ptr, w_gate.data(), w_gate.size(), cudaMemcpyHostToDevice), cudaSuccess);
        Q4_EXPECT_EQ(cudaMemcpy(d_u.ptr, w_up.data(), w_up.size(), cudaMemcpyHostToDevice), cudaSuccess);
        Q4_EXPECT_EQ(cudaMemcpy(d_d.ptr, w_down.data(), w_down.size(), cudaMemcpyHostToDevice), cudaSuccess);

        // Pre-fill d_out with garbage to ensure moe_shared_expert overwrites rather than accumulates.
        Q4_EXPECT_EQ(cudaMemset(d_out.ptr, 0x7F, d_out.bytes), cudaSuccess);

        q4::cuda::moe_shared_expert(d_h.as<float>(), d_ginp.as<float>(), t,
                                    d_g.ptr, d_u.ptr, d_d.ptr,
                                    d_out.as<float>(), d_scratch.as<float>(),
                                    n_tokens, kDim, kFfSh, nullptr);
        Q4_EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<float> got(static_cast<size_t>(n_tokens) * kDim);
        Q4_EXPECT_EQ(cudaMemcpy(got.data(), d_out.ptr, got.size() * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);

        std::vector<float> ref(static_cast<size_t>(n_tokens) * kDim, 0.0f);
        for (int tok = 0; tok < n_tokens; ++tok) {
            scalar_shared_expert(h_in.data() + static_cast<size_t>(tok) * kDim,
                                 gate_inp.data(), t,
                                 w_gate.data(), w_up.data(), w_down.data(),
                                 kDim, kFfSh,
                                 ref.data() + static_cast<size_t>(tok) * kDim);
        }
        verify_parity(got, ref, 1e-3f, 0.99995f, "shared_expert");
    }
}

Q4_TEST(hybrid_1layer_3tier_concurrent_parity) {
    Q4_EXPECT_TRUE(q4::cuda::init_device_tables().is_ok());

    run_hybrid_decode_parity_test(
        q4::GGMLType::IQ3_S, q4::GGMLType::IQ4_XS, q4::GGMLType::Q4_K, q4::GGMLType::Q8_0,
        L"q4_t11_hybrid_a.gguf", 5000ULL, "hybrid_iq3s_iq4xs_q4k_q8");

    run_hybrid_decode_parity_test(
        q4::GGMLType::IQ4_XS, q4::GGMLType::Q4_K, q4::GGMLType::Q8_0, q4::GGMLType::IQ3_S,
        L"q4_t11_hybrid_b.gguf", 6000ULL, "hybrid_iq4xs_q4k_q8_iq3s");
}

Q4_TEST(batch_prefill_dedup_and_parity) {
    Q4_EXPECT_TRUE(q4::cuda::init_device_tables().is_ok());
    TempFileGuard tmp(L"q4_t11_prefill.gguf");

    const MockMoeData data = build_mock_1layer_gguf(
        tmp.path,
        q4::GGMLType::IQ3_S, q4::GGMLType::IQ4_XS, q4::GGMLType::Q4_K, q4::GGMLType::Q8_0,
        7000ULL);

    q4::GGUFReader reader;
    Q4_EXPECT_TRUE(reader.open(tmp.path.wstring()).is_ok());
    q4::Qwen4Config cfg;
    Q4_EXPECT_TRUE(q4::parse_qwen4_config(reader, cfg).is_ok());
    q4::NvmeStore store;
    Q4_EXPECT_TRUE(store.open(tmp.path.wstring(), true).is_ok());

    const size_t raw_slot =
        data.gate_exp_bytes + 256 + data.up_exp_bytes + 256 + data.down_exp_bytes + 4096;

    // 16 RAM slots so all unique CPU experts in a <=32-token chunk fit in one fetch_ram_batch call.
    q4::ExpertCache cache;
    Q4_EXPECT_TRUE(cache.init(reader, cfg, &store, 3 * raw_slot, 16 * raw_slot).is_ok());

    q4::cuda::CudaContext ctx;
    Q4_EXPECT_TRUE(ctx.init(16ULL * 1024ULL * 1024ULL).is_ok());

    // Pre-promote {0, 3, 7} into Tier-1 VRAM
    {
        const uint16_t vram_warm[3] = {0, 3, 7};
        q4::ExpertView vv[3];
        Q4_EXPECT_TRUE(cache.fetch_ram_batch(0, vram_warm, 3, vv).is_ok());
        cache.release_ram_batch(0, vram_warm, 3);
        cache.maybe_promote_to_vram(ctx.copy_stream, 3);
        Q4_EXPECT_EQ(cudaStreamSynchronize(ctx.copy_stream), cudaSuccess);
    }

    q4::ThreadPool pool(8);

    auto run_prefill_case = [&](int n_tokens, bool check_single_chunk_dedup, const char* label) {
        const std::vector<float> h_in = make_random_vec(n_tokens * kDim, 8000ULL + n_tokens, 0.7f);

        DeviceBuffer d_h, d_gate_inp, d_ids, d_weights;
        DeviceBuffer d_gate_inp_shexp, d_sh_gate, d_sh_up, d_sh_down;
        DeviceBuffer d_out, d_cpu_upload, d_scratch;
        Q4_EXPECT_TRUE(d_h.alloc(h_in.size() * sizeof(float)));
        Q4_EXPECT_TRUE(d_gate_inp.alloc(data.gate_inp.size() * sizeof(float)));
        Q4_EXPECT_TRUE(d_ids.alloc(static_cast<size_t>(n_tokens) * kTopK * sizeof(uint16_t)));
        Q4_EXPECT_TRUE(d_weights.alloc(static_cast<size_t>(n_tokens) * kTopK * sizeof(float)));
        Q4_EXPECT_TRUE(d_gate_inp_shexp.alloc(data.gate_inp_shexp.size() * sizeof(float)));
        Q4_EXPECT_TRUE(d_sh_gate.alloc(data.sh_gate.size()));
        Q4_EXPECT_TRUE(d_sh_up.alloc(data.sh_up.size()));
        Q4_EXPECT_TRUE(d_sh_down.alloc(data.sh_down.size()));
        Q4_EXPECT_TRUE(d_out.alloc(static_cast<size_t>(n_tokens) * kDim * sizeof(float)));
        Q4_EXPECT_TRUE(d_cpu_upload.alloc(static_cast<size_t>(n_tokens) * kDim * sizeof(float)));
        Q4_EXPECT_TRUE(d_scratch.alloc(2ULL * static_cast<size_t>(n_tokens) * std::max(kFfExp, kFfSh) * sizeof(float)));

        Q4_EXPECT_EQ(cudaMemcpy(d_h.ptr, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
        Q4_EXPECT_EQ(cudaMemcpy(d_gate_inp.ptr, data.gate_inp.data(),
                                data.gate_inp.size() * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
        Q4_EXPECT_EQ(cudaMemcpy(d_gate_inp_shexp.ptr, data.gate_inp_shexp.data(),
                                data.gate_inp_shexp.size() * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
        Q4_EXPECT_EQ(cudaMemcpy(d_sh_gate.ptr, data.sh_gate.data(), data.sh_gate.size(), cudaMemcpyHostToDevice), cudaSuccess);
        Q4_EXPECT_EQ(cudaMemcpy(d_sh_up.ptr, data.sh_up.data(), data.sh_up.size(), cudaMemcpyHostToDevice), cudaSuccess);
        Q4_EXPECT_EQ(cudaMemcpy(d_sh_down.ptr, data.sh_down.data(), data.sh_down.size(), cudaMemcpyHostToDevice), cudaSuccess);

        q4::cuda::moe_router_top8(d_h.as<float>(), d_gate_inp.as<float>(),
                                  d_ids.as<uint16_t>(), d_weights.as<float>(),
                                  n_tokens, kNumExperts, kTopK, ctx.compute_stream);

        std::vector<uint16_t> h_ids(static_cast<size_t>(n_tokens) * kTopK);
        std::vector<float> h_weights(static_cast<size_t>(n_tokens) * kTopK);
        Q4_EXPECT_EQ(cudaMemcpyAsync(h_ids.data(), d_ids.ptr, h_ids.size() * sizeof(uint16_t),
                                     cudaMemcpyDeviceToHost, ctx.compute_stream), cudaSuccess);
        Q4_EXPECT_EQ(cudaMemcpyAsync(h_weights.data(), d_weights.ptr, h_weights.size() * sizeof(float),
                                     cudaMemcpyDeviceToHost, ctx.compute_stream), cudaSuccess);
        Q4_EXPECT_EQ(cudaEventRecord(ctx.router_done_event, ctx.compute_stream), cudaSuccess);

        q4::cuda::moe_shared_expert(d_h.as<float>(), d_gate_inp_shexp.as<float>(),
                                    q4::GGMLType::Q8_0, d_sh_gate.ptr, d_sh_up.ptr, d_sh_down.ptr,
                                    d_out.as<float>(), d_scratch.as<float>(),
                                    n_tokens, kDim, kFfSh, ctx.compute_stream);

        Q4_EXPECT_EQ(cudaEventSynchronize(ctx.router_done_event), cudaSuccess);

        std::vector<uint16_t> cpu_ids = h_ids;
        std::vector<float> cpu_weights = h_weights;
        std::unordered_set<uint16_t> unique_cpu_eids;

        for (int t = 0; t < n_tokens; ++t) {
            q4::ExpertView vram_views[kTopK];
            float vram_w[kTopK] = {};
            int vram_cnt = 0;
            for (int k = 0; k < kTopK; ++k) {
                const size_t idx = static_cast<size_t>(t) * kTopK + k;
                const uint16_t eid = h_ids[idx];
                q4::ExpertView ev;
                if (cache.get_vram_expert(0, eid, ev)) {
                    vram_views[vram_cnt] = ev;
                    vram_w[vram_cnt] = h_weights[idx];
                    ++vram_cnt;
                    cpu_ids[idx] = q4::cpu::kSkipExpertId;
                } else {
                    unique_cpu_eids.insert(eid);
                }
            }
            if (vram_cnt > 0) {
                q4::cuda::moe_vram_experts_add(d_h.as<float>() + static_cast<size_t>(t) * kDim,
                                               vram_views, vram_w, vram_cnt,
                                               d_out.as<float>() + static_cast<size_t>(t) * kDim,
                                               d_scratch.as<float>(), kDim, kFfExp, ctx.compute_stream);
            }
        }

        q4::Profiler prof;
        std::vector<float> h_cpu_accum(static_cast<size_t>(n_tokens) * kDim, 0.0f);
        Q4_EXPECT_TRUE(q4::cpu::moe_run_cpu_experts_batch(
            0, h_in.data(), cpu_ids.data(), cpu_weights.data(),
            n_tokens, kTopK, cache, pool, &prof,
            h_cpu_accum.data(), kDim, kFfExp).is_ok());

        if (check_single_chunk_dedup) {
            // Each unique CPU expert in the <=32-token chunk must be fetched ONCE from ExpertCache.
            Q4_EXPECT_EQ(prof.tier_hits(2) + prof.tier_hits(3),
                         static_cast<uint64_t>(unique_cpu_eids.size()));
        }

        Q4_EXPECT_EQ(cudaMemcpyAsync(d_cpu_upload.ptr, h_cpu_accum.data(),
                                     h_cpu_accum.size() * sizeof(float),
                                     cudaMemcpyHostToDevice, ctx.compute_stream), cudaSuccess);
        q4::cuda::vec_add_f32(d_out.as<float>(), d_cpu_upload.as<float>(),
                              n_tokens * kDim, ctx.compute_stream);
        Q4_EXPECT_EQ(cudaStreamSynchronize(ctx.compute_stream), cudaSuccess);

        std::vector<float> got(static_cast<size_t>(n_tokens) * kDim);
        Q4_EXPECT_EQ(cudaMemcpy(got.data(), d_out.ptr, got.size() * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);

        std::vector<float> ref(static_cast<size_t>(n_tokens) * kDim, 0.0f);
        for (int t = 0; t < n_tokens; ++t) {
            const float* ht = h_in.data() + static_cast<size_t>(t) * kDim;
            float* rt = ref.data() + static_cast<size_t>(t) * kDim;
            scalar_shared_expert(ht, data.gate_inp_shexp.data(), q4::GGMLType::Q8_0,
                                 data.sh_gate.data(), data.sh_up.data(), data.sh_down.data(),
                                 kDim, kFfSh, rt);
            for (int k = 0; k < kTopK; ++k) {
                const size_t idx = static_cast<size_t>(t) * kTopK + k;
                const uint16_t eid = h_ids[idx];
                scalar_expert_add(q4::GGMLType::IQ3_S,
                                  data.exp_gate.data() + static_cast<size_t>(eid) * data.gate_exp_bytes,
                                  q4::GGMLType::IQ4_XS,
                                  data.exp_up.data() + static_cast<size_t>(eid) * data.up_exp_bytes,
                                  q4::GGMLType::Q4_K,
                                  data.exp_down.data() + static_cast<size_t>(eid) * data.down_exp_bytes,
                                  ht, kDim, kFfExp, h_weights[idx], rt);
            }
        }
        verify_parity(got, ref, 1e-3f, 0.99999f, label);
    };

    // Single chunk (<= 32 tokens) verifies deduplicated 1x ExpertCache fetch per unique expert
    run_prefill_case(12, true, "prefill_12tok_dedup");
    // Multi-chunk (> 32 tokens) verifies 32+4 chunk boundary parity
    run_prefill_case(36, false, "prefill_36tok_multichunk");
}

Q4_TEST(cpu_error_paths_and_raii_unpin) {
    TempFileGuard tmp(L"q4_t11_err.gguf");
    const MockMoeData data = build_mock_1layer_gguf(
        tmp.path,
        q4::GGMLType::IQ3_S, q4::GGMLType::IQ4_XS, q4::GGMLType::Q4_K, q4::GGMLType::Q8_0,
        9000ULL);

    q4::GGUFReader reader;
    Q4_EXPECT_TRUE(reader.open(tmp.path.wstring()).is_ok());
    q4::Qwen4Config cfg;
    Q4_EXPECT_TRUE(q4::parse_qwen4_config(reader, cfg).is_ok());
    q4::NvmeStore store;
    Q4_EXPECT_TRUE(store.open(tmp.path.wstring(), true).is_ok());

    const size_t raw_slot =
        data.gate_exp_bytes + 256 + data.up_exp_bytes + 256 + data.down_exp_bytes + 4096;
    q4::ExpertCache cache;
    Q4_EXPECT_TRUE(cache.init(reader, cfg, &store, 0, 2 * raw_slot).is_ok());
    q4::ThreadPool pool(4);

    std::vector<float> h_in(kDim, 1.0f);
    std::vector<float> h_out(kDim, 99.0f);

    // 1. miss_count == 0 zeroes output and returns ok
    Q4_EXPECT_TRUE(q4::cpu::moe_run_cpu_experts(
        0, h_in.data(), nullptr, nullptr, 0,
        cache, pool, nullptr, h_out.data(), kDim, kFfExp).is_ok());
    for (float v : h_out) {
        Q4_EXPECT_EQ(v, 0.0f);
    }

    // 2. Exhaust all 2 RAM slots with external pins, then verify moe_run_cpu_experts returns error cleanly
    const uint16_t pinned[2] = {0, 1};
    q4::ExpertView pv[2];
    Q4_EXPECT_TRUE(cache.fetch_ram_batch(0, pinned, 2, pv).is_ok());
    const uint16_t miss[1] = {2};
    const float miss_w[1] = {1.0f};
    auto st = q4::cpu::moe_run_cpu_experts(
        0, h_in.data(), miss, miss_w, 1,
        cache, pool, nullptr, h_out.data(), kDim, kFfExp);
    Q4_EXPECT_TRUE(!st.is_ok());
    cache.release_ram_batch(0, pinned, 2);

    // 3. After RAII cleanup from previous calls, fetching {2, 3} must succeed cleanly
    const uint16_t next[2] = {2, 3};
    const float next_w[2] = {0.5f, 0.5f};
    Q4_EXPECT_TRUE(q4::cpu::moe_run_cpu_experts(
        0, h_in.data(), next, next_w, 2,
        cache, pool, nullptr, h_out.data(), kDim, kFfExp).is_ok());

    // 4. All-skip batch helper returns ok and zeroes h_out
    std::fill(h_out.begin(), h_out.end(), 7.0f);
    const uint16_t all_skip[4] = {
        q4::cpu::kSkipExpertId, q4::cpu::kSkipExpertId,
        q4::cpu::kSkipExpertId, q4::cpu::kSkipExpertId
    };
    const float w4[4] = {0.25f, 0.25f, 0.25f, 0.25f};
    Q4_EXPECT_TRUE(q4::cpu::moe_run_cpu_experts_batch(
        0, h_in.data(), all_skip, w4, 1, 4,
        cache, pool, nullptr, h_out.data(), kDim, kFfExp).is_ok());
    for (float v : h_out) {
        Q4_EXPECT_EQ(v, 0.0f);
    }
}

Q4_TEST(single_barrier_decode_and_workspace_reuse_parity) {
    TempFileGuard tmp(L"q4_v11_single_barrier.gguf");
    const MockMoeData data = build_mock_1layer_gguf(
        tmp.path,
        q4::GGMLType::IQ3_S, q4::GGMLType::IQ4_XS, q4::GGMLType::Q4_K, q4::GGMLType::Q8_0,
        11000ULL);

    q4::GGUFReader reader;
    Q4_EXPECT_TRUE(reader.open(tmp.path.wstring()).is_ok());
    q4::Qwen4Config cfg;
    Q4_EXPECT_TRUE(q4::parse_qwen4_config(reader, cfg).is_ok());
    q4::NvmeStore store;
    Q4_EXPECT_TRUE(store.open(tmp.path.wstring(), true).is_ok());

    const size_t raw_slot =
        data.gate_exp_bytes + 256 + data.up_exp_bytes + 256 + data.down_exp_bytes + 4096;

    q4::ThreadPool pool(8);

    for (bool use_mmap : {false, true}) {
        q4::ExpertCache cache;
        Q4_EXPECT_TRUE(cache.init(
            reader, cfg, &store, 0, 12 * raw_slot,
            use_mmap, use_mmap ? tmp.path.wstring() : L"").is_ok());

        const int counts[3] = {1, 5, 8};
        for (int ci = 0; ci < 3; ++ci) {
            const int mc = counts[ci];
            const std::vector<float> h_in = make_random_vec(kDim, 12000ULL + ci + (use_mmap ? 100ULL : 0ULL), 0.7f);
            std::vector<uint16_t> ids(static_cast<size_t>(mc));
            std::vector<float> weights(static_cast<size_t>(mc));
            for (int i = 0; i < mc; ++i) {
                ids[static_cast<size_t>(i)] = static_cast<uint16_t>((i * 3 + ci) % kNumExperts);
                weights[static_cast<size_t>(i)] = (mc == 5 && i == 2) ? 0.0f : (0.25f - 0.02f * static_cast<float>(i));
            }

            std::vector<float> got(kDim, 123.0f);
            Q4_EXPECT_TRUE(q4::cpu::moe_run_cpu_experts(
                0, h_in.data(), ids.data(), weights.data(), mc,
                cache, pool, nullptr, got.data(), kDim, kFfExp).is_ok());

            std::vector<float> ref(kDim, 0.0f);
            for (int i = 0; i < mc; ++i) {
                if (weights[static_cast<size_t>(i)] == 0.0f) {
                    continue;
                }
                const uint16_t eid = ids[static_cast<size_t>(i)];
                scalar_expert_add(
                    q4::GGMLType::IQ3_S,
                    data.exp_gate.data() + static_cast<size_t>(eid) * data.gate_exp_bytes,
                    q4::GGMLType::IQ4_XS,
                    data.exp_up.data() + static_cast<size_t>(eid) * data.up_exp_bytes,
                    q4::GGMLType::Q4_K,
                    data.exp_down.data() + static_cast<size_t>(eid) * data.down_exp_bytes,
                    h_in.data(), kDim, kFfExp, weights[static_cast<size_t>(i)], ref.data());
            }

            verify_parity(got, ref, 2e-3f, 0.99995f,
                          use_mmap ? "single_barrier_mmap" : "single_barrier_direct");
        }
    }
}

Q4_TEST(multi_token_m3_m16_gemm_and_singleton_wave_parity) {
    struct TypeTriple {
        q4::GGMLType g;
        q4::GGMLType u;
        q4::GGMLType d;
        const char* tag;
    };
    const TypeTriple triples[2] = {
        {q4::GGMLType::IQ3_S, q4::GGMLType::IQ4_XS, q4::GGMLType::Q4_K, "iq3s_iq4xs_q4k"},
        {q4::GGMLType::Q8_0,  q4::GGMLType::Q8_0,   q4::GGMLType::Q8_0, "q8_0"},
    };

    q4::ThreadPool pool(8);

    for (int ti = 0; ti < 2; ++ti) {
        const auto& tr = triples[ti];
        const std::wstring wname = (ti == 0) ? L"q4_v11_gemm_iq.gguf" : L"q4_v11_gemm_q8.gguf";
        TempFileGuard tmp(wname);
        const MockMoeData data = build_mock_1layer_gguf(
            tmp.path, tr.g, tr.u, tr.d, q4::GGMLType::Q8_0, 14000ULL + ti * 100ULL);

        q4::GGUFReader reader;
        Q4_EXPECT_TRUE(reader.open(tmp.path.wstring()).is_ok());
        q4::Qwen4Config cfg;
        Q4_EXPECT_TRUE(q4::parse_qwen4_config(reader, cfg).is_ok());
        q4::NvmeStore store;
        Q4_EXPECT_TRUE(store.open(tmp.path.wstring(), true).is_ok());

        const size_t raw_slot =
            data.gate_exp_bytes + 256 + data.up_exp_bytes + 256 + data.down_exp_bytes + 4096;

        for (bool use_mmap : {false, true}) {
            q4::ExpertCache cache;
            Q4_EXPECT_TRUE(cache.init(
                reader, cfg, &store, 0, 16 * raw_slot,
                use_mmap, use_mmap ? tmp.path.wstring() : L"").is_ok());

            auto run_case = [&](int n_tokens, int stride_k,
                                const std::vector<uint16_t>& ids,
                                const std::vector<float>& weights,
                                const char* sublabel) {
                const std::vector<float> h_in = make_random_vec(
                    n_tokens * kDim, 15000ULL + n_tokens + ti * 10ULL + (use_mmap ? 1ULL : 0ULL), 0.7f);
                std::vector<float> got(static_cast<size_t>(n_tokens) * kDim, -9.0f);
                q4::Profiler prof;

                Q4_EXPECT_TRUE(q4::cpu::moe_run_cpu_experts_batch(
                    0, h_in.data(), ids.data(), weights.data(),
                    n_tokens, stride_k, cache, pool, &prof,
                    got.data(), kDim, kFfExp).is_ok());
                Q4_EXPECT_TRUE(prof.tier_hits(2) + prof.tier_hits(3) > 0);

                std::vector<float> ref(static_cast<size_t>(n_tokens) * kDim, 0.0f);
                for (int t = 0; t < n_tokens; ++t) {
                    const float* ht = h_in.data() + static_cast<size_t>(t) * kDim;
                    float* rt = ref.data() + static_cast<size_t>(t) * kDim;
                    for (int k = 0; k < stride_k; ++k) {
                        const size_t idx = static_cast<size_t>(t) * stride_k + k;
                        const uint16_t eid = ids[idx];
                        const float w = weights[idx];
                        if (eid == q4::cpu::kSkipExpertId || w == 0.0f) {
                            continue;
                        }
                        scalar_expert_add(
                            tr.g, data.exp_gate.data() + static_cast<size_t>(eid) * data.gate_exp_bytes,
                            tr.u, data.exp_up.data() + static_cast<size_t>(eid) * data.up_exp_bytes,
                            tr.d, data.exp_down.data() + static_cast<size_t>(eid) * data.down_exp_bytes,
                            ht, kDim, kFfExp, w, rt);
                    }
                }
                verify_parity(got, ref, 2e-3f, 0.99995f, sublabel);
            };

            // Case A: M=3 verify chunk (expert 0 hit by M=3, expert 1 by M=2, experts 2..7 singletons M=1).
            {
                constexpr int n_tok = 3;
                constexpr int k_str = 6;
                const std::vector<uint16_t> ids = {
                    0, 1, 2, 3, q4::cpu::kSkipExpertId, 8,
                    0, 1, 4, 5, 9, q4::cpu::kSkipExpertId,
                    0, 6, 7, 10, 11, q4::cpu::kSkipExpertId
                };
                std::vector<float> w(n_tok * k_str, 0.0f);
                for (size_t i = 0; i < w.size(); ++i) {
                    w[i] = (ids[i] == q4::cpu::kSkipExpertId) ? 0.0f : (0.18f + 0.01f * static_cast<float>(i % 5));
                }
                run_case(n_tok, k_str, ids, w, use_mmap ? "gemm_m3_mmap" : "gemm_m3_direct");
            }

            // Case B: M=16 prefill chunk (expert 4 hit by M=16, expert 5 hit by M=3, plus M=1 singletons).
            {
                constexpr int n_tok = 16;
                constexpr int k_str = 4;
                std::vector<uint16_t> ids(n_tok * k_str, q4::cpu::kSkipExpertId);
                std::vector<float> w(n_tok * k_str, 0.0f);
                for (int t = 0; t < n_tok; ++t) {
                    ids[static_cast<size_t>(t) * k_str + 0] = 4; // M=16
                    w[static_cast<size_t>(t) * k_str + 0] = 0.25f;
                    if (t == 1 || t == 7 || t == 14) {
                        ids[static_cast<size_t>(t) * k_str + 1] = 5; // M=3
                        w[static_cast<size_t>(t) * k_str + 1] = 0.20f;
                    }
                    if (t < 10) {
                        const uint16_t singleton_eid = static_cast<uint16_t>((6 + t) % kNumExperts);
                        if (singleton_eid != 4 && singleton_eid != 5) {
                            ids[static_cast<size_t>(t) * k_str + 2] = singleton_eid; // M=1
                            w[static_cast<size_t>(t) * k_str + 2] = 0.15f;
                        }
                    }
                }
                run_case(n_tok, k_str, ids, w, use_mmap ? "gemm_m16_mmap" : "gemm_m16_direct");
            }
        }
    }
}

int main() { return q4test::run_all(); }
