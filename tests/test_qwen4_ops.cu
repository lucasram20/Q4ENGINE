#include "test_framework.h"
#include "core/types.h"
#include "kernels/cuda/attention_cuda.cuh"
#include "kernels/cuda/cuda_utils.cuh"
#include "kernels/cuda/deltanet_cuda.cuh"
#include "kernels/cuda/hc_ple_cuda.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <utility>
#include <vector>

namespace {

struct Rng {
    uint64_t state = 0x9E3779B97F4A7C15ULL;

    explicit Rng(uint64_t seed) : state(seed) {}

    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    float next_uniform(float lo, float hi) {
        const float u = static_cast<float>(next_u64() >> 40) * (1.0f / 16777216.0f);
        return lo + (hi - lo) * u;
    }
};

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float silu_f32(float x) {
    return x * sigmoid_f32(x);
}

inline uint16_t fp32_to_bf16_round(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline uint16_t fp32_to_fp16_round(float f) {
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
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (sub & 1u) != 0u)) {
            ++sub;
        }
        return static_cast<uint16_t>(sign | sub);
    }
    uint32_t mant = (abs_bits & 0x007FFFFFu) + 0x00001000u;
    if ((abs_bits & 0x00001FFFu) == 0x00001000u) {
        mant -= 0x00001000u;
    }
    int final_exp = exp;
    if (mant >= 0x00800000u) {
        mant = 0;
        ++final_exp;
        if (final_exp >= 31) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(final_exp) << 10) | (mant >> 13));
}

struct ParityMetrics {
    float max_abs_err = 0.0f;
    double cosine_sim = 0.0;
};

ParityMetrics compute_parity(const std::vector<float>& got, const std::vector<float>& ref) {
    ParityMetrics m;
    double dot = 0.0;
    double n_got = 0.0;
    double n_ref = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float g = got[i];
        const float r = ref[i];
        if (!std::isfinite(g) || !std::isfinite(r)) {
            m.max_abs_err = 1e9f;
            m.cosine_sim = 0.0;
            return m;
        }
        const float diff = std::fabs(g - r);
        if (diff > m.max_abs_err) {
            m.max_abs_err = diff;
        }
        dot += static_cast<double>(g) * static_cast<double>(r);
        n_got += static_cast<double>(g) * static_cast<double>(g);
        n_ref += static_cast<double>(r) * static_cast<double>(r);
    }
    const double denom = std::sqrt(n_got) * std::sqrt(n_ref);
    m.cosine_sim = (denom > 0.0) ? (dot / denom) : 1.0;
    return m;
}

template <typename T>
class DeviceVec {
public:
    DeviceVec() = default;
    explicit DeviceVec(size_t count) { resize(count); }
    DeviceVec(const DeviceVec&) = delete;
    DeviceVec& operator=(const DeviceVec&) = delete;
    ~DeviceVec() { release(); }

    void release() {
        if (ptr_ != nullptr) {
            (void)cudaFree(ptr_);
            ptr_ = nullptr;
            count_ = 0;
        }
    }

    void resize(size_t count) {
        release();
        count_ = count;
        if (count > 0) {
            const cudaError_t err = cudaMalloc(&ptr_, count * sizeof(T));
            Q4_EXPECT_EQ(err, cudaSuccess);
        }
    }

    void upload(const std::vector<T>& host) {
        if (host.size() != count_) {
            resize(host.size());
        }
        if (count_ > 0) {
            const cudaError_t err = cudaMemcpy(ptr_, host.data(), count_ * sizeof(T), cudaMemcpyHostToDevice);
            Q4_EXPECT_EQ(err, cudaSuccess);
        }
    }

    void download(std::vector<T>& host) const {
        host.resize(count_);
        if (count_ > 0) {
            const cudaError_t err = cudaMemcpy(host.data(), ptr_, count_ * sizeof(T), cudaMemcpyDeviceToHost);
            Q4_EXPECT_EQ(err, cudaSuccess);
        }
    }

    void zero() {
        if (ptr_ != nullptr && count_ > 0) {
            const cudaError_t err = cudaMemset(ptr_, 0, count_ * sizeof(T));
            Q4_EXPECT_EQ(err, cudaSuccess);
        }
    }

    T* data() { return ptr_; }
    const T* data() const { return ptr_; }

private:
    T* ptr_ = nullptr;
    size_t count_ = 0;
};

void cpu_rmsnorm(float* dst, const float* src, const float* w, int D, float eps) {
    double ss = 0.0;
    for (int i = 0; i < D; ++i) {
        ss += static_cast<double>(src[i]) * static_cast<double>(src[i]);
    }
    const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(D) + static_cast<double>(eps)));
    for (int i = 0; i < D; ++i) {
        dst[i] = src[i] * inv * w[i];
    }
}

void cpu_rope_neox(float* v, int n_rot, int pos, float rope_base) {
    const int half = n_rot / 2;
    for (int i = 0; i < half; ++i) {
        const double inv_freq = std::pow(static_cast<double>(rope_base), -2.0 * static_cast<double>(i) / static_cast<double>(n_rot));
        const double ang = static_cast<double>(pos) * inv_freq;
        const float cs = static_cast<float>(std::cos(ang));
        const float sn = static_cast<float>(std::sin(ang));
        const float x0 = v[i];
        const float x1 = v[i + half];
        v[i] = x0 * cs - x1 * sn;
        v[i + half] = x0 * sn + x1 * cs;
    }
}

void cpu_q8_quant_vec(const float* src, int len, int8_t* dst_q, float* dst_scale) {
    const int nb = len / 32;
    for (int b = 0; b < nb; ++b) {
        const float* x = src + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            amax = std::max(amax, std::fabs(x[i]));
        }
        const float scale = amax / 127.0f;
        dst_scale[b] = scale;
        const float inv = (scale > 0.0f) ? (127.0f / amax) : 0.0f;
        for (int i = 0; i < 32; ++i) {
            const long q = std::lrintf(x[i] * inv);
            const long clamped = std::max(-127L, std::min(127L, q));
            dst_q[b * 32 + i] = static_cast<int8_t>(clamped);
        }
    }
}

// ============================================================================
// Suite 1: Hyper-Connections (rmsnorm, silu/split inject, gated mean, combine)
// ============================================================================

void run_hc_case(int n, int hc, int D, int hc_lr, int dw, float eps, uint64_t seed) {
    Rng rng(seed);
    const int HD = hc * D;
    const bool has_inject = (dw == hc_lr + hc);

    std::vector<float> h_res(static_cast<size_t>(n) * HD);
    std::vector<float> h_w(static_cast<size_t>(HD));
    std::vector<float> h_lo_inj(static_cast<size_t>(n) * dw);
    std::vector<float> h_gate(static_cast<size_t>(n) * HD);
    std::vector<float> h_out(static_cast<size_t>(n) * D);

    for (float& x : h_res) x = rng.next_uniform(-1.5f, 1.5f);
    for (float& x : h_w) x = rng.next_uniform(0.5f, 1.5f);
    for (float& x : h_lo_inj) x = rng.next_uniform(-2.0f, 2.0f);
    for (float& x : h_gate) x = rng.next_uniform(-2.0f, 2.0f);
    for (float& x : h_out) x = rng.next_uniform(-1.0f, 1.0f);

    // CPU reference
    std::vector<float> ref_xn(static_cast<size_t>(n) * HD);
    std::vector<float> ref_lo_inj = h_lo_inj;
    std::vector<float> ref_inj(has_inject ? static_cast<size_t>(n) * hc : 0);
    std::vector<float> ref_h(static_cast<size_t>(n) * D);
    std::vector<float> ref_res = h_res;

    for (int t = 0; t < n; ++t) {
        for (int s = 0; s < hc; ++s) {
            cpu_rmsnorm(&ref_xn[(static_cast<size_t>(t) * hc + s) * D],
                        &h_res[(static_cast<size_t>(t) * hc + s) * D],
                        &h_w[static_cast<size_t>(s) * D],
                        D, eps);
        }
        const float inv_hc = 1.0f / static_cast<float>(hc);
        for (int i = 0; i < hc_lr; ++i) {
            const float v = ref_lo_inj[static_cast<size_t>(t) * dw + i] * inv_hc;
            ref_lo_inj[static_cast<size_t>(t) * dw + i] = silu_f32(v);
        }
        if (has_inject) {
            for (int s = 0; s < hc; ++s) {
                ref_inj[static_cast<size_t>(t) * hc + s] = ref_lo_inj[static_cast<size_t>(t) * dw + hc_lr + s] * inv_hc;
            }
        }
        for (int i = 0; i < D; ++i) {
            float acc = 0.0f;
            for (int s = 0; s < hc; ++s) {
                const size_t idx = (static_cast<size_t>(t) * hc + s) * D + i;
                acc += ref_xn[idx] * sigmoid_f32(h_gate[idx]);
            }
            ref_h[static_cast<size_t>(t) * D + i] = acc * inv_hc;
        }
        if (has_inject) {
            for (int s = 0; s < hc; ++s) {
                const float w = 2.0f * sigmoid_f32(ref_inj[static_cast<size_t>(t) * hc + s]);
                for (int i = 0; i < D; ++i) {
                    ref_res[(static_cast<size_t>(t) * hc + s) * D + i] += w * h_out[static_cast<size_t>(t) * D + i];
                }
            }
        }
    }

    // CUDA execution
    DeviceVec<float> d_res, d_w, d_xn, d_lo_inj, d_inj, d_gate, d_h, d_out;
    d_res.upload(h_res);
    d_w.upload(h_w);
    d_xn.resize(static_cast<size_t>(n) * HD);
    d_lo_inj.upload(h_lo_inj);
    if (has_inject) {
        d_inj.resize(static_cast<size_t>(n) * hc);
    }
    d_gate.upload(h_gate);
    d_h.resize(static_cast<size_t>(n) * D);
    d_out.upload(h_out);

    q4::cuda::hc_rmsnorm_streams(d_res.data(), d_w.data(), d_xn.data(), n, hc, D, eps, nullptr);
    q4::cuda::hc_silu_split_inject(d_lo_inj.data(), has_inject ? d_inj.data() : nullptr, n, hc, hc_lr, dw, nullptr);
    q4::cuda::hc_gated_mean(d_xn.data(), d_gate.data(), d_h.data(), n, hc, D, nullptr);
    if (has_inject) {
        q4::cuda::hc_combine_add(d_res.data(), d_out.data(), d_inj.data(), n, hc, D, nullptr);
    }
    Q4_EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<float> got_xn, got_lo_inj, got_inj, got_h, got_res;
    d_xn.download(got_xn);
    d_lo_inj.download(got_lo_inj);
    d_h.download(got_h);

    const ParityMetrics m_xn = compute_parity(got_xn, ref_xn);
    Q4_EXPECT_TRUE(m_xn.max_abs_err < 5e-4f);
    Q4_EXPECT_TRUE(m_xn.cosine_sim > 0.9999);

    const ParityMetrics m_lo = compute_parity(got_lo_inj, ref_lo_inj);
    Q4_EXPECT_TRUE(m_lo.max_abs_err < 5e-4f);
    Q4_EXPECT_TRUE(m_lo.cosine_sim > 0.9999);

    const ParityMetrics m_h = compute_parity(got_h, ref_h);
    Q4_EXPECT_TRUE(m_h.max_abs_err < 5e-4f);
    Q4_EXPECT_TRUE(m_h.cosine_sim > 0.9999);

    if (has_inject) {
        d_inj.download(got_inj);
        d_res.download(got_res);
        const ParityMetrics m_inj = compute_parity(got_inj, ref_inj);
        Q4_EXPECT_TRUE(m_inj.max_abs_err < 5e-4f);
        const ParityMetrics m_res = compute_parity(got_res, ref_res);
        Q4_EXPECT_TRUE(m_res.max_abs_err < 5e-4f);
        Q4_EXPECT_TRUE(m_res.cosine_sim > 0.9999);
    }
}

// ============================================================================
// Suite 2: PLE Signed-Sqrt Sigmoid Gate + Dilated Causal Conv1d (10 tokens)
// ============================================================================

void cpu_ple_gate_and_conv(
    std::vector<float>& res, const std::vector<float>& key, const std::vector<float>& v,
    const std::vector<float>& norm_k, const std::vector<float>& norm_q, const std::vector<float>& norm_c,
    const std::vector<uint16_t>& conv_bf16, std::vector<float>& conv_hist,
    int n, int hc, int D, int K, int dil, float eps) {
    const int HD = hc * D;
    const int hist = (K - 1) * dil;
    std::vector<float> kn(D), qn(D), gated(HD), conv_in(HD);

    for (int t = 0; t < n; ++t) {
        const float* kt = &key[static_cast<size_t>(t) * HD];
        float* rt = &res[static_cast<size_t>(t) * HD];
        const float* vt = &v[static_cast<size_t>(t) * D];

        for (int s = 0; s < hc; ++s) {
            cpu_rmsnorm(kn.data(), kt + s * D, &norm_k[static_cast<size_t>(s) * D], D, eps);
            cpu_rmsnorm(qn.data(), rt + s * D, &norm_q[static_cast<size_t>(s) * D], D, eps);
            double dot = 0.0;
            for (int i = 0; i < D; ++i) {
                dot += static_cast<double>(kn[i]) * static_cast<double>(qn[i]);
            }
            const float sc = static_cast<float>(dot / std::sqrt(static_cast<double>(D)));
            const float mag = std::sqrt(std::max(std::fabs(sc), 1e-6f));
            const float signed_mag = (sc > 0.0f) ? mag : ((sc < 0.0f) ? -mag : 0.0f);
            const float g = sigmoid_f32(signed_mag);
            for (int i = 0; i < D; ++i) {
                gated[static_cast<size_t>(s) * D + i] = g * vt[i];
            }
            cpu_rmsnorm(&conv_in[static_cast<size_t>(s) * D],
                        &gated[static_cast<size_t>(s) * D],
                        &norm_c[static_cast<size_t>(s) * D], D, eps);
        }

        for (int ch = 0; ch < HD; ++ch) {
            float acc = q4::bf16_to_fp32(conv_bf16[static_cast<size_t>(ch) * K + (K - 1)]) * conv_in[ch];
            for (int k = 0; k < K - 1; ++k) {
                const float w = q4::bf16_to_fp32(conv_bf16[static_cast<size_t>(ch) * K + k]);
                acc += w * conv_hist[static_cast<size_t>(k * dil) * HD + ch];
            }
            rt[ch] += gated[ch] + silu_f32(acc);
        }

        std::memmove(conv_hist.data(), conv_hist.data() + HD, sizeof(float) * static_cast<size_t>(hist - 1) * HD);
        std::memcpy(conv_hist.data() + static_cast<size_t>(hist - 1) * HD, conv_in.data(), sizeof(float) * HD);
    }
}

// ============================================================================
// Suite 3: Gated DeltaNet (conv1d + SiLU + L2 norm + 32x128x128 recurrence)
// ============================================================================

void cpu_gdn_forward(
    std::vector<float>& qkv_z, const std::vector<float>& ba,
    const std::vector<float>& w_conv, std::vector<float>& conv_state,
    const std::vector<float>& ssm_a, const std::vector<float>& ssm_dt, const std::vector<float>& ssm_norm,
    std::vector<float>& state_S, std::vector<float>& out,
    int n, int kh, int vh, int d, int qkv_stride, int K, float eps, bool sigmoid_gate) {
    const int kd = kh * d;
    const int vd = vh * d;
    const int qkv_dim = 2 * kd + vd;

    // 1. Causal conv1d + SiLU on [0..qkv_dim)
    for (int t = 0; t < n; ++t) {
        float* row = &qkv_z[static_cast<size_t>(t) * qkv_stride];
        for (int ch = 0; ch < qkv_dim; ++ch) {
            const float xin = row[ch];
            const float* w = &w_conv[static_cast<size_t>(ch) * K];
            float acc = w[K - 1] * xin;
            for (int k = 0; k < K - 1; ++k) {
                acc += w[k] * conv_state[static_cast<size_t>(k) * qkv_dim + ch];
            }
            for (int k = 0; k < K - 2; ++k) {
                conv_state[static_cast<size_t>(k) * qkv_dim + ch] = conv_state[static_cast<size_t>(k + 1) * qkv_dim + ch];
            }
            conv_state[static_cast<size_t>(K - 2) * qkv_dim + ch] = xin;
            row[ch] = silu_f32(acc);
        }
    }

    // 2. L2 norm Q and K; Q *= 1/sqrt(d)
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(d));
    for (int t = 0; t < n; ++t) {
        for (int h = 0; h < 2 * kh; ++h) {
            float* vec = &qkv_z[static_cast<size_t>(t) * qkv_stride + static_cast<size_t>(h) * d];
            double ss = 0.0;
            for (int i = 0; i < d; ++i) {
                ss += static_cast<double>(vec[i]) * static_cast<double>(vec[i]);
            }
            float s = static_cast<float>(1.0 / std::sqrt(ss + static_cast<double>(eps)));
            if (h < kh) {
                s *= q_scale;
            }
            for (int i = 0; i < d; ++i) {
                vec[i] *= s;
            }
        }
    }

    // 3. Recurrence & gated RMSNorm
    out.assign(static_cast<size_t>(n) * vd, 0.0f);
    std::vector<float> u(d), o(d);
    for (int j = 0; j < vh; ++j) {
        const int kj = j % kh;
        float* S = &state_S[static_cast<size_t>(j) * d * d];
        for (int t = 0; t < n; ++t) {
            const float* row = &qkv_z[static_cast<size_t>(t) * qkv_stride];
            const float* q = row + kj * d;
            const float* k = row + kd + kj * d;
            const float* v = row + 2 * kd + j * d;
            const float* z = row + qkv_dim + j * d;

            // Verified order: [beta(vh) | alpha(vh)]
            const float beta = ba[static_cast<size_t>(t) * 2 * vh + j];
            const float alpha = ba[static_cast<size_t>(t) * 2 * vh + vh + j];
            const float x = alpha + ssm_dt[j];
            const float sp = (x > 20.0f) ? x : std::log1pf(std::exp(x));
            const float decay = std::exp(sp * ssm_a[j]);
            const float b = sigmoid_f32(beta);

            std::fill(u.begin(), u.end(), 0.0f);
            for (int i = 0; i < d; ++i) {
                float* Si = S + static_cast<size_t>(i) * d;
                const float ki = k[i];
                for (int c = 0; c < d; ++c) {
                    Si[c] *= decay;
                    u[c] += Si[c] * ki;
                }
            }
            for (int c = 0; c < d; ++c) {
                u[c] = b * (v[c] - u[c]);
            }
            std::fill(o.begin(), o.end(), 0.0f);
            for (int i = 0; i < d; ++i) {
                float* Si = S + static_cast<size_t>(i) * d;
                const float ki = k[i];
                const float qi = q[i];
                for (int c = 0; c < d; ++c) {
                    Si[c] += ki * u[c];
                    o[c] += Si[c] * qi;
                }
            }
            double ss = 0.0;
            for (int c = 0; c < d; ++c) {
                ss += static_cast<double>(o[c]) * static_cast<double>(o[c]);
            }
            const float inv_rms = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(d) + static_cast<double>(eps)));
            float* dst = &out[static_cast<size_t>(t) * vd + j * d];
            for (int c = 0; c < d; ++c) {
                const float g = sigmoid_gate ? sigmoid_f32(z[c]) : silu_f32(z[c]);
                dst[c] = o[c] * inv_rms * ssm_norm[c] * g;
            }
        }
    }
}

// ============================================================================
// Suite 4: Sparse Full Attention (Q/K norm + RoPE + Q8_0 KV + QSA + GQA)
// ============================================================================

void cpu_qk_norm_rope_kv_quant(
    std::vector<float>& q_gated, std::vector<float>& k, const std::vector<float>& v,
    const std::vector<float>& q_norm, const std::vector<float>& k_norm,
    std::vector<int8_t>& kv_q8_k, std::vector<float>& kv_scale_k,
    std::vector<int8_t>& kv_q8_v, std::vector<float>& kv_scale_v,
    int n, int pos0, int n_head, int n_kv, int head_dim, int n_rot, float rope_base, float eps) {
    const int nb_head = head_dim / 32;
    for (int t = 0; t < n; ++t) {
        const int pos = pos0 + t;
        for (int h = 0; h < n_head; ++h) {
            float* qh = &q_gated[(static_cast<size_t>(t) * n_head + h) * 2 * head_dim];
            cpu_rmsnorm(qh, qh, q_norm.data(), head_dim, eps);
            cpu_rope_neox(qh, n_rot, pos, rope_base);
        }
        for (int kh = 0; kh < n_kv; ++kh) {
            float* kh_ptr = &k[(static_cast<size_t>(t) * n_kv + kh) * head_dim];
            cpu_rmsnorm(kh_ptr, kh_ptr, k_norm.data(), head_dim, eps);
            cpu_rope_neox(kh_ptr, n_rot, pos, rope_base);
            const size_t q_off = (static_cast<size_t>(pos) * n_kv + kh) * head_dim;
            const size_t s_off = (static_cast<size_t>(pos) * n_kv + kh) * nb_head;
            cpu_q8_quant_vec(kh_ptr, head_dim, &kv_q8_k[q_off], &kv_scale_k[s_off]);
            const float* vh_ptr = &v[(static_cast<size_t>(t) * n_kv + kh) * head_dim];
            cpu_q8_quant_vec(vh_ptr, head_dim, &kv_q8_v[q_off], &kv_scale_v[s_off]);
        }
    }
}

void cpu_qsa_indexer_select(
    const std::vector<float>& ixq, const std::vector<float>& ixk,
    const std::vector<float>& q_norm, const std::vector<float>& k_norm,
    std::vector<uint16_t>& ix_raw_k, std::vector<float>& ix_pool_k,
    std::vector<int32_t>& out_sel_pos, std::vector<int32_t>& out_sel_cnt,
    int n, int pos0, int /*n_ctx*/, int idx_heads, int idx_dim,
    int kpool, int topk, int n_rot, float rope_base, float eps) {
    for (int t = 0; t < n; ++t) {
        const int pos = pos0 + t;
        for (int i = 0; i < idx_dim; ++i) {
            ix_raw_k[static_cast<size_t>(pos) * idx_dim + i] = fp32_to_fp16_round(ixk[static_cast<size_t>(t) * idx_dim + i]);
        }
    }

    const int b_start = pos0 / kpool;
    const int b_end = (pos0 + n) / kpool;
    for (int b = b_start; b < b_end; ++b) {
        float* dst = &ix_pool_k[static_cast<size_t>(b) * idx_dim];
        std::fill(dst, dst + idx_dim, 0.0f);
        for (int j = 0; j < kpool; ++j) {
            const uint16_t* raw = &ix_raw_k[(static_cast<size_t>(b) * kpool + j) * idx_dim];
            for (int i = 0; i < idx_dim; ++i) {
                dst[i] += q4::fp16_to_fp32(raw[i]);
            }
        }
        const float inv_kp = 1.0f / static_cast<float>(kpool);
        for (int i = 0; i < idx_dim; ++i) {
            dst[i] *= inv_kp;
        }
        cpu_rmsnorm(dst, dst, k_norm.data(), idx_dim, eps);
        cpu_rope_neox(dst, n_rot, b * kpool, rope_base);
    }

    const int nsel = topk / kpool;
    const int stride = topk + kpool;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(idx_dim));
    out_sel_pos.assign(static_cast<size_t>(n) * stride, 0);
    out_sel_cnt.assign(static_cast<size_t>(n), 0);

    std::vector<float> q_buf(static_cast<size_t>(idx_heads) * idx_dim);
    for (int t = 0; t < n; ++t) {
        const int p = pos0 + t;
        const int nv = (p + 1) / kpool;
        const int ntail = (p + 1) % kpool;
        if (nv <= nsel) {
            out_sel_cnt[t] = 0;
            continue;
        }
        for (int h = 0; h < idx_heads; ++h) {
            float* qh = &q_buf[static_cast<size_t>(h) * idx_dim];
            std::memcpy(qh, &ixq[(static_cast<size_t>(t) * idx_heads + h) * idx_dim], sizeof(float) * idx_dim);
            cpu_rmsnorm(qh, qh, q_norm.data(), idx_dim, eps);
            cpu_rope_neox(qh, n_rot, p, rope_base);
        }
        std::vector<std::pair<float, int>> scores(nv);
        for (int b = 0; b < nv; ++b) {
            const float* kb = &ix_pool_k[static_cast<size_t>(b) * idx_dim];
            float s = 0.0f;
            for (int h = 0; h < idx_heads; ++h) {
                const float* qh = &q_buf[static_cast<size_t>(h) * idx_dim];
                float d = 0.0f;
                for (int i = 0; i < idx_dim; ++i) {
                    d += qh[i] * kb[i];
                }
                if (d > 0.0f) {
                    s += d;
                }
            }
            scores[b] = {s * inv_sqrt_d, b};
        }
        std::partial_sort(scores.begin(), scores.begin() + nsel, scores.end(),
                          [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                              if (a.first != b.first) return a.first > b.first;
                              return a.second < b.second;
                          });
        int cnt = 0;
        int32_t* dst = &out_sel_pos[static_cast<size_t>(t) * stride];
        for (int i = 0; i < nsel; ++i) {
            const int b = scores[i].second;
            for (int j = 0; j < kpool; ++j) {
                dst[cnt++] = b * kpool + j;
            }
        }
        for (int k = 0; k < ntail; ++k) {
            dst[cnt++] = nv * kpool + k;
        }
        out_sel_cnt[t] = cnt;
    }
}

void cpu_gqa_attention_q8(
    const std::vector<float>& q_gated,
    const std::vector<int8_t>& kv_q8_k, const std::vector<float>& kv_scale_k,
    const std::vector<int8_t>& kv_q8_v, const std::vector<float>& kv_scale_v,
    const std::vector<int32_t>& sel_pos, const std::vector<int32_t>& sel_cnt,
    std::vector<float>& out,
    int n, int pos0, int n_head, int n_kv, int head_dim, int qsa_max_sel) {
    const int nb_head = head_dim / 32;
    const int group = n_head / n_kv;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    out.assign(static_cast<size_t>(n) * n_head * head_dim, 0.0f);

    for (int t = 0; t < n; ++t) {
        const int cnt = sel_cnt.empty() ? 0 : sel_cnt[t];
        const int n_pos = (cnt > 0) ? cnt : (pos0 + t + 1);
        for (int h = 0; h < n_head; ++h) {
            const int kh = h / group;
            const float* q = &q_gated[(static_cast<size_t>(t) * n_head + h) * 2 * head_dim];
            const float* gate = q + head_dim;

            std::vector<float> logits(n_pos);
            float mx = -1e30f;
            for (int idx = 0; idx < n_pos; ++idx) {
                const int j = (cnt > 0) ? sel_pos[static_cast<size_t>(t) * qsa_max_sel + idx] : idx;
                const size_t q_off = (static_cast<size_t>(j) * n_kv + kh) * head_dim;
                const size_t s_off = (static_cast<size_t>(j) * n_kv + kh) * nb_head;
                double dot = 0.0;
                for (int i = 0; i < head_dim; ++i) {
                    const float kf = static_cast<float>(kv_q8_k[q_off + i]) * kv_scale_k[s_off + (i / 32)];
                    dot += static_cast<double>(q[i]) * static_cast<double>(kf);
                }
                const float sc = static_cast<float>(dot) * scale;
                logits[idx] = sc;
                if (sc > mx) mx = sc;
            }
            double sum = 0.0;
            for (int idx = 0; idx < n_pos; ++idx) {
                logits[idx] = std::exp(logits[idx] - mx);
                sum += logits[idx];
            }
            const float inv_sum = static_cast<float>(1.0 / sum);
            std::vector<float> acc(head_dim, 0.0f);
            for (int idx = 0; idx < n_pos; ++idx) {
                const int j = (cnt > 0) ? sel_pos[static_cast<size_t>(t) * qsa_max_sel + idx] : idx;
                const size_t q_off = (static_cast<size_t>(j) * n_kv + kh) * head_dim;
                const size_t s_off = (static_cast<size_t>(j) * n_kv + kh) * nb_head;
                const float w = logits[idx] * inv_sum;
                for (int i = 0; i < head_dim; ++i) {
                    const float vf = static_cast<float>(kv_q8_v[q_off + i]) * kv_scale_v[s_off + (i / 32)];
                    acc[i] += w * vf;
                }
            }
            float* dst = &out[(static_cast<size_t>(t) * n_head + h) * head_dim];
            for (int i = 0; i < head_dim; ++i) {
                dst[i] = acc[i] * sigmoid_f32(gate[i]);
            }
        }
    }
}

void cpu_gqa_attention_fp32(
    const std::vector<float>& q_gated,
    const std::vector<float>& k_all, const std::vector<float>& v_all,
    const std::vector<int32_t>& sel_pos, const std::vector<int32_t>& sel_cnt,
    std::vector<float>& out,
    int n, int pos0, int n_head, int n_kv, int head_dim, int qsa_max_sel) {
    const int group = n_head / n_kv;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    out.assign(static_cast<size_t>(n) * n_head * head_dim, 0.0f);

    for (int t = 0; t < n; ++t) {
        const int cnt = sel_cnt.empty() ? 0 : sel_cnt[t];
        const int n_pos = (cnt > 0) ? cnt : (pos0 + t + 1);
        for (int h = 0; h < n_head; ++h) {
            const int kh = h / group;
            const float* q = &q_gated[(static_cast<size_t>(t) * n_head + h) * 2 * head_dim];
            const float* gate = q + head_dim;

            std::vector<float> logits(n_pos);
            float mx = -1e30f;
            for (int idx = 0; idx < n_pos; ++idx) {
                const int j = (cnt > 0) ? sel_pos[static_cast<size_t>(t) * qsa_max_sel + idx] : idx;
                const float* k_j = &k_all[(static_cast<size_t>(j) * n_kv + kh) * head_dim];
                double dot = 0.0;
                for (int i = 0; i < head_dim; ++i) {
                    dot += static_cast<double>(q[i]) * static_cast<double>(k_j[i]);
                }
                const float sc = static_cast<float>(dot) * scale;
                logits[idx] = sc;
                if (sc > mx) mx = sc;
            }
            double sum = 0.0;
            for (int idx = 0; idx < n_pos; ++idx) {
                logits[idx] = std::exp(logits[idx] - mx);
                sum += logits[idx];
            }
            const float inv_sum = static_cast<float>(1.0 / sum);
            std::vector<float> acc(head_dim, 0.0f);
            for (int idx = 0; idx < n_pos; ++idx) {
                const int j = (cnt > 0) ? sel_pos[static_cast<size_t>(t) * qsa_max_sel + idx] : idx;
                const float* v_j = &v_all[(static_cast<size_t>(j) * n_kv + kh) * head_dim];
                const float w = logits[idx] * inv_sum;
                for (int i = 0; i < head_dim; ++i) {
                    acc[i] += w * v_j[i];
                }
            }
            float* dst = &out[(static_cast<size_t>(t) * n_head + h) * head_dim];
            for (int i = 0; i < head_dim; ++i) {
                dst[i] = acc[i] * sigmoid_f32(gate[i]);
            }
        }
    }
}

} // namespace

Q4_TEST(hyper_connections_decode_prefill_and_head) {
    run_hc_case(/*n=*/1, /*hc=*/4, /*D=*/2048, /*hc_lr=*/256, /*dw=*/260, 1e-6f, 0x1111ULL);
    run_hc_case(/*n=*/5, /*hc=*/4, /*D=*/2048, /*hc_lr=*/256, /*dw=*/260, 1e-6f, 0x2222ULL);
    run_hc_case(/*n=*/3, /*hc=*/4, /*D=*/2048, /*hc_lr=*/256, /*dw=*/256, 1e-6f, 0x3333ULL);
}

Q4_TEST(ple_gate_and_dilated_conv_10_tokens) {
    constexpr int n = 10;
    constexpr int hc = 4;
    constexpr int D = 2048;
    constexpr int HD = hc * D;
    constexpr int K = 4;
    constexpr int dil = 3;
    constexpr int hist = (K - 1) * dil;
    constexpr float eps = 1e-6f;

    Rng rng(0x4444ULL);
    std::vector<float> h_res(static_cast<size_t>(n) * HD);
    std::vector<float> h_key(static_cast<size_t>(n) * HD);
    std::vector<float> h_v(static_cast<size_t>(n) * D);
    std::vector<float> h_nk(HD), h_nq(HD), h_nc(HD);
    std::vector<uint16_t> h_conv_bf16(static_cast<size_t>(HD) * K);
    std::vector<float> h_hist_init(static_cast<size_t>(hist) * HD);

    for (float& x : h_res) x = rng.next_uniform(-1.0f, 1.0f);
    for (float& x : h_key) x = rng.next_uniform(-1.0f, 1.0f);
    for (float& x : h_v) x = rng.next_uniform(-1.0f, 1.0f);
    for (float& x : h_nk) x = rng.next_uniform(0.5f, 1.5f);
    for (float& x : h_nq) x = rng.next_uniform(0.5f, 1.5f);
    for (float& x : h_nc) x = rng.next_uniform(0.5f, 1.5f);
    for (uint16_t& w : h_conv_bf16) w = fp32_to_bf16_round(rng.next_uniform(-0.4f, 0.4f));
    for (float& x : h_hist_init) x = rng.next_uniform(-0.8f, 0.8f);

    std::vector<float> ref_res = h_res;
    std::vector<float> ref_hist = h_hist_init;
    cpu_ple_gate_and_conv(ref_res, h_key, h_v, h_nk, h_nq, h_nc, h_conv_bf16, ref_hist,
                          n, hc, D, K, dil, eps);

    // One-shot 10-token CUDA run
    DeviceVec<float> d_res, d_key, d_v, d_nk, d_nq, d_nc, d_hist;
    DeviceVec<uint16_t> d_conv;
    d_res.upload(h_res);
    d_key.upload(h_key);
    d_v.upload(h_v);
    d_nk.upload(h_nk);
    d_nq.upload(h_nq);
    d_nc.upload(h_nc);
    d_conv.upload(h_conv_bf16);
    d_hist.upload(h_hist_init);

    q4::cuda::ple_gate_and_conv(d_res.data(), d_key.data(), d_v.data(),
                                d_nk.data(), d_nq.data(), d_nc.data(),
                                d_conv.data(), d_hist.data(),
                                n, hc, D, K, dil, eps, nullptr);
    Q4_EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<float> got_res, got_hist;
    d_res.download(got_res);
    d_hist.download(got_hist);

    const ParityMetrics m_res = compute_parity(got_res, ref_res);
    const ParityMetrics m_hist = compute_parity(got_hist, ref_hist);
    Q4_EXPECT_TRUE(m_res.max_abs_err < 5e-4f);
    Q4_EXPECT_TRUE(m_res.cosine_sim > 0.9999);
    Q4_EXPECT_TRUE(m_hist.max_abs_err < 5e-4f);
    Q4_EXPECT_TRUE(m_hist.cosine_sim > 0.9999);

    // Chunked equivalence: 4 tokens + 6 tokens must match 10-token one-shot
    d_res.upload(h_res);
    d_hist.upload(h_hist_init);
    q4::cuda::ple_gate_and_conv(d_res.data(), d_key.data(), d_v.data(),
                                d_nk.data(), d_nq.data(), d_nc.data(),
                                d_conv.data(), d_hist.data(),
                                4, hc, D, K, dil, eps, nullptr);
    q4::cuda::ple_gate_and_conv(d_res.data() + static_cast<size_t>(4) * HD,
                                d_key.data() + static_cast<size_t>(4) * HD,
                                d_v.data() + static_cast<size_t>(4) * D,
                                d_nk.data(), d_nq.data(), d_nc.data(),
                                d_conv.data(), d_hist.data(),
                                6, hc, D, K, dil, eps, nullptr);
    Q4_EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<float> got_res_chunked, got_hist_chunked;
    d_res.download(got_res_chunked);
    d_hist.download(got_hist_chunked);
    Q4_EXPECT_TRUE(compute_parity(got_res_chunked, ref_res).max_abs_err < 5e-4f);
    Q4_EXPECT_TRUE(compute_parity(got_hist_chunked, ref_hist).max_abs_err < 5e-4f);
}

Q4_TEST(gated_deltanet_6_tokens_sigmoid_and_silu) {
    constexpr int n = 6;
    constexpr int kh = 16;
    constexpr int vh = 32;
    constexpr int d = 128;
    constexpr int K = 4;
    constexpr int kd = kh * d;
    constexpr int vd = vh * d;
    constexpr int qkv_dim = 2 * kd + vd;
    constexpr int stride = qkv_dim + vd;
    constexpr float eps = 1e-6f;

    Rng rng(0x5555ULL);
    std::vector<float> h_qkv_z(static_cast<size_t>(n) * stride);
    std::vector<float> h_ba(static_cast<size_t>(n) * 2 * vh);
    std::vector<float> h_w_conv(static_cast<size_t>(qkv_dim) * K);
    std::vector<float> h_conv_init(static_cast<size_t>(K - 1) * qkv_dim);
    std::vector<float> h_ssm_a(vh);
    std::vector<float> h_ssm_dt(vh);
    std::vector<float> h_ssm_norm(d);
    std::vector<float> h_S_init(static_cast<size_t>(vh) * d * d);

    for (float& x : h_qkv_z) x = rng.next_uniform(-1.0f, 1.0f);
    for (float& x : h_ba) x = rng.next_uniform(-1.5f, 1.5f);
    for (float& x : h_w_conv) x = rng.next_uniform(-0.4f, 0.4f);
    for (float& x : h_conv_init) x = rng.next_uniform(-0.8f, 0.8f);
    for (float& x : h_ssm_a) x = -std::exp(rng.next_uniform(-2.0f, 0.5f));
    for (float& x : h_ssm_dt) x = rng.next_uniform(-0.5f, 0.5f);
    for (float& x : h_ssm_norm) x = rng.next_uniform(0.5f, 1.5f);
    for (float& x : h_S_init) x = rng.next_uniform(-0.1f, 0.1f);

    for (int gate_mode = 0; gate_mode < 2; ++gate_mode) {
        const bool sigmoid_gate = (gate_mode == 0);
        std::vector<float> ref_qkv_z = h_qkv_z;
        std::vector<float> ref_conv = h_conv_init;
        std::vector<float> ref_S = h_S_init;
        std::vector<float> ref_out;
        cpu_gdn_forward(ref_qkv_z, h_ba, h_w_conv, ref_conv, h_ssm_a, h_ssm_dt, h_ssm_norm,
                        ref_S, ref_out, n, kh, vh, d, stride, K, eps, sigmoid_gate);

        DeviceVec<float> d_qkv_z, d_ba, d_w_conv, d_conv, d_a, d_dt, d_norm, d_S, d_out;
        d_qkv_z.upload(h_qkv_z);
        d_ba.upload(h_ba);
        d_w_conv.upload(h_w_conv);
        d_conv.upload(h_conv_init);
        d_a.upload(h_ssm_a);
        d_dt.upload(h_ssm_dt);
        d_norm.upload(h_ssm_norm);
        d_S.upload(h_S_init);
        d_out.resize(static_cast<size_t>(n) * vd);

        // Step-by-step chunked (2 tokens then 4 tokens) vs 6-token CPU reference
        q4::cuda::gdn_conv1d_silu(d_qkv_z.data(), d_w_conv.data(), d_conv.data(), 2, qkv_dim, stride, K, nullptr);
        q4::cuda::gdn_l2_norm_qk(d_qkv_z.data(), 2, kh, d, stride, eps, nullptr);
        q4::cuda::gdn_recurrence_and_norm(d_qkv_z.data(), d_ba.data(), d_a.data(), d_dt.data(), d_norm.data(),
                                          d_S.data(), d_out.data(), 2, kh, vh, d, stride, eps, sigmoid_gate, nullptr);

        q4::cuda::gdn_conv1d_silu(d_qkv_z.data() + static_cast<size_t>(2) * stride,
                                  d_w_conv.data(), d_conv.data(), 4, qkv_dim, stride, K, nullptr);
        q4::cuda::gdn_l2_norm_qk(d_qkv_z.data() + static_cast<size_t>(2) * stride, 4, kh, d, stride, eps, nullptr);
        q4::cuda::gdn_recurrence_and_norm(d_qkv_z.data() + static_cast<size_t>(2) * stride,
                                          d_ba.data() + static_cast<size_t>(2) * 2 * vh,
                                          d_a.data(), d_dt.data(), d_norm.data(),
                                          d_S.data(), d_out.data() + static_cast<size_t>(2) * vd,
                                          4, kh, vh, d, stride, eps, sigmoid_gate, nullptr);
        Q4_EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<float> got_out, got_conv, got_S;
        d_out.download(got_out);
        d_conv.download(got_conv);
        d_S.download(got_S);

        const ParityMetrics m_out = compute_parity(got_out, ref_out);
        const ParityMetrics m_conv = compute_parity(got_conv, ref_conv);
        const ParityMetrics m_S = compute_parity(got_S, ref_S);
        Q4_EXPECT_TRUE(m_out.max_abs_err < 5e-4f);
        Q4_EXPECT_TRUE(m_out.cosine_sim > 0.9999);
        Q4_EXPECT_TRUE(m_conv.max_abs_err < 5e-4f);
        Q4_EXPECT_TRUE(m_S.max_abs_err < 5e-4f);
        Q4_EXPECT_TRUE(m_S.cosine_sim > 0.9999);

        // Also verify 6x single-token decode (n=1) equivalence
        d_qkv_z.upload(h_qkv_z);
        d_conv.upload(h_conv_init);
        d_S.upload(h_S_init);
        for (int t = 0; t < n; ++t) {
            q4::cuda::gdn_conv1d_silu(d_qkv_z.data() + static_cast<size_t>(t) * stride,
                                      d_w_conv.data(), d_conv.data(), 1, qkv_dim, stride, K, nullptr);
            q4::cuda::gdn_l2_norm_qk(d_qkv_z.data() + static_cast<size_t>(t) * stride,
                                     1, kh, d, stride, eps, nullptr);
            q4::cuda::gdn_recurrence_and_norm(d_qkv_z.data() + static_cast<size_t>(t) * stride,
                                              d_ba.data() + static_cast<size_t>(t) * 2 * vh,
                                              d_a.data(), d_dt.data(), d_norm.data(),
                                              d_S.data(), d_out.data() + static_cast<size_t>(t) * vd,
                                              1, kh, vh, d, stride, eps, sigmoid_gate, nullptr);
        }
        Q4_EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        d_out.download(got_out);
        d_S.download(got_S);
        Q4_EXPECT_TRUE(compute_parity(got_out, ref_out).max_abs_err < 5e-4f);
        Q4_EXPECT_TRUE(compute_parity(got_S, ref_S).max_abs_err < 5e-4f);
    }
}

Q4_TEST(qsa_sparse_and_dense_gqa_q8_attention) {
    constexpr int n_head = 16;
    constexpr int n_kv = 2;
    constexpr int head_dim = 256;
    constexpr int n_rot = 64;
    constexpr float rope_base = 1e7f;
    constexpr float eps = 1e-6f;
    constexpr int idx_heads = 4;
    constexpr int idx_dim = 128;
    constexpr int kpool = 4;
    constexpr int topk = 16;       // 4 blocks -> sparse triggers at pos >= 19 (nv = 5 > 4)
    constexpr int n_ctx = 32;
    constexpr int max_sel = topk + kpool;

    Rng rng(0x6666ULL);
    const int n_total = 26;
    std::vector<float> h_qg(static_cast<size_t>(n_total) * n_head * 2 * head_dim);
    std::vector<float> h_k(static_cast<size_t>(n_total) * n_kv * head_dim);
    std::vector<float> h_v(static_cast<size_t>(n_total) * n_kv * head_dim);
    std::vector<float> h_qn(head_dim), h_kn(head_dim);
    std::vector<float> h_ixq(static_cast<size_t>(n_total) * idx_heads * idx_dim);
    std::vector<float> h_ixk(static_cast<size_t>(n_total) * idx_dim);
    std::vector<float> h_iqn(idx_dim), h_ikn(idx_dim);

    for (float& x : h_qg) x = rng.next_uniform(-1.0f, 1.0f);
    for (float& x : h_k) x = rng.next_uniform(-1.0f, 1.0f);
    for (float& x : h_v) x = rng.next_uniform(-1.0f, 1.0f);
    for (float& x : h_qn) x = rng.next_uniform(0.5f, 1.5f);
    for (float& x : h_kn) x = rng.next_uniform(0.5f, 1.5f);
    for (float& x : h_ixq) x = rng.next_uniform(-1.0f, 1.0f);
    for (float& x : h_ixk) x = rng.next_uniform(-1.0f, 1.0f);
    for (float& x : h_iqn) x = rng.next_uniform(0.5f, 1.5f);
    for (float& x : h_ikn) x = rng.next_uniform(0.5f, 1.5f);

    // CPU reference over two chunks: [0..14) dense, then [14..26) crossing dense->sparse boundary
    std::vector<float> ref_qg = h_qg;
    std::vector<float> ref_k = h_k;
    std::vector<int8_t> ref_q8_k(static_cast<size_t>(n_ctx) * n_kv * head_dim, 0);
    std::vector<float> ref_sc_k(static_cast<size_t>(n_ctx) * n_kv * (head_dim / 32), 0.0f);
    std::vector<int8_t> ref_q8_v(static_cast<size_t>(n_ctx) * n_kv * head_dim, 0);
    std::vector<float> ref_sc_v(static_cast<size_t>(n_ctx) * n_kv * (head_dim / 32), 0.0f);
    cpu_qk_norm_rope_kv_quant(ref_qg, ref_k, h_v, h_qn, h_kn,
                              ref_q8_k, ref_sc_k, ref_q8_v, ref_sc_v,
                              n_total, 0, n_head, n_kv, head_dim, n_rot, rope_base, eps);

    std::vector<uint16_t> ref_ix_raw(static_cast<size_t>(n_ctx) * idx_dim, 0);
    std::vector<float> ref_ix_pool(static_cast<size_t>(n_ctx / kpool + 1) * idx_dim, 0.0f);
    std::vector<int32_t> ref_sel_pos, ref_sel_cnt;
    cpu_qsa_indexer_select(h_ixq, h_ixk, h_iqn, h_ikn, ref_ix_raw, ref_ix_pool,
                           ref_sel_pos, ref_sel_cnt, n_total, 0, n_ctx, idx_heads, idx_dim,
                           kpool, topk, n_rot, rope_base, eps);

    std::vector<float> ref_out_q8, ref_out_fp32;
    cpu_gqa_attention_q8(ref_qg, ref_q8_k, ref_sc_k, ref_q8_v, ref_sc_v,
                         ref_sel_pos, ref_sel_cnt, ref_out_q8,
                         n_total, 0, n_head, n_kv, head_dim, max_sel);
    cpu_gqa_attention_fp32(ref_qg, ref_k, h_v, ref_sel_pos, ref_sel_cnt, ref_out_fp32,
                           n_total, 0, n_head, n_kv, head_dim, max_sel);

    // CUDA execution in 2 stages: [0..14) prefill + [14..26) mixed dense->sparse
    DeviceVec<float> d_qg, d_k, d_v, d_qn, d_kn, d_ixq, d_ixk, d_iqn, d_ikn;
    DeviceVec<int8_t> d_q8_k(static_cast<size_t>(n_ctx) * n_kv * head_dim);
    DeviceVec<float> d_sc_k(static_cast<size_t>(n_ctx) * n_kv * (head_dim / 32));
    DeviceVec<int8_t> d_q8_v(static_cast<size_t>(n_ctx) * n_kv * head_dim);
    DeviceVec<float> d_sc_v(static_cast<size_t>(n_ctx) * n_kv * (head_dim / 32));
    DeviceVec<uint16_t> d_ix_raw(static_cast<size_t>(n_ctx) * idx_dim);
    DeviceVec<float> d_ix_pool(static_cast<size_t>(n_ctx / kpool + 1) * idx_dim);
    DeviceVec<int32_t> d_sel_pos(static_cast<size_t>(n_total) * max_sel);
    DeviceVec<int32_t> d_sel_cnt(n_total);
    DeviceVec<float> d_out(static_cast<size_t>(n_total) * n_head * head_dim);

    d_qg.upload(h_qg);
    d_k.upload(h_k);
    d_v.upload(h_v);
    d_qn.upload(h_qn);
    d_kn.upload(h_kn);
    d_ixq.upload(h_ixq);
    d_ixk.upload(h_ixk);
    d_iqn.upload(h_iqn);
    d_ikn.upload(h_ikn);
    d_q8_k.zero();
    d_sc_k.zero();
    d_q8_v.zero();
    d_sc_v.zero();
    d_ix_raw.zero();
    d_ix_pool.zero();

    for (auto [p0, cn] : std::vector<std::pair<int, int>>{{0, 14}, {14, 12}}) {
        const size_t qg_off = static_cast<size_t>(p0) * n_head * 2 * head_dim;
        const size_t kv_off = static_cast<size_t>(p0) * n_kv * head_dim;
        q4::cuda::qk_norm_rope_kv_quant(
            d_qg.data() + qg_off, d_k.data() + kv_off, d_v.data() + kv_off,
            d_qn.data(), d_kn.data(),
            d_q8_k.data(), d_sc_k.data(), d_q8_v.data(), d_sc_v.data(),
            cn, p0, n_head, n_kv, head_dim, n_rot, rope_base, eps, nullptr);
        q4::cuda::qsa_indexer_select(
            d_ixq.data() + static_cast<size_t>(p0) * idx_heads * idx_dim,
            d_ixk.data() + static_cast<size_t>(p0) * idx_dim,
            d_iqn.data(), d_ikn.data(),
            d_ix_raw.data(), d_ix_pool.data(),
            d_sel_pos.data() + static_cast<size_t>(p0) * max_sel,
            d_sel_cnt.data() + p0,
            cn, p0, n_ctx, idx_heads, idx_dim, kpool, topk, n_rot, rope_base, eps, nullptr);
        q4::cuda::gqa_sparse_attention_gated(
            d_qg.data() + qg_off,
            d_q8_k.data(), d_sc_k.data(), d_q8_v.data(), d_sc_v.data(),
            d_sel_pos.data() + static_cast<size_t>(p0) * max_sel,
            d_sel_cnt.data() + p0,
            d_out.data() + static_cast<size_t>(p0) * n_head * head_dim,
            cn, p0, n_head, n_kv, head_dim, max_sel, nullptr);
    }
    Q4_EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<float> got_qg, got_sc_k, got_sc_v, got_ix_pool, got_out;
    std::vector<int8_t> got_q8_k, got_q8_v;
    std::vector<uint16_t> got_ix_raw;
    std::vector<int32_t> got_sel_pos, got_sel_cnt;
    d_qg.download(got_qg);
    d_q8_k.download(got_q8_k);
    d_sc_k.download(got_sc_k);
    d_q8_v.download(got_q8_v);
    d_sc_v.download(got_sc_v);
    d_ix_raw.download(got_ix_raw);
    d_ix_pool.download(got_ix_pool);
    d_sel_pos.download(got_sel_pos);
    d_sel_cnt.download(got_sel_cnt);
    d_out.download(got_out);

    Q4_EXPECT_TRUE(compute_parity(got_qg, ref_qg).max_abs_err < 5e-4f);
    Q4_EXPECT_TRUE(compute_parity(got_sc_k, ref_sc_k).max_abs_err < 1e-5f);
    Q4_EXPECT_TRUE(compute_parity(got_sc_v, ref_sc_v).max_abs_err < 1e-5f);
    Q4_EXPECT_TRUE(compute_parity(got_ix_pool, ref_ix_pool).max_abs_err < 5e-4f);

    for (int t = 0; t < n_total; ++t) {
        Q4_EXPECT_EQ(got_sel_cnt[t], ref_sel_cnt[t]);
        if (ref_sel_cnt[t] > 0) {
            std::set<int32_t> s_got(
                got_sel_pos.begin() + static_cast<size_t>(t) * max_sel,
                got_sel_pos.begin() + static_cast<size_t>(t) * max_sel + got_sel_cnt[t]);
            std::set<int32_t> s_ref(
                ref_sel_pos.begin() + static_cast<size_t>(t) * max_sel,
                ref_sel_pos.begin() + static_cast<size_t>(t) * max_sel + ref_sel_cnt[t]);
            Q4_EXPECT_EQ(s_got.size(), static_cast<size_t>(ref_sel_cnt[t]));
            Q4_EXPECT_TRUE(s_got == s_ref);
        }
    }

    const ParityMetrics m_q8 = compute_parity(got_out, ref_out_q8);
    const ParityMetrics m_fp32 = compute_parity(got_out, ref_out_fp32);
    Q4_EXPECT_TRUE(m_q8.max_abs_err < 5e-4f);
    Q4_EXPECT_TRUE(m_q8.cosine_sim > 0.9999);
    Q4_EXPECT_TRUE(m_fp32.max_abs_err < 2e-2f);
    Q4_EXPECT_TRUE(m_fp32.cosine_sim > 0.9999);

    // Dense fallback via nullptr sel_pos / sel_cnt (tokens 0..7)
    DeviceVec<float> d_out_dense(static_cast<size_t>(8) * n_head * head_dim);
    q4::cuda::gqa_sparse_attention_gated(
        d_qg.data(),
        d_q8_k.data(), d_sc_k.data(), d_q8_v.data(), d_sc_v.data(),
        nullptr, nullptr,
        d_out_dense.data(),
        8, 0, n_head, n_kv, head_dim, 0, nullptr);
    Q4_EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<float> got_dense;
    d_out_dense.download(got_dense);
    std::vector<float> ref_dense_8(ref_out_q8.begin(), ref_out_q8.begin() + static_cast<size_t>(8) * n_head * head_dim);
    Q4_EXPECT_TRUE(compute_parity(got_dense, ref_dense_8).max_abs_err < 5e-4f);

    // Full Qwen4 scale QSA test (topk=2048, kpool=4, nv=525 > 512)
    constexpr int q_topk = 2048;
    constexpr int q_nctx = 2112;
    constexpr int q_n = 2; // decode at pos0 = 2101 (nv=525, ntail=2) and 2102 (nv=525, ntail=3)
    constexpr int q_pos0 = 2101;
    std::vector<float> h_q_ixq(static_cast<size_t>(q_n) * idx_heads * idx_dim);
    std::vector<uint16_t> h_q_ixraw(static_cast<size_t>(q_nctx) * idx_dim, 0);
    std::vector<float> h_q_ixpool(static_cast<size_t>(q_nctx / kpool + 1) * idx_dim, 0.0f);
    for (float& x : h_q_ixq) x = rng.next_uniform(-1.0f, 1.0f);
    for (int p = 0; p < q_pos0; ++p) {
        for (int i = 0; i < idx_dim; ++i) {
            h_q_ixraw[static_cast<size_t>(p) * idx_dim + i] = fp32_to_fp16_round(rng.next_uniform(-1.0f, 1.0f));
        }
    }
    for (int b = 0; b < q_pos0 / kpool; ++b) {
        float* dst = &h_q_ixpool[static_cast<size_t>(b) * idx_dim];
        for (int j = 0; j < kpool; ++j) {
            for (int i = 0; i < idx_dim; ++i) {
                dst[i] += 0.25f * q4::fp16_to_fp32(h_q_ixraw[(static_cast<size_t>(b) * kpool + j) * idx_dim + i]);
            }
        }
        cpu_rmsnorm(dst, dst, h_ikn.data(), idx_dim, eps);
        cpu_rope_neox(dst, n_rot, b * kpool, rope_base);
    }
    std::vector<float> h_q_ixk(static_cast<size_t>(q_n) * idx_dim);
    for (float& x : h_q_ixk) x = rng.next_uniform(-1.0f, 1.0f);

    std::vector<uint16_t> ref_q_raw = h_q_ixraw;
    std::vector<float> ref_q_pool = h_q_ixpool;
    std::vector<int32_t> ref_q_pos, ref_q_cnt;
    cpu_qsa_indexer_select(h_q_ixq, h_q_ixk, h_iqn, h_ikn, ref_q_raw, ref_q_pool,
                           ref_q_pos, ref_q_cnt, q_n, q_pos0, q_nctx, idx_heads, idx_dim,
                           kpool, q_topk, n_rot, rope_base, eps);

    DeviceVec<float> d_q_ixq, d_q_ixk, d_q_pool;
    DeviceVec<uint16_t> d_q_raw;
    DeviceVec<int32_t> d_q_pos(static_cast<size_t>(q_n) * (q_topk + kpool)), d_q_cnt(q_n);
    d_q_ixq.upload(h_q_ixq);
    d_q_ixk.upload(h_q_ixk);
    d_q_raw.upload(h_q_ixraw);
    d_q_pool.upload(h_q_ixpool);
    q4::cuda::qsa_indexer_select(
        d_q_ixq.data(), d_q_ixk.data(), d_iqn.data(), d_ikn.data(),
        d_q_raw.data(), d_q_pool.data(), d_q_pos.data(), d_q_cnt.data(),
        q_n, q_pos0, q_nctx, idx_heads, idx_dim, kpool, q_topk, n_rot, rope_base, eps, nullptr);
    Q4_EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<int32_t> got_q_pos, got_q_cnt;
    d_q_pos.download(got_q_pos);
    d_q_cnt.download(got_q_cnt);
    for (int t = 0; t < q_n; ++t) {
        Q4_EXPECT_EQ(got_q_cnt[t], ref_q_cnt[t]);
        std::set<int32_t> s_got(
            got_q_pos.begin() + static_cast<size_t>(t) * (q_topk + kpool),
            got_q_pos.begin() + static_cast<size_t>(t) * (q_topk + kpool) + got_q_cnt[t]);
        std::set<int32_t> s_ref(
            ref_q_pos.begin() + static_cast<size_t>(t) * (q_topk + kpool),
            ref_q_pos.begin() + static_cast<size_t>(t) * (q_topk + kpool) + ref_q_cnt[t]);
        Q4_EXPECT_EQ(s_got.size(), static_cast<size_t>(ref_q_cnt[t]));
        Q4_EXPECT_TRUE(s_got == s_ref);
    }
}

int main() {
    return q4test::run_all();
}
