#include "test_framework.h"
#include "core/profiler.h"
#include "core/status.h"
#include "core/types.h"
#include "gguf/gguf_reader.h"
#include "gguf/qwen4_config.h"
#include "memory/expert_cache.h"
#include "memory/nvme_store.h"
#include "memory/vram_budget.h"

#include <cuda_runtime.h>
#include <windows.h>
#include <winioctl.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr size_t kMiB = 1024ULL * 1024ULL;
constexpr size_t kGiB = 1024ULL * 1024ULL * 1024ULL;

struct TempFileGuard {
    std::filesystem::path path;
    explicit TempFileGuard(const std::wstring& filename)
        : path(std::filesystem::temp_directory_path() / filename) {}
    ~TempFileGuard() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

struct CudaStreamGuard {
    cudaStream_t stream = nullptr;
    ~CudaStreamGuard() {
        if (stream != nullptr) {
            cudaStreamDestroy(stream);
        }
    }
};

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
    std::vector<uint8_t>& bytes() { return buf_; }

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

uint8_t expected_expert_byte(uint16_t layer, uint16_t eid, uint8_t kind, size_t offset) {
    uint64_t x = static_cast<uint64_t>(layer) * 0x9E3779B97F4A7C15ULL ^
                 static_cast<uint64_t>(eid) * 0xBF58476D1CE4E5B9ULL ^
                 static_cast<uint64_t>(kind) * 0x94D049BB133111EBULL ^
                 static_cast<uint64_t>(offset) * 0x2545F4914F6CDD1DULL;
    x ^= x >> 33;
    x *= 0xFF51AFD7ED558CCDULL;
    x ^= x >> 33;
    return static_cast<uint8_t>(x & 0xFFu);
}

bool write_sparse_gguf(const std::filesystem::path& path,
                       const std::vector<uint8_t>& header,
                       uint64_t total_file_size) {
    HANDLE h = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return false;
    }
    DWORD bytes_ret = 0;
    DeviceIoControl(h, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &bytes_ret, nullptr);

    size_t written_total = 0;
    while (written_total < header.size()) {
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(header.size() - written_total, 1u << 20));
        DWORD written = 0;
        if (!WriteFile(h, header.data() + written_total, chunk, &written, nullptr) || written != chunk) {
            CloseHandle(h);
            return false;
        }
        written_total += written;
    }

    LARGE_INTEGER li{};
    li.QuadPart = static_cast<LONGLONG>(total_file_size);
    if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN) || !SetEndOfFile(h)) {
        CloseHandle(h);
        return false;
    }
    CloseHandle(h);
    return true;
}

bool has_gpu_device() {
    int dev_cnt = 0;
    const cudaError_t err = cudaGetDeviceCount(&dev_cnt);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return dev_cnt > 0;
}

void build_budget_test_gguf_40l(const std::filesystem::path& path, bool heterogeneous_mtp = false) {
    const uint32_t n_layers = 40;
    const uint32_t nextn = 1;
    const uint32_t block_count = n_layers + nextn;
    const uint64_t dim = 2048;
    const uint64_t hc = 4;
    const uint64_t hc_lr = 256;
    const uint64_t n_head = 16;
    const uint64_t n_kv = 2;
    const uint64_t head_dim = 256;
    const uint64_t n_rot = 64;
    const uint64_t n_exp = 256;
    const uint64_t n_exp_used = 8;
    const uint64_t ff_exp = 512;
    const uint64_t ff_shexp = 512;
    const uint64_t ssm_conv_k = 4;
    const uint64_t ssm_d = 128;
    const uint64_t ssm_kh = 16;
    const uint64_t ssm_vh = 32;
    const uint64_t ssm_inner = ssm_vh * ssm_d; // 4096
    const uint64_t idx_heads = 4;
    const uint64_t idx_dim = 128;
    const uint64_t ple_dim = 128;
    const uint64_t ple_rows = 32;
    const uint64_t vocab = 248320;

    std::vector<TensorSpec> specs = {
        {"token_embd.weight", {dim, vocab}, q4::GGMLType::Q8_0},
        {"output.weight", {dim, vocab}, q4::GGMLType::Q8_0},
        {"output_hc_norm.weight", {hc * dim}, q4::GGMLType::F32},
        {"output_hc_down.weight", {hc * dim, hc_lr}, q4::GGMLType::Q8_0},
        {"output_hc_up.weight", {hc_lr, hc * dim}, q4::GGMLType::Q8_0},
        {"per_layer_token_embd.weight", {ple_dim, ple_rows}, q4::GGMLType::Q4_0},
    };

    std::vector<bool> recurrent(block_count, false);
    std::vector<int32_t> compress(block_count, 0);
    for (uint32_t l = 0; l < n_layers; ++l) {
        if ((l % 4) != 3) {
            recurrent[l] = true;
        } else {
            recurrent[l] = false;
            compress[l] = 4;
        }
    }
    recurrent[40] = false;
    compress[40] = 4;

    for (uint32_t l = 0; l < block_count; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        specs.push_back({p + "hc_attn_norm.weight", {hc * dim}, q4::GGMLType::F32});
        specs.push_back({p + "hc_attn_down_inject.weight", {hc * dim, hc_lr + hc}, q4::GGMLType::Q8_0});
        specs.push_back({p + "hc_attn_up.weight", {hc_lr, hc * dim}, q4::GGMLType::Q8_0});
        specs.push_back({p + "hc_ffn_norm.weight", {hc * dim}, q4::GGMLType::F32});
        specs.push_back({p + "hc_ffn_down_inject.weight", {hc * dim, hc_lr + hc}, q4::GGMLType::Q8_0});
        specs.push_back({p + "hc_ffn_up.weight", {hc_lr, hc * dim}, q4::GGMLType::Q8_0});
        specs.push_back({p + "ffn_gate_inp.weight", {dim, n_exp}, q4::GGMLType::F32});
        const auto exp_gate_type = (heterogeneous_mtp && l == n_layers)
                                       ? q4::GGMLType::Q8_0
                                       : (heterogeneous_mtp ? q4::GGMLType::IQ3_S : q4::GGMLType::IQ4_XS);
        const auto exp_up_type = exp_gate_type;
        const auto exp_down_type = (heterogeneous_mtp && l == n_layers)
                                       ? q4::GGMLType::Q8_0
                                       : q4::GGMLType::Q4_K;
        specs.push_back({p + "ffn_gate_exps.weight", {dim, ff_exp, n_exp}, exp_gate_type});
        specs.push_back({p + "ffn_up_exps.weight", {dim, ff_exp, n_exp}, exp_up_type});
        specs.push_back({p + "ffn_down_exps.weight", {ff_exp, dim, n_exp}, exp_down_type});
        specs.push_back({p + "ffn_gate_inp_shexp.weight", {dim}, q4::GGMLType::F32});
        specs.push_back({p + "ffn_gate_shexp.weight", {dim, ff_shexp}, q4::GGMLType::Q8_0});
        specs.push_back({p + "ffn_up_shexp.weight", {dim, ff_shexp}, q4::GGMLType::Q8_0});
        specs.push_back({p + "ffn_down_shexp.weight", {ff_shexp, dim}, q4::GGMLType::Q8_0});

        if (recurrent[l]) {
            const uint64_t qk_dim = 2 * ssm_kh * ssm_d;
            // Use Q8_0 for first 12 layers and Q4_K for remaining GDN layers to place
            // trunk_dense cleanly around ~1.69 GiB so 4.0 / 3.0 / 2.6 / 2.1 GiB hit
            // every single degradation tier deterministically.
            const auto qkv_type = (l < 16) ? q4::GGMLType::Q8_0 : q4::GGMLType::Q4_K;
            specs.push_back({p + "attn_qkv_gate.weight", {dim, qk_dim + 2 * ssm_inner}, qkv_type});
            specs.push_back({p + "ssm_beta_alpha.weight", {dim, 2 * ssm_vh}, q4::GGMLType::Q8_0});
            specs.push_back({p + "ssm_conv1d.weight", {ssm_conv_k, qk_dim + ssm_inner}, q4::GGMLType::F32});
            specs.push_back({p + "ssm_a", {ssm_vh}, q4::GGMLType::F32});
            specs.push_back({p + "ssm_dt.bias", {ssm_vh}, q4::GGMLType::F32});
            specs.push_back({p + "ssm_norm.weight", {ssm_d}, q4::GGMLType::F32});
            specs.push_back({p + "ssm_out.weight", {ssm_inner, dim}, q4::GGMLType::Q8_0});
        } else {
            specs.push_back({p + "attn_q.weight", {dim, 2 * n_head * head_dim}, q4::GGMLType::Q8_0});
            specs.push_back({p + "attn_k.weight", {dim, n_kv * head_dim}, q4::GGMLType::Q8_0});
            specs.push_back({p + "attn_v.weight", {dim, n_kv * head_dim}, q4::GGMLType::Q8_0});
            specs.push_back({p + "attn_output.weight", {n_head * head_dim, dim}, q4::GGMLType::Q8_0});
            specs.push_back({p + "attn_q_norm.weight", {head_dim}, q4::GGMLType::F32});
            specs.push_back({p + "attn_k_norm.weight", {head_dim}, q4::GGMLType::F32});
            specs.push_back({p + "indexer.q_proj.weight", {dim, idx_heads * idx_dim}, q4::GGMLType::BF16});
            specs.push_back({p + "indexer.k_proj.weight", {dim, idx_dim}, q4::GGMLType::BF16});
            specs.push_back({p + "indexer.q_norm.weight", {idx_dim}, q4::GGMLType::F32});
            specs.push_back({p + "indexer.k_norm.weight", {idx_dim}, q4::GGMLType::F32});
        }

        if (l == 1) {
            specs.push_back({p + "ple_key.weight", {dim, hc * dim}, q4::GGMLType::Q8_0});
            specs.push_back({p + "ple_value.weight", {dim, dim}, q4::GGMLType::Q8_0});
            specs.push_back({p + "ple_conv1d.weight", {4, hc * dim}, q4::GGMLType::BF16});
            specs.push_back({p + "ple_norm_key.weight", {hc * dim}, q4::GGMLType::F32});
            specs.push_back({p + "ple_norm_query.weight", {hc * dim}, q4::GGMLType::F32});
            specs.push_back({p + "ple_norm_conv.weight", {hc * dim}, q4::GGMLType::F32});
        }
        if (l == block_count - 1) {
            specs.push_back({p + "nextn.eh_proj.weight", {2 * dim, dim}, q4::GGMLType::Q8_0});
            specs.push_back({p + "nextn.enorm.weight", {dim}, q4::GGMLType::F32});
            specs.push_back({p + "nextn.hnorm.weight", {hc * dim}, q4::GGMLType::F32});
            specs.push_back({p + "nextn.hc_head_norm.weight", {hc * dim}, q4::GGMLType::F32});
            specs.push_back({p + "nextn.hc_head_down.weight", {hc * dim, hc_lr}, q4::GGMLType::Q8_0});
            specs.push_back({p + "nextn.hc_head_up.weight", {hc_lr, hc * dim}, q4::GGMLType::Q8_0});
        }
    }

    std::vector<uint64_t> ple_off(16);
    std::vector<uint64_t> ple_voc(16, 2);
    for (size_t i = 0; i < 16; ++i) ple_off[i] = i * 2;

    GgufBuilder b;
    b.write_header(3, specs.size(), 39);
    b.write_kv_str("general.architecture", "qwen4exp");
    b.write_kv_u32("qwen4exp.block_count", block_count);
    b.write_kv_u32("qwen4exp.context_length", 1048576);
    b.write_kv_u32("qwen4exp.embedding_length", static_cast<uint32_t>(dim));
    b.write_kv_u32("qwen4exp.attention.head_count", static_cast<uint32_t>(n_head));
    b.write_kv_u32("qwen4exp.attention.head_count_kv", static_cast<uint32_t>(n_kv));
    b.write_kv_f32("qwen4exp.rope.freq_base", 1e7f);
    b.write_kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    b.write_kv_u32("qwen4exp.expert_count", static_cast<uint32_t>(n_exp));
    b.write_kv_u32("qwen4exp.expert_used_count", static_cast<uint32_t>(n_exp_used));
    b.write_kv_u32("qwen4exp.attention.key_length", static_cast<uint32_t>(head_dim));
    b.write_kv_u32("qwen4exp.attention.value_length", static_cast<uint32_t>(head_dim));
    b.write_kv_u32("qwen4exp.expert_feed_forward_length", static_cast<uint32_t>(ff_exp));
    b.write_kv_u32("qwen4exp.expert_shared_feed_forward_length", static_cast<uint32_t>(ff_shexp));
    b.write_kv_u32("qwen4exp.nextn_predict_layers", nextn);
    b.write_kv_u32("qwen4exp.ssm.conv_kernel", static_cast<uint32_t>(ssm_conv_k));
    b.write_kv_u32("qwen4exp.ssm.state_size", static_cast<uint32_t>(ssm_d));
    b.write_kv_u32("qwen4exp.ssm.group_count", static_cast<uint32_t>(ssm_kh));
    b.write_kv_u32("qwen4exp.ssm.time_step_rank", static_cast<uint32_t>(ssm_vh));
    b.write_kv_u32("qwen4exp.ssm.inner_size", static_cast<uint32_t>(ssm_inner));
    b.write_kv_bool_array("qwen4exp.attention.recurrent_layers", recurrent);
    b.write_kv_u32("qwen4exp.full_attention_interval", 4);
    b.write_kv_u32("qwen4exp.rope.dimension_count", static_cast<uint32_t>(n_rot));
    b.write_kv_u32("qwen4exp.hyper_connection.count", static_cast<uint32_t>(hc));
    b.write_kv_u32("qwen4exp.hyper_connection.low_rank", static_cast<uint32_t>(hc_lr));
    b.write_kv_u32("qwen4exp.attention.indexer.head_count", static_cast<uint32_t>(idx_heads));
    b.write_kv_u32("qwen4exp.attention.indexer.key_length", static_cast<uint32_t>(idx_dim));
    b.write_kv_u32("qwen4exp.attention.indexer.top_k", 2048);
    b.write_kv_i32_array("qwen4exp.attention.compress_ratios", compress);
    b.write_kv_i32_array("qwen4exp.ple.layers", {1});
    b.write_kv_u32("qwen4exp.ple.ngram_size", 3);
    b.write_kv_u32("qwen4exp.ple.heads_per_ngram", 8);
    b.write_kv_u32("qwen4exp.ple.conv_kernel", 4);
    b.write_kv_u32("qwen4exp.ple.eos_token_id", 2);
    b.write_kv_u32("qwen4exp.ple.image_token_id", 3);
    b.write_kv_u32("qwen4exp.embedding_length_per_layer_input", static_cast<uint32_t>(ple_dim));
    b.write_kv_u64_array("qwen4exp.ple.layer_multipliers", {11ULL, 22ULL, 33ULL});
    b.write_kv_u64_array("qwen4exp.ple.head_offsets", ple_off);
    b.write_kv_u64_array("qwen4exp.ple.head_vocab_sizes", ple_voc);

    uint64_t cur_off = 0;
    for (auto& s : specs) {
        s.n_bytes = compute_tensor_bytes(s.type, s.dims);
        s.rel_offset = cur_off;
        b.write_tensor_info(s.name, s.dims, static_cast<uint32_t>(s.type), cur_off);
        cur_off += ((s.n_bytes + 31ULL) & ~31ULL);
    }
    b.pad_to(32);

    const uint64_t total_size = static_cast<uint64_t>(b.bytes().size()) + cur_off;
    Q4_EXPECT_TRUE(write_sparse_gguf(path, b.bytes(), total_size));
}

struct Synthetic2x16Layout {
    uint16_t n_layers = 2;
    uint16_t n_expert = 16;
    q4::GGMLType t_gate[2] = {q4::GGMLType::IQ3_S, q4::GGMLType::IQ4_XS};
    q4::GGMLType t_up[2]   = {q4::GGMLType::IQ3_S, q4::GGMLType::IQ4_XS};
    q4::GGMLType t_down[2] = {q4::GGMLType::Q4_K,  q4::GGMLType::Q8_0};
    size_t gate_bytes[2] = {};
    size_t up_bytes[2] = {};
    size_t down_bytes[2] = {};
};

Synthetic2x16Layout build_synthetic_2x16_gguf(const std::filesystem::path& path) {
    Synthetic2x16Layout layout;
    const uint32_t block_count = 2;
    const uint64_t dim = 256;
    const uint64_t hc = 4;
    const uint64_t hc_lr = 32;
    const uint64_t n_head = 4;
    const uint64_t n_kv = 2;
    const uint64_t head_dim = 64;
    const uint64_t n_rot = 16;
    const uint64_t n_exp = 16;
    const uint64_t n_exp_used = 4;
    const uint64_t ff_exp = 256;
    const uint64_t ff_shexp = 256;
    const uint64_t ssm_conv_k = 4;
    const uint64_t ssm_d = 32;
    const uint64_t ssm_kh = 2;
    const uint64_t ssm_vh = 4;
    const uint64_t ssm_inner = ssm_vh * ssm_d; // 128
    const uint64_t idx_heads = 2;
    const uint64_t idx_dim = 32;
    const uint64_t ple_dim = 32;
    const uint64_t ple_rows = 32;
    const uint64_t vocab = 64;

    std::vector<TensorSpec> specs = {
        {"token_embd.weight", {dim, vocab}, q4::GGMLType::Q8_0},
        {"output.weight", {dim, vocab}, q4::GGMLType::Q8_0},
        {"output_hc_norm.weight", {hc * dim}, q4::GGMLType::F32},
        {"output_hc_down.weight", {hc * dim, hc_lr}, q4::GGMLType::Q8_0},
        {"output_hc_up.weight", {hc_lr, hc * dim}, q4::GGMLType::Q8_0},
        {"per_layer_token_embd.weight", {ple_dim, ple_rows}, q4::GGMLType::Q4_0},
    };

    const std::vector<bool> recurrent = {true, false};
    const std::vector<int32_t> compress = {0, 4};

    for (uint32_t l = 0; l < block_count; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        specs.push_back({p + "hc_attn_norm.weight", {hc * dim}, q4::GGMLType::F32});
        specs.push_back({p + "hc_attn_down_inject.weight", {hc * dim, hc_lr + hc}, q4::GGMLType::Q8_0});
        specs.push_back({p + "hc_attn_up.weight", {hc_lr, hc * dim}, q4::GGMLType::Q8_0});
        specs.push_back({p + "hc_ffn_norm.weight", {hc * dim}, q4::GGMLType::F32});
        specs.push_back({p + "hc_ffn_down_inject.weight", {hc * dim, hc_lr + hc}, q4::GGMLType::Q8_0});
        specs.push_back({p + "hc_ffn_up.weight", {hc_lr, hc * dim}, q4::GGMLType::Q8_0});
        specs.push_back({p + "ffn_gate_inp.weight", {dim, n_exp}, q4::GGMLType::F32});
        specs.push_back({p + "ffn_gate_exps.weight", {dim, ff_exp, n_exp}, layout.t_gate[l]});
        specs.push_back({p + "ffn_up_exps.weight", {dim, ff_exp, n_exp}, layout.t_up[l]});
        specs.push_back({p + "ffn_down_exps.weight", {ff_exp, dim, n_exp}, layout.t_down[l]});
        specs.push_back({p + "ffn_gate_inp_shexp.weight", {dim}, q4::GGMLType::F32});
        specs.push_back({p + "ffn_gate_shexp.weight", {dim, ff_shexp}, q4::GGMLType::Q8_0});
        specs.push_back({p + "ffn_up_shexp.weight", {dim, ff_shexp}, q4::GGMLType::Q8_0});
        specs.push_back({p + "ffn_down_shexp.weight", {ff_shexp, dim}, q4::GGMLType::Q8_0});

        if (recurrent[l]) {
            const uint64_t qk_dim = 2 * ssm_kh * ssm_d;
            specs.push_back({p + "attn_qkv_gate.weight", {dim, qk_dim + 2 * ssm_inner}, q4::GGMLType::Q8_0});
            specs.push_back({p + "ssm_beta_alpha.weight", {dim, 2 * ssm_vh}, q4::GGMLType::Q8_0});
            specs.push_back({p + "ssm_conv1d.weight", {ssm_conv_k, qk_dim + ssm_inner}, q4::GGMLType::F32});
            specs.push_back({p + "ssm_a", {ssm_vh}, q4::GGMLType::F32});
            specs.push_back({p + "ssm_dt.bias", {ssm_vh}, q4::GGMLType::F32});
            specs.push_back({p + "ssm_norm.weight", {ssm_d}, q4::GGMLType::F32});
            specs.push_back({p + "ssm_out.weight", {ssm_inner, dim}, q4::GGMLType::Q8_0});
        } else {
            specs.push_back({p + "attn_q.weight", {dim, 2 * n_head * head_dim}, q4::GGMLType::Q8_0});
            specs.push_back({p + "attn_k.weight", {dim, n_kv * head_dim}, q4::GGMLType::Q8_0});
            specs.push_back({p + "attn_v.weight", {dim, n_kv * head_dim}, q4::GGMLType::Q8_0});
            specs.push_back({p + "attn_output.weight", {n_head * head_dim, dim}, q4::GGMLType::Q8_0});
            specs.push_back({p + "attn_q_norm.weight", {head_dim}, q4::GGMLType::F32});
            specs.push_back({p + "attn_k_norm.weight", {head_dim}, q4::GGMLType::F32});
            specs.push_back({p + "indexer.q_proj.weight", {dim, idx_heads * idx_dim}, q4::GGMLType::BF16});
            specs.push_back({p + "indexer.k_proj.weight", {dim, idx_dim}, q4::GGMLType::BF16});
            specs.push_back({p + "indexer.q_norm.weight", {idx_dim}, q4::GGMLType::F32});
            specs.push_back({p + "indexer.k_norm.weight", {idx_dim}, q4::GGMLType::F32});
        }

        if (l == 1) {
            specs.push_back({p + "ple_key.weight", {dim, hc * dim}, q4::GGMLType::Q8_0});
            specs.push_back({p + "ple_value.weight", {dim, dim}, q4::GGMLType::Q8_0});
            specs.push_back({p + "ple_conv1d.weight", {4, hc * dim}, q4::GGMLType::BF16});
            specs.push_back({p + "ple_norm_key.weight", {hc * dim}, q4::GGMLType::F32});
            specs.push_back({p + "ple_norm_query.weight", {hc * dim}, q4::GGMLType::F32});
            specs.push_back({p + "ple_norm_conv.weight", {hc * dim}, q4::GGMLType::F32});
        }

        layout.gate_bytes[l] = q4::row_bytes(layout.t_gate[l], static_cast<int64_t>(dim)) * static_cast<size_t>(ff_exp);
        layout.up_bytes[l]   = q4::row_bytes(layout.t_up[l],   static_cast<int64_t>(dim)) * static_cast<size_t>(ff_exp);
        layout.down_bytes[l] = q4::row_bytes(layout.t_down[l], static_cast<int64_t>(ff_exp)) * static_cast<size_t>(dim);
    }

    std::vector<uint64_t> ple_off(16);
    std::vector<uint64_t> ple_voc(16, 2);
    for (size_t i = 0; i < 16; ++i) ple_off[i] = i * 2;
    std::vector<std::string> tokens(vocab);
    for (size_t i = 0; i < vocab; ++i) tokens[i] = "tok" + std::to_string(i);

    GgufBuilder b;
    b.write_header(3, specs.size(), 40);
    b.write_kv_str("general.architecture", "qwen4exp");
    b.write_kv_u32("qwen4exp.block_count", block_count);
    b.write_kv_u32("qwen4exp.context_length", 4096);
    b.write_kv_u32("qwen4exp.embedding_length", static_cast<uint32_t>(dim));
    b.write_kv_u32("qwen4exp.attention.head_count", static_cast<uint32_t>(n_head));
    b.write_kv_u32("qwen4exp.attention.head_count_kv", static_cast<uint32_t>(n_kv));
    b.write_kv_f32("qwen4exp.rope.freq_base", 1e7f);
    b.write_kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    b.write_kv_u32("qwen4exp.expert_count", static_cast<uint32_t>(n_exp));
    b.write_kv_u32("qwen4exp.expert_used_count", static_cast<uint32_t>(n_exp_used));
    b.write_kv_u32("qwen4exp.attention.key_length", static_cast<uint32_t>(head_dim));
    b.write_kv_u32("qwen4exp.attention.value_length", static_cast<uint32_t>(head_dim));
    b.write_kv_u32("qwen4exp.expert_feed_forward_length", static_cast<uint32_t>(ff_exp));
    b.write_kv_u32("qwen4exp.expert_shared_feed_forward_length", static_cast<uint32_t>(ff_shexp));
    b.write_kv_u32("qwen4exp.nextn_predict_layers", 0);
    b.write_kv_u32("qwen4exp.ssm.conv_kernel", static_cast<uint32_t>(ssm_conv_k));
    b.write_kv_u32("qwen4exp.ssm.state_size", static_cast<uint32_t>(ssm_d));
    b.write_kv_u32("qwen4exp.ssm.group_count", static_cast<uint32_t>(ssm_kh));
    b.write_kv_u32("qwen4exp.ssm.time_step_rank", static_cast<uint32_t>(ssm_vh));
    b.write_kv_u32("qwen4exp.ssm.inner_size", static_cast<uint32_t>(ssm_inner));
    b.write_kv_bool_array("qwen4exp.attention.recurrent_layers", recurrent);
    b.write_kv_u32("qwen4exp.full_attention_interval", 4);
    b.write_kv_u32("qwen4exp.rope.dimension_count", static_cast<uint32_t>(n_rot));
    b.write_kv_u32("qwen4exp.hyper_connection.count", static_cast<uint32_t>(hc));
    b.write_kv_u32("qwen4exp.hyper_connection.low_rank", static_cast<uint32_t>(hc_lr));
    b.write_kv_u32("qwen4exp.attention.indexer.head_count", static_cast<uint32_t>(idx_heads));
    b.write_kv_u32("qwen4exp.attention.indexer.key_length", static_cast<uint32_t>(idx_dim));
    b.write_kv_u32("qwen4exp.attention.indexer.top_k", 2048);
    b.write_kv_i32_array("qwen4exp.attention.compress_ratios", compress);
    b.write_kv_i32_array("qwen4exp.ple.layers", {1});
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

    // Non-32-aligned offsets (shifted by 32 after first tensor, plus unaligned tensor sizes)
    // and deterministic payload bytes for all expert matrices.
    uint64_t cur_off = 0;
    for (auto& s : specs) {
        s.n_bytes = compute_tensor_bytes(s.type, s.dims);
        s.rel_offset = cur_off;
        b.write_tensor_info(s.name, s.dims, static_cast<uint32_t>(s.type), cur_off);
        cur_off += ((s.n_bytes + 31ULL) & ~31ULL);
    }
    b.pad_to(32);

    const size_t data_start = b.bytes().size();
    b.bytes().resize(data_start + static_cast<size_t>(cur_off), 0xA5u);

    auto find_spec = [&](const std::string& name) -> const TensorSpec* {
        for (const auto& s : specs) {
            if (s.name == name) return &s;
        }
        return nullptr;
    };

    for (uint16_t l = 0; l < layout.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const TensorSpec* sg = find_spec(p + "ffn_gate_exps.weight");
        const TensorSpec* su = find_spec(p + "ffn_up_exps.weight");
        const TensorSpec* sd = find_spec(p + "ffn_down_exps.weight");
        Q4_EXPECT_TRUE(sg != nullptr && su != nullptr && sd != nullptr);
        if (!sg || !su || !sd) continue;

        for (uint16_t e = 0; e < layout.n_expert; ++e) {
            uint8_t* dst_g = b.bytes().data() + data_start + sg->rel_offset + static_cast<size_t>(e) * layout.gate_bytes[l];
            for (size_t i = 0; i < layout.gate_bytes[l]; ++i) {
                dst_g[i] = expected_expert_byte(l, e, 0, i);
            }
            uint8_t* dst_u = b.bytes().data() + data_start + su->rel_offset + static_cast<size_t>(e) * layout.up_bytes[l];
            for (size_t i = 0; i < layout.up_bytes[l]; ++i) {
                dst_u[i] = expected_expert_byte(l, e, 1, i);
            }
            uint8_t* dst_d = b.bytes().data() + data_start + sd->rel_offset + static_cast<size_t>(e) * layout.down_bytes[l];
            for (size_t i = 0; i < layout.down_bytes[l]; ++i) {
                dst_d[i] = expected_expert_byte(l, e, 2, i);
            }
        }
    }

    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(b.bytes().data()), static_cast<std::streamsize>(b.bytes().size()));
    Q4_EXPECT_TRUE(static_cast<bool>(f));
    return layout;
}

bool verify_expert_host_bytes(const q4::ExpertView& v, uint16_t layer, uint16_t eid, const Synthetic2x16Layout& layout) {
    if (v.gate == nullptr || v.up == nullptr || v.down == nullptr) return false;
    if (v.t_gate != layout.t_gate[layer] || v.t_up != layout.t_up[layer] || v.t_down != layout.t_down[layer]) {
        return false;
    }
    const auto* pg = static_cast<const uint8_t*>(v.gate);
    for (size_t i = 0; i < layout.gate_bytes[layer]; ++i) {
        if (pg[i] != expected_expert_byte(layer, eid, 0, i)) return false;
    }
    const auto* pu = static_cast<const uint8_t*>(v.up);
    for (size_t i = 0; i < layout.up_bytes[layer]; ++i) {
        if (pu[i] != expected_expert_byte(layer, eid, 1, i)) return false;
    }
    const auto* pd = static_cast<const uint8_t*>(v.down);
    for (size_t i = 0; i < layout.down_bytes[layer]; ++i) {
        if (pd[i] != expected_expert_byte(layer, eid, 2, i)) return false;
    }
    return true;
}

bool verify_expert_vram_bytes(const q4::ExpertView& v, uint16_t layer, uint16_t eid, const Synthetic2x16Layout& layout) {
    if (v.tier != 1 || v.gate == nullptr || v.up == nullptr || v.down == nullptr) return false;
    if (v.t_gate != layout.t_gate[layer] || v.t_up != layout.t_up[layer] || v.t_down != layout.t_down[layer]) {
        return false;
    }
    std::vector<uint8_t> hg(layout.gate_bytes[layer]);
    std::vector<uint8_t> hu(layout.up_bytes[layer]);
    std::vector<uint8_t> hd(layout.down_bytes[layer]);
    if (cudaMemcpy(hg.data(), v.gate, hg.size(), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    if (cudaMemcpy(hu.data(), v.up, hu.size(), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    if (cudaMemcpy(hd.data(), v.down, hd.size(), cudaMemcpyDeviceToHost) != cudaSuccess) return false;

    for (size_t i = 0; i < hg.size(); ++i) {
        if (hg[i] != expected_expert_byte(layer, eid, 0, i)) return false;
    }
    for (size_t i = 0; i < hu.size(); ++i) {
        if (hu[i] != expected_expert_byte(layer, eid, 1, i)) return false;
    }
    for (size_t i = 0; i < hd.size(); ++i) {
        if (hd[i] != expected_expert_byte(layer, eid, 2, i)) return false;
    }
    return true;
}

} // namespace

Q4_TEST(vram_budget_graceful_degradation_4_0_to_2_1_gib) {
    TempFileGuard tmp(L"q4_t7_budget_40l.gguf");
    build_budget_test_gguf_40l(tmp.path);

    q4::GGUFReader r;
    Q4_EXPECT_TRUE(r.open(tmp.path.wstring()).is_ok());
    q4::Qwen4Config cfg;
    Q4_EXPECT_TRUE(q4::parse_qwen4_config(r, cfg).is_ok());

    const size_t ram_total = 16ULL * kGiB;
    const size_t ram_avail = 11ULL * kGiB;

    // 1) 4.0 GiB free VRAM: full residency (LM head + MTP + 16K ctx + large hot experts)
    q4::MemoryPlan p40;
    auto st = q4::plan_memory_budgets_for_probe(r, cfg, 4ULL * kGiB, 4ULL * kGiB,
                                                ram_total, ram_avail, 16384, 0, 256, true, p40);
    Q4_EXPECT_TRUE(st.is_ok());
    Q4_EXPECT_TRUE(p40.lm_head_on_gpu);
    Q4_EXPECT_TRUE(p40.mtp_dense_on_gpu);
    Q4_EXPECT_EQ(p40.effective_ctx, 16384);
    Q4_EXPECT_TRUE(p40.vram_hot_expert_bytes > 512ULL * kMiB);
    Q4_EXPECT_TRUE(p40.vram_fixed_bytes + p40.vram_hot_expert_bytes <= p40.vram_free_bytes - 256ULL * kMiB);
    Q4_EXPECT_TRUE(p40.ram_arena_bytes <= ram_avail - 2048ULL * kMiB);
    Q4_EXPECT_TRUE(!p40.summary.empty());

    // 2) 3.0 GiB free VRAM: shrinks hot expert cache while preserving MTP, LM head, and 16K ctx
    q4::MemoryPlan p30;
    st = q4::plan_memory_budgets_for_probe(r, cfg, 4ULL * kGiB, 3ULL * kGiB,
                                           ram_total, ram_avail, 16384, 0, 256, true, p30);
    Q4_EXPECT_TRUE(st.is_ok());
    Q4_EXPECT_TRUE(p30.vram_hot_expert_bytes < p40.vram_hot_expert_bytes);
    Q4_EXPECT_TRUE(p30.vram_fixed_bytes + p30.vram_hot_expert_bytes <= p30.vram_free_bytes - 256ULL * kMiB);

    // 3) 2.6 GiB free VRAM: hot experts = 0, disables MTP GPU, offloads LM head, preserves 16K ctx
    const size_t vram_26 = static_cast<size_t>(2.6 * static_cast<double>(kGiB));
    q4::MemoryPlan p26;
    st = q4::plan_memory_budgets_for_probe(r, cfg, 4ULL * kGiB, vram_26,
                                           ram_total, ram_avail, 16384, 0, 256, true, p26);
    Q4_EXPECT_TRUE(st.is_ok());
    Q4_EXPECT_EQ(p26.vram_hot_expert_bytes, 0u);
    Q4_EXPECT_TRUE(!p26.mtp_dense_on_gpu);
    Q4_EXPECT_TRUE(!p26.lm_head_on_gpu);
    Q4_EXPECT_EQ(p26.effective_ctx, 16384);
    Q4_EXPECT_TRUE(p26.vram_fixed_bytes <= p26.vram_free_bytes - 256ULL * kMiB);

    // 4) 2.1 GiB free VRAM: shrinks effective_ctx cleanly below 16384
    const size_t vram_21 = static_cast<size_t>(2.1 * static_cast<double>(kGiB));
    q4::MemoryPlan p21;
    st = q4::plan_memory_budgets_for_probe(r, cfg, 4ULL * kGiB, vram_21,
                                           ram_total, ram_avail, 16384, 0, 256, true, p21);
    Q4_EXPECT_TRUE(st.is_ok());
    Q4_EXPECT_EQ(p21.vram_hot_expert_bytes, 0u);
    Q4_EXPECT_TRUE(!p21.mtp_dense_on_gpu);
    Q4_EXPECT_TRUE(!p21.lm_head_on_gpu);
    Q4_EXPECT_TRUE(p21.effective_ctx < 16384);
    Q4_EXPECT_TRUE(p21.effective_ctx >= 512);
    Q4_EXPECT_TRUE(p21.vram_fixed_bytes <= p21.vram_free_bytes - 256ULL * kMiB);

    // 5) Guardrail enforcement: WDDM 256 MiB reserve & OS 2048 MiB RAM reserve cannot be bypassed
    q4::MemoryPlan p_clamp;
    st = q4::plan_memory_budgets_for_probe(r, cfg, 4ULL * kGiB, 4ULL * kGiB,
                                           ram_total, ram_avail, 16384, 15000, 64, true, p_clamp);
    Q4_EXPECT_TRUE(st.is_ok());
    Q4_EXPECT_TRUE(p_clamp.vram_fixed_bytes + p_clamp.vram_hot_expert_bytes <= 4ULL * kGiB - 256ULL * kMiB);
    Q4_EXPECT_TRUE(p_clamp.ram_arena_bytes <= ram_avail - 2048ULL * kMiB);

    // 6) Impossible VRAM fails cleanly with error status
    q4::MemoryPlan p_fail;
    st = q4::plan_memory_budgets_for_probe(r, cfg, 4ULL * kGiB, 1ULL * kGiB,
                                           ram_total, ram_avail, 16384, 0, 256, true, p_fail);
    Q4_EXPECT_TRUE(!st.is_ok());
}

Q4_TEST(vram_budget_live_ad_iq3_s_if_present) {
    const std::wstring model_path = q4test::find_model_file(L"Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf");
    if (model_path.empty() || !std::filesystem::exists(model_path)) {
        return;
    }

    q4::GGUFReader r;
    Q4_EXPECT_TRUE(r.open(model_path).is_ok());
    q4::Qwen4Config cfg;
    Q4_EXPECT_TRUE(q4::parse_qwen4_config(r, cfg).is_ok());

    if (has_gpu_device()) {
        q4::MemoryPlan live_plan;
        auto st = q4::plan_memory_budgets(r, cfg, 16384, 0, 256, true, live_plan);
        Q4_EXPECT_TRUE(st.is_ok());
        Q4_EXPECT_TRUE(live_plan.vram_total_bytes > 0u);
        Q4_EXPECT_TRUE(live_plan.ram_total_bytes > 0u);
        Q4_EXPECT_TRUE(live_plan.vram_fixed_bytes + live_plan.vram_hot_expert_bytes <=
                       live_plan.vram_free_bytes - 256ULL * kMiB);
        Q4_EXPECT_TRUE(live_plan.ram_arena_bytes <= live_plan.ram_avail_bytes - 2048ULL * kMiB);
        Q4_EXPECT_TRUE(live_plan.effective_ctx >= 512);
        Q4_EXPECT_TRUE(!live_plan.summary.empty());
        std::printf("  [live plan] %s\n", live_plan.summary.c_str());
    }

    // Deterministic probes on the real AD-IQ3_S header across 4.0 / 3.0 / 2.6 GiB
    q4::MemoryPlan a40, a30, a26;
    Q4_EXPECT_TRUE(q4::plan_memory_budgets_for_probe(r, cfg, 4ULL * kGiB, 4ULL * kGiB,
                                                     16ULL * kGiB, 11ULL * kGiB,
                                                     16384, 0, 256, true, a40).is_ok());
    Q4_EXPECT_TRUE(a40.lm_head_on_gpu && a40.mtp_dense_on_gpu && a40.effective_ctx == 16384);
    Q4_EXPECT_TRUE(a40.vram_hot_expert_bytes > 512ULL * kMiB);

    Q4_EXPECT_TRUE(q4::plan_memory_budgets_for_probe(r, cfg, 4ULL * kGiB, 3ULL * kGiB,
                                                     16ULL * kGiB, 11ULL * kGiB,
                                                     16384, 0, 256, true, a30).is_ok());
    Q4_EXPECT_TRUE(a30.vram_hot_expert_bytes < a40.vram_hot_expert_bytes);
    Q4_EXPECT_TRUE(a30.lm_head_on_gpu);

    Q4_EXPECT_TRUE(q4::plan_memory_budgets_for_probe(r, cfg, 4ULL * kGiB,
                                                     static_cast<size_t>(2.6 * static_cast<double>(kGiB)),
                                                     16ULL * kGiB, 11ULL * kGiB,
                                                     16384, 0, 256, true, a26).is_ok());
    Q4_EXPECT_EQ(a26.vram_hot_expert_bytes, 0u);
    Q4_EXPECT_TRUE(!a26.mtp_dense_on_gpu);
    Q4_EXPECT_TRUE(!a26.lm_head_on_gpu);
    Q4_EXPECT_EQ(a26.effective_ctx, 16384);
}

Q4_TEST(expert_cache_byte_integrity_and_promotions) {
    TempFileGuard tmp(L"q4_t7_exp_2x16.gguf");
    const Synthetic2x16Layout layout = build_synthetic_2x16_gguf(tmp.path);

    q4::GGUFReader r;
    Q4_EXPECT_TRUE(r.open(tmp.path.wstring()).is_ok());
    q4::Qwen4Config cfg;
    Q4_EXPECT_TRUE(q4::parse_qwen4_config(r, cfg).is_ok());

    q4::NvmeStore store;
    Q4_EXPECT_TRUE(store.open(tmp.path.wstring(), true).is_ok());

    const bool has_gpu = has_gpu_device();

    // Measure slot bytes first with 16-slot budget, or compute >= largest layer
    const size_t raw_max_slot =
        layout.gate_bytes[1] + 256 + layout.up_bytes[1] + 256 + layout.down_bytes[1] + 4096;
    const size_t ram_cap = 8 * raw_max_slot;
    const size_t vram_cap = has_gpu ? (4 * raw_max_slot) : 0ULL;

    q4::ExpertCache cache;
    Q4_EXPECT_TRUE(cache.init(r, cfg, &store, vram_cap, ram_cap).is_ok());
    Q4_EXPECT_EQ(cache.ram_slot_count(), 8u);
    Q4_EXPECT_EQ(cache.vram_slot_count(), has_gpu ? 4u : 0u);
    Q4_EXPECT_TRUE(cache.ram_arena_bytes() <= ram_cap);
    Q4_EXPECT_TRUE(cache.vram_cache_bytes() <= vram_cap);
    Q4_EXPECT_EQ(cache.ram_arena_bytes(), cache.ram_slot_count() * cache.max_expert_bytes());
    Q4_EXPECT_EQ(cache.vram_cache_bytes(), cache.vram_slot_count() * cache.max_expert_bytes());

    q4::ExpertView tmp_v;
    Q4_EXPECT_TRUE(!cache.get_vram_expert(0, 0, tmp_v));

    q4::Profiler prof;
    const uint16_t batch0[4] = {0, 1, 2, 3};
    q4::ExpertView views0[4];
    Q4_EXPECT_TRUE(cache.fetch_ram_batch(0, batch0, 4, views0, &prof).is_ok());
    Q4_EXPECT_EQ(prof.tier_hits(3), 4ULL);
    Q4_EXPECT_EQ(prof.tier_hits(2), 0ULL);
    for (int i = 0; i < 4; ++i) {
        Q4_EXPECT_TRUE(verify_expert_host_bytes(views0[i], 0, batch0[i], layout));
        Q4_EXPECT_EQ(reinterpret_cast<uintptr_t>(views0[i].gate) % 256u, 0u);
        Q4_EXPECT_EQ(reinterpret_cast<uintptr_t>(views0[i].up) % 256u, 0u);
        Q4_EXPECT_EQ(reinterpret_cast<uintptr_t>(views0[i].down) % 256u, 0u);
    }
    cache.release_ram_batch(0, batch0, 4);

    // Second fetch of same experts must be 100% Tier-2 RAM hits
    Q4_EXPECT_TRUE(cache.fetch_ram_batch(0, batch0, 4, views0, &prof).is_ok());
    Q4_EXPECT_EQ(prof.tier_hits(2), 4ULL);
    Q4_EXPECT_EQ(prof.tier_hits(3), 4ULL);
    for (int i = 0; i < 4; ++i) {
        Q4_EXPECT_EQ(views0[i].tier, 2);
        Q4_EXPECT_TRUE(verify_expert_host_bytes(views0[i], 0, batch0[i], layout));
    }
    cache.release_ram_batch(0, batch0, 4);

    // Fetch heterogeneous layer 1 experts
    const uint16_t batch1[2] = {5, 11};
    q4::ExpertView views1[2];
    Q4_EXPECT_TRUE(cache.fetch_ram_batch(1, batch1, 2, views1, &prof).is_ok());
    Q4_EXPECT_EQ(prof.tier_hits(3), 6ULL);
    for (int i = 0; i < 2; ++i) {
        Q4_EXPECT_TRUE(verify_expert_host_bytes(views1[i], 1, batch1[i], layout));
    }
    cache.release_ram_batch(1, batch1, 2);

    if (has_gpu) {
        // Promote hottest experts into Tier-1 VRAM and verify GPU bytes match file bytes
        CudaStreamGuard sg;
        Q4_EXPECT_EQ(cudaStreamCreateWithFlags(&sg.stream, cudaStreamNonBlocking), cudaSuccess);
        cache.maybe_promote_to_vram(sg.stream, 4);
        Q4_EXPECT_EQ(cudaStreamSynchronize(sg.stream), cudaSuccess);

        for (uint16_t eid : batch0) {
            q4::ExpertView v;
            Q4_EXPECT_TRUE(cache.get_vram_expert(0, eid, v));
            Q4_EXPECT_TRUE(verify_expert_vram_bytes(v, 0, eid, layout));
        }
    }
}

Q4_TEST(expert_cache_pin_safety_and_strict_cap) {
    TempFileGuard tmp(L"q4_t7_pin_2x16.gguf");
    const Synthetic2x16Layout layout = build_synthetic_2x16_gguf(tmp.path);

    q4::GGUFReader r;
    Q4_EXPECT_TRUE(r.open(tmp.path.wstring()).is_ok());
    q4::Qwen4Config cfg;
    Q4_EXPECT_TRUE(q4::parse_qwen4_config(r, cfg).is_ok());
    q4::NvmeStore store;
    Q4_EXPECT_TRUE(store.open(tmp.path.wstring(), true).is_ok());

    const size_t raw_max_slot =
        layout.gate_bytes[1] + 256 + layout.up_bytes[1] + 256 + layout.down_bytes[1] + 4096;

    q4::ExpertCache cache;
    Q4_EXPECT_TRUE(cache.init(r, cfg, &store, 0, 8 * raw_max_slot).is_ok());
    Q4_EXPECT_EQ(cache.ram_slot_count(), 8u);
    Q4_EXPECT_EQ(cache.vram_slot_count(), 0u);

    const uint16_t batch_a[6] = {0, 1, 2, 3, 4, 5};
    const uint16_t batch_b[2] = {6, 7};
    q4::ExpertView views_a[6];
    q4::ExpertView views_b[2];
    Q4_EXPECT_TRUE(cache.fetch_ram_batch(0, batch_a, 6, views_a).is_ok());
    Q4_EXPECT_TRUE(cache.fetch_ram_batch(0, batch_b, 2, views_b).is_ok());

    // All 8 slots are pinned: fetching a 9th distinct expert MUST fail without evicting pinned slots
    const uint16_t overflow_eid[1] = {8};
    q4::ExpertView overflow_view[1];
    auto st = cache.fetch_ram_batch(0, overflow_eid, 1, overflow_view);
    Q4_EXPECT_TRUE(!st.is_ok());

    for (int i = 0; i < 6; ++i) {
        Q4_EXPECT_TRUE(verify_expert_host_bytes(views_a[i], 0, batch_a[i], layout));
    }
    for (int i = 0; i < 2; ++i) {
        Q4_EXPECT_TRUE(verify_expert_host_bytes(views_b[i], 0, batch_b[i], layout));
    }

    // Release batch_b, keep batch_a pinned, then fetch {8, 9} into the 2 unpinned slots
    cache.release_ram_batch(0, batch_b, 2);
    const uint16_t batch_c[2] = {8, 9};
    q4::ExpertView views_c[2];
    Q4_EXPECT_TRUE(cache.fetch_ram_batch(0, batch_c, 2, views_c).is_ok());
    for (int i = 0; i < 2; ++i) {
        Q4_EXPECT_TRUE(verify_expert_host_bytes(views_c[i], 0, batch_c[i], layout));
    }
    for (int i = 0; i < 6; ++i) {
        Q4_EXPECT_TRUE(verify_expert_host_bytes(views_a[i], 0, batch_a[i], layout));
    }

    cache.release_ram_batch(0, batch_a, 6);
    cache.release_ram_batch(0, batch_c, 2);
}

Q4_TEST(expert_cache_lfu_beats_cold_eviction_and_vram_replace) {
    TempFileGuard tmp(L"q4_t7_lfu_2x16.gguf");
    const Synthetic2x16Layout layout = build_synthetic_2x16_gguf(tmp.path);

    q4::GGUFReader r;
    Q4_EXPECT_TRUE(r.open(tmp.path.wstring()).is_ok());
    q4::Qwen4Config cfg;
    Q4_EXPECT_TRUE(q4::parse_qwen4_config(r, cfg).is_ok());
    q4::NvmeStore store;
    Q4_EXPECT_TRUE(store.open(tmp.path.wstring(), true).is_ok());

    const bool has_gpu = has_gpu_device();
    const size_t raw_max_slot =
        layout.gate_bytes[1] + 256 + layout.up_bytes[1] + 256 + layout.down_bytes[1] + 4096;

    q4::ExpertCache cache;
    Q4_EXPECT_TRUE(cache.init(r, cfg, &store, has_gpu ? (4 * raw_max_slot) : 0ULL, 8 * raw_max_slot).is_ok());

    // Warm up {0, 1} to high frequency (10 hits each)
    const uint16_t hot[2] = {0, 1};
    q4::ExpertView hot_v[2];
    for (int iter = 0; iter < 10; ++iter) {
        Q4_EXPECT_TRUE(cache.fetch_ram_batch(0, hot, 2, hot_v).is_ok());
        cache.release_ram_batch(0, hot, 2);
    }

    // Stream 12 one-shot cold experts {2..13}
    for (uint16_t e = 2; e <= 13; ++e) {
        q4::ExpertView cv;
        Q4_EXPECT_TRUE(cache.fetch_ram_batch(0, &e, 1, &cv).is_ok());
        cache.release_ram_batch(0, &e, 1);
    }

    // {0, 1} must STILL be Tier-2 RAM hits (not evicted by 1-shot cold stream)
    q4::Profiler prof;
    Q4_EXPECT_TRUE(cache.fetch_ram_batch(0, hot, 2, hot_v, &prof).is_ok());
    Q4_EXPECT_EQ(prof.tier_hits(2), 2ULL);
    Q4_EXPECT_EQ(prof.tier_hits(3), 0ULL);
    cache.release_ram_batch(0, hot, 2);

    if (has_gpu) {
        // Fill Tier-1 VRAM (4 slots): warm {2, 3} with 3 hits and promote {0, 1, 2, 3}
        const uint16_t warm23[2] = {2, 3};
        q4::ExpertView wv[2];
        for (int iter = 0; iter < 3; ++iter) {
            Q4_EXPECT_TRUE(cache.fetch_ram_batch(0, warm23, 2, wv).is_ok());
            cache.release_ram_batch(0, warm23, 2);
        }

        CudaStreamGuard sg;
        Q4_EXPECT_EQ(cudaStreamCreateWithFlags(&sg.stream, cudaStreamNonBlocking), cudaSuccess);
        cache.maybe_promote_to_vram(sg.stream, 4);
        Q4_EXPECT_EQ(cudaStreamSynchronize(sg.stream), cudaSuccess);

        q4::ExpertView vv;
        for (uint16_t e = 0; e < 4; ++e) {
            Q4_EXPECT_TRUE(cache.get_vram_expert(0, e, vv));
        }
        // Bump {0, 1} in VRAM so they remain far hotter than {2, 3}
        for (int iter = 0; iter < 15; ++iter) {
            Q4_EXPECT_TRUE(cache.get_vram_expert(0, 0, vv));
            Q4_EXPECT_TRUE(cache.get_vram_expert(0, 1, vv));
        }

        // Now heat {4, 5} in Tier-2 RAM to 20 hits (hotter than {2, 3} which have ~4 hits)
        const uint16_t rising[2] = {4, 5};
        q4::ExpertView rv[2];
        for (int iter = 0; iter < 20; ++iter) {
            Q4_EXPECT_TRUE(cache.fetch_ram_batch(0, rising, 2, rv).is_ok());
            cache.release_ram_batch(0, rising, 2);
        }

        cache.maybe_promote_to_vram(sg.stream, 2);
        Q4_EXPECT_EQ(cudaStreamSynchronize(sg.stream), cudaSuccess);

        Q4_EXPECT_TRUE(cache.get_vram_expert(0, 0, vv));
        Q4_EXPECT_TRUE(verify_expert_vram_bytes(vv, 0, 0, layout));
        Q4_EXPECT_TRUE(cache.get_vram_expert(0, 1, vv));
        Q4_EXPECT_TRUE(verify_expert_vram_bytes(vv, 0, 1, layout));
        Q4_EXPECT_TRUE(cache.get_vram_expert(0, 4, vv));
        Q4_EXPECT_TRUE(verify_expert_vram_bytes(vv, 0, 4, layout));
        Q4_EXPECT_TRUE(cache.get_vram_expert(0, 5, vv));
        Q4_EXPECT_TRUE(verify_expert_vram_bytes(vv, 0, 5, layout));
        Q4_EXPECT_TRUE(!cache.get_vram_expert(0, 2, vv));
        Q4_EXPECT_TRUE(!cache.get_vram_expert(0, 3, vv));
    }
}

Q4_TEST(expert_cache_concurrent_threads_zero_races) {
    TempFileGuard tmp(L"q4_t7_mt_2x16.gguf");
    const Synthetic2x16Layout layout = build_synthetic_2x16_gguf(tmp.path);

    q4::GGUFReader r;
    Q4_EXPECT_TRUE(r.open(tmp.path.wstring()).is_ok());
    q4::Qwen4Config cfg;
    Q4_EXPECT_TRUE(q4::parse_qwen4_config(r, cfg).is_ok());
    q4::NvmeStore store;
    Q4_EXPECT_TRUE(store.open(tmp.path.wstring(), true).is_ok());

    const bool has_gpu = has_gpu_device();
    const size_t raw_max_slot =
        layout.gate_bytes[1] + 256 + layout.up_bytes[1] + 256 + layout.down_bytes[1] + 4096;

    // 16 RAM slots so 4 threads * 2 pins = 8 concurrent pins never exhausts slots
    q4::ExpertCache cache;
    Q4_EXPECT_TRUE(cache.init(r, cfg, &store, has_gpu ? (4 * raw_max_slot) : 0ULL, 16 * raw_max_slot).is_ok());

    CudaStreamGuard sg;
    if (has_gpu) {
        Q4_EXPECT_EQ(cudaStreamCreateWithFlags(&sg.stream, cudaStreamNonBlocking), cudaSuccess);
    }

    std::atomic<int> errors{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t]() {
            for (int iter = 0; iter < 40; ++iter) {
                const uint16_t layer = static_cast<uint16_t>((iter + t) % 2);
                const uint16_t eids[2] = {
                    static_cast<uint16_t>((t * 3 + iter) % 16),
                    static_cast<uint16_t>((t * 3 + iter + 5) % 16)
                };
                q4::ExpertView views[2];
                if (!cache.fetch_ram_batch(layer, eids, 2, views).is_ok()) {
                    errors.fetch_add(1);
                    continue;
                }
                for (int i = 0; i < 2; ++i) {
                    if (!verify_expert_host_bytes(views[i], layer, eids[i], layout)) {
                        errors.fetch_add(1);
                    }
                }
                cache.release_ram_batch(layer, eids, 2);
            }
        });
    }

    if (has_gpu) {
        for (int i = 0; i < 10; ++i) {
            cache.maybe_promote_to_vram(sg.stream, 2);
            q4::ExpertView v;
            cache.get_vram_expert(0, static_cast<uint16_t>(i % 16), v);
        }
    }

    for (auto& th : threads) {
        th.join();
    }
    if (has_gpu) {
        Q4_EXPECT_EQ(cudaStreamSynchronize(sg.stream), cudaSuccess);
    }
    Q4_EXPECT_EQ(errors.load(), 0);
}

Q4_TEST(expert_cache_zero_vram_and_duplicate_eids) {
    TempFileGuard tmp(L"q4_t7_dup_2x16.gguf");
    const Synthetic2x16Layout layout = build_synthetic_2x16_gguf(tmp.path);

    q4::GGUFReader r;
    Q4_EXPECT_TRUE(r.open(tmp.path.wstring()).is_ok());
    q4::Qwen4Config cfg;
    Q4_EXPECT_TRUE(q4::parse_qwen4_config(r, cfg).is_ok());
    q4::NvmeStore store;
    Q4_EXPECT_TRUE(store.open(tmp.path.wstring(), true).is_ok());

    const size_t raw_max_slot =
        layout.gate_bytes[1] + 256 + layout.up_bytes[1] + 256 + layout.down_bytes[1] + 4096;

    q4::ExpertCache cache;
    Q4_EXPECT_TRUE(cache.init(r, cfg, &store, 0, 2 * raw_max_slot).is_ok());
    Q4_EXPECT_EQ(cache.vram_slot_count(), 0u);
    Q4_EXPECT_EQ(cache.vram_cache_bytes(), 0u);
    Q4_EXPECT_EQ(cache.ram_slot_count(), 2u);

    q4::ExpertView vv;
    Q4_EXPECT_TRUE(!cache.get_vram_expert(0, 3, vv));
    cache.maybe_promote_to_vram(nullptr, 4);

    // 3 items with duplicate eid=3 must fit in 2 RAM slots and unpin symmetrically
    const uint16_t dup_batch[3] = {3, 7, 3};
    q4::ExpertView views[3];
    Q4_EXPECT_TRUE(cache.fetch_ram_batch(0, dup_batch, 3, views).is_ok());
    for (int i = 0; i < 3; ++i) {
        Q4_EXPECT_TRUE(verify_expert_host_bytes(views[i], 0, dup_batch[i], layout));
    }
    cache.release_ram_batch(0, dup_batch, 3);

    const uint16_t next_batch[2] = {9, 10};
    q4::ExpertView next_views[2];
    Q4_EXPECT_TRUE(cache.fetch_ram_batch(1, next_batch, 2, next_views).is_ok());
    for (int i = 0; i < 2; ++i) {
        Q4_EXPECT_TRUE(verify_expert_host_bytes(next_views[i], 1, next_batch[i], layout));
    }
    cache.release_ram_batch(1, next_batch, 2);
}

Q4_TEST(expert_cache_live_ad_iq3_s_blk0_and_blk40_if_present) {
    const std::wstring model_path = q4test::find_model_file(L"Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf");
    if (model_path.empty() || !std::filesystem::exists(model_path)) {
        return;
    }

    q4::GGUFReader r;
    Q4_EXPECT_TRUE(r.open(model_path).is_ok());
    q4::Qwen4Config cfg;
    Q4_EXPECT_TRUE(q4::parse_qwen4_config(r, cfg).is_ok());
    Q4_EXPECT_TRUE(cfg.has_mtp);

    q4::NvmeStore store;
    Q4_EXPECT_TRUE(store.open(model_path, true).is_ok());

    const bool has_gpu = has_gpu_device();
    q4::ExpertCache cache;
    Q4_EXPECT_TRUE(cache.init(r, cfg, &store, has_gpu ? (8ULL * kMiB) : 0ULL, 16ULL * kMiB).is_ok());
    Q4_EXPECT_TRUE(cache.trunk_slot_bytes() > 0u);
    Q4_EXPECT_TRUE(cache.mtp_slot_bytes() > cache.trunk_slot_bytes());
    Q4_EXPECT_EQ(cache.max_expert_bytes(), cache.mtp_slot_bytes());
    if (has_gpu) {
        Q4_EXPECT_EQ(cache.vram_slot_count(), 8ULL * kMiB / cache.trunk_slot_bytes());
        Q4_EXPECT_TRUE(cache.vram_slot_count() >= 2u * (8ULL * kMiB / cache.mtp_slot_bytes()));
    }
    Q4_EXPECT_EQ(cache.trunk_ram_slot_count() + cache.mtp_ram_slot_count(), cache.ram_slot_count());
    Q4_EXPECT_TRUE(cache.trunk_ram_slot_count() > 0u);
    Q4_EXPECT_TRUE(cache.mtp_ram_slot_count() > 0u);
    Q4_EXPECT_TRUE(cache.ram_arena_bytes() <= 16ULL * kMiB);
    Q4_EXPECT_TRUE(cache.vram_cache_bytes() <= 8ULL * kMiB);

    std::ifstream ifs(model_path, std::ios::binary);
    Q4_EXPECT_TRUE(static_cast<bool>(ifs));

    auto check_live_expert = [&](uint16_t layer, uint16_t eid, const q4::ExpertView& view, bool on_gpu) {
        const std::string p = "blk." + std::to_string(layer) + ".";
        const q4::TensorDesc* tg = r.find_tensor(p + "ffn_gate_exps.weight");
        const q4::TensorDesc* tu = r.find_tensor(p + "ffn_up_exps.weight");
        const q4::TensorDesc* td = r.find_tensor(p + "ffn_down_exps.weight");
        Q4_EXPECT_TRUE(tg != nullptr && tu != nullptr && td != nullptr);
        if (!tg || !tu || !td) return;

        const size_t gb = static_cast<size_t>(tg->n_bytes) / static_cast<size_t>(cfg.n_expert);
        const size_t ub = static_cast<size_t>(tu->n_bytes) / static_cast<size_t>(cfg.n_expert);
        const size_t db = static_cast<size_t>(td->n_bytes) / static_cast<size_t>(cfg.n_expert);

        std::vector<uint8_t> ref_g(gb), ref_u(ub), ref_d(db);
        ifs.seekg(static_cast<std::streamoff>(tg->file_offset + static_cast<uint64_t>(eid) * gb));
        ifs.read(reinterpret_cast<char*>(ref_g.data()), static_cast<std::streamsize>(gb));
        ifs.seekg(static_cast<std::streamoff>(tu->file_offset + static_cast<uint64_t>(eid) * ub));
        ifs.read(reinterpret_cast<char*>(ref_u.data()), static_cast<std::streamsize>(ub));
        ifs.seekg(static_cast<std::streamoff>(td->file_offset + static_cast<uint64_t>(eid) * db));
        ifs.read(reinterpret_cast<char*>(ref_d.data()), static_cast<std::streamsize>(db));

        Q4_EXPECT_EQ(view.t_gate, tg->type);
        Q4_EXPECT_EQ(view.t_up, tu->type);
        Q4_EXPECT_EQ(view.t_down, td->type);

        if (on_gpu) {
            std::vector<uint8_t> gpu_g(gb), gpu_u(ub), gpu_d(db);
            Q4_EXPECT_EQ(cudaMemcpy(gpu_g.data(), view.gate, gb, cudaMemcpyDeviceToHost), cudaSuccess);
            Q4_EXPECT_EQ(cudaMemcpy(gpu_u.data(), view.up, ub, cudaMemcpyDeviceToHost), cudaSuccess);
            Q4_EXPECT_EQ(cudaMemcpy(gpu_d.data(), view.down, db, cudaMemcpyDeviceToHost), cudaSuccess);
            Q4_EXPECT_EQ(std::memcmp(gpu_g.data(), ref_g.data(), gb), 0);
            Q4_EXPECT_EQ(std::memcmp(gpu_u.data(), ref_u.data(), ub), 0);
            Q4_EXPECT_EQ(std::memcmp(gpu_d.data(), ref_d.data(), db), 0);
        } else {
            Q4_EXPECT_EQ(std::memcmp(view.gate, ref_g.data(), gb), 0);
            Q4_EXPECT_EQ(std::memcmp(view.up, ref_u.data(), ub), 0);
            Q4_EXPECT_EQ(std::memcmp(view.down, ref_d.data(), db), 0);
        }
    };

    const uint16_t eid0 = 7;
    q4::ExpertView v0;
    Q4_EXPECT_TRUE(cache.fetch_ram_batch(0, &eid0, 1, &v0).is_ok());
    check_live_expert(0, eid0, v0, false);
    cache.release_ram_batch(0, &eid0, 1);

    const uint16_t eid40 = 3;
    q4::ExpertView v40;
    Q4_EXPECT_TRUE(cache.fetch_ram_batch(40, &eid40, 1, &v40).is_ok());
    check_live_expert(40, eid40, v40, false);
    cache.release_ram_batch(40, &eid40, 1);

    if (has_gpu) {
        CudaStreamGuard sg;
        Q4_EXPECT_EQ(cudaStreamCreateWithFlags(&sg.stream, cudaStreamNonBlocking), cudaSuccess);
        cache.maybe_promote_to_vram(sg.stream, 2);
        Q4_EXPECT_EQ(cudaStreamSynchronize(sg.stream), cudaSuccess);

        // Tier-1 VRAM holds ONLY trunk experts (blk.0..39), never blk.40 MTP.
        q4::ExpertView vg0, vg40;
        Q4_EXPECT_TRUE(cache.get_vram_expert(0, eid0, vg0));
        check_live_expert(0, eid0, vg0, true);
        Q4_EXPECT_TRUE(!cache.get_vram_expert(40, eid40, vg40));
    }
}

Q4_TEST(vram_budget_split_slots_and_force_lm_head_cpu) {
    TempFileGuard tmp(L"q4_v11_budget_split_40l.gguf");
    build_budget_test_gguf_40l(tmp.path, /*heterogeneous_mtp=*/true);

    q4::GGUFReader r;
    Q4_EXPECT_TRUE(r.open(tmp.path.wstring()).is_ok());
    q4::Qwen4Config cfg;
    Q4_EXPECT_TRUE(q4::parse_qwen4_config(r, cfg).is_ok());

    const size_t ram_total = 16ULL * kGiB;
    const size_t ram_avail = 4820ULL * kMiB;

    q4::MemoryPlan p_gpu;
    Q4_EXPECT_TRUE(q4::plan_memory_budgets_for_probe(
        r, cfg, 4ULL * kGiB, 4ULL * kGiB, ram_total, ram_avail,
        16384, 0, 256, true, p_gpu, /*force_lm_head_cpu=*/false).is_ok());
    Q4_EXPECT_TRUE(p_gpu.lm_head_on_gpu);
    Q4_EXPECT_TRUE(p_gpu.mtp_dense_on_gpu);
    Q4_EXPECT_TRUE(p_gpu.trunk_expert_slot_bytes > 0u);
    Q4_EXPECT_TRUE(p_gpu.mtp_expert_slot_bytes > 2u * p_gpu.trunk_expert_slot_bytes);
    Q4_EXPECT_EQ(p_gpu.vram_hot_expert_slots,
                 p_gpu.vram_hot_expert_bytes / p_gpu.trunk_expert_slot_bytes);
    const size_t unsplit_vram_slots = p_gpu.vram_hot_expert_bytes / p_gpu.mtp_expert_slot_bytes;
    Q4_EXPECT_TRUE(p_gpu.vram_hot_expert_slots >= 2u * unsplit_vram_slots);
    const size_t unsplit_ram_slots = p_gpu.ram_arena_bytes / p_gpu.mtp_expert_slot_bytes;
    Q4_EXPECT_TRUE(p_gpu.ram_trunk_expert_slots >= (unsplit_ram_slots * 19u) / 10u);

    q4::MemoryPlan p_cpu;
    Q4_EXPECT_TRUE(q4::plan_memory_budgets_for_probe(
        r, cfg, 4ULL * kGiB, 4ULL * kGiB, ram_total, ram_avail,
        16384, 0, 256, true, p_cpu, /*force_lm_head_cpu=*/true).is_ok());
    Q4_EXPECT_TRUE(!p_cpu.lm_head_on_gpu);
    Q4_EXPECT_TRUE(p_cpu.mtp_dense_on_gpu);
    Q4_EXPECT_TRUE(p_cpu.vram_hot_expert_bytes >= p_gpu.vram_hot_expert_bytes + 450ULL * kMiB);
    Q4_EXPECT_TRUE(p_cpu.vram_hot_expert_slots >= p_gpu.vram_hot_expert_slots + 300u);

    const std::wstring model_path = q4test::find_model_file(L"Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf");
    if (!model_path.empty() && std::filesystem::exists(model_path)) {
        q4::GGUFReader rl;
        Q4_EXPECT_TRUE(rl.open(model_path).is_ok());
        q4::Qwen4Config cfgl;
        Q4_EXPECT_TRUE(q4::parse_qwen4_config(rl, cfgl).is_ok());

        q4::MemoryPlan l_gpu, l_cpu;
        const size_t probe_vram_free = 3295ULL * kMiB;
        const size_t probe_ram_avail = 4821ULL * kMiB;
        Q4_EXPECT_TRUE(q4::plan_memory_budgets_for_probe(
            rl, cfgl, 4096ULL * kMiB, probe_vram_free, 16ULL * kGiB, probe_ram_avail,
            16384, 0, 256, true, l_gpu, false).is_ok());
        Q4_EXPECT_TRUE(q4::plan_memory_budgets_for_probe(
            rl, cfgl, 4096ULL * kMiB, probe_vram_free, 16ULL * kGiB, probe_ram_avail,
            16384, 0, 256, true, l_cpu, true).is_ok());

        Q4_EXPECT_TRUE(l_gpu.lm_head_on_gpu);
        Q4_EXPECT_TRUE(!l_cpu.lm_head_on_gpu);
        Q4_EXPECT_TRUE(l_gpu.mtp_expert_slot_bytes * 100ULL >= 195ULL * l_gpu.trunk_expert_slot_bytes);
        const size_t unsplit_live_vram = l_gpu.vram_hot_expert_bytes / l_gpu.mtp_expert_slot_bytes;
        Q4_EXPECT_TRUE(l_gpu.vram_hot_expert_slots >= (unsplit_live_vram * 19u) / 10u);
        Q4_EXPECT_TRUE(l_gpu.ram_trunk_expert_slots >= 1600u);
        Q4_EXPECT_TRUE(l_cpu.vram_hot_expert_bytes >= l_gpu.vram_hot_expert_bytes + 450ULL * kMiB);
        Q4_EXPECT_TRUE(l_cpu.vram_hot_expert_slots >= l_gpu.vram_hot_expert_slots + 300u);

        std::printf("  [live slot bytes] trunk=%zu B (%.2f MiB), mtp=%zu B (%.2f MiB)\n",
                    l_gpu.trunk_expert_slot_bytes,
                    static_cast<double>(l_gpu.trunk_expert_slot_bytes) / static_cast<double>(kMiB),
                    l_gpu.mtp_expert_slot_bytes,
                    static_cast<double>(l_gpu.mtp_expert_slot_bytes) / static_cast<double>(kMiB));
        std::printf("  [live split gpu-lm] %s\n", l_gpu.summary.c_str());
        std::printf("  [live split cpu-lm] %s\n", l_cpu.summary.c_str());
    }
}

Q4_TEST(expert_cache_mmap_byte_exact_non_ple_prefetch_and_vram_promote) {
    TempFileGuard tmp(L"q4_v11_mmap_2x16.gguf");
    const Synthetic2x16Layout layout = build_synthetic_2x16_gguf(tmp.path);

    q4::GGUFReader r;
    Q4_EXPECT_TRUE(r.open(tmp.path.wstring()).is_ok());
    q4::Qwen4Config cfg;
    Q4_EXPECT_TRUE(q4::parse_qwen4_config(r, cfg).is_ok());
    q4::NvmeStore store;
    Q4_EXPECT_TRUE(store.open(tmp.path.wstring(), true).is_ok());

    const q4::TensorDesc* ple_t = r.find_tensor("per_layer_token_embd.weight");
    Q4_EXPECT_TRUE(ple_t != nullptr);
    const uint64_t ple_end = ple_t->file_offset + ple_t->n_bytes;

    const bool has_gpu = has_gpu_device();
    const size_t raw_max_slot =
        layout.gate_bytes[1] + 256 + layout.up_bytes[1] + 256 + layout.down_bytes[1] + 4096;

    q4::ExpertCache direct_cache;
    Q4_EXPECT_TRUE(direct_cache.init(r, cfg, &store, 0, 8 * raw_max_slot, false).is_ok());
    Q4_EXPECT_EQ(direct_cache.io_mode(), q4::ExpertIoMode::Direct);

    q4::ExpertCache mmap_cache;
    Q4_EXPECT_TRUE(mmap_cache.init(
        r, cfg, &store, has_gpu ? (4 * raw_max_slot) : 0ULL, 0ULL, true, tmp.path.wstring()).is_ok());
    Q4_EXPECT_EQ(mmap_cache.io_mode(), q4::ExpertIoMode::Mmap);
    Q4_EXPECT_TRUE(mmap_cache.is_mmap_mode());
    Q4_EXPECT_EQ(mmap_cache.ram_arena_bytes(), 0ULL);
    Q4_EXPECT_TRUE(mmap_cache.ram_slot_count() == 32u);
    Q4_EXPECT_TRUE(mmap_cache.mmap_file_start() >= ple_end);
    Q4_EXPECT_TRUE(mmap_cache.mmap_file_end() > mmap_cache.mmap_file_start());

    const uint16_t batch0[4] = {0, 3, 7, 15};
    mmap_cache.prefetch_experts(0, batch0, 4);
    const uint16_t skip_batch[2] = {0xFFFFu, 2};
    mmap_cache.prefetch_experts(1, skip_batch, 2);

    q4::Profiler prof_dir, prof_mmap;
    q4::ExpertView dv[4], mv[4];
    Q4_EXPECT_TRUE(direct_cache.fetch_ram_batch(0, batch0, 4, dv, &prof_dir).is_ok());
    Q4_EXPECT_TRUE(mmap_cache.fetch_ram_batch(0, batch0, 4, mv, &prof_mmap).is_ok());
    Q4_EXPECT_EQ(prof_mmap.tier_hits(2), 4ULL);
    Q4_EXPECT_EQ(prof_mmap.tier_hits(3), 0ULL);
    for (int i = 0; i < 4; ++i) {
        Q4_EXPECT_EQ(mv[i].tier, 2);
        Q4_EXPECT_TRUE(verify_expert_host_bytes(mv[i], 0, batch0[i], layout));
        Q4_EXPECT_EQ(std::memcmp(mv[i].gate, dv[i].gate, layout.gate_bytes[0]), 0);
        Q4_EXPECT_EQ(std::memcmp(mv[i].up, dv[i].up, layout.up_bytes[0]), 0);
        Q4_EXPECT_EQ(std::memcmp(mv[i].down, dv[i].down, layout.down_bytes[0]), 0);
    }
    direct_cache.release_ram_batch(0, batch0, 4);
    mmap_cache.release_ram_batch(0, batch0, 4);

    if (has_gpu) {
        CudaStreamGuard sg;
        Q4_EXPECT_EQ(cudaStreamCreateWithFlags(&sg.stream, cudaStreamNonBlocking), cudaSuccess);
        mmap_cache.maybe_promote_to_vram(sg.stream, 4, /*eager_fill=*/true);
        Q4_EXPECT_EQ(cudaStreamSynchronize(sg.stream), cudaSuccess);
        Q4_EXPECT_EQ(mmap_cache.vram_resident_count(), 4u);
        for (uint16_t eid : batch0) {
            q4::ExpertView vg;
            Q4_EXPECT_TRUE(mmap_cache.get_vram_expert(0, eid, vg));
            Q4_EXPECT_TRUE(verify_expert_vram_bytes(vg, 0, eid, layout));
        }
    }

    // Negative guardrail test: if per_layer_token_embd.weight is placed inside the 64 KiB
    // mmap window before blk.0 experts, mmap init MUST refuse to map PLE.
    {
        TempFileGuard overlap_tmp(L"q4_v11_overlap_ple.gguf");
        {
            const uint64_t dim = 256, hc = 4, hc_lr = 32, n_head = 4, n_kv = 2, head_dim = 64;
            const uint64_t n_exp = 16, ff_exp = 256, ff_shexp = 256, vocab = 64;
            std::vector<TensorSpec> specs = {
                {"token_embd.weight", {dim, vocab}, q4::GGMLType::Q8_0},
                {"output.weight", {dim, vocab}, q4::GGMLType::Q8_0},
                {"output_hc_norm.weight", {hc * dim}, q4::GGMLType::F32},
                {"output_hc_down.weight", {hc * dim, hc_lr}, q4::GGMLType::Q8_0},
                {"output_hc_up.weight", {hc_lr, hc * dim}, q4::GGMLType::Q8_0},
            };
            for (uint32_t l = 0; l < 2; ++l) {
                const std::string p = "blk." + std::to_string(l) + ".";
                if (l == 1) {
                    specs.push_back({"per_layer_token_embd.weight", {32, 32}, q4::GGMLType::Q4_0});
                }
                specs.push_back({p + "hc_attn_norm.weight", {hc * dim}, q4::GGMLType::F32});
                specs.push_back({p + "hc_attn_down_inject.weight", {hc * dim, hc_lr + hc}, q4::GGMLType::Q8_0});
                specs.push_back({p + "hc_attn_up.weight", {hc_lr, hc * dim}, q4::GGMLType::Q8_0});
                specs.push_back({p + "hc_ffn_norm.weight", {hc * dim}, q4::GGMLType::F32});
                specs.push_back({p + "hc_ffn_down_inject.weight", {hc * dim, hc_lr + hc}, q4::GGMLType::Q8_0});
                specs.push_back({p + "hc_ffn_up.weight", {hc_lr, hc * dim}, q4::GGMLType::Q8_0});
                specs.push_back({p + "ffn_gate_inp.weight", {dim, n_exp}, q4::GGMLType::F32});
                specs.push_back({p + "ffn_gate_exps.weight", {dim, ff_exp, n_exp}, q4::GGMLType::IQ3_S});
                specs.push_back({p + "ffn_up_exps.weight", {dim, ff_exp, n_exp}, q4::GGMLType::IQ3_S});
                specs.push_back({p + "ffn_down_exps.weight", {ff_exp, dim, n_exp}, q4::GGMLType::Q4_K});
                specs.push_back({p + "ffn_gate_inp_shexp.weight", {dim}, q4::GGMLType::F32});
                specs.push_back({p + "ffn_gate_shexp.weight", {dim, ff_shexp}, q4::GGMLType::Q8_0});
                specs.push_back({p + "ffn_up_shexp.weight", {dim, ff_shexp}, q4::GGMLType::Q8_0});
                specs.push_back({p + "ffn_down_shexp.weight", {ff_shexp, dim}, q4::GGMLType::Q8_0});
                if (l == 0) {
                    specs.push_back({p + "attn_qkv_gate.weight", {dim, 2 * 2 * 32 + 256}, q4::GGMLType::Q8_0});
                    specs.push_back({p + "ssm_beta_alpha.weight", {dim, 8}, q4::GGMLType::Q8_0});
                    specs.push_back({p + "ssm_conv1d.weight", {4, 2 * 2 * 32 + 128}, q4::GGMLType::F32});
                    specs.push_back({p + "ssm_a", {4}, q4::GGMLType::F32});
                    specs.push_back({p + "ssm_dt.bias", {4}, q4::GGMLType::F32});
                    specs.push_back({p + "ssm_norm.weight", {32}, q4::GGMLType::F32});
                    specs.push_back({p + "ssm_out.weight", {128, dim}, q4::GGMLType::Q8_0});
                } else {
                    specs.push_back({p + "attn_q.weight", {dim, 2 * n_head * head_dim}, q4::GGMLType::Q8_0});
                    specs.push_back({p + "attn_k.weight", {dim, n_kv * head_dim}, q4::GGMLType::Q8_0});
                    specs.push_back({p + "attn_v.weight", {dim, n_kv * head_dim}, q4::GGMLType::Q8_0});
                    specs.push_back({p + "attn_output.weight", {n_head * head_dim, dim}, q4::GGMLType::Q8_0});
                    specs.push_back({p + "attn_q_norm.weight", {head_dim}, q4::GGMLType::F32});
                    specs.push_back({p + "attn_k_norm.weight", {head_dim}, q4::GGMLType::F32});
                    specs.push_back({p + "indexer.q_proj.weight", {dim, 64}, q4::GGMLType::BF16});
                    specs.push_back({p + "indexer.k_proj.weight", {dim, 32}, q4::GGMLType::BF16});
                    specs.push_back({p + "indexer.q_norm.weight", {32}, q4::GGMLType::F32});
                    specs.push_back({p + "indexer.k_norm.weight", {32}, q4::GGMLType::F32});
                    specs.push_back({p + "ple_key.weight", {dim, hc * dim}, q4::GGMLType::Q8_0});
                    specs.push_back({p + "ple_value.weight", {dim, dim}, q4::GGMLType::Q8_0});
                    specs.push_back({p + "ple_conv1d.weight", {4, hc * dim}, q4::GGMLType::BF16});
                    specs.push_back({p + "ple_norm_key.weight", {hc * dim}, q4::GGMLType::F32});
                    specs.push_back({p + "ple_norm_query.weight", {hc * dim}, q4::GGMLType::F32});
                    specs.push_back({p + "ple_norm_conv.weight", {hc * dim}, q4::GGMLType::F32});
                }
            }
            std::vector<uint64_t> ple_off(16), ple_voc(16, 2);
            for (size_t i = 0; i < 16; ++i) ple_off[i] = i * 2;
            std::vector<std::string> tokens(vocab);
            for (size_t i = 0; i < vocab; ++i) tokens[i] = "t" + std::to_string(i);

            GgufBuilder ob;
            ob.write_header(3, specs.size(), 40);
            ob.write_kv_str("general.architecture", "qwen4exp");
            ob.write_kv_u32("qwen4exp.block_count", 2);
            ob.write_kv_u32("qwen4exp.context_length", 4096);
            ob.write_kv_u32("qwen4exp.embedding_length", 256);
            ob.write_kv_u32("qwen4exp.attention.head_count", 4);
            ob.write_kv_u32("qwen4exp.attention.head_count_kv", 2);
            ob.write_kv_f32("qwen4exp.rope.freq_base", 1e7f);
            ob.write_kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
            ob.write_kv_u32("qwen4exp.expert_count", 16);
            ob.write_kv_u32("qwen4exp.expert_used_count", 4);
            ob.write_kv_u32("qwen4exp.attention.key_length", 64);
            ob.write_kv_u32("qwen4exp.attention.value_length", 64);
            ob.write_kv_u32("qwen4exp.expert_feed_forward_length", 256);
            ob.write_kv_u32("qwen4exp.expert_shared_feed_forward_length", 256);
            ob.write_kv_u32("qwen4exp.nextn_predict_layers", 0);
            ob.write_kv_u32("qwen4exp.ssm.conv_kernel", 4);
            ob.write_kv_u32("qwen4exp.ssm.state_size", 32);
            ob.write_kv_u32("qwen4exp.ssm.group_count", 2);
            ob.write_kv_u32("qwen4exp.ssm.time_step_rank", 4);
            ob.write_kv_u32("qwen4exp.ssm.inner_size", 128);
            ob.write_kv_bool_array("qwen4exp.attention.recurrent_layers", {true, false});
            ob.write_kv_u32("qwen4exp.full_attention_interval", 4);
            ob.write_kv_u32("qwen4exp.rope.dimension_count", 16);
            ob.write_kv_u32("qwen4exp.hyper_connection.count", 4);
            ob.write_kv_u32("qwen4exp.hyper_connection.low_rank", 32);
            ob.write_kv_u32("qwen4exp.attention.indexer.head_count", 2);
            ob.write_kv_u32("qwen4exp.attention.indexer.key_length", 32);
            ob.write_kv_u32("qwen4exp.attention.indexer.top_k", 2048);
            ob.write_kv_i32_array("qwen4exp.attention.compress_ratios", {0, 4});
            ob.write_kv_i32_array("qwen4exp.ple.layers", {1});
            ob.write_kv_u32("qwen4exp.ple.ngram_size", 3);
            ob.write_kv_u32("qwen4exp.ple.heads_per_ngram", 8);
            ob.write_kv_u32("qwen4exp.ple.conv_kernel", 4);
            ob.write_kv_u32("qwen4exp.ple.eos_token_id", 2);
            ob.write_kv_u32("qwen4exp.ple.image_token_id", 3);
            ob.write_kv_u32("qwen4exp.embedding_length_per_layer_input", 32);
            ob.write_kv_u64_array("qwen4exp.ple.layer_multipliers", {11ULL, 22ULL, 33ULL});
            ob.write_kv_u64_array("qwen4exp.ple.head_offsets", ple_off);
            ob.write_kv_u64_array("qwen4exp.ple.head_vocab_sizes", ple_voc);
            ob.write_kv_str_array("tokenizer.ggml.tokens", tokens);

            uint64_t cur_off = 0;
            for (auto& s : specs) {
                s.n_bytes = compute_tensor_bytes(s.type, s.dims);
                ob.write_tensor_info(s.name, s.dims, static_cast<uint32_t>(s.type), cur_off);
                cur_off += ((s.n_bytes + 31ULL) & ~31ULL);
            }
            ob.pad_to(32);
            ob.bytes().resize(ob.bytes().size() + static_cast<size_t>(cur_off), 0);
            std::ofstream f(overlap_tmp.path, std::ios::binary);
            f.write(reinterpret_cast<const char*>(ob.bytes().data()),
                    static_cast<std::streamsize>(ob.bytes().size()));
            f.close();

            q4::GGUFReader ro;
            Q4_EXPECT_TRUE(ro.open(overlap_tmp.path.wstring()).is_ok());
            q4::Qwen4Config cfgo;
            Q4_EXPECT_TRUE(q4::parse_qwen4_config(ro, cfgo).is_ok());
            q4::ExpertCache bad_mmap;
            auto bad_st = bad_mmap.init(ro, cfgo, nullptr, 0, 0, true, overlap_tmp.path.wstring());
            Q4_EXPECT_TRUE(!bad_st.is_ok());
        }
    }

    // Live AD-IQ3_S.gguf mmap verification (strictly non-PLE, byte-exact, VRAM promotion)
    const std::wstring model_path = q4test::find_model_file(L"Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf");
    if (!model_path.empty() && std::filesystem::exists(model_path)) {
        q4::GGUFReader rl;
        Q4_EXPECT_TRUE(rl.open(model_path).is_ok());
        q4::Qwen4Config cfgl;
        Q4_EXPECT_TRUE(q4::parse_qwen4_config(rl, cfgl).is_ok());
        const q4::TensorDesc* live_ple = rl.find_tensor("per_layer_token_embd.weight");
        Q4_EXPECT_TRUE(live_ple != nullptr);

        q4::ExpertCache live_mmap;
        Q4_EXPECT_TRUE(live_mmap.init(
            rl, cfgl, nullptr, has_gpu ? (16ULL * kMiB) : 0ULL, 0ULL, true, model_path).is_ok());
        Q4_EXPECT_TRUE(live_mmap.mmap_file_start() >= live_ple->file_offset + live_ple->n_bytes);

        const uint16_t eids0[2] = {7, 19};
        live_mmap.prefetch_experts(0, eids0, 2);
        q4::ExpertView mv0[2];
        q4::Profiler lprof;
        Q4_EXPECT_TRUE(live_mmap.fetch_ram_batch(0, eids0, 2, mv0, &lprof).is_ok());
        Q4_EXPECT_EQ(lprof.tier_hits(2), 2ULL);

        std::ifstream ifs(model_path, std::ios::binary);
        Q4_EXPECT_TRUE(static_cast<bool>(ifs));
        const q4::TensorDesc* tg0 = rl.find_tensor("blk.0.ffn_gate_exps.weight");
        const q4::TensorDesc* tu0 = rl.find_tensor("blk.0.ffn_up_exps.weight");
        const q4::TensorDesc* td0 = rl.find_tensor("blk.0.ffn_down_exps.weight");
        const size_t gb0 = static_cast<size_t>(tg0->n_bytes) / static_cast<size_t>(cfgl.n_expert);
        const size_t ub0 = static_cast<size_t>(tu0->n_bytes) / static_cast<size_t>(cfgl.n_expert);
        const size_t db0 = static_cast<size_t>(td0->n_bytes) / static_cast<size_t>(cfgl.n_expert);
        std::vector<uint8_t> ref_g(gb0), ref_u(ub0), ref_d(db0);
        ifs.seekg(static_cast<std::streamoff>(tg0->file_offset + static_cast<uint64_t>(eids0[0]) * gb0));
        ifs.read(reinterpret_cast<char*>(ref_g.data()), static_cast<std::streamsize>(gb0));
        ifs.seekg(static_cast<std::streamoff>(tu0->file_offset + static_cast<uint64_t>(eids0[0]) * ub0));
        ifs.read(reinterpret_cast<char*>(ref_u.data()), static_cast<std::streamsize>(ub0));
        ifs.seekg(static_cast<std::streamoff>(td0->file_offset + static_cast<uint64_t>(eids0[0]) * db0));
        ifs.read(reinterpret_cast<char*>(ref_d.data()), static_cast<std::streamsize>(db0));
        Q4_EXPECT_EQ(std::memcmp(mv0[0].gate, ref_g.data(), gb0), 0);
        Q4_EXPECT_EQ(std::memcmp(mv0[0].up, ref_u.data(), ub0), 0);
        Q4_EXPECT_EQ(std::memcmp(mv0[0].down, ref_d.data(), db0), 0);
        live_mmap.release_ram_batch(0, eids0, 2);

        const uint16_t eid40 = 3;
        q4::ExpertView mv40;
        Q4_EXPECT_TRUE(live_mmap.fetch_ram_batch(40, &eid40, 1, &mv40, &lprof).is_ok());
        live_mmap.release_ram_batch(40, &eid40, 1);

        if (has_gpu) {
            CudaStreamGuard sg;
            Q4_EXPECT_EQ(cudaStreamCreateWithFlags(&sg.stream, cudaStreamNonBlocking), cudaSuccess);
            live_mmap.maybe_promote_to_vram(sg.stream, 16, /*eager_fill=*/true);
            Q4_EXPECT_EQ(cudaStreamSynchronize(sg.stream), cudaSuccess);

            q4::ExpertView vg0, vg40;
            Q4_EXPECT_TRUE(live_mmap.get_vram_expert(0, eids0[0], vg0));
            Q4_EXPECT_TRUE(!live_mmap.get_vram_expert(40, eid40, vg40));
            std::vector<uint8_t> gpu_g(gb0), gpu_u(ub0), gpu_d(db0);
            Q4_EXPECT_EQ(cudaMemcpy(gpu_g.data(), vg0.gate, gb0, cudaMemcpyDeviceToHost), cudaSuccess);
            Q4_EXPECT_EQ(cudaMemcpy(gpu_u.data(), vg0.up, ub0, cudaMemcpyDeviceToHost), cudaSuccess);
            Q4_EXPECT_EQ(cudaMemcpy(gpu_d.data(), vg0.down, db0, cudaMemcpyDeviceToHost), cudaSuccess);
            Q4_EXPECT_EQ(std::memcmp(gpu_g.data(), ref_g.data(), gb0), 0);
            Q4_EXPECT_EQ(std::memcmp(gpu_u.data(), ref_u.data(), ub0), 0);
            Q4_EXPECT_EQ(std::memcmp(gpu_d.data(), ref_d.data(), db0), 0);
        }
    }
}

Q4_TEST(expert_cache_eager_vram_fill_and_sampled_eviction) {
    TempFileGuard tmp(L"q4_v11_eager_sampled.gguf");
    const Synthetic2x16Layout layout = build_synthetic_2x16_gguf(tmp.path);

    q4::GGUFReader r;
    Q4_EXPECT_TRUE(r.open(tmp.path.wstring()).is_ok());
    q4::Qwen4Config cfg;
    Q4_EXPECT_TRUE(q4::parse_qwen4_config(r, cfg).is_ok());
    q4::NvmeStore store;
    Q4_EXPECT_TRUE(store.open(tmp.path.wstring(), true).is_ok());

    const size_t raw_max_slot =
        layout.gate_bytes[1] + 256 + layout.up_bytes[1] + 256 + layout.down_bytes[1] + 4096;

    // 1. Eager VRAM fill from mmap mode (up to 16 slots in a single call)
    if (has_gpu_device()) {
        q4::ExpertCache cache;
        Q4_EXPECT_TRUE(cache.init(r, cfg, &store, 16 * raw_max_slot, 0, true, tmp.path.wstring()).is_ok());
        Q4_EXPECT_EQ(cache.vram_slot_count(), 16u);
        Q4_EXPECT_EQ(cache.vram_resident_count(), 0u);
        Q4_EXPECT_TRUE(cache.has_empty_vram_slots());

        uint16_t all16[16];
        for (uint16_t i = 0; i < 16; ++i) all16[i] = i;
        q4::ExpertView views16[16];
        Q4_EXPECT_TRUE(cache.fetch_ram_batch(0, all16, 16, views16).is_ok());
        cache.release_ram_batch(0, all16, 16);

        CudaStreamGuard sg;
        Q4_EXPECT_EQ(cudaStreamCreateWithFlags(&sg.stream, cudaStreamNonBlocking), cudaSuccess);
        cache.maybe_promote_to_vram(sg.stream, 16, /*eager_fill=*/true);
        Q4_EXPECT_EQ(cudaStreamSynchronize(sg.stream), cudaSuccess);

        Q4_EXPECT_EQ(cache.vram_resident_count(), 16u);
        Q4_EXPECT_TRUE(!cache.has_empty_vram_slots());
        for (uint16_t eid = 0; eid < 16; ++eid) {
            q4::ExpertView vg;
            Q4_EXPECT_TRUE(cache.get_vram_expert(0, eid, vg));
            Q4_EXPECT_TRUE(verify_expert_vram_bytes(vg, 0, eid, layout));
        }
    }

    // 2. Direct mode with >128 RAM slots triggers bounded 64-slot clock-hand sampled eviction
    // Build a 10-layer x 16-expert = 160-expert GGUF with 140 RAM slots (>128) and stream misses.
    {
        TempFileGuard big_tmp(L"q4_v11_sampled_140.gguf");
        const uint32_t nl = 10;
        const uint64_t dim = 256, hc = 4, hc_lr = 32, n_head = 4, n_kv = 2, head_dim = 64;
        const uint64_t n_exp = 16, ff_exp = 256, ff_shexp = 256, vocab = 64;
        std::vector<TensorSpec> specs = {
            {"token_embd.weight", {dim, vocab}, q4::GGMLType::Q8_0},
            {"output.weight", {dim, vocab}, q4::GGMLType::Q8_0},
            {"output_hc_norm.weight", {hc * dim}, q4::GGMLType::F32},
            {"output_hc_down.weight", {hc * dim, hc_lr}, q4::GGMLType::Q8_0},
            {"output_hc_up.weight", {hc_lr, hc * dim}, q4::GGMLType::Q8_0},
            {"per_layer_token_embd.weight", {32, 32}, q4::GGMLType::Q4_0},
        };
        std::vector<bool> rec(nl, true);
        std::vector<int32_t> comp(nl, 0);
        rec[1] = false;
        comp[1] = 4;
        for (uint32_t l = 0; l < nl; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            specs.push_back({p + "hc_attn_norm.weight", {hc * dim}, q4::GGMLType::F32});
            specs.push_back({p + "hc_attn_down_inject.weight", {hc * dim, hc_lr + hc}, q4::GGMLType::Q8_0});
            specs.push_back({p + "hc_attn_up.weight", {hc_lr, hc * dim}, q4::GGMLType::Q8_0});
            specs.push_back({p + "hc_ffn_norm.weight", {hc * dim}, q4::GGMLType::F32});
            specs.push_back({p + "hc_ffn_down_inject.weight", {hc * dim, hc_lr + hc}, q4::GGMLType::Q8_0});
            specs.push_back({p + "hc_ffn_up.weight", {hc_lr, hc * dim}, q4::GGMLType::Q8_0});
            specs.push_back({p + "ffn_gate_inp.weight", {dim, n_exp}, q4::GGMLType::F32});
            specs.push_back({p + "ffn_gate_exps.weight", {dim, ff_exp, n_exp}, q4::GGMLType::IQ3_S});
            specs.push_back({p + "ffn_up_exps.weight", {dim, ff_exp, n_exp}, q4::GGMLType::IQ3_S});
            specs.push_back({p + "ffn_down_exps.weight", {ff_exp, dim, n_exp}, q4::GGMLType::Q4_K});
            specs.push_back({p + "ffn_gate_inp_shexp.weight", {dim}, q4::GGMLType::F32});
            specs.push_back({p + "ffn_gate_shexp.weight", {dim, ff_shexp}, q4::GGMLType::Q8_0});
            specs.push_back({p + "ffn_up_shexp.weight", {dim, ff_shexp}, q4::GGMLType::Q8_0});
            specs.push_back({p + "ffn_down_shexp.weight", {ff_shexp, dim}, q4::GGMLType::Q8_0});
            if (rec[l]) {
                specs.push_back({p + "attn_qkv_gate.weight", {dim, 2 * 2 * 32 + 256}, q4::GGMLType::Q8_0});
                specs.push_back({p + "ssm_beta_alpha.weight", {dim, 8}, q4::GGMLType::Q8_0});
                specs.push_back({p + "ssm_conv1d.weight", {4, 2 * 2 * 32 + 128}, q4::GGMLType::F32});
                specs.push_back({p + "ssm_a", {4}, q4::GGMLType::F32});
                specs.push_back({p + "ssm_dt.bias", {4}, q4::GGMLType::F32});
                specs.push_back({p + "ssm_norm.weight", {32}, q4::GGMLType::F32});
                specs.push_back({p + "ssm_out.weight", {128, dim}, q4::GGMLType::Q8_0});
            } else {
                specs.push_back({p + "attn_q.weight", {dim, 2 * n_head * head_dim}, q4::GGMLType::Q8_0});
                specs.push_back({p + "attn_k.weight", {dim, n_kv * head_dim}, q4::GGMLType::Q8_0});
                specs.push_back({p + "attn_v.weight", {dim, n_kv * head_dim}, q4::GGMLType::Q8_0});
                specs.push_back({p + "attn_output.weight", {n_head * head_dim, dim}, q4::GGMLType::Q8_0});
                specs.push_back({p + "attn_q_norm.weight", {head_dim}, q4::GGMLType::F32});
                specs.push_back({p + "attn_k_norm.weight", {head_dim}, q4::GGMLType::F32});
                specs.push_back({p + "indexer.q_proj.weight", {dim, 64}, q4::GGMLType::BF16});
                specs.push_back({p + "indexer.k_proj.weight", {dim, 32}, q4::GGMLType::BF16});
                specs.push_back({p + "indexer.q_norm.weight", {32}, q4::GGMLType::F32});
                specs.push_back({p + "indexer.k_norm.weight", {32}, q4::GGMLType::F32});
                specs.push_back({p + "ple_key.weight", {dim, hc * dim}, q4::GGMLType::Q8_0});
                specs.push_back({p + "ple_value.weight", {dim, dim}, q4::GGMLType::Q8_0});
                specs.push_back({p + "ple_conv1d.weight", {4, hc * dim}, q4::GGMLType::BF16});
                specs.push_back({p + "ple_norm_key.weight", {hc * dim}, q4::GGMLType::F32});
                specs.push_back({p + "ple_norm_query.weight", {hc * dim}, q4::GGMLType::F32});
                specs.push_back({p + "ple_norm_conv.weight", {hc * dim}, q4::GGMLType::F32});
            }
        }
        std::vector<uint64_t> ple_off(16), ple_voc(16, 2);
        for (size_t i = 0; i < 16; ++i) ple_off[i] = i * 2;
        std::vector<std::string> tokens(vocab);
        for (size_t i = 0; i < vocab; ++i) tokens[i] = "t" + std::to_string(i);

        GgufBuilder bb;
        bb.write_header(3, specs.size(), 40);
        bb.write_kv_str("general.architecture", "qwen4exp");
        bb.write_kv_u32("qwen4exp.block_count", nl);
        bb.write_kv_u32("qwen4exp.context_length", 4096);
        bb.write_kv_u32("qwen4exp.embedding_length", 256);
        bb.write_kv_u32("qwen4exp.attention.head_count", 4);
        bb.write_kv_u32("qwen4exp.attention.head_count_kv", 2);
        bb.write_kv_f32("qwen4exp.rope.freq_base", 1e7f);
        bb.write_kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
        bb.write_kv_u32("qwen4exp.expert_count", 16);
        bb.write_kv_u32("qwen4exp.expert_used_count", 4);
        bb.write_kv_u32("qwen4exp.attention.key_length", 64);
        bb.write_kv_u32("qwen4exp.attention.value_length", 64);
        bb.write_kv_u32("qwen4exp.expert_feed_forward_length", 256);
        bb.write_kv_u32("qwen4exp.expert_shared_feed_forward_length", 256);
        bb.write_kv_u32("qwen4exp.nextn_predict_layers", 0);
        bb.write_kv_u32("qwen4exp.ssm.conv_kernel", 4);
        bb.write_kv_u32("qwen4exp.ssm.state_size", 32);
        bb.write_kv_u32("qwen4exp.ssm.group_count", 2);
        bb.write_kv_u32("qwen4exp.ssm.time_step_rank", 4);
        bb.write_kv_u32("qwen4exp.ssm.inner_size", 128);
        bb.write_kv_bool_array("qwen4exp.attention.recurrent_layers", rec);
        bb.write_kv_u32("qwen4exp.full_attention_interval", 4);
        bb.write_kv_u32("qwen4exp.rope.dimension_count", 16);
        bb.write_kv_u32("qwen4exp.hyper_connection.count", 4);
        bb.write_kv_u32("qwen4exp.hyper_connection.low_rank", 32);
        bb.write_kv_u32("qwen4exp.attention.indexer.head_count", 2);
        bb.write_kv_u32("qwen4exp.attention.indexer.key_length", 32);
        bb.write_kv_u32("qwen4exp.attention.indexer.top_k", 2048);
        bb.write_kv_i32_array("qwen4exp.attention.compress_ratios", comp);
        bb.write_kv_i32_array("qwen4exp.ple.layers", {1});
        bb.write_kv_u32("qwen4exp.ple.ngram_size", 3);
        bb.write_kv_u32("qwen4exp.ple.heads_per_ngram", 8);
        bb.write_kv_u32("qwen4exp.ple.conv_kernel", 4);
        bb.write_kv_u32("qwen4exp.ple.eos_token_id", 2);
        bb.write_kv_u32("qwen4exp.ple.image_token_id", 3);
        bb.write_kv_u32("qwen4exp.embedding_length_per_layer_input", 32);
        bb.write_kv_u64_array("qwen4exp.ple.layer_multipliers", {11ULL, 22ULL, 33ULL});
        bb.write_kv_u64_array("qwen4exp.ple.head_offsets", ple_off);
        bb.write_kv_u64_array("qwen4exp.ple.head_vocab_sizes", ple_voc);
        bb.write_kv_str_array("tokenizer.ggml.tokens", tokens);

        uint64_t cur_off = 0;
        for (auto& s : specs) {
            s.n_bytes = compute_tensor_bytes(s.type, s.dims);
            s.rel_offset = cur_off;
            bb.write_tensor_info(s.name, s.dims, static_cast<uint32_t>(s.type), cur_off);
            cur_off += ((s.n_bytes + 31ULL) & ~31ULL);
        }
        bb.pad_to(32);
        const size_t data_start = bb.bytes().size();
        bb.bytes().resize(data_start + static_cast<size_t>(cur_off), 0);
        for (const auto& s : specs) {
            if (s.name.find("ffn_gate_exps.weight") != std::string::npos) {
                for (size_t i = 0; i < s.n_bytes; ++i) {
                    bb.bytes()[data_start + s.rel_offset + i] = static_cast<uint8_t>((i + 13) & 0xFFu);
                }
            }
        }
        std::ofstream bf(big_tmp.path, std::ios::binary);
        bf.write(reinterpret_cast<const char*>(bb.bytes().data()),
                 static_cast<std::streamsize>(bb.bytes().size()));
        bf.close();

        q4::GGUFReader rb;
        Q4_EXPECT_TRUE(rb.open(big_tmp.path.wstring()).is_ok());
        q4::Qwen4Config cfgb;
        Q4_EXPECT_TRUE(q4::parse_qwen4_config(rb, cfgb).is_ok());
        q4::NvmeStore sb;
        Q4_EXPECT_TRUE(sb.open(big_tmp.path.wstring(), true).is_ok());

        // Compute exact 140-slot budget using smaller IQ3_S/Q4_K slot size
        const size_t gb = q4::row_bytes(q4::GGMLType::IQ3_S, 256) * 256;
        const size_t ub = gb;
        const size_t db = q4::row_bytes(q4::GGMLType::Q4_K, 256) * 256;
        const size_t slot_raw = ((gb + 255) & ~255ULL) + ((ub + 255) & ~255ULL) + db;
        const size_t slot_4k = (slot_raw + 4095ULL) & ~4095ULL;

        q4::ExpertCache big_cache;
        Q4_EXPECT_TRUE(big_cache.init(rb, cfgb, &sb, 0, 140 * slot_4k, false).is_ok());
        Q4_EXPECT_EQ(big_cache.ram_slot_count(), 140u);

        // Warm {0, 1} on layer 0 heavily (15 hits), then stream all 160 experts across 10 layers
        const uint16_t hot2[2] = {0, 1};
        q4::ExpertView hv[2];
        for (int it = 0; it < 15; ++it) {
            Q4_EXPECT_TRUE(big_cache.fetch_ram_batch(0, hot2, 2, hv).is_ok());
            big_cache.release_ram_batch(0, hot2, 2);
        }
        uint16_t eids16[16];
        for (uint16_t e = 0; e < 16; ++e) eids16[e] = e;
        q4::ExpertView ev16[16];
        for (uint16_t l = 0; l < nl; ++l) {
            Q4_EXPECT_TRUE(big_cache.fetch_ram_batch(l, eids16, 16, ev16).is_ok());
            big_cache.release_ram_batch(l, eids16, 16);
        }
        // Re-fetch {0, 1} on layer 0 (with 140 slots and 160 total, bounded sampled eviction
        // MUST keep high-hit {0, 1} resident in Tier-2 RAM).
        q4::Profiler p_big;
        Q4_EXPECT_TRUE(big_cache.fetch_ram_batch(0, hot2, 2, hv, &p_big).is_ok());
        Q4_EXPECT_EQ(p_big.tier_hits(2), 2ULL);
        Q4_EXPECT_EQ(static_cast<const uint8_t*>(hv[0].gate)[0], 13u);
        big_cache.release_ram_batch(0, hot2, 2);
    }
}

int main() { return q4test::run_all(); }
