#include "test_framework.h"
#include "gguf/gguf_reader.h"
#include "gguf/qwen4_config.h"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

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

    void write_kv_u8(const std::string& k, uint8_t v) { write_str(k); write_val<uint32_t>(0); write_val<uint8_t>(v); }
    void write_kv_i8(const std::string& k, int8_t v) { write_str(k); write_val<uint32_t>(1); write_val<int8_t>(v); }
    void write_kv_u16(const std::string& k, uint16_t v) { write_str(k); write_val<uint32_t>(2); write_val<uint16_t>(v); }
    void write_kv_i16(const std::string& k, int16_t v) { write_str(k); write_val<uint32_t>(3); write_val<int16_t>(v); }
    void write_kv_u32(const std::string& k, uint32_t v) { write_str(k); write_val<uint32_t>(4); write_val<uint32_t>(v); }
    void write_kv_i32(const std::string& k, int32_t v) { write_str(k); write_val<uint32_t>(5); write_val<int32_t>(v); }
    void write_kv_f32(const std::string& k, float v) { write_str(k); write_val<uint32_t>(6); write_val<float>(v); }
    void write_kv_bool(const std::string& k, bool v) { write_str(k); write_val<uint32_t>(7); write_val<uint8_t>(v ? 1u : 0u); }
    void write_kv_str(const std::string& k, const std::string& v) { write_str(k); write_val<uint32_t>(8); write_str(v); }
    void write_kv_u64(const std::string& k, uint64_t v) { write_str(k); write_val<uint32_t>(10); write_val<uint64_t>(v); }
    void write_kv_i64(const std::string& k, int64_t v) { write_str(k); write_val<uint32_t>(11); write_val<int64_t>(v); }
    void write_kv_f64(const std::string& k, double v) { write_str(k); write_val<uint32_t>(12); write_val<double>(v); }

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

    void append_zeroes(size_t n) {
        buf_.resize(buf_.size() + n, 0);
    }

    size_t size() const { return buf_.size(); }

    void write_to_file(const std::filesystem::path& p) const {
        std::ofstream f(p, std::ios::binary);
        f.write(reinterpret_cast<const char*>(buf_.data()), static_cast<std::streamsize>(buf_.size()));
    }

private:
    std::vector<uint8_t> buf_;
};

struct TempFileGuard {
    std::filesystem::path path;
    explicit TempFileGuard(const std::wstring& name)
        : path(std::filesystem::temp_directory_path() / name) {}
    ~TempFileGuard() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

struct SyntheticTensorSpec {
    std::string name;
    std::vector<uint64_t> dims;
    q4::GGMLType type;
};

void build_synthetic_qwen4(const std::filesystem::path& path,
                           const std::string& arch = "qwen4exp",
                           const std::string& omit_tensor = "",
                           bool corrupt_embd_dim = false,
                           bool with_mtp = true,
                           bool ad_iq2_xs_types = false,
                           uint16_t split_count = 0) {
    // Minimal 4-layer qwen4exp layout: 3 recurrent (0,1,2), 1 attention (3), optional 1 MTP (4), ple_layer=1
    const uint32_t nextn = with_mtp ? 1u : 0u;
    const uint32_t block_count = 4u + nextn;
    const uint64_t dim = ad_iq2_xs_types ? 256 : 32;
    const uint64_t hc = 4;
    const uint64_t hc_lr = ad_iq2_xs_types ? 256 : 32;
    const uint64_t n_head = 4;
    const uint64_t n_kv = 2;
    const uint64_t head_dim = ad_iq2_xs_types ? 256 : 32;
    const uint64_t n_rot = 16;
    const uint64_t n_exp = 4;
    const uint64_t n_exp_used = 2;
    const uint64_t ff_exp = ad_iq2_xs_types ? 256 : 32;
    const uint64_t ff_shexp = ad_iq2_xs_types ? 256 : 32;
    const uint64_t ssm_conv_k = 4;
    const uint64_t ssm_d = ad_iq2_xs_types ? 64 : 32;
    const uint64_t ssm_kh = 2;
    const uint64_t ssm_vh = 4;
    const uint64_t ssm_inner = ssm_vh * ssm_d; // 128 or 256
    const uint64_t idx_heads = 2;
    const uint64_t idx_dim = 32;
    const uint64_t ple_dim = 32;
    const uint64_t ple_rows = 32;
    const uint64_t vocab = 64;

    const q4::GGMLType t_embd = ad_iq2_xs_types ? q4::GGMLType::Q4_0 : q4::GGMLType::Q8_0;
    const q4::GGMLType t_head = ad_iq2_xs_types ? q4::GGMLType::Q6_K : q4::GGMLType::Q8_0;
    const q4::GGMLType t_hc   = ad_iq2_xs_types ? q4::GGMLType::Q5_K : q4::GGMLType::Q8_0;
    const q4::GGMLType t_dense = ad_iq2_xs_types ? q4::GGMLType::Q6_K : q4::GGMLType::Q8_0;

    std::vector<SyntheticTensorSpec> specs = {
        {"token_embd.weight", {corrupt_embd_dim ? 64ULL : dim, vocab}, t_embd},
        {"output.weight", {dim, vocab}, t_head},
        {"output_hc_norm.weight", {hc * dim}, q4::GGMLType::F32},
        {"output_hc_down.weight", {hc * dim, hc_lr}, t_head},
        {"output_hc_up.weight", {hc_lr, hc * dim}, t_head},
        {"per_layer_token_embd.weight", {ple_dim, ple_rows}, q4::GGMLType::Q4_0},
    };

    std::vector<bool> recurrent = {true, true, true, false};
    std::vector<int32_t> compress_ratios = {0, 0, 0, 4};
    if (with_mtp) {
        recurrent.push_back(false);
        compress_ratios.push_back(4);
    }
    for (uint32_t l = 0; l < block_count; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const bool is_mtp = (with_mtp && l == block_count - 1);
        const q4::GGMLType l_hc = (ad_iq2_xs_types && is_mtp) ? q4::GGMLType::Q4_K : t_hc;
        const q4::GGMLType l_dense = (ad_iq2_xs_types && is_mtp) ? q4::GGMLType::Q4_K : t_dense;
        q4::GGMLType l_gate_up = q4::GGMLType::Q4_0;
        q4::GGMLType l_down = q4::GGMLType::Q4_0;
        if (ad_iq2_xs_types) {
            if (is_mtp) {
                l_gate_up = q4::GGMLType::Q4_K;
                l_down = q4::GGMLType::Q4_K;
            } else if (l == 0) {
                l_gate_up = q4::GGMLType::IQ2_S;
                l_down = q4::GGMLType::IQ3_XXS;
            } else {
                l_gate_up = q4::GGMLType::IQ2_XS;
                l_down = q4::GGMLType::IQ2_S;
            }
        }
        specs.push_back({p + "hc_attn_norm.weight", {hc * dim}, q4::GGMLType::F32});
        specs.push_back({p + "hc_attn_down_inject.weight", {hc * dim, hc_lr + hc}, l_hc});
        specs.push_back({p + "hc_attn_up.weight", {hc_lr, hc * dim}, l_hc});
        specs.push_back({p + "hc_ffn_norm.weight", {hc * dim}, q4::GGMLType::F32});
        specs.push_back({p + "hc_ffn_down_inject.weight", {hc * dim, hc_lr + hc}, l_hc});
        specs.push_back({p + "hc_ffn_up.weight", {hc_lr, hc * dim}, l_hc});
        specs.push_back({p + "ffn_gate_inp.weight", {dim, n_exp}, q4::GGMLType::F32});
        specs.push_back({p + "ffn_gate_exps.weight", {dim, ff_exp, n_exp}, l_gate_up});
        specs.push_back({p + "ffn_up_exps.weight", {dim, ff_exp, n_exp}, l_gate_up});
        specs.push_back({p + "ffn_down_exps.weight", {ff_exp, dim, n_exp}, l_down});
        specs.push_back({p + "ffn_gate_inp_shexp.weight", {dim}, q4::GGMLType::F32});
        specs.push_back({p + "ffn_gate_shexp.weight", {dim, ff_shexp}, l_dense});
        specs.push_back({p + "ffn_up_shexp.weight", {dim, ff_shexp}, l_dense});
        specs.push_back({p + "ffn_down_shexp.weight", {ff_shexp, dim}, l_dense});

        if (recurrent[l]) {
            const uint64_t qk_dim = 2 * ssm_kh * ssm_d;
            specs.push_back({p + "attn_qkv_gate.weight", {dim, qk_dim + 2 * ssm_inner}, l_dense});
            specs.push_back({p + "ssm_beta_alpha.weight", {dim, 2 * ssm_vh}, l_dense});
            specs.push_back({p + "ssm_conv1d.weight", {ssm_conv_k, qk_dim + ssm_inner}, q4::GGMLType::F32});
            specs.push_back({p + "ssm_a", {ssm_vh}, q4::GGMLType::F32});
            specs.push_back({p + "ssm_dt.bias", {ssm_vh}, q4::GGMLType::F32});
            specs.push_back({p + "ssm_norm.weight", {ssm_d}, q4::GGMLType::F32});
            specs.push_back({p + "ssm_out.weight", {ssm_inner, dim}, l_dense});
        } else {
            specs.push_back({p + "attn_q.weight", {dim, 2 * n_head * head_dim}, l_dense});
            specs.push_back({p + "attn_k.weight", {dim, n_kv * head_dim}, l_dense});
            specs.push_back({p + "attn_v.weight", {dim, n_kv * head_dim}, l_dense});
            specs.push_back({p + "attn_output.weight", {n_head * head_dim, dim}, l_dense});
            specs.push_back({p + "attn_q_norm.weight", {head_dim}, q4::GGMLType::F32});
            specs.push_back({p + "attn_k_norm.weight", {head_dim}, q4::GGMLType::F32});
            specs.push_back({p + "indexer.q_proj.weight", {dim, idx_heads * idx_dim}, q4::GGMLType::BF16});
            specs.push_back({p + "indexer.k_proj.weight", {dim, idx_dim}, q4::GGMLType::BF16});
            specs.push_back({p + "indexer.q_norm.weight", {idx_dim}, q4::GGMLType::F32});
            specs.push_back({p + "indexer.k_norm.weight", {idx_dim}, q4::GGMLType::F32});
        }

        if (l == 1) {
            specs.push_back({p + "ple_key.weight", {dim, hc * dim}, l_dense});
            specs.push_back({p + "ple_value.weight", {dim, dim}, l_dense});
            specs.push_back({p + "ple_conv1d.weight", {4, hc * dim}, q4::GGMLType::BF16});
            specs.push_back({p + "ple_norm_key.weight", {hc * dim}, q4::GGMLType::F32});
            specs.push_back({p + "ple_norm_query.weight", {hc * dim}, q4::GGMLType::F32});
            specs.push_back({p + "ple_norm_conv.weight", {hc * dim}, q4::GGMLType::F32});
        }
        if (is_mtp) {
            specs.push_back({p + "nextn.eh_proj.weight", {2 * dim, dim}, l_dense});
            specs.push_back({p + "nextn.enorm.weight", {dim}, q4::GGMLType::F32});
            specs.push_back({p + "nextn.hnorm.weight", {hc * dim}, q4::GGMLType::F32});
            specs.push_back({p + "nextn.hc_head_norm.weight", {hc * dim}, q4::GGMLType::F32});
            specs.push_back({p + "nextn.hc_head_down.weight", {hc * dim, hc_lr}, l_dense});
            specs.push_back({p + "nextn.hc_head_up.weight", {hc_lr, hc * dim}, l_dense});
        }
    }

    if (!omit_tensor.empty()) {
        std::vector<SyntheticTensorSpec> filtered;
        for (auto& s : specs) {
            if (s.name != omit_tensor) filtered.push_back(std::move(s));
        }
        specs = std::move(filtered);
    }

    std::vector<uint64_t> ple_off(16);
    std::vector<uint64_t> ple_voc(16, 2);
    for (size_t i = 0; i < 16; ++i) ple_off[i] = i * 2;

    std::vector<std::string> tokens(vocab);
    for (size_t i = 0; i < vocab; ++i) tokens[i] = "t" + std::to_string(i);

    const uint64_t n_kvs = 40ULL + (split_count > 0 ? 1ULL : 0ULL);
    GgufBuilder b;
    b.write_header(3, specs.size(), n_kvs);
    b.write_kv_str("general.architecture", arch);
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
    b.write_kv_i32_array("qwen4exp.attention.compress_ratios", compress_ratios);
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
    if (split_count > 0) {
        b.write_kv_u16("split.count", split_count);
    }

    // Put all tensors at rel_offset = 0 with payload sized to max tensor size (valid overlap in synthetic test)
    // Wait: better yet, place sequentially so offsets are distinct and valid!
    uint64_t cur_off = 0;
    for (const auto& s : specs) {
        b.write_tensor_info(s.name, s.dims, static_cast<uint32_t>(s.type), cur_off);
        uint64_t nb = q4::row_bytes(s.type, static_cast<int64_t>(s.dims[0]));
        for (size_t i = 1; i < s.dims.size(); ++i) nb *= s.dims[i];
        cur_off += ((nb + 31ULL) & ~31ULL);
    }
    b.pad_to(32);
    b.append_zeroes(static_cast<size_t>(cur_off));
    b.write_to_file(path);
}

} // namespace

Q4_TEST(reject_invalid_magic) {
    TempFileGuard tf(L"q4_t3_bad_magic.gguf");
    {
        std::ofstream f(tf.path, std::ios::binary);
        f.write("NOPE1234", 8);
    }
    q4::GGUFReader r;
    auto st = r.open(tf.path.wstring());
    Q4_EXPECT_TRUE(!st.is_ok());
}

Q4_TEST(reject_unsupported_version) {
    TempFileGuard tf(L"q4_t3_bad_ver.gguf");
    GgufBuilder b;
    b.write_header(2, 0, 0);
    b.write_to_file(tf.path);
    q4::GGUFReader r;
    auto st = r.open(tf.path.wstring());
    Q4_EXPECT_TRUE(!st.is_ok());
}

Q4_TEST(reject_truncated_and_corrupt_lengths) {
    TempFileGuard tf1(L"q4_t3_trunc_hdr.gguf");
    {
        GgufBuilder b;
        b.write_header(3, 1, 2);
        b.write_kv_u32("a", 42);
        // Missing 2nd KV and tensor
        b.write_to_file(tf1.path);
        q4::GGUFReader r;
        Q4_EXPECT_TRUE(!r.open(tf1.path.wstring()).is_ok());
    }

    TempFileGuard tf2(L"q4_t3_huge_str.gguf");
    {
        GgufBuilder b;
        b.write_header(3, 0, 1);
        b.write_val<uint64_t>(0x7FFFFFFFFFFFFFFFULL);
        b.write_to_file(tf2.path);
        q4::GGUFReader r;
        Q4_EXPECT_TRUE(!r.open(tf2.path.wstring()).is_ok());
    }

    TempFileGuard tf3(L"q4_t3_trunc_data.gguf");
    {
        GgufBuilder b;
        b.write_header(3, 1, 0);
        b.write_tensor_info("w", {64, 4}, static_cast<uint32_t>(q4::GGMLType::Q8_0), 0);
        b.pad_to(32);
        // Needs 272 bytes of Q8_0 data, only write 16 bytes
        b.append_zeroes(16);
        b.write_to_file(tf3.path);
        q4::GGUFReader r;
        Q4_EXPECT_TRUE(!r.open(tf3.path.wstring()).is_ok());
    }

    TempFileGuard tf4(L"q4_t3_bad_type.gguf");
    {
        GgufBuilder b;
        b.write_header(3, 1, 0);
        b.write_tensor_info("w", {64}, 999u, 0);
        b.pad_to(32);
        b.append_zeroes(256);
        b.write_to_file(tf4.path);
        q4::GGUFReader r;
        Q4_EXPECT_TRUE(!r.open(tf4.path.wstring()).is_ok());
    }

    TempFileGuard tf5(L"q4_t3_bad_align.gguf");
    {
        GgufBuilder b;
        b.write_header(3, 0, 1);
        b.write_kv_u32("general.alignment", 24u);
        b.write_to_file(tf5.path);
        q4::GGUFReader r;
        Q4_EXPECT_TRUE(!r.open(tf5.path.wstring()).is_ok());
    }
}

Q4_TEST(synthetic_all_kv_types_and_alignment) {
    TempFileGuard tf(L"q4_t3_synth_all.gguf");
    GgufBuilder b;
    b.write_header(3, 2, 17);
    b.write_kv_u32("general.alignment", 64);
    b.write_kv_u8("k.u8", 250);
    b.write_kv_i8("k.i8", -42);
    b.write_kv_u16("k.u16", 65000);
    b.write_kv_i16("k.i16", -12345);
    b.write_kv_u32("k.u32", 3000000000u);
    b.write_kv_i32("k.i32", -987654);
    b.write_kv_f32("k.f32", 3.5f);
    b.write_kv_bool("k.bool_t", true);
    b.write_kv_bool("k.bool_f", false);
    b.write_kv_str("k.str", "hello_q4engine");
    b.write_kv_u64("k.u64", 1234567890123ULL);
    b.write_kv_i64("k.i64", -1234567890123LL);
    b.write_kv_f64("k.f64", 1e7);
    b.write_kv_i32_array("k.arr_i32", {10, -20, 30});
    b.write_kv_u64_array("k.arr_u64", {100ULL, 200000000000ULL});
    b.write_kv_str_array("k.arr_str", {"alpha", "beta", "gamma"});

    // Tensors: w0 (Q8_0 [64, 4] -> 272 bytes), w1 (IQ3_S [256, 2] -> 220 bytes)
    b.write_tensor_info("w0", {64, 4}, static_cast<uint32_t>(q4::GGMLType::Q8_0), 0);
    b.write_tensor_info("w1", {256, 2}, static_cast<uint32_t>(q4::GGMLType::IQ3_S), 320);
    b.pad_to(64);
    const uint64_t expected_data_off = static_cast<uint64_t>(b.size());
    b.append_zeroes(320 + 220);
    const uint64_t expected_file_size = static_cast<uint64_t>(b.size());
    b.write_to_file(tf.path);

    q4::GGUFReader r;
    auto st = r.open(tf.path.wstring());
    Q4_EXPECT_TRUE(st.is_ok());
    Q4_EXPECT_EQ(r.data_offset(), expected_data_off);
    Q4_EXPECT_EQ(r.data_offset() % 64ULL, 0ULL);
    Q4_EXPECT_EQ(r.file_size(), expected_file_size);

    Q4_EXPECT_TRUE(r.has_kv("k.str"));
    Q4_EXPECT_TRUE(!r.has_kv("k.missing"));
    Q4_EXPECT_EQ(r.get_i64("k.u8"), int64_t{250});
    Q4_EXPECT_EQ(r.get_i64("k.i8"), int64_t{-42});
    Q4_EXPECT_EQ(r.get_i64("k.u16"), int64_t{65000});
    Q4_EXPECT_EQ(r.get_i64("k.i16"), int64_t{-12345});
    Q4_EXPECT_EQ(r.get_i64("k.u32"), int64_t{3000000000LL});
    Q4_EXPECT_EQ(r.get_i64("k.i32"), int64_t{-987654});
    Q4_EXPECT_EQ(r.get_i64("k.bool_t"), int64_t{1});
    Q4_EXPECT_EQ(r.get_i64("k.bool_f"), int64_t{0});
    Q4_EXPECT_EQ(r.get_i64("k.u64"), int64_t{1234567890123LL});
    Q4_EXPECT_EQ(r.get_i64("k.i64"), int64_t{-1234567890123LL});
    Q4_EXPECT_EQ(r.get_i64("k.missing", 77), int64_t{77});
    Q4_EXPECT_NEAR(r.get_f64("k.f32"), 3.5, 1e-6);
    Q4_EXPECT_NEAR(r.get_f64("k.f64"), 1e7, 1e-6);
    Q4_EXPECT_NEAR(r.get_f64("k.missing", 1.25), 1.25, 1e-6);
    Q4_EXPECT_EQ(r.get_str("k.str"), std::string("hello_q4engine"));
    Q4_EXPECT_EQ(r.get_str("k.missing", "def"), std::string("def"));

    auto ai = r.get_i64_array("k.arr_i32");
    Q4_EXPECT_EQ(ai.size(), size_t{3});
    Q4_EXPECT_EQ(ai[1], int64_t{-20});
    auto au = r.get_u64_array("k.arr_u64");
    Q4_EXPECT_EQ(au.size(), size_t{2});
    Q4_EXPECT_EQ(au[1], uint64_t{200000000000ULL});
    auto as = r.get_str_array("k.arr_str");
    Q4_EXPECT_EQ(as.size(), size_t{3});
    Q4_EXPECT_EQ(as[2], std::string("gamma"));

    Q4_EXPECT_EQ(r.tensors().size(), size_t{2});
    const auto* w0 = r.find_tensor("w0");
    Q4_EXPECT_TRUE(w0 != nullptr);
    Q4_EXPECT_EQ(w0->n_dims, 2u);
    Q4_EXPECT_EQ(w0->dims[0], 64ULL);
    Q4_EXPECT_EQ(w0->dims[1], 4ULL);
    Q4_EXPECT_EQ(w0->n_bytes, 272ULL);
    Q4_EXPECT_EQ(w0->file_offset, expected_data_off);

    const auto* w1 = r.find_tensor("w1");
    Q4_EXPECT_TRUE(w1 != nullptr);
    Q4_EXPECT_EQ(w1->type, q4::GGMLType::IQ3_S);
    Q4_EXPECT_EQ(w1->n_bytes, 220ULL);
    Q4_EXPECT_EQ(w1->file_offset, expected_data_off + 320ULL);
    Q4_EXPECT_TRUE(r.find_tensor("does_not_exist") == nullptr);
}

Q4_TEST(synthetic_qwen4_config_validation) {
    {
        TempFileGuard tf(L"q4_t3_qwen4_ok.gguf");
        build_synthetic_qwen4(tf.path);
        q4::GGUFReader r;
        Q4_EXPECT_TRUE(r.open(tf.path.wstring()).is_ok());
        q4::Qwen4Config cfg;
        auto st = q4::parse_qwen4_config(r, cfg);
        Q4_EXPECT_TRUE(st.is_ok());
        Q4_EXPECT_EQ(cfg.n_layers, 4);
        Q4_EXPECT_TRUE(cfg.has_mtp);
        Q4_EXPECT_EQ(cfg.ple_layer, 1);
        Q4_EXPECT_EQ(cfg.dim, 32);
    }

    {
        TempFileGuard tf(L"q4_t3_qwen4_no_mtp.gguf");
        build_synthetic_qwen4(tf.path, "qwen4exp", "", false, false);
        q4::GGUFReader r;
        Q4_EXPECT_TRUE(r.open(tf.path.wstring()).is_ok());
        q4::Qwen4Config cfg;
        auto st = q4::parse_qwen4_config(r, cfg);
        Q4_EXPECT_TRUE(st.is_ok());
        Q4_EXPECT_EQ(cfg.n_layers, 4);
        Q4_EXPECT_TRUE(!cfg.has_mtp);
    }

    {
        TempFileGuard tf(L"q4_t3_qwen4_bad_arch.gguf");
        build_synthetic_qwen4(tf.path, "llama");
        q4::GGUFReader r;
        Q4_EXPECT_TRUE(r.open(tf.path.wstring()).is_ok());
        q4::Qwen4Config cfg;
        Q4_EXPECT_TRUE(!q4::parse_qwen4_config(r, cfg).is_ok());
    }

    {
        TempFileGuard tf(L"q4_t3_qwen4_missing_tensor.gguf");
        build_synthetic_qwen4(tf.path, "qwen4exp", "blk.1.ple_key.weight");
        q4::GGUFReader r;
        Q4_EXPECT_TRUE(r.open(tf.path.wstring()).is_ok());
        q4::Qwen4Config cfg;
        Q4_EXPECT_TRUE(!q4::parse_qwen4_config(r, cfg).is_ok());
    }

    {
        TempFileGuard tf(L"q4_t3_qwen4_bad_shape.gguf");
        build_synthetic_qwen4(tf.path, "qwen4exp", "", true);
        q4::GGUFReader r;
        Q4_EXPECT_TRUE(r.open(tf.path.wstring()).is_ok());
        q4::Qwen4Config cfg;
        Q4_EXPECT_TRUE(!q4::parse_qwen4_config(r, cfg).is_ok());
    }
}

Q4_TEST(parse_live_ad_iq3_s_if_present) {
    const std::wstring p = q4test::find_model_file(L"Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf");
    if (p.empty() || !std::filesystem::exists(p)) {
        std::printf("  [SKIP] Live GGUF not found\n");
        return;
    }

    q4::GGUFReader r;
    auto st = r.open(p);
    Q4_EXPECT_TRUE(st.is_ok());
    Q4_EXPECT_EQ(r.file_size(), 31088349472ULL);
    Q4_EXPECT_EQ(r.data_offset(), 11006752ULL);
    Q4_EXPECT_EQ(r.tensors().size(), size_t{912});
    Q4_EXPECT_EQ(r.get_str("general.architecture"), std::string("qwen4exp"));

    auto mults = r.get_u64_array("qwen4exp.ple.layer_multipliers");
    Q4_EXPECT_EQ(mults.size(), size_t{3});
    Q4_EXPECT_EQ(mults[0], 23703573157769ULL);
    Q4_EXPECT_EQ(mults[1], 20109073645365ULL);
    Q4_EXPECT_EQ(mults[2], 8052911324071ULL);

    Q4_EXPECT_EQ(r.get_str_array("tokenizer.ggml.tokens").size(), size_t{248320});
    Q4_EXPECT_EQ(r.get_i64_array("tokenizer.ggml.token_type").size(), size_t{248320});
    Q4_EXPECT_EQ(r.get_str_array("tokenizer.ggml.merges").size(), size_t{247587});

    q4::Qwen4Config cfg;
    st = q4::parse_qwen4_config(r, cfg);
    Q4_EXPECT_TRUE(st.is_ok());
    Q4_EXPECT_EQ(cfg.n_layers, 40);
    Q4_EXPECT_TRUE(cfg.has_mtp);
    Q4_EXPECT_EQ(cfg.dim, 2048);
    Q4_EXPECT_EQ(cfg.hc, 4);
    Q4_EXPECT_EQ(cfg.hc_lr, 256);
    Q4_EXPECT_EQ(cfg.n_head, 16);
    Q4_EXPECT_EQ(cfg.n_kv_head, 2);
    Q4_EXPECT_EQ(cfg.head_dim, 256);
    Q4_EXPECT_EQ(cfg.n_rot, 64);
    Q4_EXPECT_NEAR(cfg.rope_theta, 1e7, 1.0);
    Q4_EXPECT_NEAR(cfg.eps, 1e-6, 1e-9);
    Q4_EXPECT_EQ(cfg.n_expert, 256);
    Q4_EXPECT_EQ(cfg.n_expert_used, 8);
    Q4_EXPECT_EQ(cfg.ff_exp, 512);
    Q4_EXPECT_EQ(cfg.ff_shexp, 512);
    Q4_EXPECT_EQ(cfg.ssm_conv_k, 4);
    Q4_EXPECT_EQ(cfg.ssm_d, 128);
    Q4_EXPECT_EQ(cfg.ssm_kh, 16);
    Q4_EXPECT_EQ(cfg.ssm_vh, 32);
    Q4_EXPECT_EQ(cfg.idx_heads, 4);
    Q4_EXPECT_EQ(cfg.idx_dim, 128);
    Q4_EXPECT_EQ(cfg.qsa_topk, 2048);
    Q4_EXPECT_EQ(cfg.qsa_kpool, 4);
    Q4_EXPECT_EQ(cfg.ple_layer, 1);
    Q4_EXPECT_EQ(cfg.ple_ngram, 3);
    Q4_EXPECT_EQ(cfg.ple_per_gram, 8);
    Q4_EXPECT_EQ(cfg.ple_conv_k, 4);
    Q4_EXPECT_EQ(cfg.ple_dim, 128);
    Q4_EXPECT_EQ(cfg.ple_eos, int32_t{248044});
    Q4_EXPECT_EQ(cfg.ple_img, int32_t{248056});
    Q4_EXPECT_EQ(cfg.ple_mult[0], 23703573157769ULL);
    Q4_EXPECT_EQ(cfg.ple_mult[1], 20109073645365ULL);
    Q4_EXPECT_EQ(cfg.ple_mult[2], 8052911324071ULL);
    Q4_EXPECT_EQ(cfg.ple_off[0], 0ULL);
    Q4_EXPECT_EQ(cfg.ple_off[15], 150002747ULL);
    Q4_EXPECT_EQ(cfg.ple_voc[0], 10000019ULL);
    Q4_EXPECT_EQ(cfg.ple_voc[15], 10000339ULL);
    Q4_EXPECT_TRUE(cfg.is_recurrent[0]);
    Q4_EXPECT_TRUE(!cfg.is_recurrent[3]);
    Q4_EXPECT_TRUE(!cfg.is_recurrent[39]);
    Q4_EXPECT_TRUE(!cfg.is_recurrent[40]);

    const auto* ple = r.find_tensor("per_layer_token_embd.weight");
    Q4_EXPECT_TRUE(ple != nullptr);
    Q4_EXPECT_EQ(ple->n_bytes, 11520258048ULL);
    Q4_EXPECT_EQ(ple->type, q4::GGMLType::Q4_0);

    const auto* mtp = r.find_tensor("blk.40.nextn.eh_proj.weight");
    Q4_EXPECT_TRUE(mtp != nullptr);
    Q4_EXPECT_EQ(mtp->type, q4::GGMLType::Q8_0);

    const auto* ple_conv = r.find_tensor("blk.1.ple_conv1d.weight");
    Q4_EXPECT_TRUE(ple_conv != nullptr);
    Q4_EXPECT_EQ(ple_conv->type, q4::GGMLType::BF16);
}

Q4_TEST(synthetic_v12_quant_types_and_ad_iq2_xs_config) {
    // Verify GGUFReader accepts all 5 new quant types (Q5_K, Q6_K, IQ2_XS, IQ3_XXS, IQ2_S)
    {
        TempFileGuard tf(L"q4_v12_types_ok.gguf");
        GgufBuilder b;
        b.write_header(3, 5, 0);
        b.write_tensor_info("t_q5k",    {256, 2}, static_cast<uint32_t>(q4::GGMLType::Q5_K),    0);
        b.write_tensor_info("t_q6k",    {512, 1}, static_cast<uint32_t>(q4::GGMLType::Q6_K),    352);
        b.write_tensor_info("t_iq2xs",  {512, 1}, static_cast<uint32_t>(q4::GGMLType::IQ2_XS),  800);
        b.write_tensor_info("t_iq3xxs", {256, 2}, static_cast<uint32_t>(q4::GGMLType::IQ3_XXS), 960);
        b.write_tensor_info("t_iq2s",   {256, 3}, static_cast<uint32_t>(q4::GGMLType::IQ2_S),   1184);
        b.pad_to(32);
        b.append_zeroes(1184 + 246);
        b.write_to_file(tf.path);

        q4::GGUFReader r;
        Q4_EXPECT_TRUE(r.open(tf.path.wstring()).is_ok());
        Q4_EXPECT_EQ(r.find_tensor("t_q5k")->n_bytes, 352ULL);
        Q4_EXPECT_EQ(r.find_tensor("t_q6k")->n_bytes, 420ULL);
        Q4_EXPECT_EQ(r.find_tensor("t_iq2xs")->n_bytes, 148ULL);
        Q4_EXPECT_EQ(r.find_tensor("t_iq3xxs")->n_bytes, 196ULL);
        Q4_EXPECT_EQ(r.find_tensor("t_iq2s")->n_bytes, 246ULL);
    }

    // Verify unaligned dims[0] is rejected for each new 256-elem quant type
    for (q4::GGMLType qt : {q4::GGMLType::Q5_K, q4::GGMLType::Q6_K,
                            q4::GGMLType::IQ2_XS, q4::GGMLType::IQ3_XXS, q4::GGMLType::IQ2_S}) {
        TempFileGuard tf(L"q4_v12_unaligned.gguf");
        GgufBuilder b;
        b.write_header(3, 1, 0);
        b.write_tensor_info("bad", {128, 1}, static_cast<uint32_t>(qt), 0);
        b.pad_to(32);
        b.append_zeroes(256);
        b.write_to_file(tf.path);
        q4::GGUFReader r;
        Q4_EXPECT_TRUE(!r.open(tf.path.wstring()).is_ok());
    }

    // Verify full synthetic AD-IQ2_XS layout passes parse_qwen4_config
    {
        TempFileGuard tf(L"q4_v12_ad_iq2_xs_synth.gguf");
        build_synthetic_qwen4(tf.path, "qwen4exp", "", false, true, true);
        q4::GGUFReader r;
        Q4_EXPECT_TRUE(r.open(tf.path.wstring()).is_ok());
        q4::Qwen4Config cfg;
        auto st = q4::parse_qwen4_config(r, cfg);
        Q4_EXPECT_TRUE(st.is_ok());
        Q4_EXPECT_EQ(cfg.dim, 256);
        Q4_EXPECT_TRUE(cfg.has_mtp);
        Q4_EXPECT_EQ(r.find_tensor("token_embd.weight")->type, q4::GGMLType::Q4_0);
        Q4_EXPECT_EQ(r.find_tensor("output.weight")->type, q4::GGMLType::Q6_K);
        Q4_EXPECT_EQ(r.find_tensor("blk.0.hc_attn_down_inject.weight")->type, q4::GGMLType::Q5_K);
        Q4_EXPECT_EQ(r.find_tensor("blk.0.ffn_gate_exps.weight")->type, q4::GGMLType::IQ2_S);
        Q4_EXPECT_EQ(r.find_tensor("blk.0.ffn_down_exps.weight")->type, q4::GGMLType::IQ3_XXS);
        Q4_EXPECT_EQ(r.find_tensor("blk.1.ffn_gate_exps.weight")->type, q4::GGMLType::IQ2_XS);
        Q4_EXPECT_EQ(r.find_tensor("blk.4.nextn.eh_proj.weight")->type, q4::GGMLType::Q4_K);
    }

    // Verify unmerged split shard missing per_layer_token_embd.weight returns clear error
    {
        TempFileGuard tf(L"q4_v12_split_shard.gguf");
        build_synthetic_qwen4(tf.path, "qwen4exp", "per_layer_token_embd.weight", false, true, true, 2);
        q4::GGUFReader r;
        Q4_EXPECT_TRUE(r.open(tf.path.wstring()).is_ok());
        q4::Qwen4Config cfg;
        auto st = q4::parse_qwen4_config(r, cfg);
        Q4_EXPECT_TRUE(!st.is_ok());
        Q4_EXPECT_TRUE(st.message().find("split GGUF shard") != std::string::npos);
    }
}

Q4_TEST(parse_live_ad_iq2_xs_if_present) {
    const std::wstring p = q4test::find_model_file(L"Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf");
    if (p.empty() || !std::filesystem::exists(p)) {
        std::printf("  [SKIP] Live AD-IQ2_XS GGUF not found\n");
        return;
    }

    q4::GGUFReader r;
    auto st = r.open(p);
    Q4_EXPECT_TRUE(st.is_ok());
    Q4_EXPECT_TRUE(r.file_size() > 24000000000ULL);
    Q4_EXPECT_EQ(r.tensors().size(), size_t{912});
    Q4_EXPECT_EQ(r.get_str("general.architecture"), std::string("qwen4exp"));

    q4::Qwen4Config cfg;
    st = q4::parse_qwen4_config(r, cfg);
    Q4_EXPECT_TRUE(st.is_ok());
    Q4_EXPECT_EQ(cfg.n_layers, 40);
    Q4_EXPECT_TRUE(cfg.has_mtp);
    Q4_EXPECT_EQ(cfg.dim, 2048);
    Q4_EXPECT_EQ(cfg.vocab_size, 248320);

    Q4_EXPECT_EQ(r.find_tensor("token_embd.weight")->type, q4::GGMLType::Q4_0);
    Q4_EXPECT_EQ(r.find_tensor("output.weight")->type, q4::GGMLType::Q6_K);
    Q4_EXPECT_EQ(r.find_tensor("output.weight")->n_bytes, 417177600ULL);
    Q4_EXPECT_EQ(r.find_tensor("blk.0.hc_attn_down_inject.weight")->type, q4::GGMLType::Q5_K);
    Q4_EXPECT_EQ(r.find_tensor("blk.0.ffn_gate_exps.weight")->type, q4::GGMLType::IQ2_S);
    Q4_EXPECT_EQ(r.find_tensor("blk.0.ffn_down_exps.weight")->type, q4::GGMLType::IQ3_XXS);
    Q4_EXPECT_EQ(r.find_tensor("blk.3.ffn_gate_exps.weight")->type, q4::GGMLType::IQ2_XS);
    Q4_EXPECT_EQ(r.find_tensor("blk.3.ffn_down_exps.weight")->type, q4::GGMLType::IQ2_S);
    Q4_EXPECT_EQ(r.find_tensor("blk.40.nextn.eh_proj.weight")->type, q4::GGMLType::Q4_K);
    const auto* ple = r.find_tensor("per_layer_token_embd.weight");
    Q4_EXPECT_TRUE(ple != nullptr);
    Q4_EXPECT_EQ(ple->type, q4::GGMLType::Q4_0);
    Q4_EXPECT_EQ(ple->n_bytes, 11520258048ULL);
}

int main() { return q4test::run_all(); }
