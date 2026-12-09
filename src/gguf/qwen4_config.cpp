#include "gguf/qwen4_config.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace q4 {
namespace {

Status require_int(const GGUFReader& r, const std::string& key, int& out, int min_val, int max_val) {
    if (!r.has_kv(key)) {
        return Status::error("Missing required GGUF key: " + key);
    }
    const int64_t sentinel = (std::numeric_limits<int64_t>::min)();
    const int64_t v = r.get_i64(key, sentinel);
    if (v == sentinel || v < static_cast<int64_t>(min_val) || v > static_cast<int64_t>(max_val)) {
        return Status::error("Invalid GGUF integer key: " + key);
    }
    out = static_cast<int>(v);
    return Status::ok();
}

Status require_pos_f32(const GGUFReader& r, const std::string& key, float& out) {
    if (!r.has_kv(key)) {
        return Status::error("Missing required GGUF key: " + key);
    }
    const double v = r.get_f64(key, -1.0);
    if (!std::isfinite(v) || v <= 0.0) {
        return Status::error("Invalid positive float key: " + key);
    }
    out = static_cast<float>(v);
    return Status::ok();
}

Status require_tensor_shape(const GGUFReader& r, const std::string& name, uint32_t n_dims,
                           const uint64_t* expected_dims, const char* err_tag) {
    const TensorDesc* t = r.find_tensor(name);
    if (t == nullptr) {
        return Status::error("Missing required tensor: " + name);
    }
    if (block_size(t->type) == 0 || type_size(t->type) == 0) {
        return Status::error("Unsupported GGMLType on tensor: " + name);
    }
    if (t->n_dims != n_dims) {
        return Status::error(std::string("Unexpected ") + err_tag + " tensor shape for: " + name);
    }
    for (uint32_t d = 0; d < n_dims; ++d) {
        if (t->dims[d] != expected_dims[d]) {
            return Status::error(std::string("Unexpected ") + err_tag + " tensor shape for: " + name);
        }
    }
    return Status::ok();
}

Status require_tensor_1d(const GGUFReader& r, const std::string& name, uint64_t d0) {
    return require_tensor_shape(r, name, 1, &d0, "1D");
}

Status require_tensor_2d(const GGUFReader& r, const std::string& name, uint64_t d0, uint64_t d1) {
    const uint64_t dims[2] = {d0, d1};
    return require_tensor_shape(r, name, 2, dims, "2D");
}

Status require_tensor_3d(const GGUFReader& r, const std::string& name, uint64_t d0, uint64_t d1, uint64_t d2) {
    const uint64_t dims[3] = {d0, d1, d2};
    return require_tensor_shape(r, name, 3, dims, "3D");
}

Status validate_block_common(const GGUFReader& r, const Qwen4Config& c, int layer) {
    const std::string p = "blk." + std::to_string(layer) + ".";
    const uint64_t dim = static_cast<uint64_t>(c.dim);
    const uint64_t hc = static_cast<uint64_t>(c.hc);
    const uint64_t hc_lr = static_cast<uint64_t>(c.hc_lr);
    const uint64_t hd = hc * dim;
    const uint64_t n_exp = static_cast<uint64_t>(c.n_expert);
    const uint64_t ff_exp = static_cast<uint64_t>(c.ff_exp);
    const uint64_t ff_sh = static_cast<uint64_t>(c.ff_shexp);

    Status st = require_tensor_1d(r, p + "hc_attn_norm.weight", hd);
    if (!st) return st;
    if (!(st = require_tensor_2d(r, p + "hc_attn_down_inject.weight", hd, hc_lr + hc))) return st;
    if (!(st = require_tensor_2d(r, p + "hc_attn_up.weight", hc_lr, hd))) return st;
    if (!(st = require_tensor_1d(r, p + "hc_ffn_norm.weight", hd))) return st;
    if (!(st = require_tensor_2d(r, p + "hc_ffn_down_inject.weight", hd, hc_lr + hc))) return st;
    if (!(st = require_tensor_2d(r, p + "hc_ffn_up.weight", hc_lr, hd))) return st;

    if (!(st = require_tensor_2d(r, p + "ffn_gate_inp.weight", dim, n_exp))) return st;
    if (!(st = require_tensor_3d(r, p + "ffn_gate_exps.weight", dim, ff_exp, n_exp))) return st;
    if (!(st = require_tensor_3d(r, p + "ffn_up_exps.weight", dim, ff_exp, n_exp))) return st;
    if (!(st = require_tensor_3d(r, p + "ffn_down_exps.weight", ff_exp, dim, n_exp))) return st;

    if (!(st = require_tensor_1d(r, p + "ffn_gate_inp_shexp.weight", dim))) return st;
    if (!(st = require_tensor_2d(r, p + "ffn_gate_shexp.weight", dim, ff_sh))) return st;
    if (!(st = require_tensor_2d(r, p + "ffn_up_shexp.weight", dim, ff_sh))) return st;
    if (!(st = require_tensor_2d(r, p + "ffn_down_shexp.weight", ff_sh, dim))) return st;

    return Status::ok();
}

Status validate_block_gdn(const GGUFReader& r, const Qwen4Config& c, int layer) {
    const std::string p = "blk." + std::to_string(layer) + ".";
    const uint64_t dim = static_cast<uint64_t>(c.dim);
    const uint64_t qk_dim = 2ULL * static_cast<uint64_t>(c.ssm_kh) * static_cast<uint64_t>(c.ssm_d);
    const uint64_t inner = static_cast<uint64_t>(c.ssm_inner);
    const uint64_t vh = static_cast<uint64_t>(c.ssm_vh);

    Status st = require_tensor_2d(r, p + "attn_qkv_gate.weight", dim, qk_dim + 2ULL * inner);
    if (!st) return st;
    if (!(st = require_tensor_2d(r, p + "ssm_beta_alpha.weight", dim, 2ULL * vh))) return st;
    if (!(st = require_tensor_2d(r, p + "ssm_conv1d.weight", static_cast<uint64_t>(c.ssm_conv_k), qk_dim + inner))) return st;
    if (!(st = require_tensor_1d(r, p + "ssm_a", vh))) return st;
    if (!(st = require_tensor_1d(r, p + "ssm_dt.bias", vh))) return st;
    if (!(st = require_tensor_1d(r, p + "ssm_norm.weight", static_cast<uint64_t>(c.ssm_d)))) return st;
    if (!(st = require_tensor_2d(r, p + "ssm_out.weight", inner, dim))) return st;
    return Status::ok();
}

Status validate_block_attention(const GGUFReader& r, const Qwen4Config& c, int layer) {
    const std::string p = "blk." + std::to_string(layer) + ".";
    const uint64_t dim = static_cast<uint64_t>(c.dim);
    const uint64_t hd = static_cast<uint64_t>(c.head_dim);
    const uint64_t q_out = static_cast<uint64_t>(c.n_head) * hd;
    const uint64_t kv_out = static_cast<uint64_t>(c.n_kv_head) * hd;
    const uint64_t idx_d = static_cast<uint64_t>(c.idx_dim);

    Status st = require_tensor_2d(r, p + "attn_q.weight", dim, 2ULL * q_out);
    if (!st) return st;
    if (!(st = require_tensor_2d(r, p + "attn_k.weight", dim, kv_out))) return st;
    if (!(st = require_tensor_2d(r, p + "attn_v.weight", dim, kv_out))) return st;
    if (!(st = require_tensor_2d(r, p + "attn_output.weight", q_out, dim))) return st;
    if (!(st = require_tensor_1d(r, p + "attn_q_norm.weight", hd))) return st;
    if (!(st = require_tensor_1d(r, p + "attn_k_norm.weight", hd))) return st;
    if (!(st = require_tensor_2d(r, p + "indexer.q_proj.weight", dim, static_cast<uint64_t>(c.idx_heads) * idx_d))) return st;
    if (!(st = require_tensor_2d(r, p + "indexer.k_proj.weight", dim, idx_d))) return st;
    if (!(st = require_tensor_1d(r, p + "indexer.q_norm.weight", idx_d))) return st;
    if (!(st = require_tensor_1d(r, p + "indexer.k_norm.weight", idx_d))) return st;
    return Status::ok();
}

} // namespace

Status parse_qwen4_config(const GGUFReader& reader, Qwen4Config& out) {
    out = Qwen4Config{};

    const std::string arch = reader.get_str("general.architecture");
    if (arch != "qwen4exp") {
        return Status::error("Unsupported GGUF architecture '" + arch + "' (expected 'qwen4exp')");
    }

    int block_count = 0;
    Status st = require_int(reader, "qwen4exp.block_count", block_count, 1, 41);
    if (!st) return st;

    int nextn = 0;
    if (reader.has_kv("qwen4exp.nextn_predict_layers")) {
        if (!(st = require_int(reader, "qwen4exp.nextn_predict_layers", nextn, 0, 1))) return st;
    }
    if (block_count <= nextn) {
        return Status::error("qwen4exp.block_count must exceed nextn_predict_layers");
    }
    out.n_layers = block_count - nextn;
    out.has_mtp = (nextn == 1);

    if (!(st = require_int(reader, "qwen4exp.context_length", out.max_ctx_train, 1, 1 << 24))) return st;
    if (!(st = require_int(reader, "qwen4exp.embedding_length", out.dim, 32, 65536))) return st;
    if ((out.dim % 32) != 0) {
        return Status::error("qwen4exp.embedding_length must be divisible by 32");
    }

    if (!(st = require_int(reader, "qwen4exp.hyper_connection.count", out.hc, 1, 16))) return st;
    if (!(st = require_int(reader, "qwen4exp.hyper_connection.low_rank", out.hc_lr, 1, 8192))) return st;

    if (!(st = require_int(reader, "qwen4exp.attention.head_count", out.n_head, 1, 256))) return st;
    if (!(st = require_int(reader, "qwen4exp.attention.head_count_kv", out.n_kv_head, 1, out.n_head))) return st;
    if ((out.n_head % out.n_kv_head) != 0) {
        return Status::error("attention.head_count must be divisible by head_count_kv");
    }

    int key_len = 0;
    int val_len = 0;
    if (!(st = require_int(reader, "qwen4exp.attention.key_length", key_len, 1, 2048))) return st;
    if (!(st = require_int(reader, "qwen4exp.attention.value_length", val_len, 1, 2048))) return st;
    if (key_len != val_len) {
        return Status::error("qwen4exp key_length and value_length must match");
    }
    out.head_dim = key_len;

    if (!(st = require_int(reader, "qwen4exp.rope.dimension_count", out.n_rot, 2, out.head_dim))) return st;
    if ((out.n_rot % 2) != 0) {
        return Status::error("qwen4exp.rope.dimension_count must be even");
    }
    if (!(st = require_pos_f32(reader, "qwen4exp.rope.freq_base", out.rope_theta))) return st;
    if (!(st = require_pos_f32(reader, "qwen4exp.attention.layer_norm_rms_epsilon", out.eps))) return st;

    if (!(st = require_int(reader, "qwen4exp.expert_count", out.n_expert, 1, 4096))) return st;
    if (!(st = require_int(reader, "qwen4exp.expert_used_count", out.n_expert_used, 1, out.n_expert))) return st;
    if (!(st = require_int(reader, "qwen4exp.expert_feed_forward_length", out.ff_exp, 32, 65536))) return st;
    if (!(st = require_int(reader, "qwen4exp.expert_shared_feed_forward_length", out.ff_shexp, 32, 65536))) return st;

    if (!(st = require_int(reader, "qwen4exp.ssm.conv_kernel", out.ssm_conv_k, 1, 64))) return st;
    if (!(st = require_int(reader, "qwen4exp.ssm.state_size", out.ssm_d, 1, 2048))) return st;
    if (!(st = require_int(reader, "qwen4exp.ssm.group_count", out.ssm_kh, 1, 256))) return st;
    if (!(st = require_int(reader, "qwen4exp.ssm.time_step_rank", out.ssm_vh, 1, 256))) return st;
    if ((out.ssm_vh % out.ssm_kh) != 0) {
        return Status::error("qwen4exp.ssm.time_step_rank must be divisible by group_count");
    }
    if (!(st = require_int(reader, "qwen4exp.ssm.inner_size", out.ssm_inner, 1, 65536))) return st;
    if (out.ssm_inner != out.ssm_vh * out.ssm_d) {
        return Status::error("qwen4exp.ssm.inner_size must equal time_step_rank * state_size");
    }

    if (reader.has_kv("qwen4exp.full_attention_interval")) {
        if (!(st = require_int(reader, "qwen4exp.full_attention_interval", out.full_attention_interval, 1, 64))) return st;
    }
    if (!(st = require_int(reader, "qwen4exp.attention.indexer.head_count", out.idx_heads, 1, 64))) return st;
    if (!(st = require_int(reader, "qwen4exp.attention.indexer.key_length", out.idx_dim, 1, 1024))) return st;
    if (!(st = require_int(reader, "qwen4exp.attention.indexer.top_k", out.qsa_topk, 1, 1 << 20))) return st;

    const auto recurrent = reader.get_i64_array("qwen4exp.attention.recurrent_layers");
    if (recurrent.size() != static_cast<size_t>(block_count)) {
        return Status::error("qwen4exp.attention.recurrent_layers size mismatch");
    }
    for (int i = 0; i < block_count; ++i) {
        out.is_recurrent[i] = (recurrent[static_cast<size_t>(i)] != 0);
    }
    if (out.has_mtp && out.is_recurrent[out.n_layers]) {
        return Status::error("MTP block must be non-recurrent sparse attention");
    }

    const auto compress = reader.get_i64_array("qwen4exp.attention.compress_ratios");
    if (compress.size() != static_cast<size_t>(block_count)) {
        return Status::error("qwen4exp.attention.compress_ratios size mismatch");
    }
    int kpool = 0;
    for (int i = 0; i < block_count; ++i) {
        if (!out.is_recurrent[i]) {
            const int64_t rval = compress[static_cast<size_t>(i)];
            if (rval <= 0 || rval > 1024) {
                return Status::error("Invalid compress_ratio on attention layer");
            }
            if (kpool == 0) {
                kpool = static_cast<int>(rval);
            } else if (kpool != static_cast<int>(rval)) {
                return Status::error("Inconsistent attention.compress_ratios across attention layers");
            }
        }
    }
    if (kpool == 0) {
        return Status::error("qwen4exp model must contain at least one sparse attention layer");
    }
    out.qsa_kpool = kpool;

    const auto ple_layers = reader.get_i64_array("qwen4exp.ple.layers");
    if (ple_layers.size() != 1 || ple_layers[0] < 0 || ple_layers[0] >= out.n_layers) {
        return Status::error("Invalid qwen4exp.ple.layers");
    }
    out.ple_layer = static_cast<int>(ple_layers[0]);

    if (!(st = require_int(reader, "qwen4exp.ple.ngram_size", out.ple_ngram, 3, 3))) return st;
    if (!(st = require_int(reader, "qwen4exp.ple.heads_per_ngram", out.ple_per_gram, 8, 8))) return st;
    if (!(st = require_int(reader, "qwen4exp.ple.conv_kernel", out.ple_conv_k, 1, 64))) return st;
    if (!(st = require_int(reader, "qwen4exp.embedding_length_per_layer_input", out.ple_dim, 32, 4096))) return st;
    if ((out.ple_dim % 32) != 0) {
        return Status::error("qwen4exp.embedding_length_per_layer_input must be divisible by 32");
    }

    int eos_i = 0;
    int img_i = 0;
    if (!(st = require_int(reader, "qwen4exp.ple.eos_token_id", eos_i, 0, (std::numeric_limits<int32_t>::max)()))) return st;
    if (!(st = require_int(reader, "qwen4exp.ple.image_token_id", img_i, 0, (std::numeric_limits<int32_t>::max)()))) return st;
    out.ple_eos = static_cast<int32_t>(eos_i);
    out.ple_img = static_cast<int32_t>(img_i);

    const auto mults = reader.get_u64_array("qwen4exp.ple.layer_multipliers");
    const auto offs = reader.get_u64_array("qwen4exp.ple.head_offsets");
    const auto vocs = reader.get_u64_array("qwen4exp.ple.head_vocab_sizes");
    if (mults.size() != 3 || offs.size() != 16 || vocs.size() != 16) {
        return Status::error("Invalid PLE multipliers/offsets/vocab_sizes array length");
    }
    for (size_t i = 0; i < 3; ++i) {
        out.ple_mult[i] = mults[i];
    }

    uint64_t max_ple_end = 0;
    for (size_t h = 0; h < 16; ++h) {
        out.ple_off[h] = offs[h];
        out.ple_voc[h] = vocs[h];
        if (out.ple_voc[h] == 0) {
            return Status::error("Zero PLE head vocab size");
        }
        if (out.ple_voc[h] > (std::numeric_limits<uint64_t>::max)() - out.ple_off[h]) {
            return Status::error("PLE head offset + vocab_size overflow");
        }
        max_ple_end = std::max(max_ple_end, out.ple_off[h] + out.ple_voc[h]);
    }

    // Global tensors (accept any valid quant type, e.g. Q8_0, Q6_K, Q5_K, Q4_K, Q4_0)
    const TensorDesc* tok_emb = reader.find_tensor("token_embd.weight");
    if (tok_emb == nullptr || block_size(tok_emb->type) == 0 || type_size(tok_emb->type) == 0 ||
        tok_emb->n_dims != 2 || tok_emb->dims[0] != static_cast<uint64_t>(out.dim) ||
        tok_emb->dims[1] > static_cast<uint64_t>((std::numeric_limits<int>::max)())) {
        return Status::error("Missing or invalid token_embd.weight");
    }
    out.vocab_size = static_cast<int>(tok_emb->dims[1]);
    if (reader.has_kv("tokenizer.ggml.tokens")) {
        const auto toks = reader.get_str_array("tokenizer.ggml.tokens");
        if (toks.size() != static_cast<size_t>(out.vocab_size)) {
            return Status::error("tokenizer.ggml.tokens size does not match token_embd.weight");
        }
    }

    const uint64_t hd = static_cast<uint64_t>(out.hc) * static_cast<uint64_t>(out.dim);
    if (!(st = require_tensor_2d(reader, "output.weight", static_cast<uint64_t>(out.dim), static_cast<uint64_t>(out.vocab_size)))) return st;
    if (!(st = require_tensor_1d(reader, "output_hc_norm.weight", hd))) return st;
    if (!(st = require_tensor_2d(reader, "output_hc_down.weight", hd, static_cast<uint64_t>(out.hc_lr)))) return st;
    if (!(st = require_tensor_2d(reader, "output_hc_up.weight", static_cast<uint64_t>(out.hc_lr), hd))) return st;

    const TensorDesc* ple_emb = reader.find_tensor("per_layer_token_embd.weight");
    if (ple_emb == nullptr) {
        if (reader.get_i64("split.count", 1) > 1) {
            return Status::error("Missing per_layer_token_embd.weight (unmerged split GGUF shard; merge shards before loading)");
        }
        return Status::error("Missing or invalid per_layer_token_embd.weight");
    }
    if (block_size(ple_emb->type) == 0 || type_size(ple_emb->type) == 0 ||
        ple_emb->n_dims != 2 ||
        ple_emb->dims[0] != static_cast<uint64_t>(out.ple_dim) ||
        ple_emb->dims[1] < max_ple_end) {
        return Status::error("Missing or invalid per_layer_token_embd.weight");
    }
    out.ple_total_rows = ple_emb->dims[1];

    // Trunk layers 0..n_layers-1
    for (int l = 0; l < out.n_layers; ++l) {
        if (!(st = validate_block_common(reader, out, l))) return st;
        if (out.is_recurrent[l]) {
            if (!(st = validate_block_gdn(reader, out, l))) return st;
        } else {
            if (!(st = validate_block_attention(reader, out, l))) return st;
        }
        if (l == out.ple_layer) {
            const std::string p = "blk." + std::to_string(l) + ".";
            if (!(st = require_tensor_2d(reader, p + "ple_key.weight", static_cast<uint64_t>(out.dim), hd))) return st;
            if (!(st = require_tensor_2d(reader, p + "ple_value.weight", static_cast<uint64_t>(out.dim), static_cast<uint64_t>(out.dim)))) return st;
            if (!(st = require_tensor_2d(reader, p + "ple_conv1d.weight", static_cast<uint64_t>(out.ple_conv_k), hd))) return st;
            if (!(st = require_tensor_1d(reader, p + "ple_norm_key.weight", hd))) return st;
            if (!(st = require_tensor_1d(reader, p + "ple_norm_query.weight", hd))) return st;
            if (!(st = require_tensor_1d(reader, p + "ple_norm_conv.weight", hd))) return st;
        }
    }

    // Optional MTP block (blk.40 on 40-layer trunk)
    if (out.has_mtp) {
        const int m = out.n_layers;
        const std::string p = "blk." + std::to_string(m) + ".";
        if (!(st = validate_block_common(reader, out, m))) return st;
        if (!(st = validate_block_attention(reader, out, m))) return st;
        if (!(st = require_tensor_2d(reader, p + "nextn.eh_proj.weight", 2ULL * static_cast<uint64_t>(out.dim), static_cast<uint64_t>(out.dim)))) return st;
        if (!(st = require_tensor_1d(reader, p + "nextn.enorm.weight", static_cast<uint64_t>(out.dim)))) return st;
        if (!(st = require_tensor_1d(reader, p + "nextn.hnorm.weight", hd))) return st;
        if (!(st = require_tensor_1d(reader, p + "nextn.hc_head_norm.weight", hd))) return st;
        if (!(st = require_tensor_2d(reader, p + "nextn.hc_head_down.weight", hd, static_cast<uint64_t>(out.hc_lr)))) return st;
        if (!(st = require_tensor_2d(reader, p + "nextn.hc_head_up.weight", static_cast<uint64_t>(out.hc_lr), hd))) return st;
    }

    return Status::ok();
}

} // namespace q4
