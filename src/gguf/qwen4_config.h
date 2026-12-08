#pragma once
#include "core/status.h"
#include "gguf/gguf_reader.h"

#include <cstdint>

namespace q4 {

struct Qwen4Config {
    int n_layers = 40;
    bool has_mtp = true;
    int vocab_size = 248320;
    int max_ctx_train = 1048576;

    int dim = 2048;
    int hc = 4;
    int hc_lr = 256;

    int n_head = 16;
    int n_kv_head = 2;
    int head_dim = 256;
    int n_rot = 64;
    float rope_theta = 1e7f;
    float eps = 1e-6f;

    int n_expert = 256;
    int n_expert_used = 8;
    int ff_exp = 512;
    int ff_shexp = 512;

    int ssm_conv_k = 4;
    int ssm_d = 128;
    int ssm_kh = 16;
    int ssm_vh = 32;
    int ssm_inner = 4096;

    int idx_heads = 4;
    int idx_dim = 128;
    int qsa_topk = 2048;
    int qsa_kpool = 4;
    int full_attention_interval = 4;

    int ple_layer = 1;
    int ple_ngram = 3;
    int ple_per_gram = 8;
    int ple_conv_k = 4;
    int ple_dim = 128;
    int32_t ple_eos = 248044;
    int32_t ple_img = 248056;
    uint64_t ple_mult[3] = {0, 0, 0};
    uint64_t ple_off[16] = {};
    uint64_t ple_voc[16] = {};
    uint64_t ple_total_rows = 0;

    bool is_recurrent[41] = {};
};

/// Validates qwen4exp metadata and verifies all required tensors and shapes exist.
Status parse_qwen4_config(const GGUFReader& reader, Qwen4Config& out);

} // namespace q4
