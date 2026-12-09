#include "test_framework.h"
#include "gguf/gguf_reader.h"
#include "gguf/qwen4_config.h"
#include "model/kv_state.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <vector>

namespace {

constexpr size_t kMiB = 1024ULL * 1024ULL;

q4::Qwen4Config make_qwen4_full_config() {
    q4::Qwen4Config cfg;
    cfg.n_layers = 40;
    cfg.has_mtp = true;
    cfg.vocab_size = 248320;
    cfg.max_ctx_train = 1048576;
    cfg.dim = 2048;
    cfg.hc = 4;
    cfg.hc_lr = 256;
    cfg.n_head = 16;
    cfg.n_kv_head = 2;
    cfg.head_dim = 256;
    cfg.n_rot = 64;
    cfg.rope_theta = 1e7f;
    cfg.eps = 1e-6f;
    cfg.n_expert = 256;
    cfg.n_expert_used = 8;
    cfg.ff_exp = 512;
    cfg.ff_shexp = 512;
    cfg.ssm_conv_k = 4;
    cfg.ssm_d = 128;
    cfg.ssm_kh = 16;
    cfg.ssm_vh = 32;
    cfg.ssm_inner = 4096;
    cfg.idx_heads = 4;
    cfg.idx_dim = 128;
    cfg.qsa_topk = 2048;
    cfg.qsa_kpool = 4;
    cfg.full_attention_interval = 4;
    cfg.ple_layer = 1;
    cfg.ple_ngram = 3;
    cfg.ple_per_gram = 8;
    cfg.ple_conv_k = 4;
    cfg.ple_dim = 128;

    for (int l = 0; l < cfg.n_layers; ++l) {
        cfg.is_recurrent[l] = ((l + 1) % cfg.full_attention_interval != 0);
    }
    cfg.is_recurrent[cfg.n_layers] = false;
    return cfg;
}

uint32_t xorshift32(uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

std::vector<float> make_pattern_f32(size_t count, uint32_t seed) {
    std::vector<float> v(count);
    uint32_t s = seed == 0 ? 1u : seed;
    for (size_t i = 0; i < count; ++i) {
        const uint32_t r = xorshift32(s);
        v[i] = static_cast<float>(static_cast<int32_t>(r & 0xFFFFu) - 32768) * 0.00125f;
    }
    return v;
}

struct CudaStreamGuard {
    cudaStream_t stream = nullptr;
    ~CudaStreamGuard() {
        if (stream != nullptr) {
            cudaStreamDestroy(stream);
        }
    }
};

void populate_recurrent_state(q4::KvState& kv,
                              uint32_t seed_base,
                              std::vector<std::vector<float>>& expected_delta_s,
                              std::vector<std::vector<float>>& expected_delta_conv,
                              std::vector<float>& expected_ple_conv) {
    const int n_delta = kv.n_delta_layers();
    const size_t ds_elems = kv.delta_state_layer_elems();
    const size_t dc_elems = kv.delta_conv_layer_elems();
    const size_t ple_elems = kv.ple_conv_elems();

    expected_delta_s.resize(static_cast<size_t>(n_delta));
    expected_delta_conv.resize(static_cast<size_t>(n_delta));

    for (int d = 0; d < n_delta; ++d) {
        expected_delta_s[static_cast<size_t>(d)] =
            make_pattern_f32(ds_elems, seed_base + static_cast<uint32_t>(d) * 17u + 1u);
        Q4_EXPECT_TRUE(cudaMemcpy(kv.delta_state(d),
                                  expected_delta_s[static_cast<size_t>(d)].data(),
                                  ds_elems * sizeof(float),
                                  cudaMemcpyHostToDevice) == cudaSuccess);

        expected_delta_conv[static_cast<size_t>(d)] =
            make_pattern_f32(dc_elems, seed_base + static_cast<uint32_t>(d) * 31u + 99u);
        Q4_EXPECT_TRUE(cudaMemcpy(kv.delta_conv(d),
                                  expected_delta_conv[static_cast<size_t>(d)].data(),
                                  dc_elems * sizeof(float),
                                  cudaMemcpyHostToDevice) == cudaSuccess);
    }

    expected_ple_conv = make_pattern_f32(ple_elems, seed_base + 77777u);
    Q4_EXPECT_TRUE(cudaMemcpy(kv.ple_conv(),
                              expected_ple_conv.data(),
                              ple_elems * sizeof(float),
                              cudaMemcpyHostToDevice) == cudaSuccess);
}

void verify_recurrent_state_exact(const q4::KvState& kv,
                                  const std::vector<std::vector<float>>& expected_delta_s,
                                  const std::vector<std::vector<float>>& expected_delta_conv,
                                  const std::vector<float>& expected_ple_conv) {
    const int n_delta = kv.n_delta_layers();
    const size_t ds_elems = kv.delta_state_layer_elems();
    const size_t dc_elems = kv.delta_conv_layer_elems();
    const size_t ple_elems = kv.ple_conv_elems();

    std::vector<float> got_ds(ds_elems);
    std::vector<float> got_dc(dc_elems);

    for (int d = 0; d < n_delta; ++d) {
        Q4_EXPECT_TRUE(cudaMemcpy(got_ds.data(),
                                  kv.delta_state(d),
                                  ds_elems * sizeof(float),
                                  cudaMemcpyDeviceToHost) == cudaSuccess);
        Q4_EXPECT_TRUE(std::memcmp(got_ds.data(),
                                   expected_delta_s[static_cast<size_t>(d)].data(),
                                   ds_elems * sizeof(float)) == 0);

        Q4_EXPECT_TRUE(cudaMemcpy(got_dc.data(),
                                  kv.delta_conv(d),
                                  dc_elems * sizeof(float),
                                  cudaMemcpyDeviceToHost) == cudaSuccess);
        Q4_EXPECT_TRUE(std::memcmp(got_dc.data(),
                                   expected_delta_conv[static_cast<size_t>(d)].data(),
                                   dc_elems * sizeof(float)) == 0);
    }

    std::vector<float> got_ple(ple_elems);
    Q4_EXPECT_TRUE(cudaMemcpy(got_ple.data(),
                              kv.ple_conv(),
                              ple_elems * sizeof(float),
                              cudaMemcpyDeviceToHost) == cudaSuccess);
    Q4_EXPECT_TRUE(std::memcmp(got_ple.data(),
                               expected_ple_conv.data(),
                               ple_elems * sizeof(float)) == 0);
}

void run_rollback_suite(bool force_host_checkpoint) {
    const q4::Qwen4Config cfg = make_qwen4_full_config();
    q4::KvState kv;
    auto st = kv.allocate(cfg, 4096, /*alloc_mtp_kv=*/true, force_host_checkpoint);
    Q4_EXPECT_TRUE(st.is_ok());
    Q4_EXPECT_EQ(kv.max_ctx(), 4096);
    Q4_EXPECT_EQ(kv.n_attn_trunk(), 10);
    Q4_EXPECT_EQ(kv.n_attn_layers(), 11);
    Q4_EXPECT_EQ(kv.n_delta_layers(), 30);
    Q4_EXPECT_TRUE(kv.has_mtp_kv());

    if (force_host_checkpoint) {
        Q4_EXPECT_TRUE(!kv.uses_gpu_checkpoint());
        Q4_EXPECT_TRUE(kv.host_pinned_bytes_allocated() > 0u);
        Q4_EXPECT_TRUE(kv.host_pinned_bytes_allocated() <= 64ULL * kMiB);
    } else {
        size_t free_after = 0;
        size_t total_vram = 0;
        if (cudaMemGetInfo(&free_after, &total_vram) == cudaSuccess &&
            free_after >= (128ULL + 256ULL) * kMiB) {
            Q4_EXPECT_TRUE(kv.uses_gpu_checkpoint());
            Q4_EXPECT_EQ(kv.host_pinned_bytes_allocated(), 0u);
        }
    }

    // Verify all typed accessors are non-null in valid range and null out of bounds.
    for (int a = 0; a < 11; ++a) {
        Q4_EXPECT_TRUE(kv.kv_q8_k(a) != nullptr);
        Q4_EXPECT_TRUE(kv.kv_scale_k(a) != nullptr);
        Q4_EXPECT_TRUE(kv.kv_q8_v(a) != nullptr);
        Q4_EXPECT_TRUE(kv.kv_scale_v(a) != nullptr);
        Q4_EXPECT_TRUE(kv.ix_raw_k(a) != nullptr);
        Q4_EXPECT_TRUE(kv.ix_pool_k(a) != nullptr);
    }
    Q4_EXPECT_EQ(kv.kv_q8_k(10), kv.mtp_kv_q8_k());
    Q4_EXPECT_EQ(kv.kv_scale_k(10), kv.mtp_kv_scale_k());
    Q4_EXPECT_EQ(kv.kv_q8_v(10), kv.mtp_kv_q8_v());
    Q4_EXPECT_EQ(kv.kv_scale_v(10), kv.mtp_kv_scale_v());
    Q4_EXPECT_EQ(kv.ix_raw_k(10), kv.mtp_ix_raw_k());
    Q4_EXPECT_EQ(kv.ix_pool_k(10), kv.mtp_ix_pool_k());
    Q4_EXPECT_TRUE(kv.kv_q8_k(-1) == nullptr);
    Q4_EXPECT_TRUE(kv.kv_q8_k(11) == nullptr);

    for (int d = 0; d < 30; ++d) {
        Q4_EXPECT_TRUE(kv.delta_state(d) != nullptr);
        Q4_EXPECT_TRUE(kv.delta_conv(d) != nullptr);
    }
    Q4_EXPECT_TRUE(kv.delta_state(-1) == nullptr);
    Q4_EXPECT_TRUE(kv.delta_state(30) == nullptr);
    Q4_EXPECT_TRUE(kv.ple_conv() != nullptr);

    CudaStreamGuard sg;
    Q4_EXPECT_TRUE(cudaStreamCreate(&sg.stream) == cudaSuccess);

    // Plant KV sentinel in layer 0 & MTP layer 10 to ensure checkpoint/rollback does not touch KV.
    const size_t kv_prefix_elems = 64ULL * static_cast<size_t>(cfg.n_kv_head) * static_cast<size_t>(cfg.head_dim);
    std::vector<int8_t> kv_sentinel(kv_prefix_elems, 0x5A);
    Q4_EXPECT_TRUE(cudaMemcpy(kv.kv_q8_k(0), kv_sentinel.data(), kv_prefix_elems, cudaMemcpyHostToDevice) == cudaSuccess);
    Q4_EXPECT_TRUE(cudaMemcpy(kv.mtp_kv_q8_v(), kv_sentinel.data(), kv_prefix_elems, cudaMemcpyHostToDevice) == cudaSuccess);

    // Mutate checkpoint A state and save.
    std::vector<std::vector<float>> exp_ds_a;
    std::vector<std::vector<float>> exp_dc_a;
    std::vector<float> exp_ple_a;
    populate_recurrent_state(kv, 1337u, exp_ds_a, exp_dc_a, exp_ple_a);

    kv.pos = 42;
    kv.ple_prev[0] = 1001;
    kv.ple_prev[1] = 2002;
    kv.mtp_pos = 7;
    Q4_EXPECT_EQ(kv.ix_valid_blocks.size(), 11u);
    for (int a = 0; a < 11; ++a) {
        kv.ix_valid_blocks[static_cast<size_t>(a)] = 10 + a;
    }

    Q4_EXPECT_TRUE(kv.save_checkpoint(sg.stream).is_ok());

    // Simulate 3 draft tokens overwriting GPU & host state.
    std::vector<std::vector<float>> draft_ds;
    std::vector<std::vector<float>> draft_dc;
    std::vector<float> draft_ple;
    populate_recurrent_state(kv, 99991u, draft_ds, draft_dc, draft_ple);
    kv.pos = 45;
    kv.ple_prev[0] = 8888;
    kv.ple_prev[1] = 9999;
    kv.mtp_pos = 10;
    for (int a = 0; a < 11; ++a) {
        kv.ix_valid_blocks[static_cast<size_t>(a)] = 99 + a;
    }

    Q4_EXPECT_TRUE(kv.restore_checkpoint(sg.stream).is_ok());
    Q4_EXPECT_TRUE(cudaStreamSynchronize(sg.stream) == cudaSuccess);

    Q4_EXPECT_EQ(kv.pos, 42);
    Q4_EXPECT_EQ(kv.ple_prev[0], 1001);
    Q4_EXPECT_EQ(kv.ple_prev[1], 2002);
    Q4_EXPECT_EQ(kv.mtp_pos, 7);
    for (int a = 0; a < 11; ++a) {
        Q4_EXPECT_EQ(kv.ix_valid_blocks[static_cast<size_t>(a)], 10 + a);
    }
    verify_recurrent_state_exact(kv, exp_ds_a, exp_dc_a, exp_ple_a);

    // Ensure KV sentinels remained untouched.
    std::vector<int8_t> got_kv(kv_prefix_elems);
    Q4_EXPECT_TRUE(cudaMemcpy(got_kv.data(), kv.kv_q8_k(0), kv_prefix_elems, cudaMemcpyDeviceToHost) == cudaSuccess);
    Q4_EXPECT_TRUE(std::memcmp(got_kv.data(), kv_sentinel.data(), kv_prefix_elems) == 0);
    Q4_EXPECT_TRUE(cudaMemcpy(got_kv.data(), kv.mtp_kv_q8_v(), kv_prefix_elems, cudaMemcpyDeviceToHost) == cudaSuccess);
    Q4_EXPECT_TRUE(std::memcmp(got_kv.data(), kv_sentinel.data(), kv_prefix_elems) == 0);

    // Second checkpoint reuse cycle: save B -> mutate -> restore B.
    std::vector<std::vector<float>> exp_ds_b;
    std::vector<std::vector<float>> exp_dc_b;
    std::vector<float> exp_ple_b;
    populate_recurrent_state(kv, 54321u, exp_ds_b, exp_dc_b, exp_ple_b);
    kv.pos = 128;
    kv.ple_prev[0] = 314;
    kv.ple_prev[1] = 159;
    kv.mtp_pos = 15;
    Q4_EXPECT_TRUE(kv.save_checkpoint(sg.stream).is_ok());

    populate_recurrent_state(kv, 11111u, draft_ds, draft_dc, draft_ple);
    kv.pos = 131;
    kv.ple_prev[0] = -1;
    kv.ple_prev[1] = -1;
    kv.mtp_pos = 18;
    Q4_EXPECT_TRUE(kv.restore_checkpoint(sg.stream).is_ok());
    Q4_EXPECT_TRUE(cudaStreamSynchronize(sg.stream) == cudaSuccess);

    Q4_EXPECT_EQ(kv.pos, 128);
    Q4_EXPECT_EQ(kv.ple_prev[0], 314);
    Q4_EXPECT_EQ(kv.ple_prev[1], 159);
    Q4_EXPECT_EQ(kv.mtp_pos, 15);
    verify_recurrent_state_exact(kv, exp_ds_b, exp_dc_b, exp_ple_b);
}

} // namespace

Q4_TEST(kv_state_16k_budget_without_mtp_double_counting) {
    const q4::Qwen4Config cfg = make_qwen4_full_config();

    size_t bytes_no_mtp = 0;
    {
        q4::KvState kv;
        auto st = kv.allocate(cfg, 16384, /*alloc_mtp_kv=*/false, /*force_host_checkpoint=*/true);
        Q4_EXPECT_TRUE(st.is_ok());
        Q4_EXPECT_TRUE(!kv.uses_gpu_checkpoint());
        Q4_EXPECT_TRUE(!kv.has_mtp_kv());
        Q4_EXPECT_EQ(kv.n_attn_layers(), 10);
        Q4_EXPECT_TRUE(kv.kv_q8_k(10) == nullptr);
        Q4_EXPECT_TRUE(kv.mtp_kv_q8_k() == nullptr);

        bytes_no_mtp = kv.gpu_bytes_allocated();
        // Locked Q8_0 KV + QSA indexer + 60 MiB DeltaNet S + 2.81 MiB conv + 0.28 MiB PLE = ~303.10 MiB <= 320 MiB.
        Q4_EXPECT_TRUE(bytes_no_mtp <= 320ULL * kMiB);
        Q4_EXPECT_TRUE(kv.host_pinned_bytes_allocated() <= 64ULL * kMiB);
        std::printf("  [16k no-MTP, host ckpt] GPU=%.2f MiB, HostPinned=%.2f MiB\n",
                    static_cast<double>(bytes_no_mtp) / static_cast<double>(kMiB),
                    static_cast<double>(kv.host_pinned_bytes_allocated()) / static_cast<double>(kMiB));
    }

    {
        q4::KvState kv_mtp;
        auto st = kv_mtp.allocate(cfg, 16384, /*alloc_mtp_kv=*/true, /*force_host_checkpoint=*/true);
        Q4_EXPECT_TRUE(st.is_ok());
        Q4_EXPECT_TRUE(kv_mtp.has_mtp_kv());
        Q4_EXPECT_EQ(kv_mtp.n_attn_layers(), 11);

        // Adding MTP KV allocates only 1 additional attention KV + QSA indexer layer (~24 MiB),
        // never double-counting DeltaNet/conv/PLE or checkpoint buffers.
        const size_t expected_extra_kv_layer =
            (kv_mtp.kv_q8_layer_elems() * 2ULL * sizeof(int8_t)) +
            (kv_mtp.kv_scale_layer_elems() * 2ULL * sizeof(float)) +
            (kv_mtp.ix_raw_layer_elems() * sizeof(uint16_t)) +
            (kv_mtp.ix_pool_layer_elems() * sizeof(float));
        const size_t delta_bytes = kv_mtp.gpu_bytes_allocated() - bytes_no_mtp;
        Q4_EXPECT_TRUE(delta_bytes >= expected_extra_kv_layer);
        Q4_EXPECT_TRUE(delta_bytes <= expected_extra_kv_layer + 4096ULL);
        Q4_EXPECT_TRUE(kv_mtp.host_pinned_bytes_allocated() <= 64ULL * kMiB);
        std::printf("  [16k with-MTP, host ckpt] GPU=%.2f MiB (delta=%.2f MiB)\n",
                    static_cast<double>(kv_mtp.gpu_bytes_allocated()) / static_cast<double>(kMiB),
                    static_cast<double>(delta_bytes) / static_cast<double>(kMiB));
    }
}

Q4_TEST(kv_state_gpu_checkpoint_rollback_byte_exact) {
    run_rollback_suite(/*force_host_checkpoint=*/false);
}

Q4_TEST(kv_state_host_checkpoint_rollback_byte_exact) {
    run_rollback_suite(/*force_host_checkpoint=*/true);
}

Q4_TEST(kv_state_reset_zeroes_all_buffers_and_cursors) {
    const q4::Qwen4Config cfg = make_qwen4_full_config();
    q4::KvState kv;
    Q4_EXPECT_TRUE(kv.allocate(cfg, 512, /*alloc_mtp_kv=*/true, /*force_host_checkpoint=*/true).is_ok());

    std::vector<std::vector<float>> ds;
    std::vector<std::vector<float>> dc;
    std::vector<float> ple;
    populate_recurrent_state(kv, 4242u, ds, dc, ple);

    const std::vector<int8_t> dirty_q8(kv.kv_q8_layer_elems(), 0x3C);
    const std::vector<float> dirty_scale(kv.kv_scale_layer_elems(), 2.5f);
    const std::vector<uint16_t> dirty_raw(kv.ix_raw_layer_elems(), 0x3C00u);
    const std::vector<float> dirty_pool(kv.ix_pool_layer_elems(), -1.25f);
    for (int a = 0; a < kv.n_attn_layers(); ++a) {
        Q4_EXPECT_TRUE(cudaMemcpy(kv.kv_q8_k(a), dirty_q8.data(), dirty_q8.size(), cudaMemcpyHostToDevice) == cudaSuccess);
        Q4_EXPECT_TRUE(cudaMemcpy(kv.kv_q8_v(a), dirty_q8.data(), dirty_q8.size(), cudaMemcpyHostToDevice) == cudaSuccess);
        Q4_EXPECT_TRUE(cudaMemcpy(kv.kv_scale_k(a), dirty_scale.data(), dirty_scale.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        Q4_EXPECT_TRUE(cudaMemcpy(kv.kv_scale_v(a), dirty_scale.data(), dirty_scale.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        Q4_EXPECT_TRUE(cudaMemcpy(kv.ix_raw_k(a), dirty_raw.data(), dirty_raw.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
        Q4_EXPECT_TRUE(cudaMemcpy(kv.ix_pool_k(a), dirty_pool.data(), dirty_pool.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    }

    kv.pos = 321;
    kv.ple_prev[0] = 123;
    kv.ple_prev[1] = 456;
    kv.mtp_pos = 12;
    for (int& b : kv.ix_valid_blocks) {
        b = 77;
    }

    Q4_EXPECT_TRUE(kv.reset().is_ok());
    Q4_EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);

    Q4_EXPECT_EQ(kv.pos, 0);
    Q4_EXPECT_EQ(kv.ple_prev[0], -1);
    Q4_EXPECT_EQ(kv.ple_prev[1], -1);
    Q4_EXPECT_EQ(kv.mtp_pos, 0);
    for (int b : kv.ix_valid_blocks) {
        Q4_EXPECT_EQ(b, 0);
    }

    const std::vector<int8_t> zero_q8(kv.kv_q8_layer_elems(), 0);
    const std::vector<float> zero_scale(kv.kv_scale_layer_elems(), 0.0f);
    const std::vector<uint16_t> zero_raw(kv.ix_raw_layer_elems(), 0);
    const std::vector<float> zero_pool(kv.ix_pool_layer_elems(), 0.0f);
    std::vector<int8_t> got_q8(kv.kv_q8_layer_elems());
    std::vector<float> got_scale(kv.kv_scale_layer_elems());
    std::vector<uint16_t> got_raw(kv.ix_raw_layer_elems());
    std::vector<float> got_pool(kv.ix_pool_layer_elems());

    for (int a = 0; a < kv.n_attn_layers(); ++a) {
        Q4_EXPECT_TRUE(cudaMemcpy(got_q8.data(), kv.kv_q8_k(a), got_q8.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
        Q4_EXPECT_TRUE(std::memcmp(got_q8.data(), zero_q8.data(), zero_q8.size()) == 0);
        Q4_EXPECT_TRUE(cudaMemcpy(got_q8.data(), kv.kv_q8_v(a), got_q8.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
        Q4_EXPECT_TRUE(std::memcmp(got_q8.data(), zero_q8.data(), zero_q8.size()) == 0);
        Q4_EXPECT_TRUE(cudaMemcpy(got_scale.data(), kv.kv_scale_k(a), got_scale.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        Q4_EXPECT_TRUE(std::memcmp(got_scale.data(), zero_scale.data(), zero_scale.size() * sizeof(float)) == 0);
        Q4_EXPECT_TRUE(cudaMemcpy(got_scale.data(), kv.kv_scale_v(a), got_scale.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        Q4_EXPECT_TRUE(std::memcmp(got_scale.data(), zero_scale.data(), zero_scale.size() * sizeof(float)) == 0);
        Q4_EXPECT_TRUE(cudaMemcpy(got_raw.data(), kv.ix_raw_k(a), got_raw.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        Q4_EXPECT_TRUE(std::memcmp(got_raw.data(), zero_raw.data(), zero_raw.size() * sizeof(uint16_t)) == 0);
        Q4_EXPECT_TRUE(cudaMemcpy(got_pool.data(), kv.ix_pool_k(a), got_pool.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        Q4_EXPECT_TRUE(std::memcmp(got_pool.data(), zero_pool.data(), zero_pool.size() * sizeof(float)) == 0);
    }

    std::vector<std::vector<float>> zero_ds(static_cast<size_t>(kv.n_delta_layers()),
                                            std::vector<float>(kv.delta_state_layer_elems(), 0.0f));
    std::vector<std::vector<float>> zero_dc(static_cast<size_t>(kv.n_delta_layers()),
                                            std::vector<float>(kv.delta_conv_layer_elems(), 0.0f));
    std::vector<float> zero_ple(kv.ple_conv_elems(), 0.0f);
    verify_recurrent_state_exact(kv, zero_ds, zero_dc, zero_ple);
}

Q4_TEST(kv_state_error_paths_and_reallocate) {
    q4::KvState kv;
    Q4_EXPECT_TRUE(!kv.is_allocated());
    Q4_EXPECT_EQ(kv.gpu_bytes_allocated(), 0u);
    Q4_EXPECT_TRUE(kv.kv_q8_k(0) == nullptr);
    Q4_EXPECT_TRUE(kv.delta_state(0) == nullptr);
    Q4_EXPECT_TRUE(kv.ple_conv() == nullptr);
    Q4_EXPECT_TRUE(!kv.reset().is_ok());
    Q4_EXPECT_TRUE(!kv.save_checkpoint().is_ok());
    Q4_EXPECT_TRUE(!kv.restore_checkpoint().is_ok());

    const q4::Qwen4Config cfg = make_qwen4_full_config();
    Q4_EXPECT_TRUE(!kv.allocate(cfg, 0, false).is_ok());
    Q4_EXPECT_TRUE(!kv.allocate(cfg, -16, false).is_ok());

    q4::Qwen4Config bad_cfg = cfg;
    bad_cfg.head_dim = 100; // Not divisible by 32 for Q8_0
    Q4_EXPECT_TRUE(!kv.allocate(bad_cfg, 128, false).is_ok());

    Q4_EXPECT_TRUE(kv.allocate(cfg, 256, false, true).is_ok());
    Q4_EXPECT_TRUE(!kv.restore_checkpoint().is_ok()); // No checkpoint saved yet
    Q4_EXPECT_TRUE(kv.save_checkpoint().is_ok());
    // Reallocate over existing state should cleanly release and resize.
    Q4_EXPECT_TRUE(kv.allocate(cfg, 512, true, true).is_ok());
    Q4_EXPECT_EQ(kv.max_ctx(), 512);
    Q4_EXPECT_EQ(kv.n_attn_layers(), 11);
    Q4_EXPECT_TRUE(!kv.restore_checkpoint().is_ok()); // Prior checkpoint cleared on re-alloc

    kv.release();
    Q4_EXPECT_TRUE(!kv.is_allocated());
    Q4_EXPECT_EQ(kv.gpu_bytes_allocated(), 0u);
    Q4_EXPECT_EQ(kv.host_pinned_bytes_allocated(), 0u);
}

Q4_TEST(kv_state_live_ad_iq3_s_if_present) {
    const std::wstring model_path = q4test::find_model_file(L"Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf");
    if (model_path.empty() || !std::filesystem::exists(model_path)) {
        return;
    }

    q4::GGUFReader r;
    Q4_EXPECT_TRUE(r.open(model_path).is_ok());
    q4::Qwen4Config cfg;
    Q4_EXPECT_TRUE(q4::parse_qwen4_config(r, cfg).is_ok());

    q4::KvState kv;
    auto st = kv.allocate(cfg, 16384, /*alloc_mtp_kv=*/false, /*force_host_checkpoint=*/true);
    Q4_EXPECT_TRUE(st.is_ok());
    Q4_EXPECT_EQ(kv.n_attn_trunk(), 10);
    Q4_EXPECT_EQ(kv.n_delta_layers(), 30);
    Q4_EXPECT_TRUE(kv.gpu_bytes_allocated() <= 320ULL * kMiB);
    Q4_EXPECT_TRUE(kv.host_pinned_bytes_allocated() <= 64ULL * kMiB);
}

Q4_TEST(kv_state_nonblocking_stream_and_zero_delta_edge_case) {
    q4::Qwen4Config cfg = make_qwen4_full_config();
    cfg.n_layers = 2;
    cfg.has_mtp = false;
    cfg.is_recurrent[0] = false;
    cfg.is_recurrent[1] = false;

    q4::KvState kv;
    Q4_EXPECT_TRUE(kv.allocate(cfg, 128, /*alloc_mtp_kv=*/true, /*force_host_checkpoint=*/true).is_ok());
    Q4_EXPECT_EQ(kv.n_attn_trunk(), 2);
    Q4_EXPECT_EQ(kv.n_attn_layers(), 2); // has_mtp == false -> no MTP KV layer
    Q4_EXPECT_TRUE(!kv.has_mtp_kv());
    Q4_EXPECT_EQ(kv.n_delta_layers(), 0);
    Q4_EXPECT_TRUE(kv.delta_state(0) == nullptr);
    Q4_EXPECT_TRUE(kv.delta_conv(0) == nullptr);
    Q4_EXPECT_TRUE(kv.ple_conv() != nullptr);

    cudaStream_t nb_stream = nullptr;
    Q4_EXPECT_TRUE(cudaStreamCreateWithFlags(&nb_stream, cudaStreamNonBlocking) == cudaSuccess);

    const std::vector<float> ple_a = make_pattern_f32(kv.ple_conv_elems(), 707u);
    Q4_EXPECT_TRUE(cudaMemcpyAsync(kv.ple_conv(), ple_a.data(),
                                   ple_a.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, nb_stream) == cudaSuccess);
    kv.pos = 9;
    kv.ple_prev[0] = 11;
    kv.ple_prev[1] = 22;
    Q4_EXPECT_TRUE(kv.save_checkpoint(nb_stream).is_ok());

    const std::vector<float> ple_draft(kv.ple_conv_elems(), -3.5f);
    Q4_EXPECT_TRUE(cudaMemcpyAsync(kv.ple_conv(), ple_draft.data(),
                                   ple_draft.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, nb_stream) == cudaSuccess);
    kv.pos = 12;
    kv.ple_prev[0] = 33;
    kv.ple_prev[1] = 44;

    Q4_EXPECT_TRUE(kv.restore_checkpoint(nb_stream).is_ok());
    std::vector<float> got_ple(kv.ple_conv_elems(), 0.0f);
    Q4_EXPECT_TRUE(cudaMemcpyAsync(got_ple.data(), kv.ple_conv(),
                                   got_ple.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, nb_stream) == cudaSuccess);
    Q4_EXPECT_TRUE(cudaStreamSynchronize(nb_stream) == cudaSuccess);
    Q4_EXPECT_EQ(kv.pos, 9);
    Q4_EXPECT_EQ(kv.ple_prev[0], 11);
    Q4_EXPECT_EQ(kv.ple_prev[1], 22);
    Q4_EXPECT_TRUE(std::memcmp(got_ple.data(), ple_a.data(), got_ple.size() * sizeof(float)) == 0);

    cudaStreamDestroy(nb_stream);
}

int main() { return q4test::run_all(); }
