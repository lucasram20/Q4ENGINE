#include "test_framework.h"
#include "model/mtp_drafter.h"
#include "model/qwen4_graph.h"
#include "model/sampler.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

Q4_TEST(sampler_argmax_and_tiebreak) {
    q4::Sampler sampler(42);
    const float logits[] = {-1.0f, 3.5f, 3.5f, 2.0f, std::numeric_limits<float>::quiet_NaN()};
    Q4_EXPECT_EQ(sampler.argmax(logits, 5), 1);

    const float all_neg[] = {-10.0f, -3.25f, -5.0f};
    Q4_EXPECT_EQ(sampler.argmax(all_neg, 3), 1);

    const float nan_first[] = {std::numeric_limits<float>::quiet_NaN(), -5.0f, -9.0f};
    Q4_EXPECT_EQ(sampler.argmax(nan_first, 3), 1);

    Q4_EXPECT_EQ(sampler.argmax(nullptr, 5), -1);
    Q4_EXPECT_EQ(sampler.argmax(logits, 0), -1);
}

Q4_TEST(sampler_temp_zero_determinism_and_seed_reproducibility) {
    const std::vector<float> logits = {0.2f, 1.5f, 4.1f, -0.4f, 2.3f, 0.9f};
    const std::vector<int32_t> recent;

    q4::SamplingParams greedy_p;
    greedy_p.temp = 0.0f;
    greedy_p.top_k = 3;
    greedy_p.top_p = 0.5f;
    greedy_p.min_p = 0.8f;

    q4::Sampler s1(101);
    q4::Sampler s2(999);
    for (int i = 0; i < 10; ++i) {
        Q4_EXPECT_EQ(s1.sample(logits.data(), 6, recent, greedy_p), 2);
        Q4_EXPECT_EQ(s2.sample(logits.data(), 6, recent, greedy_p), 2);
    }

    q4::SamplingParams stoch_p;
    stoch_p.temp = 0.8f;
    stoch_p.top_k = 0;
    stoch_p.top_p = 1.0f;
    stoch_p.min_p = 0.0f;

    s1.reseed(777);
    s2.reseed(777);
    for (int i = 0; i < 32; ++i) {
        Q4_EXPECT_EQ(s1.sample(logits.data(), 6, recent, stoch_p),
                     s2.sample(logits.data(), 6, recent, stoch_p));
    }
}

Q4_TEST(sampler_top_k_truncation) {
    const std::vector<float> logits = {1.0f, 5.0f, 3.0f, 4.0f, 0.5f, 2.0f};
    q4::SamplingParams p;
    p.temp = 1.0f;
    p.top_k = 3;
    p.top_p = 1.0f;
    p.min_p = 0.0f;

    q4::Sampler sampler(123);
    const std::vector<float> probs = sampler.compute_probs(logits.data(), 6, {}, p);
    Q4_EXPECT_EQ(probs.size(), 6u);
    Q4_EXPECT_NEAR(probs[0], 0.0f, 1e-6f);
    Q4_EXPECT_NEAR(probs[4], 0.0f, 1e-6f);
    Q4_EXPECT_NEAR(probs[5], 0.0f, 1e-6f);
    Q4_EXPECT_TRUE(probs[1] > probs[3] && probs[3] > probs[2] && probs[2] > 0.0f);
    const double sum = std::accumulate(probs.begin(), probs.end(), 0.0);
    Q4_EXPECT_NEAR(sum, 1.0, 1e-5);

    for (int i = 0; i < 200; ++i) {
        const int32_t tok = sampler.sample(logits.data(), 6, {}, p);
        Q4_EXPECT_TRUE(tok == 1 || tok == 2 || tok == 3);
    }
}

Q4_TEST(sampler_top_p_nucleus_cutoff) {
    // Logits yielding softmax probs [0.60, 0.25, 0.10, 0.05]
    const std::vector<float> logits = {
        std::log(0.60f), std::log(0.25f), std::log(0.10f), std::log(0.05f)
    };
    q4::Sampler sampler(7);

    q4::SamplingParams p;
    p.temp = 1.0f;
    p.top_k = 0;
    p.top_p = 0.80f;
    p.min_p = 0.0f;

    const std::vector<float> probs = sampler.compute_probs(logits.data(), 4, {}, p);
    Q4_EXPECT_NEAR(probs[0], 0.60f / 0.85f, 1e-5f);
    Q4_EXPECT_NEAR(probs[1], 0.25f / 0.85f, 1e-5f);
    Q4_EXPECT_NEAR(probs[2], 0.0f, 1e-6f);
    Q4_EXPECT_NEAR(probs[3], 0.0f, 1e-6f);

    p.top_p = 0.50f;
    const std::vector<float> probs_top1 = sampler.compute_probs(logits.data(), 4, {}, p);
    Q4_EXPECT_NEAR(probs_top1[0], 1.0f, 1e-6f);
    Q4_EXPECT_NEAR(probs_top1[1], 0.0f, 1e-6f);
}

Q4_TEST(sampler_min_p_cutoff) {
    // p_1 / p_0 = exp(8 - 10) = exp(-2) ~= 0.135335
    // p_2 / p_0 = exp(5 - 10) = exp(-5) ~= 0.006738
    const std::vector<float> logits = {10.0f, 8.0f, 5.0f, 0.0f};
    q4::Sampler sampler(9);

    q4::SamplingParams p;
    p.temp = 1.0f;
    p.top_k = 0;
    p.top_p = 1.0f;
    p.min_p = 0.20f;

    const std::vector<float> probs_strict = sampler.compute_probs(logits.data(), 4, {}, p);
    Q4_EXPECT_NEAR(probs_strict[0], 1.0f, 1e-6f);
    Q4_EXPECT_NEAR(probs_strict[1], 0.0f, 1e-6f);

    p.min_p = 0.10f;
    const std::vector<float> probs_two = sampler.compute_probs(logits.data(), 4, {}, p);
    Q4_EXPECT_TRUE(probs_two[0] > 0.0f && probs_two[1] > 0.0f);
    Q4_EXPECT_NEAR(probs_two[2], 0.0f, 1e-6f);
    Q4_EXPECT_NEAR(probs_two[3], 0.0f, 1e-6f);
}

Q4_TEST(sampler_repeat_and_presence_penalties) {
    q4::Sampler sampler(17);
    // Token 0 has positive logit 2.2, token 1 has logit 1.9, token 2 has negative logit -1.0
    const std::vector<float> logits = {2.2f, 1.9f, -1.0f};

    q4::SamplingParams p;
    p.temp = 0.0f;
    p.repeat_penalty = 1.5f;
    p.presence_penalty = 0.0f;

    // Duplicate token 0 in recent_tokens should only apply penalty once: 2.2 / 1.5 = 1.4667 < 1.9
    Q4_EXPECT_EQ(sampler.sample(logits.data(), 3, {0, 0, 0}, p), 1);

    // Negative logit multiplied by repeat_penalty: -2.0 * 1.5 = -3.0 < -2.5
    const std::vector<float> neg_logits = {-2.0f, -2.5f};
    p.repeat_penalty = 1.5f;
    p.presence_penalty = 0.0f;
    Q4_EXPECT_EQ(sampler.sample(neg_logits.data(), 2, {0}, p), 1);

    // Presence penalty only: 2.2 - 0.5 = 1.7 < 1.9
    p.repeat_penalty = 1.0f;
    p.presence_penalty = 0.5f;
    Q4_EXPECT_EQ(sampler.sample(logits.data(), 3, {0, 0}, p), 1);

    // Large history (> 1024 entries) exercises bitset deduplication path
    std::vector<int32_t> long_recent(1500, 0);
    Q4_EXPECT_EQ(sampler.sample(logits.data(), 3, long_recent, p), 1);
}

Q4_TEST(mtp_drafter_unloaded_behavior) {
    q4::MtpDrafter drafter;
    Q4_EXPECT_TRUE(!drafter.is_ready());
    Q4_EXPECT_NEAR(drafter.stats().acceptance_rate(), 0.0, 1e-9);
    drafter.reset_stats();
    Q4_EXPECT_EQ(drafter.stats().verify_steps, 0ULL);

    q4::Qwen4Model empty_model;
    q4::Sampler sampler(42);
    q4::SamplingParams params;
    std::vector<int32_t> accepted;
    std::vector<float> h(8192, 0.0f);
    std::vector<float> l(16, 0.0f);
    Q4_EXPECT_TRUE(!drafter.draft_and_verify_step(
        empty_model, sampler, params, {}, 0, h.data(), 2, accepted, h.data(), l.data()).is_ok());
}

Q4_TEST(mtp_live_32_token_greedy_parity) {
    const std::wstring model_path =
        q4test::find_model_file(L"Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf");
    if (model_path.empty() || !std::filesystem::exists(model_path)) {
        std::printf("  [SKIP] live model not found; skipping live 32-token MTP parity test\n");
        return;
    }

    q4::Qwen4Model model;
    q4::Status st = model.load(model_path, /*max_ctx=*/4096, /*ram_budget_mb=*/0,
                               /*vram_reserve_mb=*/256, /*enable_mtp=*/true, /*threads=*/8);
    Q4_EXPECT_TRUE(st.is_ok());
    if (!st.is_ok()) {
        std::fprintf(stderr, "model.load failed: %s\n", st.message().c_str());
        return;
    }

    const std::string prompt = "Write a C++ function to reverse a string:";
    const std::vector<int32_t> prompt_ids = model.tokenizer().encode(prompt, true);
    Q4_EXPECT_TRUE(!prompt_ids.empty());

    const int vocab_size = model.config().vocab_size;
    const size_t hc_dim = static_cast<size_t>(model.config().hc) * static_cast<size_t>(model.config().dim);

    q4::SamplingParams greedy_params;
    greedy_params.temp = 0.0f;
    q4::Sampler sampler(42);

    // 1. Non-MTP baseline: generate 32 greedy tokens
    std::vector<float> logits(static_cast<size_t>(vocab_size));
    std::vector<float> hidden(hc_dim);

    st = model.forward(prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                       logits.data(), hidden.data());
    Q4_EXPECT_TRUE(st.is_ok());
    if (!st.is_ok()) {
        std::fprintf(stderr, "baseline prefill failed: %s\n", st.message().c_str());
        return;
    }

    constexpr int kGenTokens = 32;
    std::vector<int32_t> baseline_tokens;
    baseline_tokens.reserve(kGenTokens);
    int32_t cur_tok = sampler.sample(logits.data(), vocab_size, prompt_ids, greedy_params);
    baseline_tokens.push_back(cur_tok);

    std::vector<int32_t> history = prompt_ids;
    history.push_back(cur_tok);

    for (int i = 1; i < kGenTokens; ++i) {
        st = model.forward(&cur_tok, 1, logits.data(), hidden.data());
        Q4_EXPECT_TRUE(st.is_ok());
        if (!st.is_ok()) {
            std::fprintf(stderr, "baseline decode failed at %d: %s\n", i, st.message().c_str());
            return;
        }
        cur_tok = sampler.sample(logits.data(), vocab_size, history, greedy_params);
        baseline_tokens.push_back(cur_tok);
        history.push_back(cur_tok);
    }

    // 2. MTP speculative decode: reset KvState, load MtpDrafter, generate 32 greedy tokens
    st = model.reset();
    Q4_EXPECT_TRUE(st.is_ok());

    q4::MtpDrafter drafter;
    st = drafter.load(model);
    Q4_EXPECT_TRUE(st.is_ok());
    Q4_EXPECT_TRUE(drafter.is_ready());
    if (!st.is_ok() || !drafter.is_ready()) {
        std::fprintf(stderr, "MtpDrafter load failed or not ready: %s\n", st.message().c_str());
        return;
    }

    st = model.forward(prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                       logits.data(), hidden.data());
    Q4_EXPECT_TRUE(st.is_ok());

    std::vector<int32_t> mtp_tokens;
    mtp_tokens.reserve(kGenTokens + 4);
    int32_t last_tok = sampler.sample(logits.data(), vocab_size, prompt_ids, greedy_params);
    mtp_tokens.push_back(last_tok);

    std::vector<int32_t> mtp_history = prompt_ids;
    std::vector<int32_t> step_accepted;
    std::vector<float> next_hidden(hc_dim);
    std::vector<float> next_logits(static_cast<size_t>(vocab_size));

    while (static_cast<int>(mtp_tokens.size()) < kGenTokens) {
        st = drafter.draft_and_verify_step(
            model, sampler, greedy_params, mtp_history,
            last_tok, hidden.data(), /*max_draft=*/2,
            step_accepted, next_hidden.data(), next_logits.data());
        Q4_EXPECT_TRUE(st.is_ok());
        if (!st.is_ok()) {
            std::fprintf(stderr, "draft_and_verify_step failed: %s\n", st.message().c_str());
            return;
        }
        Q4_EXPECT_TRUE(!step_accepted.empty());

        mtp_history.push_back(last_tok);
        for (size_t j = 0; j + 1 < step_accepted.size(); ++j) {
            mtp_history.push_back(step_accepted[j]);
        }
        for (int32_t tok : step_accepted) {
            mtp_tokens.push_back(tok);
        }
        last_tok = step_accepted.back();
        hidden.swap(next_hidden);
    }

    Q4_EXPECT_TRUE(static_cast<int>(mtp_tokens.size()) >= kGenTokens);
    int matches = 0;
    for (int i = 0; i < kGenTokens; ++i) {
        if (mtp_tokens[static_cast<size_t>(i)] == baseline_tokens[static_cast<size_t>(i)]) {
            ++matches;
        } else {
            std::fprintf(stderr, "  token mismatch at %d: mtp=%d vs baseline=%d\n",
                         i, mtp_tokens[static_cast<size_t>(i)], baseline_tokens[static_cast<size_t>(i)]);
        }
    }
    Q4_EXPECT_EQ(matches, kGenTokens);

    const std::vector<int32_t> mtp_32(mtp_tokens.begin(), mtp_tokens.begin() + kGenTokens);
    const std::string decoded = model.tokenizer().decode(mtp_32);
    const double acc_rate = drafter.stats().acceptance_rate();
    std::printf("  [LIVE MTP] matched=%d/%d, drafts=%llu, accepted=%llu, steps=%llu, acceptance=%.1f%%\n",
                matches, kGenTokens,
                static_cast<unsigned long long>(drafter.stats().draft_tokens),
                static_cast<unsigned long long>(drafter.stats().accepted_tokens),
                static_cast<unsigned long long>(drafter.stats().verify_steps),
                acc_rate * 100.0);
    std::printf("  [LIVE TEXT] %s\n", decoded.c_str());

    Q4_EXPECT_TRUE(acc_rate > 0.30);
    const double mtp_vram_mib = static_cast<double>(drafter.vram_bytes_allocated()) / (1024.0 * 1024.0);
    std::printf("  [LIVE MTP VRAM] %.2f MiB\n", mtp_vram_mib);
    Q4_EXPECT_TRUE(mtp_vram_mib > 30.0 && mtp_vram_mib <= 80.0);

    // 3. Smoke check stochastic Leviathan speculative sampling
    q4::SamplingParams stoch_params;
    stoch_params.temp = 0.6f;
    stoch_params.top_k = 20;
    stoch_params.top_p = 0.95f;
    sampler.reseed(42);
    for (int step = 0; step < 4; ++step) {
        st = drafter.draft_and_verify_step(
            model, sampler, stoch_params, mtp_history,
            last_tok, hidden.data(), /*max_draft=*/2,
            step_accepted, next_hidden.data(), next_logits.data());
        Q4_EXPECT_TRUE(st.is_ok());
        Q4_EXPECT_TRUE(!step_accepted.empty());
        for (int32_t tok : step_accepted) {
            Q4_EXPECT_TRUE(tok >= 0 && tok < vocab_size);
        }
        mtp_history.push_back(last_tok);
        for (size_t j = 0; j + 1 < step_accepted.size(); ++j) {
            mtp_history.push_back(step_accepted[j]);
        }
        last_tok = step_accepted.back();
        hidden.swap(next_hidden);
    }

    drafter.unload();
    Q4_EXPECT_TRUE(!drafter.is_ready());
}

int main() {
    return q4test::run_all();
}
