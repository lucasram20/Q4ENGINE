#include "test_framework.h"
#include "model/qwen4_graph.h"

#include <cuda_runtime.h>
#include <windows.h>
#include <psapi.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

namespace {

int32_t greedy_argmax(const float* logits, int vocab_size) {
    int32_t best_id = 0;
    float best_val = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < vocab_size; ++i) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best_id = i;
        }
    }
    return best_id;
}

bool all_finite(const float* data, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(data[i])) {
            return false;
        }
    }
    return true;
}

} // namespace

Q4_TEST(error_handling_unloaded_and_missing_file) {
    q4::Qwen4Model model;
    Q4_EXPECT_TRUE(!model.is_loaded());

    std::vector<float> dummy_logits(16, 0.0f);
    const int32_t tok = 1;
    Q4_EXPECT_TRUE(!model.forward(&tok, 1, dummy_logits.data()).is_ok());
    Q4_EXPECT_TRUE(!model.forward_multi(&tok, 1, dummy_logits.data()).is_ok());
    Q4_EXPECT_TRUE(!model.lookup_token_embedding(0, dummy_logits.data()).is_ok());

    auto st = model.load(L"models\\does_not_exist_12345.gguf", 512, 0, 256, false, 4);
    Q4_EXPECT_TRUE(!st.is_ok());
}

Q4_TEST(live_ad_iq3_s_coherence_memory_and_multi_parity) {
    const std::wstring model_path = q4test::find_model_file(L"Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf");
    if (model_path.empty() || !std::filesystem::exists(model_path)) {
        std::printf("Skipping live test (model not found at default path)\n");
        return;
    }

    q4::Qwen4Model model;
    auto st = model.load(model_path, /*max_ctx=*/4096, /*ram_budget_mb=*/0, /*vram_reserve_mb=*/256,
                         /*enable_mtp=*/true, /*threads=*/8);
    if (!st.is_ok()) {
        std::fprintf(stderr, "load failed: %s\n", st.message().c_str());
    }
    Q4_EXPECT_TRUE(st.is_ok());
    Q4_EXPECT_TRUE(model.is_loaded());

    const auto& plan = model.memory_plan();
    std::printf("MemoryPlan: %s\n", plan.summary.c_str());

    size_t free_vram = 0;
    size_t total_vram = 0;
    Q4_EXPECT_EQ(cudaMemGetInfo(&free_vram, &total_vram), cudaSuccess);
    const double used_gib = static_cast<double>(total_vram - free_vram) / (1024.0 * 1024.0 * 1024.0);
    std::printf("Peak GPU VRAM used: %.3f GiB (free %.3f GiB / total %.3f GiB)\n",
                used_gib,
                static_cast<double>(free_vram) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(total_vram) / (1024.0 * 1024.0 * 1024.0));
    Q4_EXPECT_TRUE(used_gib <= 3.85);

    const int vocab = model.config().vocab_size;
    const int hidden_dim = model.config().hc * model.config().dim;
    Q4_EXPECT_EQ(vocab, 248320);
    Q4_EXPECT_EQ(hidden_dim, 8192);

    const std::string prompt = "The capital of France is";
    std::vector<int32_t> prompt_ids = model.tokenizer().encode(prompt, true);
    Q4_EXPECT_TRUE(!prompt_ids.empty());

    std::vector<float> logits(static_cast<size_t>(vocab), 0.0f);
    std::vector<float> hidden(static_cast<size_t>(hidden_dim), 0.0f);

    st = model.forward(prompt_ids.data(), static_cast<int>(prompt_ids.size()), logits.data(), hidden.data());
    if (!st.is_ok()) {
        std::fprintf(stderr, "forward failed: %s\n", st.message().c_str());
    }
    Q4_EXPECT_TRUE(st.is_ok());
    Q4_EXPECT_TRUE(all_finite(logits.data(), logits.size()));
    Q4_EXPECT_TRUE(all_finite(hidden.data(), hidden.size()));

    const int32_t first_tok = greedy_argmax(logits.data(), vocab);
    const std::string first_piece = model.tokenizer().decode_token(first_tok);
    std::printf("Prompt: \"%s\" -> first token %d (\"%s\")\n",
                prompt.c_str(), first_tok, first_piece.c_str());
    Q4_EXPECT_TRUE(first_piece == " Paris" || first_piece == "Paris");

    std::vector<int32_t> gen_ids;
    gen_ids.push_back(first_tok);
    int32_t cur_tok = first_tok;
    for (int step = 0; step < 16; ++step) {
        st = model.forward(&cur_tok, 1, logits.data(), nullptr);
        Q4_EXPECT_TRUE(st.is_ok());
        Q4_EXPECT_TRUE(all_finite(logits.data(), logits.size()));
        cur_tok = greedy_argmax(logits.data(), vocab);
        gen_ids.push_back(cur_tok);
    }

    const std::string completion = model.tokenizer().decode(gen_ids);
    std::printf("Greedy completion (17 tokens): \"%s%s\"\n", prompt.c_str(), completion.c_str());
    Q4_EXPECT_TRUE(!completion.empty());
    // Ensure it didn't collapse to 16 identical tokens.
    bool all_same = true;
    for (size_t i = 2; i < gen_ids.size(); ++i) {
        if (gen_ids[i] != gen_ids[1]) {
            all_same = false;
            break;
        }
    }
    Q4_EXPECT_TRUE(!all_same);

    // Check forward_multi (3 tokens) vs 3 sequential 1-token forward calls.
    st = model.reset();
    Q4_EXPECT_TRUE(st.is_ok());
    const std::vector<int32_t> prefix_ids = model.tokenizer().encode("In mathematics, the", true);
    const std::vector<int32_t> batch_ids = model.tokenizer().encode(" sum of two", true);
    Q4_EXPECT_TRUE(!prefix_ids.empty());
    Q4_EXPECT_TRUE(batch_ids.size() >= 3);
    const std::vector<int32_t> verify_3(batch_ids.begin(), batch_ids.begin() + 3);

    st = model.forward(prefix_ids.data(), static_cast<int>(prefix_ids.size()), nullptr, nullptr);
    Q4_EXPECT_TRUE(st.is_ok());

    st = model.kv_state().save_checkpoint(model.cuda_ctx().compute_stream);
    Q4_EXPECT_TRUE(st.is_ok());
    Q4_EXPECT_EQ(cudaStreamSynchronize(model.cuda_ctx().compute_stream), cudaSuccess);

    std::vector<float> seq_logits(3ULL * static_cast<size_t>(vocab), 0.0f);
    std::vector<float> seq_hidden(3ULL * static_cast<size_t>(hidden_dim), 0.0f);
    for (int i = 0; i < 3; ++i) {
        st = model.forward(&verify_3[static_cast<size_t>(i)], 1,
                           seq_logits.data() + static_cast<size_t>(i) * vocab,
                           seq_hidden.data() + static_cast<size_t>(i) * hidden_dim);
        Q4_EXPECT_TRUE(st.is_ok());
    }

    st = model.kv_state().restore_checkpoint(model.cuda_ctx().compute_stream);
    Q4_EXPECT_TRUE(st.is_ok());
    Q4_EXPECT_EQ(cudaStreamSynchronize(model.cuda_ctx().compute_stream), cudaSuccess);

    std::vector<float> multi_logits(3ULL * static_cast<size_t>(vocab), 0.0f);
    std::vector<float> multi_hidden(3ULL * static_cast<size_t>(hidden_dim), 0.0f);
    st = model.forward_multi(verify_3.data(), 3, multi_logits.data(), multi_hidden.data());
    Q4_EXPECT_TRUE(st.is_ok());

    for (int i = 0; i < 3; ++i) {
        const float* sl = seq_logits.data() + static_cast<size_t>(i) * vocab;
        const float* ml = multi_logits.data() + static_cast<size_t>(i) * vocab;
        const int32_t sa = greedy_argmax(sl, vocab);
        const int32_t ma = greedy_argmax(ml, vocab);
        Q4_EXPECT_EQ(sa, ma);

        float max_logit_diff = 0.0f;
        for (int v = 0; v < vocab; ++v) {
            max_logit_diff = std::max(max_logit_diff, std::fabs(sl[v] - ml[v]));
        }
        const float* sh = seq_hidden.data() + static_cast<size_t>(i) * hidden_dim;
        const float* mh = multi_hidden.data() + static_cast<size_t>(i) * hidden_dim;
        float max_hid_diff = 0.0f;
        for (int h = 0; h < hidden_dim; ++h) {
            max_hid_diff = std::max(max_hid_diff, std::fabs(sh[h] - mh[h]));
        }
        std::printf("forward_multi token %d: argmax=%d/%d max_logit_diff=%.6f max_hidden_diff=%.6f\n",
                    i, sa, ma, max_logit_diff, max_hid_diff);
        Q4_EXPECT_TRUE(max_logit_diff < 1e-2f);
        Q4_EXPECT_TRUE(max_hid_diff < 1e-3f);
    }

    // Verify chunked prefill (> 32 tokens) matches split prefill identically.
    std::vector<int32_t> long_prompt = model.tokenizer().encode(
        "Artificial intelligence has transformed computing across many disciplines including medicine, "
        "physics, mathematics, and software engineering by enabling systems to recognize complex patterns "
        "and reason over large datasets in real time. Explain the key benefits of hybrid inference:",
        true);
    Q4_EXPECT_TRUE(long_prompt.size() > 32);

    Q4_EXPECT_TRUE(model.reset().is_ok());
    Q4_EXPECT_EQ(model.kv_state().pos, 0);
    std::vector<float> logits_chunked(static_cast<size_t>(vocab), 0.0f);
    st = model.forward(long_prompt.data(), static_cast<int>(long_prompt.size()), logits_chunked.data(), nullptr);
    Q4_EXPECT_TRUE(st.is_ok());
    Q4_EXPECT_EQ(model.kv_state().pos, static_cast<int>(long_prompt.size()));
    Q4_EXPECT_TRUE(all_finite(logits_chunked.data(), logits_chunked.size()));

    Q4_EXPECT_TRUE(model.reset().is_ok());
    const int split = static_cast<int>(long_prompt.size()) / 2;
    st = model.forward(long_prompt.data(), split, nullptr, nullptr);
    Q4_EXPECT_TRUE(st.is_ok());
    std::vector<float> logits_split(static_cast<size_t>(vocab), 0.0f);
    st = model.forward(long_prompt.data() + split, static_cast<int>(long_prompt.size()) - split,
                       logits_split.data(), nullptr);
    Q4_EXPECT_TRUE(st.is_ok());
    Q4_EXPECT_EQ(greedy_argmax(logits_chunked.data(), vocab), greedy_argmax(logits_split.data(), vocab));

    float max_chunk_diff = 0.0f;
    for (int v = 0; v < vocab; ++v) {
        max_chunk_diff = std::max(max_chunk_diff, std::fabs(logits_chunked[v] - logits_split[v]));
    }
    std::printf("Chunked prefill (%zu tokens > 32) vs split: max_logit_diff=%.6f\n",
                long_prompt.size(), max_chunk_diff);
    Q4_EXPECT_TRUE(max_chunk_diff < 1e-2f);

    // Verify lookup_token_embedding and profiler telemetry.
    std::vector<float> emb_row(static_cast<size_t>(model.config().dim), 0.0f);
    Q4_EXPECT_TRUE(model.lookup_token_embedding(first_tok, emb_row.data()).is_ok());
    Q4_EXPECT_TRUE(all_finite(emb_row.data(), emb_row.size()));
    Q4_EXPECT_TRUE(!model.lookup_token_embedding(-1, emb_row.data()).is_ok());
    Q4_EXPECT_TRUE(!model.lookup_token_embedding(vocab, emb_row.data()).is_ok());

    const auto& prof = model.profiler();
    Q4_EXPECT_TRUE(prof.stage_calls(q4::Stage::PLE) > 0);
    Q4_EXPECT_TRUE(prof.stage_calls(q4::Stage::ROUTER) > 0);
    Q4_EXPECT_TRUE(prof.stage_calls(q4::Stage::MOE_CPU) > 0);
    Q4_EXPECT_TRUE(prof.stage_calls(q4::Stage::LM_HEAD) > 0);
    Q4_EXPECT_TRUE(prof.tier_hits(1) + prof.tier_hits(2) + prof.tier_hits(3) > 0);
    std::printf("Expert tier hits: VRAM=%llu, RAM=%llu, NVMe=%llu\n",
                static_cast<unsigned long long>(prof.tier_hits(1)),
                static_cast<unsigned long long>(prof.tier_hits(2)),
                static_cast<unsigned long long>(prof.tier_hits(3)));

    // Check Process WorkingSetSize stays well below ram_budget + 2.5 GiB (11.52 GB PLE stayed off RAM).
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    Q4_EXPECT_TRUE(GetProcessMemoryInfo(GetCurrentProcess(),
                                        reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc),
                                        sizeof(pmc)) != FALSE);
    const size_t ram_budget_bytes = plan.ram_arena_bytes;
    const size_t limit_bytes = ram_budget_bytes + static_cast<size_t>(2.5 * 1024.0 * 1024.0 * 1024.0);
    std::printf("Process WorkingSetSize: %.2f MiB (limit %.2f MiB, ram_arena %.2f MiB)\n",
                static_cast<double>(pmc.WorkingSetSize) / (1024.0 * 1024.0),
                static_cast<double>(limit_bytes) / (1024.0 * 1024.0),
                static_cast<double>(ram_budget_bytes) / (1024.0 * 1024.0));
    Q4_EXPECT_TRUE(pmc.WorkingSetSize <= limit_bytes);
}

int main() {
    return q4test::run_all();
}
