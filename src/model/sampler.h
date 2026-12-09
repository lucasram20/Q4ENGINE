#pragma once

#include <cstdint>
#include <random>
#include <vector>

namespace q4 {

struct SamplingParams {
    float temp = 0.6f;
    int top_k = 20;
    float top_p = 0.95f;
    float min_p = 0.0f;
    float repeat_penalty = 1.0f;
    float presence_penalty = 0.0f;
    uint64_t seed = 42;
};

/// Host-side token sampler supporting greedy argmax, repeat/presence penalties,
/// top-k, nucleus top-p, min-p, temperature scaling, and exact probability evaluation
/// for lossless speculative rejection sampling.
class Sampler {
public:
    explicit Sampler(uint64_t seed = 42);

    /// Resets the internal PRNG state to a deterministic seed.
    void reseed(uint64_t seed);

    /// Returns the index of the highest logit (ties broken by lowest token ID).
    int32_t argmax(const float* logits, int vocab_size) const;

    /// Applies penalties, truncation filters, and temperature scaling, then samples one token ID.
    int32_t sample(const float* logits,
                   int vocab_size,
                   const std::vector<int32_t>& recent_tokens,
                   const SamplingParams& params);

    /// Computes the exact post-filter probability distribution over vocab_size tokens.
    std::vector<float> compute_probs(const float* logits,
                                     int vocab_size,
                                     const std::vector<int32_t>& recent_tokens,
                                     const SamplingParams& params) const;

    /// Samples one token index from a probability vector using this sampler's PRNG.
    int32_t sample_from_probs(const std::vector<float>& probs);

    /// Draws a uniform random value in [0, 1) from this sampler's PRNG.
    float next_uniform();

private:
    struct Candidate {
        int32_t id = -1;
        float logit = 0.0f;
    };

    void compute_filtered_probs(const float* logits,
                                int vocab_size,
                                const std::vector<int32_t>& recent_tokens,
                                const SamplingParams& params,
                                std::vector<Candidate>& out_candidates,
                                std::vector<float>& out_probs) const;

    std::mt19937_64 rng_;
};

} // namespace q4
