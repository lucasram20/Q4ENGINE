#include "model/sampler.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>

namespace q4 {
namespace {

float apply_token_penalties(float logit, const SamplingParams& params) {
    if (params.repeat_penalty > 0.0f && params.repeat_penalty != 1.0f) {
        logit = (logit <= 0.0f) ? (logit * params.repeat_penalty)
                                : (logit / params.repeat_penalty);
    }
    if (params.presence_penalty != 0.0f) {
        logit -= params.presence_penalty;
    }
    return logit;
}

void build_penalized_logits(const float* logits,
                            int vocab_size,
                            const std::vector<int32_t>& recent_tokens,
                            const SamplingParams& params,
                            std::vector<float>& out_logits) {
    out_logits.assign(logits, logits + vocab_size);
    if (recent_tokens.size() <= 1024) {
        std::vector<int32_t> unique_recent;
        unique_recent.reserve(recent_tokens.size());
        for (int32_t tok : recent_tokens) {
            if (tok >= 0 && tok < vocab_size) {
                unique_recent.push_back(tok);
            }
        }
        std::sort(unique_recent.begin(), unique_recent.end());
        unique_recent.erase(std::unique(unique_recent.begin(), unique_recent.end()),
                            unique_recent.end());
        for (int32_t tok : unique_recent) {
            out_logits[static_cast<size_t>(tok)] =
                apply_token_penalties(out_logits[static_cast<size_t>(tok)], params);
        }
        return;
    }

    std::vector<uint8_t> seen(static_cast<size_t>(vocab_size), 0);
    for (int32_t tok : recent_tokens) {
        if (tok >= 0 && tok < vocab_size) {
            const size_t idx = static_cast<size_t>(tok);
            if (seen[idx] == 0) {
                seen[idx] = 1;
                out_logits[idx] = apply_token_penalties(out_logits[idx], params);
            }
        }
    }
}

bool candidate_better(const int32_t id_a, const float logit_a,
                      const int32_t id_b, const float logit_b) {
    const bool nan_a = std::isnan(logit_a);
    const bool nan_b = std::isnan(logit_b);
    if (nan_a != nan_b) {
        return !nan_a;
    }
    if (logit_a != logit_b) {
        return logit_a > logit_b;
    }
    return id_a < id_b;
}

} // namespace

Sampler::Sampler(uint64_t seed) : rng_(seed) {}

void Sampler::reseed(uint64_t seed) {
    rng_.seed(seed);
}

int32_t Sampler::argmax(const float* logits, int vocab_size) const {
    if (logits == nullptr || vocab_size <= 0) {
        return -1;
    }
    int32_t best_id = 0;
    float best_val = logits[0];
    for (int32_t i = 1; i < vocab_size; ++i) {
        const float v = logits[i];
        if (candidate_better(i, v, best_id, best_val)) {
            best_id = i;
            best_val = v;
        }
    }
    return best_id;
}

void Sampler::compute_filtered_probs(const float* logits,
                                     int vocab_size,
                                     const std::vector<int32_t>& recent_tokens,
                                     const SamplingParams& params,
                                     std::vector<Candidate>& out_candidates,
                                     std::vector<float>& out_probs) const {
    out_candidates.clear();
    out_probs.clear();
    if (logits == nullptr || vocab_size <= 0) {
        return;
    }

    const bool has_repeat = (params.repeat_penalty > 0.0f && params.repeat_penalty != 1.0f);
    const bool has_presence = (params.presence_penalty != 0.0f);
    const bool has_penalties = (has_repeat || has_presence) && !recent_tokens.empty();

    std::vector<float> penalized;
    const float* eff_logits = logits;
    if (has_penalties) {
        build_penalized_logits(logits, vocab_size, recent_tokens, params, penalized);
        eff_logits = penalized.data();
    }

    if (params.temp <= 0.0f || params.top_k == 1) {
        const int32_t best_id = argmax(eff_logits, vocab_size);
        out_candidates.push_back({best_id, eff_logits[best_id]});
        out_probs.push_back(1.0f);
        return;
    }

    auto heap_cmp = [](const Candidate& a, const Candidate& b) {
        return candidate_better(a.id, a.logit, b.id, b.logit);
    };

    const int eff_top_k = (params.top_k > 0 && params.top_k < vocab_size)
                            ? params.top_k
                            : vocab_size;

    if (eff_top_k < vocab_size) {
        out_candidates.reserve(static_cast<size_t>(eff_top_k));
        for (int32_t i = 0; i < vocab_size; ++i) {
            const float l = eff_logits[i];
            if (!std::isfinite(l)) {
                continue;
            }
            const Candidate cand{i, l};
            if (static_cast<int>(out_candidates.size()) < eff_top_k) {
                out_candidates.push_back(cand);
                if (static_cast<int>(out_candidates.size()) == eff_top_k) {
                    std::make_heap(out_candidates.begin(), out_candidates.end(), heap_cmp);
                }
            } else if (heap_cmp(cand, out_candidates.front())) {
                std::pop_heap(out_candidates.begin(), out_candidates.end(), heap_cmp);
                out_candidates.back() = cand;
                std::push_heap(out_candidates.begin(), out_candidates.end(), heap_cmp);
            }
        }
        if (static_cast<int>(out_candidates.size()) == eff_top_k) {
            std::sort_heap(out_candidates.begin(), out_candidates.end(), heap_cmp);
        } else {
            std::sort(out_candidates.begin(), out_candidates.end(), heap_cmp);
        }
    } else {
        out_candidates.reserve(static_cast<size_t>(vocab_size));
        for (int32_t i = 0; i < vocab_size; ++i) {
            const float l = eff_logits[i];
            if (std::isfinite(l)) {
                out_candidates.push_back({i, l});
            }
        }
        std::sort(out_candidates.begin(), out_candidates.end(), heap_cmp);
    }

    if (out_candidates.empty()) {
        const int32_t best_id = argmax(eff_logits, vocab_size);
        out_candidates.push_back({best_id, 0.0f});
        out_probs.push_back(1.0f);
        return;
    }

    // Apply nucleus top-p and min-p over the unscaled sorted candidates (standard llama.cpp order).
    if ((params.top_p < 1.0f && out_candidates.size() > 1) ||
        (params.min_p > 0.0f && out_candidates.size() > 1)) {
        const float max_l = out_candidates[0].logit;
        const size_t n = out_candidates.size();
        std::vector<double> raw_exp(n);
        double sum_exp = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double e = std::exp(static_cast<double>(out_candidates[i].logit - max_l));
            raw_exp[i] = e;
            sum_exp += e;
        }
        const double inv_sum = (sum_exp > 0.0) ? (1.0 / sum_exp) : 0.0;

        size_t keep = n;
        if (params.top_p < 1.0f) {
            double cum = 0.0;
            keep = 0;
            for (size_t i = 0; i < n; ++i) {
                cum += raw_exp[i] * inv_sum;
                keep = i + 1;
                if (cum >= static_cast<double>(params.top_p)) {
                    break;
                }
            }
            if (keep == 0) {
                keep = 1;
            }
        }

        if (params.min_p > 0.0f && keep > 1) {
            const double thresh = static_cast<double>(params.min_p);
            size_t min_p_keep = 1;
            for (size_t i = 1; i < keep; ++i) {
                // raw_exp[0] == exp(0) == 1.0, so p_i / p_max == raw_exp[i].
                if (raw_exp[i] >= thresh) {
                    min_p_keep = i + 1;
                } else {
                    break;
                }
            }
            keep = min_p_keep;
        }
        out_candidates.resize(keep);
    }

    const size_t n_keep = out_candidates.size();
    const float max_l = out_candidates[0].logit;
    const double inv_temp = 1.0 / static_cast<double>(params.temp);

    out_probs.resize(n_keep);
    double sum_scaled = 0.0;
    for (size_t i = 0; i < n_keep; ++i) {
        const double e = std::exp(static_cast<double>(out_candidates[i].logit - max_l) * inv_temp);
        out_probs[i] = static_cast<float>(e);
        sum_scaled += e;
    }

    if (sum_scaled > 0.0 && std::isfinite(sum_scaled)) {
        const float inv_norm = static_cast<float>(1.0 / sum_scaled);
        for (size_t i = 0; i < n_keep; ++i) {
            out_probs[i] *= inv_norm;
        }
    } else {
        out_candidates.resize(1);
        out_probs.assign(1, 1.0f);
    }
}

int32_t Sampler::sample(const float* logits,
                        int vocab_size,
                        const std::vector<int32_t>& recent_tokens,
                        const SamplingParams& params) {
    if (logits == nullptr || vocab_size <= 0) {
        return -1;
    }

    const bool has_repeat = (params.repeat_penalty > 0.0f && params.repeat_penalty != 1.0f);
    const bool has_presence = (params.presence_penalty != 0.0f);
    const bool has_penalties = (has_repeat || has_presence) && !recent_tokens.empty();

    if (params.temp <= 0.0f && !has_penalties) {
        return argmax(logits, vocab_size);
    }

    std::vector<Candidate> candidates;
    std::vector<float> probs;
    compute_filtered_probs(logits, vocab_size, recent_tokens, params, candidates, probs);
    if (candidates.empty()) {
        return -1;
    }
    if (candidates.size() == 1) {
        return candidates[0].id;
    }

    const float u = next_uniform();
    double cdf = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        cdf += static_cast<double>(probs[i]);
        if (static_cast<double>(u) < cdf) {
            return candidates[i].id;
        }
    }
    return candidates.back().id;
}

std::vector<float> Sampler::compute_probs(const float* logits,
                                          int vocab_size,
                                          const std::vector<int32_t>& recent_tokens,
                                          const SamplingParams& params) const {
    if (logits == nullptr || vocab_size <= 0) {
        return {};
    }
    std::vector<float> full_probs(static_cast<size_t>(vocab_size), 0.0f);
    std::vector<Candidate> candidates;
    std::vector<float> sparse_probs;
    compute_filtered_probs(logits, vocab_size, recent_tokens, params, candidates, sparse_probs);
    for (size_t i = 0; i < candidates.size(); ++i) {
        const int32_t id = candidates[i].id;
        if (id >= 0 && id < vocab_size) {
            full_probs[static_cast<size_t>(id)] = sparse_probs[i];
        }
    }
    return full_probs;
}

int32_t Sampler::sample_from_probs(const std::vector<float>& probs) {
    if (probs.empty()) {
        return -1;
    }
    double total = 0.0;
    for (float p : probs) {
        if (p > 0.0f && std::isfinite(p)) {
            total += static_cast<double>(p);
        }
    }
    if (total <= 0.0) {
        return argmax(probs.data(), static_cast<int>(probs.size()));
    }

    const double target = static_cast<double>(next_uniform()) * total;
    double cdf = 0.0;
    int32_t last_nonzero = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
        const float p = probs[i];
        if (p > 0.0f && std::isfinite(p)) {
            last_nonzero = static_cast<int32_t>(i);
            cdf += static_cast<double>(p);
            if (target < cdf) {
                return static_cast<int32_t>(i);
            }
        }
    }
    return last_nonzero;
}

float Sampler::next_uniform() {
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    const float u = dist(rng_);
    return (u < 1.0f) ? u : std::nextafter(1.0f, 0.0f);
}

} // namespace q4
