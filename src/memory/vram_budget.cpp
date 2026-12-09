#include "memory/vram_budget.h"
#include "core/types.h"

#include <cuda_runtime.h>
#include <windows.h>

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

namespace q4 {
namespace {

constexpr size_t kMiB = 1024ULL * 1024ULL;
constexpr size_t kGiB = 1024ULL * 1024ULL * 1024ULL;
constexpr size_t kMinVramReserveMiB = 256ULL;
constexpr size_t kMinRamReserveMiB = 2048ULL;
constexpr size_t kDefaultAutoRamCapGiB = 10ULL;

size_t align_up_sz(size_t val, size_t align) {
    return (val + align - 1ULL) / align * align;
}

bool starts_with(const std::string& s, const std::string& prefix) {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool is_expert_tensor_name(const std::string& name) {
    return ends_with(name, ".ffn_gate_exps.weight") ||
           ends_with(name, ".ffn_up_exps.weight") ||
           ends_with(name, ".ffn_down_exps.weight");
}

struct TensorFootprint {
    size_t trunk_dense_bytes = 0;
    size_t lm_head_bytes = 0;
    size_t mtp_dense_bytes = 0;
    size_t total_expert_bytes = 0;
    size_t trunk_expert_slot_bytes = 0;
    size_t mtp_expert_slot_bytes = 0;
    size_t trunk_expert_slots = 0;
    size_t mtp_expert_slots = 0;
};

TensorFootprint measure_tensor_footprint(const GGUFReader& r, const Qwen4Config& cfg) {
    TensorFootprint fp;
    const std::string mtp_prefix = "blk." + std::to_string(cfg.n_layers) + ".";

    for (const TensorDesc& t : r.tensors()) {
        const size_t nb = static_cast<size_t>(t.n_bytes);
        if (t.name == "per_layer_token_embd.weight") {
            // 11.52 GB PLE table stays strictly on Tier-3 NVMe (never RAM or VRAM).
            continue;
        }
        if (t.name == "token_embd.weight") {
            // Token embedding rows are read on CPU/NVMe, not pinned in VRAM.
            continue;
        }
        if (starts_with(t.name, "output")) {
            fp.lm_head_bytes += nb;
            continue;
        }
        if (is_expert_tensor_name(t.name)) {
            fp.total_expert_bytes += nb;
            continue;
        }
        if (cfg.has_mtp && starts_with(t.name, mtp_prefix)) {
            fp.mtp_dense_bytes += nb;
            continue;
        }
        fp.trunk_dense_bytes += nb;
    }

    const int total_layers = cfg.n_layers + (cfg.has_mtp ? 1 : 0);
    fp.trunk_expert_slots = static_cast<size_t>(cfg.n_layers) * static_cast<size_t>(cfg.n_expert);
    fp.mtp_expert_slots = cfg.has_mtp ? static_cast<size_t>(cfg.n_expert) : 0ULL;

    size_t max_trunk_raw_slot = 0;
    size_t max_mtp_raw_slot = 0;
    for (int l = 0; l < total_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const TensorDesc* tg = r.find_tensor(p + "ffn_gate_exps.weight");
        const TensorDesc* tu = r.find_tensor(p + "ffn_up_exps.weight");
        const TensorDesc* td = r.find_tensor(p + "ffn_down_exps.weight");
        if (tg != nullptr && tu != nullptr && td != nullptr && cfg.n_expert > 0) {
            const size_t gb = static_cast<size_t>(tg->n_bytes) / static_cast<size_t>(cfg.n_expert);
            const size_t ub = static_cast<size_t>(tu->n_bytes) / static_cast<size_t>(cfg.n_expert);
            const size_t db = static_cast<size_t>(td->n_bytes) / static_cast<size_t>(cfg.n_expert);
            const size_t up_off = align_up_sz(gb, 256ULL);
            const size_t down_off = align_up_sz(up_off + ub, 256ULL);
            const size_t slot_used = down_off + db;
            if (l < cfg.n_layers) {
                max_trunk_raw_slot = std::max(max_trunk_raw_slot, slot_used);
            } else {
                max_mtp_raw_slot = std::max(max_mtp_raw_slot, slot_used);
            }
        }
    }
    fp.trunk_expert_slot_bytes =
        max_trunk_raw_slot > 0 ? align_up_sz(max_trunk_raw_slot, 4096ULL) : 4096ULL;
    fp.mtp_expert_slot_bytes =
        (cfg.has_mtp && max_mtp_raw_slot > 0) ? align_up_sz(max_mtp_raw_slot, 4096ULL) : 0ULL;
    return fp;
}

size_t compute_runtime_vram_bytes(const Qwen4Config& cfg, int ctx, bool mtp_on_gpu) {
    size_t n_attn_trunk = 0;
    size_t n_gdn_trunk = 0;
    for (int l = 0; l < cfg.n_layers; ++l) {
        if (cfg.is_recurrent[l]) {
            ++n_gdn_trunk;
        } else {
            ++n_attn_trunk;
        }
    }

    // Recurrent DeltaNet FP32 state + conv1d histories + PLE conv1d history.
    const size_t ssm_state_bytes =
        n_gdn_trunk * static_cast<size_t>(cfg.ssm_vh) *
        static_cast<size_t>(cfg.ssm_d) * static_cast<size_t>(cfg.ssm_d) * sizeof(float);
    const size_t ssm_conv_hist_steps = static_cast<size_t>(std::max(0, cfg.ssm_conv_k - 1));
    const size_t ssm_qkv_dim =
        2ULL * static_cast<size_t>(cfg.ssm_kh) * static_cast<size_t>(cfg.ssm_d) +
        static_cast<size_t>(cfg.ssm_inner);
    const size_t ssm_conv_bytes = n_gdn_trunk * ssm_conv_hist_steps * ssm_qkv_dim * sizeof(float);

    const size_t ple_conv_steps = static_cast<size_t>(std::max(0, cfg.ple_conv_k - 1)) * 3ULL;
    const size_t ple_conv_bytes =
        ple_conv_steps * static_cast<size_t>(cfg.hc) * static_cast<size_t>(cfg.dim) * sizeof(float);

    // Context-dependent Q8_0 KV cache + QSA sparse indexer raw/pooled keys.
    const size_t kv_layers = n_attn_trunk + ((mtp_on_gpu && cfg.has_mtp) ? 1ULL : 0ULL);
    const size_t ctx_u = static_cast<size_t>(std::max(1, ctx));
    const size_t q8_vec_bytes = row_bytes(GGMLType::Q8_0, cfg.head_dim);
    const size_t kv_bytes =
        kv_layers * ctx_u * 2ULL * static_cast<size_t>(cfg.n_kv_head) * q8_vec_bytes;

    const size_t idx_raw_bytes =
        kv_layers * ctx_u * static_cast<size_t>(cfg.idx_dim) * sizeof(uint16_t);
    const size_t kpool = static_cast<size_t>(std::max(1, cfg.qsa_kpool));
    const size_t pooled_slots = (ctx_u + kpool - 1ULL) / kpool;
    const size_t idx_pool_bytes =
        kv_layers * pooled_slots * static_cast<size_t>(cfg.idx_dim) * sizeof(float);

    // Activation & staging scratch buffers (<= 64 MiB for full-scale Qwen4).
    size_t scratch_bytes = 64ULL * kMiB;
    if (cfg.dim < 1024) {
        const size_t chunk = 32ULL;
        const size_t act =
            chunk * (static_cast<size_t>(cfg.hc) * static_cast<size_t>(cfg.dim) * 4ULL +
                     static_cast<size_t>(cfg.ssm_inner) * 6ULL +
                     static_cast<size_t>(cfg.n_head) * static_cast<size_t>(cfg.head_dim) * 4ULL) *
            sizeof(float);
        const size_t logits = static_cast<size_t>(cfg.vocab_size) * sizeof(float);
        scratch_bytes = std::max<size_t>(1ULL * kMiB, act + logits);
    }

    return ssm_state_bytes + ssm_conv_bytes + ple_conv_bytes +
           kv_bytes + idx_raw_bytes + idx_pool_bytes + scratch_bytes;
}

double bytes_to_mib(size_t bytes) {
    return static_cast<double>(bytes) / static_cast<double>(kMiB);
}

} // namespace

RamPoolSplit compute_ram_pool_split(size_t ram_budget_bytes,
                                    size_t trunk_slot_bytes,
                                    size_t mtp_slot_bytes,
                                    bool has_mtp,
                                    size_t min_mtp_batch) {
    RamPoolSplit res;
    if (trunk_slot_bytes == 0 || ram_budget_bytes < trunk_slot_bytes) {
        return res;
    }
    if (!has_mtp || mtp_slot_bytes == 0) {
        res.trunk_slots = ram_budget_bytes / trunk_slot_bytes;
        res.total_bytes = res.trunk_slots * trunk_slot_bytes;
        return res;
    }

    const size_t mtp_cap_16th = std::min<size_t>(32ULL * mtp_slot_bytes, ram_budget_bytes / 16ULL);
    size_t mtp_slots = mtp_cap_16th / mtp_slot_bytes;

    const size_t safe_batch = std::max<size_t>(1ULL, std::min<size_t>(min_mtp_batch, 8ULL));
    if (mtp_slots < safe_batch &&
        ram_budget_bytes >= safe_batch * mtp_slot_bytes + safe_batch * trunk_slot_bytes) {
        mtp_slots = safe_batch;
    } else if (mtp_slots == 0 && ram_budget_bytes >= mtp_slot_bytes + trunk_slot_bytes) {
        mtp_slots = 1;
    }

    const size_t mtp_bytes = mtp_slots * mtp_slot_bytes;
    const size_t rem_bytes = ram_budget_bytes - mtp_bytes;
    const size_t trunk_slots = rem_bytes / trunk_slot_bytes;
    if (trunk_slots == 0) {
        res.mtp_slots = 0;
        res.trunk_slots = ram_budget_bytes / trunk_slot_bytes;
        res.total_bytes = res.trunk_slots * trunk_slot_bytes;
        return res;
    }

    res.mtp_slots = mtp_slots;
    res.trunk_slots = trunk_slots;
    res.total_bytes = mtp_bytes + trunk_slots * trunk_slot_bytes;
    return res;
}

Status plan_memory_budgets_for_probe(const GGUFReader& r,
                                     const Qwen4Config& cfg,
                                     size_t vram_total,
                                     size_t vram_free,
                                     size_t ram_total,
                                     size_t ram_avail,
                                     int req_ctx,
                                     size_t req_ram_mb,
                                     size_t req_vram_reserve_mb,
                                     bool allow_mtp,
                                     MemoryPlan& out,
                                     bool force_lm_head_cpu) {
    out = MemoryPlan{};
    out.vram_total_bytes = vram_total;
    out.vram_free_bytes = vram_free;
    out.ram_total_bytes = ram_total;
    out.ram_avail_bytes = ram_avail;

    if (cfg.n_layers <= 0 || cfg.n_expert <= 0 || cfg.dim <= 0) {
        return Status::error("Invalid Qwen4Config for memory planning");
    }
    if (req_ctx <= 0) {
        return Status::error("Requested context length must be positive");
    }

    const size_t vram_reserve_bytes = std::max(req_vram_reserve_mb, kMinVramReserveMiB) * kMiB;
    if (vram_free <= vram_reserve_bytes) {
        return Status::error("Insufficient free VRAM after WDDM safety reserve");
    }
    const size_t vram_usable = vram_free - vram_reserve_bytes;

    const size_t ram_reserve_bytes = kMinRamReserveMiB * kMiB;
    if (ram_avail <= ram_reserve_bytes) {
        return Status::error("Insufficient available system RAM after 2048 MiB OS reserve");
    }
    const size_t max_safe_ram = ram_avail - ram_reserve_bytes;

    const TensorFootprint fp = measure_tensor_footprint(r, cfg);
    out.trunk_expert_slot_bytes = fp.trunk_expert_slot_bytes;
    out.mtp_expert_slot_bytes = fp.mtp_expert_slot_bytes;

    size_t target_ram_bytes = 0;
    if (req_ram_mb == 0) {
        target_ram_bytes = std::min(kDefaultAutoRamCapGiB * kGiB, max_safe_ram);
    } else {
        target_ram_bytes = std::min(req_ram_mb * kMiB, max_safe_ram);
    }
    const size_t useful_mtp_slots = std::min<size_t>(32ULL, fp.mtp_expert_slots);
    const size_t max_useful_ram =
        fp.trunk_expert_slots * fp.trunk_expert_slot_bytes +
        useful_mtp_slots * fp.mtp_expert_slot_bytes;
    target_ram_bytes = std::min(target_ram_bytes, max_useful_ram);

    const size_t min_mtp_batch =
        static_cast<size_t>(std::max(1, std::min(cfg.n_expert_used, cfg.n_expert)));
    const RamPoolSplit ram_split = compute_ram_pool_split(
        target_ram_bytes, fp.trunk_expert_slot_bytes, fp.mtp_expert_slot_bytes,
        cfg.has_mtp, min_mtp_batch);
    out.ram_arena_bytes = ram_split.total_bytes;
    out.ram_trunk_expert_slots = ram_split.trunk_slots;
    out.ram_mtp_expert_slots = ram_split.mtp_slots;
    if (out.ram_arena_bytes == 0 || out.ram_trunk_expert_slots == 0) {
        return Status::error("Available RAM after OS reserve is smaller than one trunk expert slot");
    }

    int eff_ctx = req_ctx;
    if (cfg.max_ctx_train > 0) {
        eff_ctx = std::min(eff_ctx, cfg.max_ctx_train);
    }
    eff_ctx = std::max(1, eff_ctx);

    bool mtp_gpu = (cfg.has_mtp && allow_mtp);
    bool lm_gpu = !force_lm_head_cpu;

    auto fixed_for = [&](int ctx, bool use_lm, bool use_mtp) -> size_t {
        return fp.trunk_dense_bytes +
               (use_lm ? fp.lm_head_bytes : 0ULL) +
               (use_mtp ? fp.mtp_dense_bytes : 0ULL) +
               compute_runtime_vram_bytes(cfg, ctx, use_mtp);
    };

    std::vector<std::string> warnings;
    size_t fixed = fixed_for(eff_ctx, lm_gpu, mtp_gpu);

    if (fixed <= vram_usable) {
        const size_t remaining = vram_usable - fixed;
        const size_t cap = fp.trunk_expert_slots * fp.trunk_expert_slot_bytes;
        const size_t raw_hot = std::min(remaining, cap);
        out.vram_hot_expert_bytes =
            (raw_hot / fp.trunk_expert_slot_bytes) * fp.trunk_expert_slot_bytes;
    } else {
        out.vram_hot_expert_bytes = 0;
        warnings.emplace_back("shrunk Tier-1 hot experts to 0 MiB");

        if (mtp_gpu) {
            mtp_gpu = false;
            fixed = fixed_for(eff_ctx, lm_gpu, mtp_gpu);
            warnings.emplace_back("disabled GPU MTP blk.40 residency");
        }

        if (fixed > vram_usable && lm_gpu) {
            lm_gpu = false;
            fixed = fixed_for(eff_ctx, lm_gpu, mtp_gpu);
            warnings.emplace_back("offloaded output LM head from GPU");
        }

        if (fixed > vram_usable) {
            const int min_ctx = std::min(eff_ctx, 512);
            while (fixed > vram_usable && eff_ctx > min_ctx) {
                const int next_ctx = std::max(min_ctx, eff_ctx / 2);
                if (next_ctx == eff_ctx) {
                    break;
                }
                eff_ctx = next_ctx;
                fixed = fixed_for(eff_ctx, lm_gpu, mtp_gpu);
            }
            if (fixed > vram_usable) {
                char err_buf[256];
                std::snprintf(
                    err_buf, sizeof(err_buf),
                    "Insufficient VRAM even at min ctx=%d: need %.1f MiB, usable %.1f MiB "
                    "(free %.1f MiB - reserve %.1f MiB)",
                    eff_ctx, bytes_to_mib(fixed), bytes_to_mib(vram_usable),
                    bytes_to_mib(vram_free), bytes_to_mib(vram_reserve_bytes));
                return Status::error(err_buf);
            }
            warnings.emplace_back("reduced effective_ctx to " + std::to_string(eff_ctx));
        }
    }

    out.vram_fixed_bytes = fixed;
    out.lm_head_on_gpu = lm_gpu;
    out.mtp_dense_on_gpu = mtp_gpu;
    out.effective_ctx = eff_ctx;

    const size_t vram_slots =
        fp.trunk_expert_slot_bytes > 0 ? (out.vram_hot_expert_bytes / fp.trunk_expert_slot_bytes) : 0ULL;
    out.vram_hot_expert_slots = vram_slots;

    char sum_buf[768];
    if (cfg.has_mtp && fp.mtp_expert_slot_bytes > 0) {
        std::snprintf(
            sum_buf, sizeof(sum_buf),
            "VRAM free=%.1f/%.1f MiB (reserve=%.1f MiB): fixed=%.1f MiB, "
            "hot_experts=%.1f MiB (%zu trunk slots @ %.2f MiB), "
            "RAM arena=%.1f MiB (%zu trunk + %zu mtp slots, avail=%.1f MiB), "
            "lm_head=%s, mtp=%s, ctx=%d",
            bytes_to_mib(vram_free), bytes_to_mib(vram_total), bytes_to_mib(vram_reserve_bytes),
            bytes_to_mib(out.vram_fixed_bytes), bytes_to_mib(out.vram_hot_expert_bytes),
            vram_slots, bytes_to_mib(fp.trunk_expert_slot_bytes),
            bytes_to_mib(out.ram_arena_bytes),
            out.ram_trunk_expert_slots, out.ram_mtp_expert_slots, bytes_to_mib(ram_avail),
            out.lm_head_on_gpu ? "GPU" : "CPU",
            out.mtp_dense_on_gpu ? "GPU" : "OFF",
            out.effective_ctx);
    } else {
        std::snprintf(
            sum_buf, sizeof(sum_buf),
            "VRAM free=%.1f/%.1f MiB (reserve=%.1f MiB): fixed=%.1f MiB, "
            "hot_experts=%.1f MiB (%zu slots @ %.2f MiB), "
            "RAM arena=%.1f MiB (%zu slots, avail=%.1f MiB), lm_head=%s, mtp=%s, ctx=%d",
            bytes_to_mib(vram_free), bytes_to_mib(vram_total), bytes_to_mib(vram_reserve_bytes),
            bytes_to_mib(out.vram_fixed_bytes), bytes_to_mib(out.vram_hot_expert_bytes),
            vram_slots, bytes_to_mib(fp.trunk_expert_slot_bytes),
            bytes_to_mib(out.ram_arena_bytes),
            out.ram_trunk_expert_slots, bytes_to_mib(ram_avail),
            out.lm_head_on_gpu ? "GPU" : "CPU",
            out.mtp_dense_on_gpu ? "GPU" : "OFF",
            out.effective_ctx);
    }
    out.summary = sum_buf;
    if (!warnings.empty()) {
        out.summary += " [degraded: ";
        for (size_t i = 0; i < warnings.size(); ++i) {
            if (i > 0) out.summary += "; ";
            out.summary += warnings[i];
        }
        out.summary += "]";
    }

    return Status::ok();
}

Status plan_memory_budgets(const GGUFReader& r,
                           const Qwen4Config& cfg,
                           int req_ctx,
                           size_t req_ram_mb,
                           size_t req_vram_reserve_mb,
                           bool allow_mtp,
                           MemoryPlan& out,
                           bool force_lm_head_cpu) {
    size_t vram_free = 0;
    size_t vram_total = 0;
    const cudaError_t cerr = cudaMemGetInfo(&vram_free, &vram_total);
    if (cerr != cudaSuccess) {
        return Status::error(std::string("cudaMemGetInfo failed: ") + cudaGetErrorString(cerr));
    }

    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms)) {
        return Status::error("GlobalMemoryStatusEx failed with error " +
                             std::to_string(GetLastError()));
    }

    return plan_memory_budgets_for_probe(
        r, cfg,
        vram_total, vram_free,
        static_cast<size_t>(ms.ullTotalPhys),
        static_cast<size_t>(ms.ullAvailPhys),
        req_ctx, req_ram_mb, req_vram_reserve_mb, allow_mtp, out, force_lm_head_cpu);
}

} // namespace q4
