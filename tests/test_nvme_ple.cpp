#include "test_framework.h"
#include "core/types.h"
#include "gguf/gguf_reader.h"
#include "gguf/qwen4_config.h"
#include "kernels/cpu/quant_cpu.h"
#include "memory/nvme_store.h"
#include "memory/ple_cache.h"

#include <windows.h>
#include <psapi.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

struct TempFileGuard {
    std::filesystem::path path;
    explicit TempFileGuard(const std::wstring& filename)
        : path(std::filesystem::temp_directory_path() / filename) {}
    ~TempFileGuard() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

struct AlignedBufferGuard {
    void* ptr = nullptr;
    explicit AlignedBufferGuard(size_t bytes, size_t alignment)
        : ptr(_aligned_malloc(bytes, alignment)) {}
    ~AlignedBufferGuard() {
        if (ptr != nullptr) {
            _aligned_free(ptr);
        }
    }
    AlignedBufferGuard(const AlignedBufferGuard&) = delete;
    AlignedBufferGuard& operator=(const AlignedBufferGuard&) = delete;
};

uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

std::vector<uint8_t> make_pattern_bytes(size_t size, uint64_t seed) {
    std::vector<uint8_t> out(size);
    size_t i = 0;
    uint64_t s = seed;
    while (i < size) {
        s = splitmix64(s);
        const size_t chunk = std::min<size_t>(sizeof(uint64_t), size - i);
        std::memcpy(out.data() + i, &s, chunk);
        i += chunk;
    }
    return out;
}

q4::Qwen4Config make_test_ple_config(uint64_t total_rows) {
    q4::Qwen4Config cfg;
    cfg.ple_ngram = 3;
    cfg.ple_per_gram = 8;
    cfg.ple_dim = 128;
    cfg.ple_eos = 248044;
    cfg.ple_img = 248056;
    cfg.ple_mult[0] = 23703573157769ULL;
    cfg.ple_mult[1] = 20109073645365ULL;
    cfg.ple_mult[2] = 8052911324071ULL;
    const uint64_t per_head = total_rows / 16ULL;
    for (size_t h = 0; h < 16; ++h) {
        cfg.ple_off[h] = h * per_head;
        cfg.ple_voc[h] = per_head;
    }
    cfg.ple_total_rows = total_rows;
    return cfg;
}

void ref_compute_rows(const q4::Qwen4Config& cfg, int32_t tok, const int32_t prev[2], uint32_t out_rows[16]) {
    int64_t w[3] = {static_cast<int64_t>(tok), 0, 0};
    bool cut = false;
    for (int s = 1; s < 3; ++s) {
        const int32_t p = cut ? -1 : prev[s - 1];
        cut = cut || p < 0 || p == cfg.ple_eos;
        w[s] = cut ? static_cast<int64_t>(cfg.ple_eos) : static_cast<int64_t>(p);
    }
    for (int ng = 2; ng <= 3; ++ng) {
        uint64_t mixed = static_cast<uint64_t>(w[0]) * cfg.ple_mult[0];
        for (int j = 1; j < ng; ++j) {
            mixed ^= static_cast<uint64_t>(w[j]) * cfg.ple_mult[j];
        }
        for (int g = 0; g < 8; ++g) {
            const int h = (ng - 2) * 8 + g;
            out_rows[h] = static_cast<uint32_t>(cfg.ple_off[h] + (mixed % cfg.ple_voc[h]));
        }
    }
}

uint16_t f32_to_f16_simple(float val) {
    uint32_t bits = 0;
    std::memcpy(&bits, &val, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    const uint32_t mant = (bits >> 13) & 0x03FFu;
    if (exp <= 0) {
        return static_cast<uint16_t>(sign);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

void write_synthetic_ple_table(const std::filesystem::path& path, uint64_t file_offset, uint64_t num_rows) {
    const size_t rb = q4::row_bytes(q4::GGMLType::Q4_0, 128);
    std::vector<uint8_t> buf(static_cast<size_t>(file_offset) + static_cast<size_t>(num_rows) * rb, 0);
    for (size_t i = 0; i < static_cast<size_t>(file_offset); ++i) {
        buf[i] = static_cast<uint8_t>((i * 7 + 3) & 0xFF);
    }
    for (uint64_t r = 0; r < num_rows; ++r) {
        uint8_t* row_ptr = buf.data() + static_cast<size_t>(file_offset) + static_cast<size_t>(r) * rb;
        for (int b = 0; b < 4; ++b) {
            q4::BlockQ4_0 blk{};
            const float d = 0.03125f * static_cast<float>(1 + ((r + static_cast<uint64_t>(b)) % 17));
            blk.d = f32_to_f16_simple(d);
            const uint64_t s = splitmix64(r * 13ULL + static_cast<uint64_t>(b));
            for (int k = 0; k < 16; ++k) {
                blk.qs[k] = static_cast<uint8_t>((s >> ((k % 8) * 8)) & 0xFFu);
            }
            std::memcpy(row_ptr + static_cast<size_t>(b) * sizeof(q4::BlockQ4_0), &blk, sizeof(blk));
        }
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
}

} // namespace

Q4_TEST(nvme_store_unaligned_sync_and_batch_parity) {
    TempFileGuard tf(L"q4_t6_nvme_pattern.bin");
    constexpr size_t kFileSize = 600123; // Deliberately non-4K-multiple to test EOF partial sector
    const std::vector<uint8_t> expected = make_pattern_bytes(kFileSize, 0x123456789ABCDEF0ULL);
    {
        std::ofstream f(tf.path, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(expected.data()), static_cast<std::streamsize>(expected.size()));
    }

    // Missing file error check
    {
        q4::NvmeStore bad;
        Q4_EXPECT_TRUE(!bad.open(tf.path.wstring() + L".missing", true).is_ok());
        Q4_EXPECT_TRUE(!bad.is_open());
    }

    q4::NvmeStore store;
    Q4_EXPECT_TRUE(store.open(tf.path.wstring(), true).is_ok());
    Q4_EXPECT_TRUE(store.is_open());
    Q4_EXPECT_EQ(store.file_size(), static_cast<uint64_t>(kFileSize));
    Q4_EXPECT_TRUE(store.sector_size() >= 512u);
    Q4_EXPECT_EQ(store.sector_size() & (store.sector_size() - 1u), size_t{0});

    // Edge cases & invalid reads
    Q4_EXPECT_TRUE(store.read_sync(0, 0, nullptr).is_ok());
    Q4_EXPECT_TRUE(!store.read_sync(0, 16, nullptr).is_ok());
    {
        uint8_t tmp[64]{};
        Q4_EXPECT_TRUE(!store.read_sync(kFileSize, 1, tmp).is_ok());
        Q4_EXPECT_TRUE(!store.read_sync(kFileSize - 10, 11, tmp).is_ok());
    }

    // Unaligned read_sync cases (plan + EOF partial sector + aligned fast path)
    struct Slice { uint64_t off; size_t sz; };
    const Slice sync_cases[] = {
        {73, 72},
        {4095, 500000},
        {0, 1},
        {4096, 4096},
        {kFileSize - 100, 100},
        {kFileSize - 1, 1},
    };
    for (const auto& sc : sync_cases) {
        std::vector<uint8_t> got(sc.sz, 0);
        Q4_EXPECT_TRUE(store.read_sync(sc.off, sc.sz, got.data()).is_ok());
        Q4_EXPECT_EQ(std::memcmp(got.data(), expected.data() + sc.off, sc.sz), 0);
    }

    // Aligned direct-DMA destination read
    {
        const size_t align = store.sector_size();
        AlignedBufferGuard aligned_dst(align * 2, align);
        Q4_EXPECT_TRUE(aligned_dst.ptr != nullptr);
        Q4_EXPECT_TRUE(store.read_sync(align, align * 2, aligned_dst.ptr).is_ok());
        Q4_EXPECT_EQ(std::memcmp(aligned_dst.ptr, expected.data() + align, align * 2), 0);
    }

    // read_batch with 100 concurrent requests (>64 WaitForMultipleObjects cap)
    {
        constexpr int kBatchN = 100;
        std::vector<std::vector<uint8_t>> bufs(kBatchN);
        std::vector<q4::IoRequest> reqs(kBatchN);
        uint64_t rng = 42;
        for (int i = 0; i < kBatchN; ++i) {
            rng = splitmix64(rng);
            size_t sz = 0;
            uint64_t off = 0;
            if (i == kBatchN - 1) {
                off = kFileSize - 77;
                sz = 77;
            } else {
                sz = 1 + static_cast<size_t>(rng % 8192ULL);
                off = (rng >> 16) % (kFileSize - sz);
            }
            bufs[static_cast<size_t>(i)].assign(sz, 0);
            reqs[static_cast<size_t>(i)] = {off, sz, bufs[static_cast<size_t>(i)].data()};
        }
        Q4_EXPECT_TRUE(store.read_batch(reqs).is_ok());
        for (int i = 0; i < kBatchN; ++i) {
            const auto& r = reqs[static_cast<size_t>(i)];
            Q4_EXPECT_EQ(std::memcmp(bufs[static_cast<size_t>(i)].data(), expected.data() + r.offset, r.size), 0);
        }
    }

    // Multi-threaded concurrent read_sync + read_batch on shared NvmeStore
    {
        std::vector<std::thread> workers;
        std::atomic<int> err_count{0};
        for (int tid = 0; tid < 4; ++tid) {
            workers.emplace_back([&, tid]() {
                uint64_t s = static_cast<uint64_t>(tid + 1) * 99991ULL;
                for (int iter = 0; iter < 32; ++iter) {
                    s = splitmix64(s);
                    std::vector<std::vector<uint8_t>> bufs(16);
                    std::vector<q4::IoRequest> reqs(16);
                    for (int j = 0; j < 16; ++j) {
                        s = splitmix64(s);
                        const size_t sz = 72 + static_cast<size_t>(s % 1024ULL);
                        const uint64_t off = (s >> 12) % (kFileSize - sz);
                        bufs[static_cast<size_t>(j)].resize(sz);
                        reqs[static_cast<size_t>(j)] = {off, sz, bufs[static_cast<size_t>(j)].data()};
                    }
                    if (!store.read_batch(reqs).is_ok()) {
                        ++err_count;
                        return;
                    }
                    for (int j = 0; j < 16; ++j) {
                        if (std::memcmp(bufs[static_cast<size_t>(j)].data(),
                                        expected.data() + reqs[static_cast<size_t>(j)].offset,
                                        reqs[static_cast<size_t>(j)].size) != 0) {
                            ++err_count;
                            return;
                        }
                    }
                }
            });
        }
        for (auto& w : workers) w.join();
        Q4_EXPECT_EQ(err_count.load(), 0);
    }

    // Move semantics & close
    {
        q4::NvmeStore moved(std::move(store));
        Q4_EXPECT_TRUE(!store.is_open());
        Q4_EXPECT_TRUE(moved.is_open());
        uint8_t slice[72]{};
        Q4_EXPECT_TRUE(moved.read_sync(73, 72, slice).is_ok());
        Q4_EXPECT_EQ(std::memcmp(slice, expected.data() + 73, 72), 0);
        moved.close();
        Q4_EXPECT_TRUE(!moved.is_open());
        Q4_EXPECT_TRUE(!moved.read_sync(73, 72, slice).is_ok());
    }

    // Buffered fallback mode (unbuffered = false)
    {
        q4::NvmeStore buf_store;
        Q4_EXPECT_TRUE(buf_store.open(tf.path.wstring(), false).is_ok());
        std::vector<uint8_t> got(1234, 0);
        Q4_EXPECT_TRUE(buf_store.read_sync(9876, 1234, got.data()).is_ok());
        Q4_EXPECT_EQ(std::memcmp(got.data(), expected.data() + 9876, 1234), 0);
    }
}

Q4_TEST(ple_compute_rows_exact_hash_and_eos_cut) {
    TempFileGuard tf(L"q4_t6_ple_hash.bin");
    constexpr uint64_t kRows = 80000;
    write_synthetic_ple_table(tf.path, 0, kRows);

    q4::NvmeStore store;
    Q4_EXPECT_TRUE(store.open(tf.path.wstring(), true).is_ok());

    q4::Qwen4Config cfg = make_test_ple_config(kRows);
    q4::PleCache ple;
    Q4_EXPECT_TRUE(ple.init(&store, cfg, 0, 1).is_ok());

    const int32_t eos = cfg.ple_eos;
    struct HashCase {
        int32_t tok;
        int32_t prev[2];
    };
    const HashCase cases[] = {
        {100, {-1, -1}},
        {200, {100, -1}},
        {300, {200, 100}},
        {300, {eos, 100}},
        {300, {200, eos}},
        {eos, {200, 100}},
        {400, {eos, 200}},
    };

    for (const auto& c : cases) {
        uint32_t got[16]{};
        uint32_t expected[16]{};
        ple.compute_rows(c.tok, c.prev, got);
        ref_compute_rows(cfg, c.tok, c.prev, expected);
        for (int h = 0; h < 16; ++h) {
            Q4_EXPECT_EQ(got[h], expected[h]);
            Q4_EXPECT_TRUE(got[h] >= cfg.ple_off[h] && got[h] < cfg.ple_off[h] + cfg.ple_voc[h]);
        }
    }

    // Verify EOS cut means {300, {eos, 100}} equals {300, {-1, -1}} and {300, {eos, eos}}
    uint32_t r_eos_cut[16]{};
    uint32_t r_bos[16]{};
    const int32_t p_eos_cut[2] = {eos, 100};
    const int32_t p_bos[2] = {-1, -1};
    ple.compute_rows(300, p_eos_cut, r_eos_cut);
    ple.compute_rows(300, p_bos, r_bos);
    for (int h = 0; h < 16; ++h) {
        Q4_EXPECT_EQ(r_eos_cut[h], r_bos[h]);
    }
}

Q4_TEST(ple_cache_gather_dequant_dedup_lru_and_cap) {
    TempFileGuard tf(L"q4_t6_ple_table.bin");
    constexpr uint64_t kFileOff = 123;
    constexpr uint64_t kRows = 80000;
    write_synthetic_ple_table(tf.path, kFileOff, kRows);

    std::vector<uint8_t> raw_file;
    {
        std::ifstream f(tf.path, std::ios::binary | std::ios::ate);
        const size_t sz = static_cast<size_t>(f.tellg());
        f.seekg(0);
        raw_file.resize(sz);
        f.read(reinterpret_cast<char*>(raw_file.data()), static_cast<std::streamsize>(sz));
    }

    q4::NvmeStore store;
    Q4_EXPECT_TRUE(store.open(tf.path.wstring(), true).is_ok());
    const q4::Qwen4Config cfg = make_test_ple_config(kRows);

    // 1. Batch vs streaming parity + dequant exactness + cache hit on 2nd pass
    {
        q4::PleCache ple;
        Q4_EXPECT_TRUE(ple.init(&store, cfg, kFileOff, 2).is_ok());

        const int32_t toks[3] = {10, 20, 30};
        int32_t prev_batch[2] = {-1, -1};
        std::vector<float> pe_batch(3 * 2048, 0.0f);
        Q4_EXPECT_TRUE(ple.gather_tokens(toks, 3, prev_batch, pe_batch.data()).is_ok());
        Q4_EXPECT_EQ(prev_batch[0], 30);
        Q4_EXPECT_EQ(prev_batch[1], 20);
        Q4_EXPECT_EQ(ple.cache_misses() + ple.cache_hits(), 48ULL);
        const uint64_t misses_after_first = ple.cache_misses();
        Q4_EXPECT_TRUE(misses_after_first > 0ULL);

        // Verify exact match with manual compute_rows + q4::cpu::dequant_row
        std::vector<float> pe_ref(3 * 2048, 0.0f);
        int32_t p[2] = {-1, -1};
        for (int t = 0; t < 3; ++t) {
            uint32_t rows[16]{};
            ref_compute_rows(cfg, toks[t], p, rows);
            for (int h = 0; h < 16; ++h) {
                const uint8_t* row_src = raw_file.data() + kFileOff + static_cast<size_t>(rows[h]) * 72;
                q4::cpu::dequant_row(q4::GGMLType::Q4_0, row_src, &pe_ref[static_cast<size_t>(t) * 2048 + static_cast<size_t>(h) * 128], 128);
            }
            p[1] = p[0];
            p[0] = toks[t];
        }
        for (size_t i = 0; i < pe_batch.size(); ++i) {
            Q4_EXPECT_NEAR(pe_batch[i], pe_ref[i], 1e-6f);
        }

        // Second pass token-by-token: must produce identical output & 0 new misses
        int32_t prev_stream[2] = {-1, -1};
        std::vector<float> pe_stream(3 * 2048, 0.0f);
        for (int t = 0; t < 3; ++t) {
            Q4_EXPECT_TRUE(ple.gather_tokens(&toks[t], 1, prev_stream, &pe_stream[static_cast<size_t>(t) * 2048]).is_ok());
        }
        Q4_EXPECT_EQ(prev_stream[0], 30);
        Q4_EXPECT_EQ(prev_stream[1], 20);
        Q4_EXPECT_EQ(ple.cache_misses(), misses_after_first);
        Q4_EXPECT_EQ(ple.cache_hits(), (48ULL - misses_after_first) + 48ULL);
        for (size_t i = 0; i < pe_stream.size(); ++i) {
            Q4_EXPECT_NEAR(pe_stream[i], pe_batch[i], 1e-6f);
        }

        ple.clear_stats();
        Q4_EXPECT_EQ(ple.cache_hits(), 0ULL);
        Q4_EXPECT_EQ(ple.cache_misses(), 0ULL);
    }

    // 2. In-batch deduplication test
    {
        q4::PleCache ple;
        Q4_EXPECT_TRUE(ple.init(&store, cfg, kFileOff, 2).is_ok());
        const int32_t eos = cfg.ple_eos;
        const int32_t toks[5] = {50, eos, 50, eos, 50};
        int32_t prev[2] = {eos, -1};
        std::vector<float> pe(5 * 2048, 0.0f);
        Q4_EXPECT_TRUE(ple.gather_tokens(toks, 5, prev, pe.data()).is_ok());
        // Token 50 after eos repeats 3x -> 16 unique rows; eos after 50 repeats 2x -> 16 unique rows
        Q4_EXPECT_EQ(ple.cache_misses(), 32ULL);
        Q4_EXPECT_EQ(ple.cache_hits(), 48ULL);
    }

    // 3. LRU eviction & strict 1 MB byte cap
    {
        q4::PleCache ple;
        Q4_EXPECT_TRUE(ple.init(&store, cfg, kFileOff, 1).is_ok());
        Q4_EXPECT_TRUE(ple.cache_bytes_used() <= 1ULL * 1024 * 1024);

        // Stream 1200 tokens (1200 * 16 = 19,200 lookups across 80k rows > ~10,426 slots in 1 MB)
        std::vector<float> pe(2048, 0.0f);
        for (int32_t t = 0; t < 1200; ++t) {
            // Cut every token with EOS prefix via prev={eos,-1} so each token's row set is distinct & repeatable
            int32_t p_local[2] = {cfg.ple_eos, -1};
            Q4_EXPECT_TRUE(ple.gather_tokens(&t, 1, p_local, pe.data()).is_ok());
        }
        Q4_EXPECT_TRUE(ple.cache_bytes_used() <= 1ULL * 1024 * 1024);
        Q4_EXPECT_EQ(ple.cache_size_slots(), ple.cache_capacity_slots());

        // Most recent token (1199) must still be cached (0 misses), while oldest (0) was evicted (>0 misses)
        ple.clear_stats();
        {
            int32_t t_recent = 1199;
            int32_t p_local[2] = {cfg.ple_eos, -1};
            Q4_EXPECT_TRUE(ple.gather_tokens(&t_recent, 1, p_local, pe.data()).is_ok());
            Q4_EXPECT_EQ(ple.cache_misses(), 0ULL);
            Q4_EXPECT_EQ(ple.cache_hits(), 16ULL);
        }
        ple.clear_stats();
        {
            int32_t t_oldest = 0;
            int32_t p_local[2] = {cfg.ple_eos, -1};
            Q4_EXPECT_TRUE(ple.gather_tokens(&t_oldest, 1, p_local, pe.data()).is_ok());
            Q4_EXPECT_TRUE(ple.cache_misses() > 0ULL);
        }
    }

    // 4. Zero-MB uncached mode
    {
        q4::PleCache ple;
        Q4_EXPECT_TRUE(ple.init(&store, cfg, kFileOff, 0).is_ok());
        Q4_EXPECT_EQ(ple.cache_bytes_used(), size_t{0});
        const int32_t tok = 7;
        int32_t prev1[2] = {-1, -1};
        int32_t prev2[2] = {-1, -1};
        std::vector<float> pe1(2048, 0.0f), pe2(2048, 0.0f);
        Q4_EXPECT_TRUE(ple.gather_tokens(&tok, 1, prev1, pe1.data()).is_ok());
        Q4_EXPECT_TRUE(ple.gather_tokens(&tok, 1, prev2, pe2.data()).is_ok());
        Q4_EXPECT_EQ(ple.cache_misses(), 32ULL);
        Q4_EXPECT_EQ(ple.cache_hits(), 0ULL);
    }
}

Q4_TEST(ple_live_ad_iq3_s_if_present) {
    const std::wstring model_path = q4test::find_model_file(L"Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf");
    if (model_path.empty() || !std::filesystem::exists(model_path)) {
        std::printf("  [SKIP] Live GGUF not found\n");
        return;
    }

    q4::GGUFReader reader;
    Q4_EXPECT_TRUE(reader.open(model_path).is_ok());
    q4::Qwen4Config cfg;
    Q4_EXPECT_TRUE(q4::parse_qwen4_config(reader, cfg).is_ok());
    const q4::TensorDesc* ple_tensor = reader.find_tensor("per_layer_token_embd.weight");
    Q4_EXPECT_TRUE(ple_tensor != nullptr);

    q4::NvmeStore store;
    Q4_EXPECT_TRUE(store.open(model_path, true).is_ok());

    q4::PleCache ple;
    Q4_EXPECT_TRUE(ple.init(&store, cfg, ple_tensor->file_offset, 64).is_ok());

    const int32_t toks[4] = {9707, 11, 1879, 0};
    int32_t prev[2] = {-1, -1};
    std::vector<float> pe(4 * 2048, 0.0f);
    Q4_EXPECT_TRUE(ple.gather_tokens(toks, 4, prev, pe.data()).is_ok());
    Q4_EXPECT_EQ(prev[0], 0);
    Q4_EXPECT_EQ(prev[1], 1879);

    for (int t = 0; t < 4; ++t) {
        double sq_sum = 0.0;
        for (int i = 0; i < 2048; ++i) {
            const float v = pe[static_cast<size_t>(t) * 2048 + static_cast<size_t>(i)];
            Q4_EXPECT_TRUE(std::isfinite(v));
            sq_sum += static_cast<double>(v) * static_cast<double>(v);
        }
        Q4_EXPECT_TRUE(sq_sum > 0.0);
    }

    // Cross-check token 0 against direct std::ifstream read + dequant_row
    uint32_t rows0[16]{};
    const int32_t p0[2] = {-1, -1};
    ple.compute_rows(toks[0], p0, rows0);
    std::ifstream ifs(model_path, std::ios::binary);
    Q4_EXPECT_TRUE(ifs.good());
    for (int h = 0; h < 16; ++h) {
        uint8_t row_bytes[72]{};
        const uint64_t off = ple_tensor->file_offset + static_cast<uint64_t>(rows0[h]) * 72ULL;
        ifs.seekg(static_cast<std::streamoff>(off));
        ifs.read(reinterpret_cast<char*>(row_bytes), 72);
        Q4_EXPECT_TRUE(ifs.good());
        float expected[128]{};
        q4::cpu::dequant_row(q4::GGMLType::Q4_0, row_bytes, expected, 128);
        for (int i = 0; i < 128; ++i) {
            Q4_EXPECT_NEAR(pe[static_cast<size_t>(h) * 128 + static_cast<size_t>(i)], expected[i], 1e-6f);
        }
    }

    // Re-gather token 0 from {-1, -1}: must be 16 cache hits, 0 new misses
    const uint64_t misses_before = ple.cache_misses();
    const uint64_t hits_before = ple.cache_hits();
    int32_t p_reset[2] = {-1, -1};
    std::vector<float> pe0_again(2048, 0.0f);
    Q4_EXPECT_TRUE(ple.gather_tokens(&toks[0], 1, p_reset, pe0_again.data()).is_ok());
    Q4_EXPECT_EQ(ple.cache_misses(), misses_before);
    Q4_EXPECT_EQ(ple.cache_hits(), hits_before + 16ULL);

    // Process RAM check (< 150 MB ensures the 11.52 GB PLE table was never loaded/mapped)
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc))) {
        Q4_EXPECT_TRUE(pmc.WorkingSetSize < 150ULL * 1024ULL * 1024ULL);
        Q4_EXPECT_TRUE(pmc.PrivateUsage < 150ULL * 1024ULL * 1024ULL);
    }
}

int main() { return q4test::run_all(); }
