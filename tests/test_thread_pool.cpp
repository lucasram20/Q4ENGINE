#include "test_framework.h"
#include "core/profiler.h"
#include "core/thread_pool.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

Q4_TEST(parallel_for_sums_exact) {
    q4::ThreadPool pool(8);
    Q4_EXPECT_EQ(pool.size(), 8);

    std::vector<int> out(1024, 0);
    std::atomic<bool> bad_tid{false};
    pool.parallel_for(1024, [&](int i, int tid) {
        if (tid < 0 || tid >= pool.size()) {
            bad_tid.store(true, std::memory_order_relaxed);
        }
        out[static_cast<size_t>(i)] = i * 3 + 1;
    });
    Q4_EXPECT_TRUE(!bad_tid.load());

    long long sum = 0;
    for (int i = 0; i < 1024; ++i) {
        Q4_EXPECT_EQ(out[static_cast<size_t>(i)], i * 3 + 1);
        sum += out[static_cast<size_t>(i)];
    }
    Q4_EXPECT_EQ(sum, 1024LL * (1 + 3070) / 2);
}

Q4_TEST(thread_pool_edge_cases) {
    // Immediate destruction without work
    {
        q4::ThreadPool empty_pool(4);
        Q4_EXPECT_EQ(empty_pool.size(), 4);
    }

    // Clamping invalid thread count
    {
        q4::ThreadPool clamped(0);
        Q4_EXPECT_EQ(clamped.size(), 1);
        int val = 0;
        clamped.parallel_for(5, [&](int i, int tid) {
            Q4_EXPECT_EQ(tid, 0);
            val += i + 1;
        });
        Q4_EXPECT_EQ(val, 15);
    }

    // 0 tasks and negative tasks
    q4::ThreadPool pool(4);
    std::atomic<int> calls{0};
    pool.parallel_for(0, [&](int, int) { calls.fetch_add(1, std::memory_order_relaxed); });
    pool.parallel_for(-7, [&](int, int) { calls.fetch_add(1, std::memory_order_relaxed); });
    Q4_EXPECT_EQ(calls.load(), 0);

    // Empty std::function
    std::function<void(int, int)> empty_fn;
    pool.parallel_for(16, empty_fn);

    // 1 task runs on caller (worker_id == 0)
    int observed_idx = -1;
    int observed_tid = -1;
    pool.parallel_for(1, [&](int idx, int tid) {
        observed_idx = idx;
        observed_tid = tid;
    });
    Q4_EXPECT_EQ(observed_idx, 0);
    Q4_EXPECT_EQ(observed_tid, 0);

    // 1 thread runs all tasks sequentially on worker_id == 0
    q4::ThreadPool single(1);
    Q4_EXPECT_EQ(single.size(), 1);
    std::vector<int> seq(32, 0);
    single.parallel_for(32, [&](int idx, int tid) {
        Q4_EXPECT_EQ(tid, 0);
        seq[static_cast<size_t>(idx)] = idx + 10;
    });
    for (int i = 0; i < 32; ++i) {
        Q4_EXPECT_EQ(seq[static_cast<size_t>(i)], i + 10);
    }
}

Q4_TEST(thread_pool_repeated_rounds_spin_and_park) {
    q4::ThreadPool pool(8);
    const int kTaskCounts[] = {0, 1, 2, 3, 7, 8, 9, 31, 64, 256};

    // Tight spin-friendly burst of 400 rounds
    std::atomic<bool> bad_tid{false};
    for (int round = 0; round < 400; ++round) {
        const int n = kTaskCounts[round % (sizeof(kTaskCounts) / sizeof(kTaskCounts[0]))];
        std::vector<int> hits(static_cast<size_t>(n), 0);
        pool.parallel_for(n, [&](int idx, int tid) {
            if (tid < 0 || tid >= 8) {
                bad_tid.store(true, std::memory_order_relaxed);
            }
            hits[static_cast<size_t>(idx)] += 1;
        });
        for (int i = 0; i < n; ++i) {
            Q4_EXPECT_EQ(hits[static_cast<size_t>(i)], 1);
        }
    }

    // Sleep long enough for workers to park on condition_variable, then wake cleanly
    for (int wake_round = 0; wake_round < 5; ++wake_round) {
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        std::atomic<long long> sum{0};
        pool.parallel_for(128, [&](int idx, int tid) {
            if (tid < 0 || tid >= 8) {
                bad_tid.store(true, std::memory_order_relaxed);
            }
            sum.fetch_add(idx + 1, std::memory_order_relaxed);
        });
        Q4_EXPECT_EQ(sum.load(), 128LL * 129LL / 2LL);
    }
    Q4_EXPECT_TRUE(!bad_tid.load());
}

Q4_TEST(thread_pool_reentrant_and_concurrent_callers) {
    q4::ThreadPool pool(4);

    // Re-entrant nested parallel_for should not deadlock
    std::atomic<int> nested_sum{0};
    std::atomic<bool> bad_inner_tid{false};
    pool.parallel_for(8, [&](int i, int) {
        pool.parallel_for(4, [&](int j, int tid_inner) {
            if (tid_inner != 0) {
                bad_inner_tid.store(true, std::memory_order_relaxed);
            }
            nested_sum.fetch_add(i * 4 + j, std::memory_order_relaxed);
        });
    });
    Q4_EXPECT_TRUE(!bad_inner_tid.load());
    Q4_EXPECT_EQ(nested_sum.load(), 31 * 32 / 2);

    // Concurrent external callers on the same pool
    std::atomic<long long> total_a{0};
    std::atomic<long long> total_b{0};
    std::thread caller_a([&]() {
        for (int r = 0; r < 50; ++r) {
            pool.parallel_for(64, [&](int idx, int) {
                total_a.fetch_add(idx, std::memory_order_relaxed);
            });
        }
    });
    std::thread caller_b([&]() {
        for (int r = 0; r < 50; ++r) {
            pool.parallel_for(64, [&](int idx, int) {
                total_b.fetch_add(idx, std::memory_order_relaxed);
            });
        }
    });
    caller_a.join();
    caller_b.join();
    const long long expected = 50LL * (63LL * 64LL / 2LL);
    Q4_EXPECT_EQ(total_a.load(), expected);
    Q4_EXPECT_EQ(total_b.load(), expected);
}

Q4_TEST(profiler_tier_hit_rates) {
    q4::Profiler p;
    for (int i = 0; i < 20; ++i) p.record_expert_access(1);
    for (int i = 0; i < 65; ++i) p.record_expert_access(2);
    for (int i = 0; i < 15; ++i) p.record_expert_access(3);
    std::string r = p.format_report(512, 8000.0, 128, 6400.0);
    Q4_EXPECT_TRUE(r.find("VRAM: 20.0%") != std::string::npos);
    Q4_EXPECT_TRUE(r.find("RAM: 65.0%") != std::string::npos);
    Q4_EXPECT_TRUE(r.find("NVMe: 15.0%") != std::string::npos);
}

Q4_TEST(profiler_stages_empty_and_multithreaded) {
    q4::Profiler empty;
    std::string empty_report = empty.format_report(0, 0.0, 0, 0.0);
    Q4_EXPECT_TRUE(empty_report.find("VRAM: 0.0%") != std::string::npos);
    Q4_EXPECT_TRUE(empty_report.find("nan") == std::string::npos);
    Q4_EXPECT_TRUE(empty_report.find("NaN") == std::string::npos);

    q4::Profiler p;
    q4::ThreadPool pool(8);
    constexpr int kTasks = 800;
    pool.parallel_for(kTasks, [&](int i, int) {
        p.record_stage(q4::Stage::PLE, 0.25);
        p.record_stage(q4::Stage::HC, 0.5);
        p.record_stage(q4::Stage::DELTANET, 1.0);
        p.record_stage(q4::Stage::ATTN, 1.25);
        p.record_stage(q4::Stage::ROUTER, 0.125);
        p.record_stage(q4::Stage::MOE_GPU, 0.75);
        p.record_stage(q4::Stage::MOE_CPU, 2.0);
        p.record_stage(q4::Stage::MOE_NVME, 1.5);
        p.record_stage(q4::Stage::LM_HEAD, 0.5);
        p.record_stage(q4::Stage::MTP_DRAFT, 0.25);
        p.record_expert_access((i % 3) + 1);
    });
    // Invalid tier should be ignored safely
    p.record_expert_access(0);
    p.record_expert_access(99);

    Q4_EXPECT_NEAR(p.stage_ms(q4::Stage::PLE), 800.0 * 0.25, 1e-6);
    Q4_EXPECT_NEAR(p.stage_ms(q4::Stage::MOE_CPU), 800.0 * 2.0, 1e-6);
    Q4_EXPECT_EQ(p.stage_calls(q4::Stage::DELTANET), static_cast<uint64_t>(kTasks));
    Q4_EXPECT_EQ(p.tier_hits(1) + p.tier_hits(2) + p.tier_hits(3), static_cast<uint64_t>(kTasks));

    std::string report = p.format_report(256, 1000.0, 64, 2000.0);
    Q4_EXPECT_TRUE(report.find("PLE") != std::string::npos);
    Q4_EXPECT_TRUE(report.find("HC") != std::string::npos);
    Q4_EXPECT_TRUE(report.find("DELTANET") != std::string::npos);
    Q4_EXPECT_TRUE(report.find("ATTN") != std::string::npos);
    Q4_EXPECT_TRUE(report.find("ROUTER") != std::string::npos);
    Q4_EXPECT_TRUE(report.find("MOE_GPU") != std::string::npos);
    Q4_EXPECT_TRUE(report.find("MOE_CPU") != std::string::npos);
    Q4_EXPECT_TRUE(report.find("MOE_NVME") != std::string::npos);
    Q4_EXPECT_TRUE(report.find("LM_HEAD") != std::string::npos);
    Q4_EXPECT_TRUE(report.find("MTP_DRAFT") != std::string::npos);

    p.reset();
    Q4_EXPECT_EQ(p.stage_calls(q4::Stage::PLE), 0ULL);
    Q4_EXPECT_EQ(p.tier_hits(1), 0ULL);
}

Q4_TEST(thread_pool_parallelism_and_exception_safety) {
    q4::ThreadPool pool(4);
    std::atomic<uint64_t> tid_mask{0};
    pool.parallel_for(8, [&](int, int tid) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        tid_mask.fetch_or(1ULL << tid, std::memory_order_relaxed);
    });
    // At least worker 0 and one background worker should participate
    Q4_EXPECT_TRUE((tid_mask.load() & 1ULL) != 0ULL);
    Q4_EXPECT_TRUE(tid_mask.load() > 1ULL);

    // Exception thrown inside a worker/caller task must propagate and leave pool usable
    bool caught = false;
    try {
        pool.parallel_for(16, [&](int idx, int) {
            if (idx == 7) {
                throw std::runtime_error("test_err");
            }
        });
    } catch (const std::runtime_error& e) {
        caught = (std::string(e.what()) == "test_err");
    }
    Q4_EXPECT_TRUE(caught);

    // Pool remains cleanly reusable after exception
    std::atomic<int> after_sum{0};
    pool.parallel_for(16, [&](int idx, int) {
        after_sum.fetch_add(idx + 1, std::memory_order_relaxed);
    });
    Q4_EXPECT_EQ(after_sum.load(), 16 * 17 / 2);
}

int main() { return q4test::run_all(); }
