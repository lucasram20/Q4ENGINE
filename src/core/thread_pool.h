#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace q4 {

class ThreadPool {
public:
    // Defaults to 8 physical cores on target i7-11800H; clamps values < 1 to 1.
    explicit ThreadPool(int num_threads = 8);
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;
    ThreadPool(ThreadPool&&) = delete;
    ThreadPool& operator=(ThreadPool&&) = delete;

    int size() const { return num_threads_; }

    // Dispatches task indices [0, n_tasks) across worker threads plus the calling
    // thread (worker_id = 0). Safe for 0/1 tasks, single-thread pools, re-use,
    // concurrent external callers, and nested re-entrant calls.
    void parallel_for(int n_tasks, const std::function<void(int task_idx, int worker_id)>& fn);

private:
    void worker_loop(int worker_id);

    int num_threads_{1};
    std::vector<std::thread> workers_;

    // Separate hot atomics onto distinct 64-byte cache lines without triggering MSVC C4324.
    std::atomic<uint64_t> epoch_{0};
    uint8_t pad0_[64 - sizeof(std::atomic<uint64_t>)]{};

    std::atomic<int> next_task_{0};
    uint8_t pad1_[64 - sizeof(std::atomic<int>)]{};

    std::atomic<int> workers_remaining_{0};
    uint8_t pad2_[64 - sizeof(std::atomic<int>)]{};

    std::atomic<int> parked_workers_{0};
    std::atomic<bool> caller_waiting_{false};
    std::atomic<bool> stop_{false};

    int n_tasks_{0};
    const std::function<void(int, int)>* active_fn_{nullptr};

    std::mutex call_mutex_;
    std::mutex mutex_;
    std::condition_variable cv_work_;

    std::mutex done_mutex_;
    std::condition_variable cv_done_;

    std::mutex exc_mutex_;
    std::exception_ptr pending_exception_{};
};

} // namespace q4
