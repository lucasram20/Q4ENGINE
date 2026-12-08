#include "core/thread_pool.h"

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace q4 {
namespace {

constexpr int kSpinIterations = 2000;

inline void cpu_pause() noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
    _mm_pause();
#endif
}

thread_local ThreadPool* tls_current_pool = nullptr;

struct PoolScopeGuard {
    ThreadPool* prev;
    explicit PoolScopeGuard(ThreadPool* curr) noexcept : prev(tls_current_pool) {
        tls_current_pool = curr;
    }
    ~PoolScopeGuard() {
        tls_current_pool = prev;
    }
    PoolScopeGuard(const PoolScopeGuard&) = delete;
    PoolScopeGuard& operator=(const PoolScopeGuard&) = delete;
};

} // namespace

ThreadPool::ThreadPool(int num_threads)
    : num_threads_(num_threads < 1 ? 1 : num_threads) {
    if (num_threads_ <= 1) {
        return;
    }
    workers_.reserve(static_cast<size_t>(num_threads_ - 1));
    try {
        for (int tid = 1; tid < num_threads_; ++tid) {
            workers_.emplace_back(&ThreadPool::worker_loop, this, tid);
        }
    } catch (...) {
        {
            std::lock_guard<std::mutex> lk(mutex_);
            stop_.store(true, std::memory_order_release);
        }
        cv_work_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) {
                w.join();
            }
        }
        throw;
    }
}

ThreadPool::~ThreadPool() {
    if (workers_.empty()) {
        return;
    }
    {
        std::lock_guard<std::mutex> lk(mutex_);
        stop_.store(true, std::memory_order_release);
    }
    cv_work_.notify_all();
    for (auto& w : workers_) {
        if (w.joinable()) {
            w.join();
        }
    }
}

void ThreadPool::parallel_for(int n_tasks, const std::function<void(int task_idx, int worker_id)>& fn) {
    if (n_tasks <= 0 || !fn) {
        return;
    }
    if (num_threads_ == 1 || n_tasks == 1 || tls_current_pool == this) {
        PoolScopeGuard scope(this);
        for (int i = 0; i < n_tasks; ++i) {
            fn(i, 0);
        }
        return;
    }

    std::lock_guard<std::mutex> call_lock(call_mutex_);

    active_fn_ = &fn;
    n_tasks_ = n_tasks;
    next_task_.store(0, std::memory_order_relaxed);
    workers_remaining_.store(num_threads_ - 1, std::memory_order_relaxed);

    const uint64_t next_epoch = epoch_.load(std::memory_order_relaxed) + 1;
    epoch_.store(next_epoch, std::memory_order_seq_cst);

    if (parked_workers_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(mutex_);
        cv_work_.notify_all();
    }

    std::exception_ptr local_exc;
    {
        PoolScopeGuard scope(this);
        try {
            for (;;) {
                const int idx = next_task_.fetch_add(1, std::memory_order_relaxed);
                if (idx >= n_tasks) {
                    break;
                }
                fn(idx, 0);
            }
        } catch (...) {
            local_exc = std::current_exception();
        }
    }

    if (workers_remaining_.load(std::memory_order_acquire) > 0) {
        bool done = false;
        for (int spin = 0; spin < kSpinIterations; ++spin) {
            if (workers_remaining_.load(std::memory_order_acquire) == 0) {
                done = true;
                break;
            }
            cpu_pause();
        }
        if (!done) {
            std::unique_lock<std::mutex> dlk(done_mutex_);
            caller_waiting_.store(true, std::memory_order_seq_cst);
            cv_done_.wait(dlk, [this] {
                return workers_remaining_.load(std::memory_order_seq_cst) == 0;
            });
            caller_waiting_.store(false, std::memory_order_relaxed);
        }
    }

    active_fn_ = nullptr;

    {
        std::lock_guard<std::mutex> elk(exc_mutex_);
        if (!local_exc && pending_exception_) {
            local_exc = pending_exception_;
        }
        pending_exception_ = nullptr;
    }

    if (local_exc) {
        std::rethrow_exception(local_exc);
    }
}

void ThreadPool::worker_loop(int worker_id) {
    PoolScopeGuard scope(this);
    uint64_t my_epoch = 0;

    for (;;) {
        bool got_work = false;
        for (int spin = 0; spin < kSpinIterations; ++spin) {
            if (stop_.load(std::memory_order_acquire)) {
                return;
            }
            if (epoch_.load(std::memory_order_acquire) != my_epoch) {
                got_work = true;
                break;
            }
            cpu_pause();
        }

        if (!got_work) {
            std::unique_lock<std::mutex> lk(mutex_);
            parked_workers_.fetch_add(1, std::memory_order_seq_cst);
            cv_work_.wait(lk, [this, my_epoch] {
                return stop_.load(std::memory_order_acquire) ||
                       epoch_.load(std::memory_order_seq_cst) != my_epoch;
            });
            parked_workers_.fetch_sub(1, std::memory_order_release);
            if (stop_.load(std::memory_order_acquire)) {
                return;
            }
        }

        my_epoch = epoch_.load(std::memory_order_acquire);
        const int n_tasks = n_tasks_;
        const auto* fn = active_fn_;

        try {
            for (;;) {
                const int idx = next_task_.fetch_add(1, std::memory_order_relaxed);
                if (idx >= n_tasks) {
                    break;
                }
                (*fn)(idx, worker_id);
            }
        } catch (...) {
            std::lock_guard<std::mutex> elk(exc_mutex_);
            if (!pending_exception_) {
                pending_exception_ = std::current_exception();
            }
        }

        if (workers_remaining_.fetch_sub(1, std::memory_order_seq_cst) == 1) {
            if (caller_waiting_.load(std::memory_order_seq_cst)) {
                std::lock_guard<std::mutex> dlk(done_mutex_);
                cv_done_.notify_one();
            }
        }
    }
}

} // namespace q4
