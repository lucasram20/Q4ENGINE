#pragma once

#include "core/status.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <string>

#define Q4_CUDA_CHECK(expr) \
    do { \
        const cudaError_t q4_cuda_err_ = (expr); \
        if (q4_cuda_err_ != cudaSuccess) { \
            const char* q4_err_str_ = cudaGetErrorString(q4_cuda_err_); \
            return ::q4::Status::error( \
                std::string(__FILE__) + ":" + std::to_string(__LINE__) + \
                ": CUDA error (" + std::to_string(static_cast<int>(q4_cuda_err_)) + "): " + \
                (q4_err_str_ != nullptr ? q4_err_str_ : "unknown CUDA error")); \
        } \
    } while (0)

namespace q4::cuda {

struct CudaContext {
    static constexpr size_t kMaxPinnedMailboxBytes = 64ULL * 1024ULL * 1024ULL;

    cudaStream_t compute_stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t router_done_event = nullptr;
    void* pinned_mailbox = nullptr;
    size_t pinned_mailbox_bytes = 0;

    CudaContext() = default;
    CudaContext(const CudaContext&) = delete;
    CudaContext& operator=(const CudaContext&) = delete;

    CudaContext(CudaContext&& other) noexcept
        : compute_stream(other.compute_stream),
          copy_stream(other.copy_stream),
          router_done_event(other.router_done_event),
          pinned_mailbox(other.pinned_mailbox),
          pinned_mailbox_bytes(other.pinned_mailbox_bytes) {
        other.compute_stream = nullptr;
        other.copy_stream = nullptr;
        other.router_done_event = nullptr;
        other.pinned_mailbox = nullptr;
        other.pinned_mailbox_bytes = 0;
    }

    CudaContext& operator=(CudaContext&& other) noexcept {
        if (this != &other) {
            destroy();
            compute_stream = other.compute_stream;
            copy_stream = other.copy_stream;
            router_done_event = other.router_done_event;
            pinned_mailbox = other.pinned_mailbox;
            pinned_mailbox_bytes = other.pinned_mailbox_bytes;
            other.compute_stream = nullptr;
            other.copy_stream = nullptr;
            other.router_done_event = nullptr;
            other.pinned_mailbox = nullptr;
            other.pinned_mailbox_bytes = 0;
        }
        return *this;
    }

    ~CudaContext() {
        destroy();
    }

    Status init(size_t mailbox_bytes = 16 * 1024 * 1024) {
        if (mailbox_bytes > kMaxPinnedMailboxBytes) {
            return Status::error(
                "CudaContext::init: mailbox_bytes (" + std::to_string(mailbox_bytes) +
                ") exceeds 64 MiB hard cap");
        }
        destroy();
        const Status st = init_resources(mailbox_bytes);
        if (!st.is_ok()) {
            destroy();
            return st;
        }
        return Status::ok();
    }

    void destroy() {
        if (pinned_mailbox != nullptr) {
            (void)cudaFreeHost(pinned_mailbox);
            pinned_mailbox = nullptr;
        }
        pinned_mailbox_bytes = 0;
        if (router_done_event != nullptr) {
            (void)cudaEventDestroy(router_done_event);
            router_done_event = nullptr;
        }
        if (copy_stream != nullptr) {
            (void)cudaStreamDestroy(copy_stream);
            copy_stream = nullptr;
        }
        if (compute_stream != nullptr) {
            (void)cudaStreamDestroy(compute_stream);
            compute_stream = nullptr;
        }
    }

private:
    Status init_resources(size_t mailbox_bytes) {
        Q4_CUDA_CHECK(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking));
        Q4_CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking));
        Q4_CUDA_CHECK(cudaEventCreateWithFlags(&router_done_event, cudaEventDisableTiming));
        if (mailbox_bytes > 0) {
            Q4_CUDA_CHECK(cudaHostAlloc(&pinned_mailbox, mailbox_bytes, cudaHostAllocDefault));
            pinned_mailbox_bytes = mailbox_bytes;
        }
        return Status::ok();
    }
};

} // namespace q4::cuda
