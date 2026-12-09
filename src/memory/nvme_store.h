#pragma once

#include "core/status.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace q4 {

struct IoRequest {
    uint64_t offset = 0;
    size_t size = 0;
    void* dst = nullptr;
};

/// Win32 Overlapped async NVMe file store supporting unbuffered sector-aligned I/O.
class NvmeStore {
public:
    NvmeStore() = default;
    ~NvmeStore();

    NvmeStore(const NvmeStore&) = delete;
    NvmeStore& operator=(const NvmeStore&) = delete;
    NvmeStore(NvmeStore&& other) noexcept;
    NvmeStore& operator=(NvmeStore&& other) noexcept;

    /// Opens an existing file for random-access overlapped reads.
    /// When unbuffered is true, opens with FILE_FLAG_NO_BUFFERING and aligns all I/O to sector_size().
    Status open(const std::wstring& path, bool unbuffered = true);
    void close();

    uint64_t file_size() const { return file_size_; }
    size_t sector_size() const { return sector_size_; }
    bool is_open() const { return handle_ != nullptr; }

    /// Reads [offset, offset + size) into dst, using an aligned bounce buffer when unaligned.
    Status read_sync(uint64_t offset, size_t size, void* dst) const;

    /// Issues concurrent Win32 OVERLAPPED reads in batches up to 64 via WaitForMultipleObjects.
    /// Thread-safe on an open NvmeStore.
    Status read_batch(const std::vector<IoRequest>& reqs) const;

private:
    void* handle_ = nullptr;
    uint64_t file_size_ = 0;
    size_t sector_size_ = 4096;
    bool unbuffered_ = true;
};

} // namespace q4
