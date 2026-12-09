#include "memory/nvme_store.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace q4 {
namespace {

constexpr size_t kMaxBatchSize = 64; // Win32 MAXIMUM_WAIT_OBJECTS
constexpr size_t kMaxIoChunkBytes = 16ULL * 1024ULL * 1024ULL;
constexpr size_t kMaxWaveBounceBytes = 64ULL * 1024ULL * 1024ULL;
constexpr size_t kSyncBounceChunkBytes = 1024ULL * 1024ULL;
constexpr size_t kRetainedBounceBytes = 2ULL * 1024ULL * 1024ULL;

std::string format_win32_error(const char* op, DWORD err) {
    return std::string(op) + " failed (Win32 error " + std::to_string(err) + ")";
}

bool is_power_of_two(size_t v) {
    return v != 0 && (v & (v - 1)) == 0;
}

uint64_t align_down_u64(uint64_t val, size_t align) {
    const uint64_t a = static_cast<uint64_t>(align);
    return (val / a) * a;
}

uint64_t align_up_u64(uint64_t val, size_t align) {
    const uint64_t a = static_cast<uint64_t>(align);
    const uint64_t rem = val % a;
    return rem == 0 ? val : (val + (a - rem));
}

size_t align_up_sz(size_t val, size_t align) {
    const size_t rem = val % align;
    return rem == 0 ? val : (val + (align - rem));
}

struct ThreadIoWorkspace {
    std::array<HANDLE, kMaxBatchSize> events{};
    size_t event_count = 0;
    void* bounce = nullptr;
    size_t bounce_cap = 0;
    size_t bounce_align = 0;

    ~ThreadIoWorkspace() {
        for (size_t i = 0; i < event_count; ++i) {
            if (events[i] != nullptr) {
                CloseHandle(events[i]);
            }
        }
        if (bounce != nullptr) {
            _aligned_free(bounce);
        }
    }

    bool ensure_events(size_t needed) {
        while (event_count < needed) {
            HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (ev == nullptr) {
                return false;
            }
            events[event_count++] = ev;
        }
        return true;
    }

    uint8_t* ensure_bounce(size_t bytes, size_t align) {
        if (bounce != nullptr && bounce_cap >= bytes && bounce_align >= align) {
            return static_cast<uint8_t*>(bounce);
        }
        if (bounce != nullptr) {
            _aligned_free(bounce);
            bounce = nullptr;
            bounce_cap = 0;
            bounce_align = 0;
        }
        void* p = _aligned_malloc(bytes, align);
        if (p != nullptr) {
            bounce = p;
            bounce_cap = bytes;
            bounce_align = align;
        }
        return static_cast<uint8_t*>(p);
    }

    void shrink_if_large() {
        if (bounce != nullptr && bounce_cap > kRetainedBounceBytes) {
            _aligned_free(bounce);
            bounce = nullptr;
            bounce_cap = 0;
            bounce_align = 0;
        }
    }
};

ThreadIoWorkspace& thread_workspace() {
    thread_local ThreadIoWorkspace ws;
    return ws;
}

void cancel_and_drain(HANDLE h, OVERLAPPED* ovs, const bool* is_pending, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (is_pending[i]) {
            CancelIoEx(h, &ovs[i]);
        }
    }
    for (size_t i = 0; i < count; ++i) {
        if (is_pending[i]) {
            DWORD dummy = 0;
            GetOverlappedResult(h, &ovs[i], &dummy, TRUE);
        }
    }
}

Status read_single_overlapped(HANDLE h, uint64_t offset, DWORD len, void* dst, HANDLE ev, DWORD& out_bytes) {
    if (!ResetEvent(ev)) {
        return Status::error(format_win32_error("ResetEvent", GetLastError()));
    }
    OVERLAPPED ov{};
    ov.Offset = static_cast<DWORD>(offset & 0xFFFFFFFFULL);
    ov.OffsetHigh = static_cast<DWORD>(offset >> 32);
    ov.hEvent = ev;

    BOOL ok = ReadFile(h, dst, len, nullptr, &ov);
    if (!ok) {
        const DWORD err = GetLastError();
        if (err != ERROR_IO_PENDING) {
            return Status::error(format_win32_error("ReadFile", err));
        }
    }
    if (!GetOverlappedResult(h, &ov, &out_bytes, TRUE)) {
        return Status::error(format_win32_error("GetOverlappedResult", GetLastError()));
    }
    return Status::ok();
}

struct PreparedSlot {
    bool direct = false;
    uint64_t aligned_off = 0;
    size_t aligned_sz = 0;
    size_t head_pad = 0;
    size_t copy_sz = 0;
    size_t bounce_off = 0;
    void* user_dst = nullptr;
};

Status execute_wave(HANDLE h, const std::vector<PreparedSlot>& slots, ThreadIoWorkspace& ws,
                    size_t total_bounce_bytes, size_t sector_size) {
    if (slots.empty()) {
        return Status::ok();
    }
    if (!ws.ensure_events(slots.size())) {
        return Status::error(format_win32_error("CreateEventW", GetLastError()));
    }

    uint8_t* bounce_base = nullptr;
    if (total_bounce_bytes > 0) {
        bounce_base = ws.ensure_bounce(total_bounce_bytes, sector_size);
        if (bounce_base == nullptr) {
            return Status::error("Failed to allocate sector-aligned NVMe bounce buffer");
        }
    }

    std::array<OVERLAPPED, kMaxBatchSize> ovs{};
    std::array<HANDLE, kMaxBatchSize> pending_handles{};
    std::array<bool, kMaxBatchSize> is_pending{};
    DWORD pending_count = 0;

    for (size_t i = 0; i < slots.size(); ++i) {
        const PreparedSlot& s = slots[i];
        if (!ResetEvent(ws.events[i])) {
            const DWORD err = GetLastError();
            cancel_and_drain(h, ovs.data(), is_pending.data(), i);
            return Status::error(format_win32_error("ResetEvent", err));
        }
        ovs[i] = OVERLAPPED{};
        ovs[i].Offset = static_cast<DWORD>(s.aligned_off & 0xFFFFFFFFULL);
        ovs[i].OffsetHigh = static_cast<DWORD>(s.aligned_off >> 32);
        ovs[i].hEvent = ws.events[i];

        void* io_dst = s.direct ? s.user_dst : static_cast<void*>(bounce_base + s.bounce_off);
        const BOOL ok = ReadFile(h, io_dst, static_cast<DWORD>(s.aligned_sz), nullptr, &ovs[i]);
        if (!ok) {
            const DWORD err = GetLastError();
            if (err == ERROR_IO_PENDING) {
                is_pending[i] = true;
                pending_handles[pending_count++] = ws.events[i];
            } else {
                cancel_and_drain(h, ovs.data(), is_pending.data(), i);
                return Status::error(format_win32_error("ReadFile", err));
            }
        }
    }

    if (pending_count > 0) {
        const DWORD w = WaitForMultipleObjects(pending_count, pending_handles.data(), TRUE, INFINITE);
        if (w == WAIT_FAILED) {
            const DWORD err = GetLastError();
            cancel_and_drain(h, ovs.data(), is_pending.data(), slots.size());
            return Status::error(format_win32_error("WaitForMultipleObjects", err));
        }
    }

    for (size_t i = 0; i < slots.size(); ++i) {
        const PreparedSlot& s = slots[i];
        DWORD bytes_read = 0;
        if (!GetOverlappedResult(h, &ovs[i], &bytes_read, TRUE)) {
            const DWORD err = GetLastError();
            // Drain remaining slots before returning
            for (size_t j = i + 1; j < slots.size(); ++j) {
                if (is_pending[j]) {
                    DWORD dummy = 0;
                    GetOverlappedResult(h, &ovs[j], &dummy, TRUE);
                }
            }
            return Status::error(format_win32_error("GetOverlappedResult", err));
        }
        if (static_cast<size_t>(bytes_read) < s.head_pad + s.copy_sz) {
            return Status::error("NvmeStore: short read before EOF");
        }
        if (!s.direct) {
            std::memcpy(s.user_dst, bounce_base + s.bounce_off + s.head_pad, s.copy_sz);
        }
    }

    return Status::ok();
}

} // namespace

NvmeStore::~NvmeStore() {
    close();
}

NvmeStore::NvmeStore(NvmeStore&& other) noexcept
    : handle_(other.handle_),
      file_size_(other.file_size_),
      sector_size_(other.sector_size_),
      unbuffered_(other.unbuffered_) {
    other.handle_ = nullptr;
    other.file_size_ = 0;
    other.sector_size_ = 4096;
    other.unbuffered_ = true;
}

NvmeStore& NvmeStore::operator=(NvmeStore&& other) noexcept {
    if (this != &other) {
        close();
        handle_ = other.handle_;
        file_size_ = other.file_size_;
        sector_size_ = other.sector_size_;
        unbuffered_ = other.unbuffered_;
        other.handle_ = nullptr;
        other.file_size_ = 0;
        other.sector_size_ = 4096;
        other.unbuffered_ = true;
    }
    return *this;
}

Status NvmeStore::open(const std::wstring& path, bool unbuffered) {
    close();
    if (path.empty()) {
        return Status::error("NvmeStore::open: empty file path");
    }

    const DWORD flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS |
                        (unbuffered ? FILE_FLAG_NO_BUFFERING : 0u);
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, flags, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return Status::error(format_win32_error("CreateFileW", GetLastError()));
    }

    LARGE_INTEGER fsize{};
    if (!GetFileSizeEx(h, &fsize) || fsize.QuadPart < 0) {
        const DWORD err = GetLastError();
        CloseHandle(h);
        return Status::error(format_win32_error("GetFileSizeEx", err));
    }

    size_t detected_sector = 4096;
    FILE_STORAGE_INFO storage_info{};
    if (GetFileInformationByHandleEx(h, FileStorageInfo, &storage_info, sizeof(storage_info))) {
        size_t chosen = static_cast<size_t>(storage_info.PhysicalBytesPerSectorForPerformance);
        const size_t logical = static_cast<size_t>(storage_info.LogicalBytesPerSector);
        const size_t atomic = static_cast<size_t>(storage_info.PhysicalBytesPerSectorForAtomicity);
        if (chosen == 0) {
            chosen = logical;
        }
        chosen = std::max(chosen, std::max(logical, atomic));
        if (chosen >= 512 && chosen <= 65536 && is_power_of_two(chosen)) {
            detected_sector = chosen;
        }
    }

    handle_ = static_cast<void*>(h);
    file_size_ = static_cast<uint64_t>(fsize.QuadPart);
    sector_size_ = detected_sector;
    unbuffered_ = unbuffered;
    return Status::ok();
}

void NvmeStore::close() {
    if (handle_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(handle_));
        handle_ = nullptr;
    }
    file_size_ = 0;
    sector_size_ = 4096;
    unbuffered_ = true;
}

Status NvmeStore::read_sync(uint64_t offset, size_t size, void* dst) const {
    if (!is_open()) {
        return Status::error("NvmeStore::read_sync: store is not open");
    }
    if (size == 0) {
        return Status::ok();
    }
    if (dst == nullptr) {
        return Status::error("NvmeStore::read_sync: dst is null");
    }
    if (offset > file_size_ || static_cast<uint64_t>(size) > file_size_ - offset) {
        return Status::error("NvmeStore::read_sync: read range exceeds file_size");
    }

    HANDLE h = static_cast<HANDLE>(handle_);
    ThreadIoWorkspace& ws = thread_workspace();
    if (!ws.ensure_events(1)) {
        return Status::error(format_win32_error("CreateEventW", GetLastError()));
    }

    const bool ptr_aligned = (reinterpret_cast<uintptr_t>(dst) % sector_size_) == 0;
    const bool off_aligned = (offset % sector_size_) == 0;
    const bool size_aligned = (size % sector_size_) == 0;
    const bool direct_ok = !unbuffered_ || (ptr_aligned && off_aligned && size_aligned);

    size_t done = 0;
    uint8_t* out = static_cast<uint8_t*>(dst);

    if (direct_ok) {
        const size_t max_chunk = unbuffered_ ? align_down_u64(kMaxIoChunkBytes, sector_size_) : kMaxIoChunkBytes;
        while (done < size) {
            const size_t chunk = std::min(size - done, max_chunk);
            DWORD bytes_read = 0;
            Status st = read_single_overlapped(h, offset + done, static_cast<DWORD>(chunk), out + done,
                                               ws.events[0], bytes_read);
            if (!st.is_ok()) {
                return st;
            }
            if (static_cast<size_t>(bytes_read) < chunk) {
                return Status::error("NvmeStore::read_sync: short direct read");
            }
            done += chunk;
        }
        return Status::ok();
    }

    const size_t window_cap = std::max(kSyncBounceChunkBytes, sector_size_ * 2);
    while (done < size) {
        const uint64_t cur_off = offset + done;
        const uint64_t aligned_off = align_down_u64(cur_off, sector_size_);
        const size_t head_pad = static_cast<size_t>(cur_off - aligned_off);
        const size_t chunk = std::min(size - done, window_cap - head_pad);
        const uint64_t aligned_end = align_up_u64(cur_off + chunk, sector_size_);
        const size_t aligned_sz = static_cast<size_t>(aligned_end - aligned_off);

        uint8_t* bounce = ws.ensure_bounce(aligned_sz, sector_size_);
        if (bounce == nullptr) {
            return Status::error("NvmeStore::read_sync: failed to allocate aligned bounce buffer");
        }

        DWORD bytes_read = 0;
        Status st = read_single_overlapped(h, aligned_off, static_cast<DWORD>(aligned_sz), bounce,
                                           ws.events[0], bytes_read);
        if (!st.is_ok()) {
            ws.shrink_if_large();
            return st;
        }
        if (static_cast<size_t>(bytes_read) < head_pad + chunk) {
            ws.shrink_if_large();
            return Status::error("NvmeStore::read_sync: short unbuffered read");
        }
        std::memcpy(out + done, bounce + head_pad, chunk);
        done += chunk;
    }

    ws.shrink_if_large();
    return Status::ok();
}

Status NvmeStore::read_batch(const std::vector<IoRequest>& reqs) const {
    if (!is_open()) {
        return Status::error("NvmeStore::read_batch: store is not open");
    }
    if (reqs.empty()) {
        return Status::ok();
    }

    for (size_t i = 0; i < reqs.size(); ++i) {
        const IoRequest& r = reqs[i];
        if (r.size == 0) {
            continue;
        }
        if (r.dst == nullptr) {
            return Status::error("NvmeStore::read_batch: null dst in request");
        }
        if (r.offset > file_size_ || static_cast<uint64_t>(r.size) > file_size_ - r.offset) {
            return Status::error("NvmeStore::read_batch: request exceeds file_size");
        }
    }

    HANDLE h = static_cast<HANDLE>(handle_);
    ThreadIoWorkspace& ws = thread_workspace();
    std::vector<PreparedSlot> wave;
    wave.reserve(kMaxBatchSize);
    size_t wave_bounce_bytes = 0;

    for (const IoRequest& r : reqs) {
        if (r.size == 0) {
            continue;
        }

        const bool ptr_aligned = (reinterpret_cast<uintptr_t>(r.dst) % sector_size_) == 0;
        const bool off_aligned = (r.offset % sector_size_) == 0;
        const bool size_aligned = (r.size % sector_size_) == 0;
        const bool can_direct = (!unbuffered_ || (ptr_aligned && off_aligned && size_aligned)) &&
                                (r.size <= kMaxIoChunkBytes);

        if (can_direct) {
            if (wave.size() == kMaxBatchSize) {
                Status st = execute_wave(h, wave, ws, wave_bounce_bytes, sector_size_);
                if (!st.is_ok()) {
                    ws.shrink_if_large();
                    return st;
                }
                wave.clear();
                wave_bounce_bytes = 0;
            }
            PreparedSlot slot;
            slot.direct = true;
            slot.aligned_off = r.offset;
            slot.aligned_sz = r.size;
            slot.head_pad = 0;
            slot.copy_sz = r.size;
            slot.bounce_off = 0;
            slot.user_dst = r.dst;
            wave.push_back(slot);
            continue;
        }

        const uint64_t aligned_off = align_down_u64(r.offset, sector_size_);
        const size_t head_pad = static_cast<size_t>(r.offset - aligned_off);
        const uint64_t aligned_end = align_up_u64(r.offset + r.size, sector_size_);
        const uint64_t aligned_sz_u64 = aligned_end - aligned_off;

        // Oversized single requests (> 16 MiB) flush any queued wave and fall back to chunked read_sync.
        if (aligned_sz_u64 > kMaxIoChunkBytes) {
            if (!wave.empty()) {
                Status st = execute_wave(h, wave, ws, wave_bounce_bytes, sector_size_);
                if (!st.is_ok()) {
                    ws.shrink_if_large();
                    return st;
                }
                wave.clear();
                wave_bounce_bytes = 0;
            }
            Status st = read_sync(r.offset, r.size, r.dst);
            if (!st.is_ok()) {
                ws.shrink_if_large();
                return st;
            }
            continue;
        }

        const size_t aligned_sz = static_cast<size_t>(aligned_sz_u64);
        const size_t slot_bounce = align_up_sz(aligned_sz, sector_size_);
        if (wave.size() == kMaxBatchSize ||
            (!wave.empty() && wave_bounce_bytes + slot_bounce > kMaxWaveBounceBytes)) {
            Status st = execute_wave(h, wave, ws, wave_bounce_bytes, sector_size_);
            if (!st.is_ok()) {
                ws.shrink_if_large();
                return st;
            }
            wave.clear();
            wave_bounce_bytes = 0;
        }

        PreparedSlot slot;
        slot.direct = false;
        slot.aligned_off = aligned_off;
        slot.aligned_sz = aligned_sz;
        slot.head_pad = head_pad;
        slot.copy_sz = r.size;
        slot.bounce_off = wave_bounce_bytes;
        slot.user_dst = r.dst;
        wave_bounce_bytes += slot_bounce;
        wave.push_back(slot);
    }

    if (!wave.empty()) {
        Status st = execute_wave(h, wave, ws, wave_bounce_bytes, sector_size_);
        ws.shrink_if_large();
        return st;
    }

    ws.shrink_if_large();
    return Status::ok();
}

} // namespace q4
