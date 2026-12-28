#pragma once

#include "kvcache/types.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <span>
#include <vector>

namespace kvcache {

// Describes a non-contiguous PagedAttention KV page table slot in GPU HBM or Host RAM.
struct PageSlice {
    void* base_ptr = nullptr;     // Pointer to KV page buffer (device or host)
    std::size_t byte_offset = 0;  // Offset within page
    std::size_t byte_length = 0;  // Bytes to gather/scatter
};

struct TransferStats {
    std::uint64_t gather_ops = 0;
    std::uint64_t scatter_ops = 0;
    std::uint64_t bytes_transferred = 0;
};

// High-throughput PagedAttention Gather/Scatter transfer engine.
// When compiled with KVCACHE_HAS_CUDA, issues batched cudaMemcpyAsync on a dedicated
// CUDA stream over pinned host slabs; otherwise executes host-side memcpy transfers.
class PagedTransferEngine {
public:
    explicit PagedTransferEngine(bool use_cuda_stream = false);
    ~PagedTransferEngine();

    // Gathers scattered PagedAttention KV pages into a single contiguous aligned BufferHandle.
    Status GatherToBuffer(std::span<const PageSlice> src_pages, BufferHandle& dst);

    // Scatters a contiguous cached BufferHandle back into PagedAttention KV page slots.
    Status ScatterFromBuffer(const BufferHandle& src, std::span<const PageSlice> dst_pages);

    // Non-blocking async Gather/Scatter with completion callback (CUDA Event / worker thread).
    std::future<Status> GatherAsync(std::vector<PageSlice> src_pages,
                                    BufferHandle dst,
                                    std::function<void(Status)> on_complete = nullptr);

    std::future<Status> ScatterAsync(BufferHandle src,
                                     std::vector<PageSlice> dst_pages,
                                     std::function<void(Status)> on_complete = nullptr);

    // Synchronizes any pending async CUDA stream operations.
    Status Synchronize();

    TransferStats Stats() const noexcept;

private:
    bool use_cuda_stream_ = false;
    void* cuda_stream_ = nullptr;
    std::atomic<std::uint64_t> gather_ops_{0};
    std::atomic<std::uint64_t> scatter_ops_{0};
    std::atomic<std::uint64_t> bytes_transferred_{0};
};

}  // namespace kvcache
