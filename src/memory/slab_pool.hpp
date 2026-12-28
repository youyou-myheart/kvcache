#pragma once

#include "kvcache/types.hpp"

#include <atomic>
#include <cstddef>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace kvcache::internal {

// 4 KiB-aligned slab buffer pool with size-class freelist reuse.
// Designed for zero-copy O_DIRECT, io_uring, and CUDA pinned host transfers.
class AlignedSlabPool final : public IBufferPool,
                              public std::enable_shared_from_this<AlignedSlabPool> {
public:
    AlignedSlabPool(std::size_t max_bytes,
                    std::size_t alignment = 4096,
                    bool use_cuda_pinned = false);
    ~AlignedSlabPool() override;

    StatusOr<BufferHandle> Allocate(std::size_t bytes) override;
    std::size_t Alignment() const noexcept override { return alignment_; }
    std::size_t CapacityBytes() const noexcept override { return max_bytes_; }
    std::size_t UsedBytes() const noexcept override {
        return in_use_bytes_.load(std::memory_order_relaxed);
    }

private:
    std::size_t RoundUpSlabSize(std::size_t bytes) const noexcept;
    void ReturnSlab(void* ptr, std::size_t slab_size);

    std::size_t max_bytes_;
    std::size_t alignment_;
    bool use_cuda_pinned_;

    std::atomic<std::size_t> in_use_bytes_{0};
    std::atomic<std::size_t> cached_free_bytes_{0};
    std::mutex mu_;
    std::unordered_map<std::size_t, std::vector<void*>> free_lists_;
};

}  // namespace kvcache::internal
