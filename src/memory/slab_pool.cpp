#include "memory/slab_pool.hpp"

#include <algorithm>
#include <cstdlib>
#include <new>

#if defined(KVCACHE_HAS_CUDA)
#include <cuda_runtime.h>
#endif

namespace kvcache::internal {
namespace {

void* AllocAligned(std::size_t alignment, std::size_t size, bool cuda_pinned) {
#if defined(KVCACHE_HAS_CUDA)
    if (cuda_pinned) {
        void* ptr = nullptr;
        if (cudaHostAlloc(&ptr, size, cudaHostAllocDefault) == cudaSuccess) {
            return ptr;
        }
    }
#else
    (void)cuda_pinned;
#endif
    void* ptr = nullptr;
    if (posix_memalign(&ptr, alignment, size) != 0) {
        return nullptr;
    }
    return ptr;
}

void FreeAligned(void* ptr, bool cuda_pinned) {
    if (!ptr) return;
#if defined(KVCACHE_HAS_CUDA)
    if (cuda_pinned) {
        cudaFreeHost(ptr);
        return;
    }
#else
    (void)cuda_pinned;
#endif
    std::free(ptr);
}

}  // namespace

AlignedSlabPool::AlignedSlabPool(std::size_t max_bytes,
                                 std::size_t alignment,
                                 bool use_cuda_pinned)
    : max_bytes_(std::max<std::size_t>(max_bytes, 4096)),
      alignment_(std::max<std::size_t>(alignment, sizeof(void*))),
      use_cuda_pinned_(use_cuda_pinned) {
    std::size_t pow2 = 64;
    while (pow2 < alignment_) pow2 <<= 1;
    alignment_ = pow2;
}

AlignedSlabPool::~AlignedSlabPool() {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto& [size, list] : free_lists_) {
        for (void* ptr : list) {
            FreeAligned(ptr, use_cuda_pinned_);
        }
    }
    free_lists_.clear();
}

std::size_t AlignedSlabPool::RoundUpSlabSize(std::size_t bytes) const noexcept {
    if (bytes == 0) return alignment_;
    const std::size_t aligned = ((bytes + alignment_ - 1) / alignment_) * alignment_;
    if (aligned <= 64 * 1024) {
        std::size_t p = alignment_;
        while (p < aligned) p <<= 1;
        return p;
    }
    return aligned;
}

StatusOr<BufferHandle> AlignedSlabPool::Allocate(std::size_t bytes) {
    if (bytes == 0) {
        return Status::InvalidArgument("cannot allocate 0-byte buffer");
    }
    const std::size_t slab_size = RoundUpSlabSize(bytes);

    void* raw = nullptr;
    {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = free_lists_.find(slab_size);
        if (it != free_lists_.end() && !it->second.empty()) {
            raw = it->second.back();
            it->second.pop_back();
            cached_free_bytes_.fetch_sub(slab_size, std::memory_order_relaxed);
        }
    }

    if (!raw) {
        raw = AllocAligned(alignment_, slab_size, use_cuda_pinned_);
        if (!raw) {
            return Status::ResourceExhausted("failed to allocate aligned slab memory");
        }
    }

    in_use_bytes_.fetch_add(slab_size, std::memory_order_relaxed);

    auto backing = std::make_shared<BufferBacking>();
    backing->base = raw;
    backing->capacity = slab_size;
    backing->alignment = alignment_;
    backing->cuda_pinned = use_cuda_pinned_;

    std::weak_ptr<AlignedSlabPool> weak_pool = shared_from_this();
    const bool pinned = use_cuda_pinned_;
    backing->deleter = [weak_pool, slab_size, pinned](void* p) {
        if (auto pool = weak_pool.lock()) {
            pool->ReturnSlab(p, slab_size);
        } else {
            FreeAligned(p, pinned);
        }
    };

    return BufferHandle(std::move(backing), 0, bytes);
}

void AlignedSlabPool::ReturnSlab(void* ptr, std::size_t slab_size) {
    if (!ptr) return;
    in_use_bytes_.fetch_sub(slab_size, std::memory_order_relaxed);

    const std::size_t max_cached = std::max<std::size_t>(max_bytes_ / 2, slab_size * 4);
    if (cached_free_bytes_.load(std::memory_order_relaxed) + slab_size <= max_cached) {
        std::lock_guard<std::mutex> lock(mu_);
        free_lists_[slab_size].push_back(ptr);
        cached_free_bytes_.fetch_add(slab_size, std::memory_order_relaxed);
        return;
    }
    FreeAligned(ptr, use_cuda_pinned_);
}

}  // namespace kvcache::internal
