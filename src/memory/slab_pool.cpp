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
                                 bool use_cuda_pinned,
                                 std::shared_ptr<IRdmaMemoryRegistrar> rdma_registrar)
    : max_bytes_(std::max<std::size_t>(max_bytes, 4096)),
      alignment_(std::max<std::size_t>(alignment, sizeof(void*))),
      use_cuda_pinned_(use_cuda_pinned),
      rdma_registrar_(std::move(rdma_registrar)) {
    std::size_t pow2 = 64;
    while (pow2 < alignment_) pow2 <<= 1;
    alignment_ = pow2;
}

AlignedSlabPool::~AlignedSlabPool() {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto& [size, list] : free_lists_) {
        for (void* ptr : list) {
            DeregisterAndFreeLocked(ptr);
        }
    }
    free_lists_.clear();
    slab_mrs_.clear();
}

void AlignedSlabPool::SetRdmaRegistrar(std::shared_ptr<IRdmaMemoryRegistrar> registrar) {
    std::lock_guard<std::mutex> lock(mu_);
    rdma_registrar_ = std::move(registrar);
    if (rdma_registrar_) {
        for (const auto& [slab_size, list] : free_lists_) {
            for (void* ptr : list) {
                (void)EnsureRegisteredLocked(ptr, slab_size);
            }
        }
    }
}

RdmaMemoryRegion AlignedSlabPool::EnsureRegisteredLocked(void* ptr, std::size_t slab_size) {
    if (!ptr || !rdma_registrar_) return {};
    auto it = slab_mrs_.find(ptr);
    if (it != slab_mrs_.end()) return it->second;

    auto mr_or = rdma_registrar_->RegisterMemory(ptr, slab_size);
    if (!mr_or.ok()) return {};
    slab_mrs_[ptr] = mr_or.value();
    registered_slabs_.fetch_add(1, std::memory_order_relaxed);
    return mr_or.value();
}

void AlignedSlabPool::DeregisterAndFreeLocked(void* ptr) {
    if (!ptr) return;
    auto it = slab_mrs_.find(ptr);
    if (it != slab_mrs_.end()) {
        if (rdma_registrar_) {
            rdma_registrar_->DeregisterMemory(it->second);
        }
        slab_mrs_.erase(it);
        registered_slabs_.fetch_sub(1, std::memory_order_relaxed);
    }
    FreeAligned(ptr, use_cuda_pinned_);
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
    RdmaMemoryRegion mr{};
    {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = free_lists_.find(slab_size);
        if (it != free_lists_.end() && !it->second.empty()) {
            raw = it->second.back();
            it->second.pop_back();
            cached_free_bytes_.fetch_sub(slab_size, std::memory_order_relaxed);
            mr = EnsureRegisteredLocked(raw, slab_size);
        }
    }

    if (!raw) {
        raw = AllocAligned(alignment_, slab_size, use_cuda_pinned_);
        if (!raw) {
            return Status::ResourceExhausted("failed to allocate aligned slab memory");
        }
        std::lock_guard<std::mutex> lock(mu_);
        mr = EnsureRegisteredLocked(raw, slab_size);
    }

    in_use_bytes_.fetch_add(slab_size, std::memory_order_relaxed);

    auto backing = std::make_shared<BufferBacking>();
    backing->base = raw;
    backing->capacity = slab_size;
    backing->alignment = alignment_;
    backing->cuda_pinned = use_cuda_pinned_;
    backing->rdma_lkey = mr.lkey;
    backing->rdma_rkey = mr.rkey;
    backing->dma_addr = reinterpret_cast<std::uint64_t>(raw);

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
    std::lock_guard<std::mutex> lock(mu_);
    if (cached_free_bytes_.load(std::memory_order_relaxed) + slab_size <= max_cached) {
        free_lists_[slab_size].push_back(ptr);
        cached_free_bytes_.fetch_add(slab_size, std::memory_order_relaxed);
        return;
    }
    DeregisterAndFreeLocked(ptr);
}

}  // namespace kvcache::internal
