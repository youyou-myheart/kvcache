#include "kvcache/transfer.hpp"

#include <cstring>

#if defined(KVCACHE_HAS_CUDA)
#include <cuda_runtime.h>
#endif

namespace kvcache {

PagedTransferEngine::PagedTransferEngine(bool use_cuda_stream)
    : use_cuda_stream_(use_cuda_stream) {
#if defined(KVCACHE_HAS_CUDA)
    if (use_cuda_stream_) {
        cudaStream_t s = nullptr;
        if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess) {
            cuda_stream_ = static_cast<void*>(s);
        }
    }
#else
    (void)use_cuda_stream_;
    (void)cuda_stream_;
#endif
}

PagedTransferEngine::~PagedTransferEngine() {
#if defined(KVCACHE_HAS_CUDA)
    if (cuda_stream_) {
        cudaStreamDestroy(static_cast<cudaStream_t>(cuda_stream_));
        cuda_stream_ = nullptr;
    }
#endif
}

Status PagedTransferEngine::GatherToBuffer(
    std::span<const PageSlice> src_pages, BufferHandle& dst) {
    std::size_t total = 0;
    for (const auto& p : src_pages) {
        if (!p.base_ptr && p.byte_length > 0) {
            return Status::InvalidArgument("null page base_ptr in GatherToBuffer");
        }
        total += p.byte_length;
    }
    if (dst.size() < total) {
        return Status::ResourceExhausted("destination BufferHandle too small for gather");
    }

    std::size_t cursor = 0;
    for (const auto& p : src_pages) {
        if (p.byte_length == 0) continue;
        const auto* src_ptr = static_cast<const std::byte*>(p.base_ptr) + p.byte_offset;
        auto* dst_ptr = dst.data() + cursor;
#if defined(KVCACHE_HAS_CUDA)
        if (use_cuda_stream_ && cuda_stream_) {
            auto err = cudaMemcpyAsync(dst_ptr, src_ptr, p.byte_length,
                                       cudaMemcpyDefault,
                                       static_cast<cudaStream_t>(cuda_stream_));
            if (err != cudaSuccess) {
                return Status::IoError("cudaMemcpyAsync D2H gather failed");
            }
        } else {
            std::memcpy(dst_ptr, src_ptr, p.byte_length);
        }
#else
        std::memcpy(dst_ptr, src_ptr, p.byte_length);
#endif
        cursor += p.byte_length;
    }

    gather_ops_.fetch_add(1, std::memory_order_relaxed);
    bytes_transferred_.fetch_add(total, std::memory_order_relaxed);
    return Status::Ok();
}

Status PagedTransferEngine::ScatterFromBuffer(
    const BufferHandle& src, std::span<const PageSlice> dst_pages) {
    std::size_t total = 0;
    for (const auto& p : dst_pages) {
        if (!p.base_ptr && p.byte_length > 0) {
            return Status::InvalidArgument("null page base_ptr in ScatterFromBuffer");
        }
        total += p.byte_length;
    }
    if (src.size() < total) {
        return Status::InvalidArgument("source BufferHandle smaller than scatter total");
    }

    std::size_t cursor = 0;
    for (const auto& p : dst_pages) {
        if (p.byte_length == 0) continue;
        const auto* src_ptr = src.data() + cursor;
        auto* dst_ptr = static_cast<std::byte*>(p.base_ptr) + p.byte_offset;
#if defined(KVCACHE_HAS_CUDA)
        if (use_cuda_stream_ && cuda_stream_) {
            auto err = cudaMemcpyAsync(dst_ptr, src_ptr, p.byte_length,
                                       cudaMemcpyDefault,
                                       static_cast<cudaStream_t>(cuda_stream_));
            if (err != cudaSuccess) {
                return Status::IoError("cudaMemcpyAsync H2D scatter failed");
            }
        } else {
            std::memcpy(dst_ptr, src_ptr, p.byte_length);
        }
#else
        std::memcpy(dst_ptr, src_ptr, p.byte_length);
#endif
        cursor += p.byte_length;
    }

    scatter_ops_.fetch_add(1, std::memory_order_relaxed);
    bytes_transferred_.fetch_add(total, std::memory_order_relaxed);
    return Status::Ok();
}

Status PagedTransferEngine::Synchronize() {
#if defined(KVCACHE_HAS_CUDA)
    if (use_cuda_stream_ && cuda_stream_) {
        if (cudaStreamSynchronize(static_cast<cudaStream_t>(cuda_stream_)) != cudaSuccess) {
            return Status::IoError("cudaStreamSynchronize failed");
        }
    }
#endif
    return Status::Ok();
}

std::future<Status> PagedTransferEngine::GatherAsync(
    std::vector<PageSlice> src_pages,
    BufferHandle dst,
    std::function<void(Status)> on_complete) {
    return std::async(std::launch::async,
                      [this, pages = std::move(src_pages), buf = std::move(dst),
                       cb = std::move(on_complete)]() mutable {
                          Status s = GatherToBuffer(pages, buf);
                          if (s.ok()) s = Synchronize();
                          if (cb) cb(s);
                          return s;
                      });
}

std::future<Status> PagedTransferEngine::ScatterAsync(
    BufferHandle src,
    std::vector<PageSlice> dst_pages,
    std::function<void(Status)> on_complete) {
    return std::async(std::launch::async,
                      [this, buf = std::move(src), pages = std::move(dst_pages),
                       cb = std::move(on_complete)]() {
                          Status s = ScatterFromBuffer(buf, pages);
                          if (s.ok()) s = Synchronize();
                          if (cb) cb(s);
                          return s;
                      });
}

TransferStats PagedTransferEngine::Stats() const noexcept {
    TransferStats s;
    s.gather_ops = gather_ops_.load(std::memory_order_relaxed);
    s.scatter_ops = scatter_ops_.load(std::memory_order_relaxed);
    s.bytes_transferred = bytes_transferred_.load(std::memory_order_relaxed);
    return s;
}

}  // namespace kvcache
