#pragma once

#include "kvcache/config.hpp"
#include "kvcache/types.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <vector>

namespace kvcache::internal {

// 64-shard L1 DRAM cache with S3-FIFO scan-resistant eviction and zero-copy
// reference-counted BufferHandle reads.
class MemoryTier {
public:
    using EvictionCallback = std::function<void(const BlockKey&, BufferHandle)>;

    explicit MemoryTier(const L1Config& cfg, EvictionCallback on_evict = nullptr);

    bool Exists(const BlockKey& key) const;
    std::optional<BufferHandle> Get(const BlockKey& key);
    void Put(const BlockKey& key, BufferHandle buf, std::uint8_t priority = 1);
    bool Pin(const BlockKey& key);
    bool Unpin(const BlockKey& key);
    bool IsPinned(const BlockKey& key) const;
    void ResizeMaxBytes(std::size_t new_max_bytes);
    bool Remove(const BlockKey& key);
    void Clear();

    std::uint64_t UsedBytes() const noexcept {
        return total_used_bytes_.load(std::memory_order_relaxed);
    }
    std::uint64_t PinnedBytes() const noexcept {
        return total_pinned_bytes_.load(std::memory_order_relaxed);
    }
    std::uint64_t EntryCount() const noexcept {
        return total_entries_.load(std::memory_order_relaxed);
    }
    std::uint64_t EvictionCount() const noexcept {
        return total_evictions_.load(std::memory_order_relaxed);
    }

private:
    enum class QueueKind : std::uint8_t { kProbation = 0, kMain = 1 };

    struct Entry {
        BlockKey key;
        BufferHandle buffer;
        std::uint8_t freq = 0;       // Saturated frequency counter (0..3)
        std::uint8_t priority = 1;
        bool pinned = false;         // Immune to eviction while pinned
        QueueKind queue = QueueKind::kProbation;
    };

    struct IndexNode {
        QueueKind queue;
        std::list<Entry>::iterator it;
    };

    struct Shard {
        mutable std::mutex mu;
        std::size_t max_bytes = 0;
        std::size_t probation_max_bytes = 0;
        std::size_t used_bytes = 0;
        std::size_t probation_bytes = 0;
        std::list<Entry> probation;
        std::list<Entry> main_queue;
        std::unordered_map<BlockKey, IndexNode, BlockKeyHash> index;
    };

    std::size_t ShardFor(const BlockKey& key) const noexcept {
        return static_cast<std::size_t>(key.FastHash64()) % shards_.size();
    }

    void EvictIfNeededLocked(Shard& shard,
                             std::size_t incoming_bytes,
                             std::vector<std::pair<BlockKey, BufferHandle>>& evicted);

    L1Config cfg_;
    EvictionCallback on_evict_;
    std::vector<std::unique_ptr<Shard>> shards_;
    std::atomic<std::uint64_t> total_used_bytes_{0};
    std::atomic<std::uint64_t> total_pinned_bytes_{0};
    std::atomic<std::uint64_t> total_entries_{0};
    std::atomic<std::uint64_t> total_evictions_{0};
};

}  // namespace kvcache::internal
