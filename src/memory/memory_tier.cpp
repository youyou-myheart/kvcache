#include "memory/memory_tier.hpp"

#include <algorithm>

namespace kvcache::internal {

MemoryTier::MemoryTier(const L1Config& cfg, EvictionCallback on_evict)
    : cfg_(cfg), on_evict_(std::move(on_evict)) {
    // Adaptive shard clamping: avoid splitting small L1 budgets across 64 tiny shards
    // (prevents balls-into-bins premature eviction on <= 128 MiB caches).
    std::size_t desired_shards = std::max<std::size_t>(cfg_.num_shards, 1);
    if (desired_shards > 1) {
        constexpr std::size_t kMinRecommendedBytesPerShard = 8ULL * 1024ULL * 1024ULL;  // 8 MiB
        const std::size_t max_reasonable_shards =
            std::max<std::size_t>(cfg_.max_bytes / kMinRecommendedBytesPerShard, 1);
        desired_shards = std::min(desired_shards, max_reasonable_shards);
    }
    const std::size_t num_shards = desired_shards;
    const std::size_t per_shard = std::max<std::size_t>(cfg_.max_bytes / num_shards, 4096);
    const double prob_ratio = std::clamp(cfg_.probation_ratio, 0.05, 0.5);

    shards_.reserve(num_shards);
    for (std::size_t i = 0; i < num_shards; ++i) {
        auto s = std::make_unique<Shard>();
        s->max_bytes = per_shard;
        s->probation_max_bytes = std::max<std::size_t>(
            static_cast<std::size_t>(static_cast<double>(per_shard) * prob_ratio), 4096);
        shards_.push_back(std::move(s));
    }
}

bool MemoryTier::Exists(const BlockKey& key) const {
    const auto& shard = *shards_[ShardFor(key)];
    std::lock_guard<std::mutex> lock(shard.mu);
    return shard.index.find(key) != shard.index.end();
}

std::optional<BufferHandle> MemoryTier::Get(const BlockKey& key) {
    auto& shard = *shards_[ShardFor(key)];
    std::lock_guard<std::mutex> lock(shard.mu);
    auto it = shard.index.find(key);
    if (it == shard.index.end()) {
        return std::nullopt;
    }
    auto& entry = *(it->second.it);
    if (entry.freq < 3) {
        ++entry.freq;
    }
    return entry.buffer;
}

void MemoryTier::Put(const BlockKey& key, BufferHandle buf, std::uint8_t priority) {
    if (buf.empty()) return;
    const std::size_t sz = buf.size();
    auto& shard = *shards_[ShardFor(key)];

    std::vector<std::pair<BlockKey, BufferHandle>> evicted;
    {
        std::lock_guard<std::mutex> lock(shard.mu);
        if (sz > shard.max_bytes) {
            // Single block exceeds shard capacity; skip L1 insertion safely.
            return;
        }

        auto existing = shard.index.find(key);
        if (existing != shard.index.end()) {
            // Content-addressed blocks are immutable: bump frequency and return.
            auto& entry = *(existing->second.it);
            if (entry.freq < 3) ++entry.freq;
            return;
        }

        EvictIfNeededLocked(shard, sz, evicted);

        Entry e;
        e.key = key;
        e.buffer = std::move(buf);
        e.freq = (priority == 0) ? 1 : 0;  // High-priority (e.g. system prompt) starts warm
        e.priority = priority;
        e.queue = QueueKind::kProbation;

        shard.probation.push_front(std::move(e));
        shard.index.emplace(key, IndexNode{QueueKind::kProbation, shard.probation.begin()});
        shard.used_bytes += sz;
        shard.probation_bytes += sz;
        total_used_bytes_.fetch_add(sz, std::memory_order_relaxed);
        total_entries_.fetch_add(1, std::memory_order_relaxed);
    }

    if (on_evict_) {
        for (auto& [ek, eb] : evicted) {
            on_evict_(ek, std::move(eb));
        }
    }
}

void MemoryTier::EvictIfNeededLocked(
    Shard& shard,
    std::size_t incoming_bytes,
    std::vector<std::pair<BlockKey, BufferHandle>>& evicted) {
    while (shard.used_bytes + incoming_bytes > shard.max_bytes && !shard.index.empty()) {
        // S3-FIFO: prefer evicting from probation when it exceeds target or main is empty.
        if (!shard.probation.empty() &&
            (shard.probation_bytes >= shard.probation_max_bytes || shard.main_queue.empty())) {
            Entry tail = std::move(shard.probation.back());
            const std::size_t tsz = tail.buffer.size();
            shard.probation.pop_back();
            shard.probation_bytes -= tsz;

            if (tail.freq > 0) {
                // Promote hot probation entry to main queue with reset freq.
                tail.freq = 0;
                tail.queue = QueueKind::kMain;
                shard.main_queue.push_front(std::move(tail));
                shard.index[shard.main_queue.front().key] =
                    IndexNode{QueueKind::kMain, shard.main_queue.begin()};
            } else {
                shard.index.erase(tail.key);
                shard.used_bytes -= tsz;
                total_used_bytes_.fetch_sub(tsz, std::memory_order_relaxed);
                total_entries_.fetch_sub(1, std::memory_order_relaxed);
                total_evictions_.fetch_add(1, std::memory_order_relaxed);
                evicted.emplace_back(tail.key, std::move(tail.buffer));
            }
            continue;
        }

        // Evict from main queue (clock-like second chance using freq counter).
        if (!shard.main_queue.empty()) {
            Entry tail = std::move(shard.main_queue.back());
            const std::size_t tsz = tail.buffer.size();
            shard.main_queue.pop_back();

            if (tail.freq > 0) {
                --tail.freq;
                shard.main_queue.push_front(std::move(tail));
                shard.index[shard.main_queue.front().key] =
                    IndexNode{QueueKind::kMain, shard.main_queue.begin()};
            } else {
                shard.index.erase(tail.key);
                shard.used_bytes -= tsz;
                total_used_bytes_.fetch_sub(tsz, std::memory_order_relaxed);
                total_entries_.fetch_sub(1, std::memory_order_relaxed);
                total_evictions_.fetch_add(1, std::memory_order_relaxed);
                evicted.emplace_back(tail.key, std::move(tail.buffer));
            }
        }
    }
}

bool MemoryTier::Remove(const BlockKey& key) {
    auto& shard = *shards_[ShardFor(key)];
    std::lock_guard<std::mutex> lock(shard.mu);
    auto it = shard.index.find(key);
    if (it == shard.index.end()) return false;

    const std::size_t sz = it->second.it->buffer.size();
    if (it->second.queue == QueueKind::kProbation) {
        shard.probation.erase(it->second.it);
        shard.probation_bytes -= sz;
    } else {
        shard.main_queue.erase(it->second.it);
    }
    shard.index.erase(it);
    shard.used_bytes -= sz;
    total_used_bytes_.fetch_sub(sz, std::memory_order_relaxed);
    total_entries_.fetch_sub(1, std::memory_order_relaxed);
    return true;
}

void MemoryTier::Clear() {
    for (auto& shard_ptr : shards_) {
        std::lock_guard<std::mutex> lock(shard_ptr->mu);
        shard_ptr->probation.clear();
        shard_ptr->main_queue.clear();
        shard_ptr->index.clear();
        shard_ptr->used_bytes = 0;
        shard_ptr->probation_bytes = 0;
    }
    total_used_bytes_.store(0, std::memory_order_relaxed);
    total_entries_.store(0, std::memory_order_relaxed);
}

}  // namespace kvcache::internal
