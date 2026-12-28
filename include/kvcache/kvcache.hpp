#pragma once

#include "kvcache/backend.hpp"
#include "kvcache/config.hpp"
#include "kvcache/types.hpp"

#include <cstddef>
#include <future>
#include <memory>
#include <span>
#include <vector>

namespace kvcache {

struct RequestOptions {
    std::uint32_t timeout_ms = 5000;
    std::uint8_t priority = 1;
    bool allow_l2 = true;
    bool allow_l3 = true;
};

struct MatchResult {
    std::size_t matched_blocks = 0;   // Longest contiguous prefix hit count
    std::vector<Tier> block_tiers;    // Tier for each matched block [0..matched_blocks)
};

struct GetResult {
    Status status;
    Tier source_tier = Tier::kNone;
    BufferHandle buffer;              // Pinned L1 zero-copy buffer
};

struct PutItem {
    BlockKey key;
    BufferHandle buffer;
    PutOptions opts;
};

class KVCacheEngine {
public:
    static StatusOr<std::unique_ptr<KVCacheEngine>> Create(
        const EngineConfig& config,
        std::shared_ptr<IStorageBackend> l3_backend = nullptr);

    ~KVCacheEngine();

    KVCacheEngine(const KVCacheEngine&) = delete;
    KVCacheEngine& operator=(const KVCacheEngine&) = delete;

    // Allocates an aligned buffer from the L1 slab pool for zero-copy D2H writes.
    StatusOr<BufferHandle> AllocateBuffer(std::size_t bytes);

    // Prefix-aware lookup across L1 -> L2 -> L3. Short-circuits on first miss.
    StatusOr<MatchResult> MatchPrefix(
        std::span<const BlockKey> prefix_keys, const RequestOptions& opts = {});

    // Single and batch retrieval with singleflight deduplication & optional promotion.
    GetResult Get(const BlockKey& key, const RequestOptions& opts = {});
    std::vector<GetResult> BatchGet(
        std::span<const BlockKey> keys, const RequestOptions& opts = {});

    // Non-blocking (under AsyncWriteBehind) insertion into L1 + background L2/L3 spill.
    Status Put(const BlockKey& key, BufferHandle buffer, const PutOptions& opts = {});
    Status BatchPut(std::span<const PutItem> items);

    // Asynchronous prefetch from L2/L3 into L1 pinned memory.
    std::future<Status> PrefetchAsync(
        std::vector<BlockKey> keys, const RequestOptions& opts = {});

    // Removes a block from L1 (useful for testing L2/L3 fallback or explicit invalidation).
    void EvictL1(const BlockKey& key);
    void ClearL1();

    // Waits for pending background L2/L3 flush queues to drain (up to timeout_ms).
    Status Flush(std::uint32_t timeout_ms = 5000);

    EngineStats Stats() const;
    Status Shutdown();

private:
    struct Impl;
    explicit KVCacheEngine(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace kvcache
