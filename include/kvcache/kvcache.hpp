#pragma once

#include "kvcache/backend.hpp"
#include "kvcache/config.hpp"
#include "kvcache/distributed.hpp"
#include "kvcache/metrics.hpp"
#include "kvcache/types.hpp"

#include <cstddef>
#include <future>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace kvcache {

struct RequestOptions {
    std::uint32_t timeout_ms = 5000;
    std::uint8_t priority = 1;
    bool allow_peer_p2p = true;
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
        std::shared_ptr<IStorageBackend> l3_backend = nullptr,
        std::shared_ptr<IClusterDirectory> cluster_dir = nullptr,
        std::shared_ptr<IP2PTransport> p2p_transport = nullptr);

    ~KVCacheEngine();

    KVCacheEngine(const KVCacheEngine&) = delete;
    KVCacheEngine& operator=(const KVCacheEngine&) = delete;

    // Allocates an aligned buffer from the L1 slab pool for zero-copy D2H writes.
    StatusOr<BufferHandle> AllocateBuffer(std::size_t bytes);

    // Prefix-aware lookup across L1 -> SHM -> Peer L1 -> L2 -> L3. Short-circuits on first miss.
    StatusOr<MatchResult> MatchPrefix(
        std::span<const BlockKey> prefix_keys, const RequestOptions& opts = {});

    // Single and batch retrieval with singleflight deduplication & optional promotion.
    GetResult Get(const BlockKey& key, const RequestOptions& opts = {});
    std::vector<GetResult> BatchGet(
        std::span<const BlockKey> keys, const RequestOptions& opts = {});

    // Non-blocking (under AsyncWriteBehind) insertion into L1 + SHM/P2P register + background L2/L3 spill.
    Status Put(const BlockKey& key, BufferHandle buffer, const PutOptions& opts = {});
    Status BatchPut(std::span<const PutItem> items);

    // Contiguous Prefix Segment API (1000+-node metadata compression):
    // Packs `keys.size()` equal-sized blocks into ONE contiguous RDMA-registered slab and
    // registers ONE single PrefixSegment record `[keys.front() .. keys.back()]` on kvcache_master
    // (reducing Master RAM & RPCs by `keys.size()`x, e.g. 32x-64x!).
    Status PutPrefixSegment(std::span<const BlockKey> keys,
                            std::span<const BufferHandle> equal_sized_blocks,
                            const PutOptions& opts = {});

    // Fetches a contiguous prefix segment via local L1 -> 1-RPC Segment Lookup + 1-DMA RDMA Read
    // -> fallback to tier-coalesced BatchGet.
    std::vector<GetResult> GetPrefixSegment(std::span<const BlockKey> keys,
                                            const RequestOptions& opts = {});

    // Asynchronous prefetch from Peer/L2/L3 into L1 pinned memory.
    std::future<Status> PrefetchAsync(
        std::vector<BlockKey> keys, const RequestOptions& opts = {});

    // Explicit L1 DRAM Pin / Unpin (protects critical System Prompts / RAG blocks from eviction).
    bool Pin(const BlockKey& key);
    bool Unpin(const BlockKey& key);
    bool IsPinned(const BlockKey& key) const;

    // Live runtime memory quota scaling & dynamic load factor reporting to kvcache-master.
    void ResizeL1(std::size_t new_max_bytes);
    void SetLoadFactor(double load_factor);

    // --- Prefill-Decode (P/D) Disaggregation Direct Push & One-Sided Target Streaming ---
    std::string P2PEndpoint() const;
    bool SupportsRdma() const noexcept;

    Status PushToPeer(const std::string& peer_endpoint,
                      const BlockKey& key,
                      const BufferHandle& buffer);
    Status BatchPushToPeer(const std::string& peer_endpoint,
                           std::span<const PushBlockItem> items);

    StatusOr<TransferTargetDescriptor> PrepareReceiveTarget(std::size_t capacity_bytes);
    Status ReleaseReceiveTarget(std::uint64_t target_id);

    Status WriteToPeerTarget(const TransferTargetDescriptor& target,
                             std::size_t remote_offset,
                             const BufferHandle& slice,
                             const std::optional<BlockKey>& commit_key = std::nullopt);

    std::future<Status> WriteToPeerTargetAsync(
        TransferTargetDescriptor target,
        std::size_t remote_offset,
        BufferHandle slice,
        std::optional<BlockKey> commit_key = std::nullopt);

    // Removes a block from L1 (useful for testing L2/L3/P2P fallback or explicit invalidation).
    void EvictL1(const BlockKey& key);
    void ClearL1();

    // Waits for pending background L2/L3 flush queues to drain (up to timeout_ms).
    Status Flush(std::uint32_t timeout_ms = 5000);

    EngineStats Stats() const;
    std::string ExportPrometheus() const;
    Status Shutdown();

private:
    struct Impl;
    explicit KVCacheEngine(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace kvcache
