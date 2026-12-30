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

// Restored Hybrid Attention (Mamba / Linear-Attention recurrent state + SWA/Full KV window).
struct HybridMatchResult {
    std::size_t matched_prefix_blocks = 0;   // 0 = no valid (state + KV window) checkpoint found
    std::size_t window_start_block = 0;      // First KV block index loaded (>= 0 when SWA enabled)
    GetResult recurrent_state;               // Recurrent Mamba/SSM state at `matched_prefix_blocks`
    std::vector<GetResult> window_kv_blocks; // Loaded KV blocks for `[window_start_block .. matched_prefix_blocks)`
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

    // Non-blocking asynchronous BatchGet executed on the engine's bounded async fetch pool
    // (enables true layer-by-layer compute/DMA pipelining in vLLM V1 / SGLang connectors).
    std::future<std::vector<GetResult>> BatchGetAsync(
        std::vector<BlockKey> keys, const RequestOptions& opts = {});

    // Non-blocking (under AsyncWriteBehind) insertion into L1 + SHM/P2P register + background L2/L3 spill.
    Status Put(const BlockKey& key, BufferHandle buffer, const PutOptions& opts = {});
    Status BatchPut(std::span<const PutItem> items);

    // Hybrid Mamba/Linear-Attention + Sliding-Window Attention (SWA) Atomic State Checkpoints:
    // Commits trailing/full KV blocks alongside the fixed-size recurrent state bound to `prefix_tail_key`.
    Status PutHybridCheckpoint(const BlockKey& prefix_tail_key,
                               BufferHandle recurrent_state,
                               std::span<const PutItem> window_kv_items,
                               std::string_view state_tag = "mamba_ssm_v1",
                               const PutOptions& state_opts = {});

    // Restores the longest prefix boundary `t` where BOTH the recurrent state at `prefix_keys[t-1]`
    // AND all required KV blocks in `[max(0, t - swa_window_blocks) .. t)` (or `[0 .. t)` when
    // `swa_window_blocks == 0`) are available across L1/SHM/Peer/L2/L3.
    StatusOr<HybridMatchResult> RestoreHybridCheckpoint(
        std::span<const BlockKey> prefix_keys,
        std::size_t swa_window_blocks = 0,
        std::string_view state_tag = "mamba_ssm_v1",
        const RequestOptions& opts = {});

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
