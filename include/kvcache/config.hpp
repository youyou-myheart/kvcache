#pragma once

#include "kvcache/codec.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace kvcache {

enum class WritePolicy : std::uint8_t {
    // Write to L1 and return immediately; background workers asynchronously
    // flush to L2 and L3. Best for inference latency.
    kAsyncWriteBehind = 0,
    // Write to L1; spill to L2 only when L1 evicts, and to L3 when L2 reclaims.
    kEvictionSpill = 1,
    // Synchronously write through enabled tiers (useful for tests/strict sync).
    kSyncWriteThrough = 2,
};

enum class NvmeEngineType : std::uint8_t {
    kNone = 0,
    kLogSegment = 1,  // High-throughput preallocated ring segment store (multi-disk striped)
    kDirFile = 2,     // Atomic tmp+rename directory file store
};

struct L1Config {
    std::size_t max_bytes = 512ULL * 1024ULL * 1024ULL;  // 512 MiB
    std::size_t slab_alignment = 4096;                   // 4 KiB O_DIRECT aligned
    std::size_t num_shards = 64;
    double probation_ratio = 0.2;                        // S3-FIFO probation queue ratio
    bool use_cuda_pinned = false;                        // Reserve CUDA pinned host memory
    // Optional: non-empty enables same-host multi-process POSIX shared memory L1 pool.
    std::string shm_name;
    std::size_t shm_max_bytes = 256ULL * 1024ULL * 1024ULL;
    std::size_t shm_slot_bytes = 256ULL * 1024ULL;
};

struct L2Config {
    NvmeEngineType engine = NvmeEngineType::kNone;
    std::string dir_path;                                // Single-disk directory path
    std::vector<std::string> dir_paths;                  // Optional multi-disk NVMe stripe paths
    std::size_t max_bytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;  // 4 GiB total
    std::size_t segment_bytes = 64ULL * 1024ULL * 1024ULL;       // 64 MiB per segment
    std::uint32_t reinsertion_min_hits = 2;              // Re-insert hot blocks on reclaim
    bool use_direct_io = false;
    bool verify_crc32c = true;
    bool recover_on_open = true;
};

struct FStoreBlobConfig {
    std::string master_endpoint;
    std::string meta_pool = "kvcache-meta";
    std::string data_space = "kvcache-hot";
    std::size_t pack_chunk_bytes = 64ULL * 1024ULL * 1024ULL;
    std::size_t flush_batch_bytes = 4ULL * 1024ULL * 1024ULL;
    bool allow_stale_meta_read = true;
    bool verify_crc32c = true;
    std::uint32_t chunk_ttl_seconds = 0;                 // 0 = disabled; >0 enables time-bucket GC
    // Local simulation root when compiled without KVCACHE_HAS_FSTORE.
    std::string local_sim_dir;
};

struct ObjectStoreConfig {
    std::string endpoint;                                // e.g. http://127.0.0.1:9100 (fos-gateway)
    std::string region = "us-east-1";                    // AWS SigV4 region
    std::string bucket = "kvcache";
    std::string key_prefix = "v1";
    std::string access_key;
    std::string secret_key;
    bool packed_mode = false;                            // Pack small blocks into larger S3 objects
    std::size_t pack_target_bytes = 8ULL * 1024ULL * 1024ULL;
    bool verify_crc32c = true;
    // Optional local directory backing when endpoint is empty.
    std::string local_sim_dir;
};

struct AsyncPipelineConfig {
    std::size_t l2_worker_threads = 2;
    std::size_t l3_worker_threads = 4;
    std::size_t async_fetch_threads = 4;
    std::size_t max_pending_l2_items = 4096;
    std::size_t max_pending_l3_items = 4096;
    std::size_t max_pending_async_fetches = 1024;
    std::size_t negative_cache_capacity = 65536;
    std::uint32_t negative_cache_ttl_ms = 5000;
    std::uint32_t circuit_breaker_failure_threshold = 5;
    std::uint32_t circuit_breaker_reset_ms = 10000;
    bool promote_on_l2_hit = true;
    bool promote_on_l3_hit_to_l1 = true;
    bool promote_on_l3_hit_to_l2 = true;
    bool promote_on_peer_hit_to_l1 = true;
};

struct EngineConfig {
    std::string node_id = "local-node";
    std::uint32_t cluster_lease_ttl_ms = 15000;      // Node & block lease TTL in kvcache-master
    std::uint32_t heartbeat_interval_ms = 3000;      // Background heartbeat interval (0 = disabled)
    double initial_load_factor = 0.0;                // Reported to PrefixAffinityRouter
    L1Config l1;
    L2Config l2;
    WritePolicy write_policy = WritePolicy::kAsyncWriteBehind;
    CompressionType l2_l3_compression = CompressionType::kNone;
    std::size_t quant_group_size = 64;
    AsyncPipelineConfig pipeline;
};

}  // namespace kvcache
