#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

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
    kLogSegment = 1,  // High-throughput preallocated ring segment store
    kDirFile = 2,     // Atomic tmp+rename directory file store
};

struct L1Config {
    std::size_t max_bytes = 512ULL * 1024ULL * 1024ULL;  // 512 MiB
    std::size_t slab_alignment = 4096;                   // 4 KiB O_DIRECT aligned
    std::size_t num_shards = 64;
    double probation_ratio = 0.2;                        // S3-FIFO probation queue ratio
    bool use_cuda_pinned = false;                        // Reserve CUDA pinned host memory
};

struct L2Config {
    NvmeEngineType engine = NvmeEngineType::kNone;
    std::string dir_path;                                // Directory for segment files or dir cache
    std::size_t max_bytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;  // 4 GiB
    std::size_t segment_bytes = 64ULL * 1024ULL * 1024ULL;       // 64 MiB per segment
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
    // Local simulation root when compiled without KVCACHE_HAS_FSTORE.
    std::string local_sim_dir;
};

struct ObjectStoreConfig {
    std::string endpoint;                                // e.g. http://127.0.0.1:9100 (fos-gateway)
    std::string bucket = "kvcache";
    std::string key_prefix = "v1";
    std::string access_key;
    std::string secret_key;
    bool packed_mode = false;                            // Pack small blocks into larger S3 objects
    std::size_t pack_target_bytes = 8ULL * 1024ULL * 1024ULL;
    bool verify_crc32c = true;
    // Local directory backing when compiled without KVCACHE_HAS_S3.
    std::string local_sim_dir;
};

struct AsyncPipelineConfig {
    std::size_t l2_worker_threads = 2;
    std::size_t l3_worker_threads = 4;
    std::size_t max_pending_l2_items = 4096;
    std::size_t max_pending_l3_items = 4096;
    std::size_t negative_cache_capacity = 65536;
    std::uint32_t negative_cache_ttl_ms = 5000;
    std::uint32_t circuit_breaker_failure_threshold = 5;
    std::uint32_t circuit_breaker_reset_ms = 10000;
    bool promote_on_l2_hit = true;
    bool promote_on_l3_hit_to_l1 = true;
    bool promote_on_l3_hit_to_l2 = true;
};

struct EngineConfig {
    L1Config l1;
    L2Config l2;
    WritePolicy write_policy = WritePolicy::kAsyncWriteBehind;
    AsyncPipelineConfig pipeline;
};

}  // namespace kvcache
