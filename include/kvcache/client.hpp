#pragma once

#include "kvcache/kvcache.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kvcache {

// Dead-simple turnkey configuration for external SDKs to manage host RAM,
// local NVMe drives, remote storage, and distributed P2P clustering in 3 lines.
struct ClientOptions {
    // Host DRAM quota: "auto:25%", "auto", "8GiB", "512MiB", or "0".
    std::string memory = "auto:25%";

    // Local NVMe directories: e.g. {"/nvme0/kvcache", "/nvme1/kvcache"}.
    // Automatically enables multi-disk striped LogSegment engine + exclusive flock.
    std::vector<std::string> disks;

    // Total NVMe quota across `disks`: "auto:50%" (50% of statvfs free space) or "100GiB".
    std::string disk_quota = "auto:50%";

    // Optional same-host multi-process shared memory pool name (e.g. "gpu-shared").
    std::string shm;
    std::string shm_quota = "256MiB";

    // Optional remote L3 URI:
    //   - "s3://host:port/bucket[/prefix]"          (HTTP/SigV4 S3 / fos-gateway)
    //   - "s3-local:///path/to/local_bucket_dir"    (local filesystem S3 layout)
    //   - "fstore:///path/to/local_fstore_dir"      (FStore chunk-packing local dir)
    //   - "fstore://master_host:port/space_name"    (native FStore cluster)
    //   - "memory://512MiB"                         (in-memory L3 reference pool)
    std::string remote;
    std::string s3_access_key;
    std::string s3_secret_key;

    // Optional distributed coordinator endpoint(s):
    //   - Single master:        "http://m1:9200"
    //   - HA replica pair:      "http://m1:9200,http://m2:9200"
    //   - Sharded HA cluster:   "http://s0a:9200,http://s0b:9200|http://s1a:9200,http://s1b:9200"
    // Automatically partitions directory traffic across shards via 128-vnode consistent hashing!
    std::string master;
    std::string p2p_bind_host = "127.0.0.1";
    std::uint16_t p2p_bind_port = 0;
    // P2P data-plane transport: "auto" (hardware RDMA if available, else TCP), "rdma", or "tcp".
    std::string transport = "auto";
    std::string rdma_device;

    // Optional embedded Prometheus /metrics & /v1/resources HTTP listen address
    // (e.g. "0.0.0.0:9201" or "127.0.0.1:0"). Empty = disabled.
    std::string metrics_listen;

    // Optional L2/L3 compression: "none", "lz", "int8", "fp8", or "int4".
    std::string compression = "none";

    // Optional write policy: "async" (default), "spill", or "sync".
    std::string write_policy = "async";

    // Optional L2 4KiB sector-aligned Direct I/O (Linux O_DIRECT / macOS F_NOCACHE) to bypass OS PageCache.
    bool direct_io = false;

    // Auto-generated as "<hostname>-<pid>" if empty.
    std::string node_id;
};

struct ResolvedResources {
    std::string node_id;
    std::size_t l1_memory_bytes = 0;
    std::size_t shm_memory_bytes = 0;
    std::size_t l2_disk_bytes = 0;
    std::vector<std::string> l2_disk_paths;
    bool l2_direct_io = false;
    bool l2_io_uring = false;
    std::string l3_backend_name;
    std::string p2p_listen_endpoint;
    std::string p2p_transport_mode;
    bool rdma_enabled = false;
    std::string master_endpoint;
    std::string metrics_listen_endpoint;
};

struct HybridClientRestore {
    std::size_t matched_prefix_blocks = 0;
    std::size_t window_start_block = 0;
    std::string recurrent_state;
    std::vector<std::string> window_kv_blocks;
};

// High-level ergonomic SDK Client wrapping KVCacheEngine.
class Client {
public:
    static StatusOr<std::unique_ptr<Client>> Open(const ClientOptions& opts = {});
    static StatusOr<std::unique_ptr<Client>> Open(std::string_view dsl);
    static StatusOr<std::unique_ptr<Client>> OpenFromEnv();
    static StatusOr<std::unique_ptr<Client>> OpenFromFile(const std::string& file_path);

    ~Client();

    Client(const Client&) = delete;
    Client& operator=(const Client&) = delete;

    // --- Ergonomic String-Key Read/Write APIs ---
    Status Put(std::string_view key, const void* data, std::size_t len);
    Status Put(std::string_view key, std::span<const std::byte> data);
    Status PutStr(std::string_view key, std::string_view value);
    Status BatchPutStr(std::span<const std::pair<std::string_view, std::string_view>> kvs);

    // Contiguous Prefix Segment Put/Get: packs `kvs` (equal-length blocks) into one contiguous
    // slab and registers ONE single compressed PrefixSegment record on kvcache_master!
    Status PutPrefixSegmentStr(std::span<const std::pair<std::string_view, std::string_view>> kvs);
    std::vector<StatusOr<std::string>> GetPrefixSegmentStr(std::span<const std::string_view> keys);

    StatusOr<std::vector<std::byte>> Get(std::string_view key, Tier* out_tier = nullptr);
    StatusOr<std::string> GetStr(std::string_view key, Tier* out_tier = nullptr);
    std::vector<StatusOr<std::string>> BatchGetStr(std::span<const std::string_view> keys);
    std::future<std::vector<StatusOr<std::string>>> BatchGetAsyncStr(
        std::vector<std::string> keys);
    StatusOr<std::size_t> GetInto(std::string_view key, void* dst, std::size_t dst_cap,
                                  Tier* out_tier = nullptr);

    // Position-Independent RAG Chunk Cache APIs (CacheBlend-style arbitrary chunk order reuse):
    Status PutRagChunk(std::string_view namespace_id,
                       std::string_view model_id,
                       std::string_view kv_layout_sig,
                       std::span<const std::int32_t> chunk_tokens,
                       std::span<const std::byte> kv_payload,
                       std::uint16_t layer_group_id = 0xFFFF);

    std::vector<StatusOr<std::vector<std::byte>>> BatchGetRagChunks(
        std::string_view namespace_id,
        std::string_view model_id,
        std::string_view kv_layout_sig,
        std::span<const std::span<const std::int32_t>> chunks_tokens,
        std::uint16_t layer_group_id = 0xFFFF);

    // Hybrid Mamba/Linear-Attention + Sliding-Window Attention (SWA) Checkpoint APIs:
    Status PutHybridCheckpointStr(
        std::string_view prefix_tail_key,
        std::string_view recurrent_state,
        std::span<const std::pair<std::string_view, std::string_view>> window_kvs,
        std::string_view state_tag = "mamba_ssm_v1");

    StatusOr<HybridClientRestore> RestoreHybridCheckpointStr(
        std::span<const std::string_view> prefix_keys,
        std::size_t swa_window_blocks = 0,
        std::string_view state_tag = "mamba_ssm_v1");

    // Zero-copy read returning pinned L1 slab handle directly.
    StatusOr<BufferHandle> GetZeroCopy(std::string_view key, Tier* out_tier = nullptr);

    bool Exists(std::string_view key);
    std::size_t MatchPrefix(std::span<const std::string_view> prefix_keys);

    // Explicit L1 DRAM Pinning & Live Runtime Scaling.
    bool Pin(std::string_view key);
    bool Unpin(std::string_view key);
    bool IsPinned(std::string_view key) const;
    Status ResizeMemory(std::string_view new_memory_quota);
    void SetLoadFactor(double load_factor);
    void EvictL1(std::string_view key);

    // Portable `.kvpack` snapshot export & cold-pod warmup (with CRC32C integrity check).
    StatusOr<std::size_t> ExportPack(std::span<const std::string_view> keys,
                                     const std::string& pack_file_path);
    StatusOr<std::size_t> WarmupFromPack(const std::string& pack_file_path,
                                         bool pin_in_l1 = false);

    // Prefill-Decode (P/D) Disaggregation Direct Push & Zero-Copy Target Streaming.
    Status PushToPeer(const std::string& peer_endpoint,
                      std::string_view key,
                      const void* data,
                      std::size_t len);
    Status PushStrToPeer(const std::string& peer_endpoint,
                         std::string_view key,
                         std::string_view value);
    Status BatchPushStrToPeer(
        const std::string& peer_endpoint,
        std::span<const std::pair<std::string_view, std::string_view>> kvs);

    StatusOr<TransferTargetDescriptor> PrepareReceiveTarget(std::size_t capacity_bytes);
    Status ReleaseReceiveTarget(std::uint64_t target_id);
    Status WriteToPeerTarget(const TransferTargetDescriptor& target,
                             std::size_t remote_offset,
                             const void* data,
                             std::size_t len,
                             std::string_view commit_key = {});

    Status Flush(std::uint32_t timeout_ms = 5000);
    EngineStats Stats() const;
    std::string ExportPrometheus() const;
    const ResolvedResources& Resources() const noexcept { return resources_; }
    KVCacheEngine& Engine() noexcept { return *engine_; }

private:
    struct AdminServer;
    Client(std::unique_ptr<KVCacheEngine> engine, ResolvedResources resources);
    std::unique_ptr<KVCacheEngine> engine_;
    ResolvedResources resources_;
    std::unique_ptr<AdminServer> admin_srv_;
};

StatusOr<ClientOptions> ParseClientOptionsDsl(std::string_view dsl);

}  // namespace kvcache
