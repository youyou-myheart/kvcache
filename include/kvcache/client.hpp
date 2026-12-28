#pragma once

#include "kvcache/kvcache.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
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

    // Optional distributed coordinator endpoint(s): "http://m1:9200[,http://m2:9200]".
    // Automatically starts local TCP P2P server, heartbeats, and hotspot diffusion!
    std::string master;
    std::string p2p_bind_host = "127.0.0.1";
    std::uint16_t p2p_bind_port = 0;

    // Optional L2/L3 compression: "none", "lz", or "int8".
    std::string compression = "none";

    // Optional write policy: "async" (default), "spill", or "sync".
    std::string write_policy = "async";

    // Auto-generated as "<hostname>-<pid>" if empty.
    std::string node_id;
};

struct ResolvedResources {
    std::string node_id;
    std::size_t l1_memory_bytes = 0;
    std::size_t shm_memory_bytes = 0;
    std::size_t l2_disk_bytes = 0;
    std::vector<std::string> l2_disk_paths;
    std::string l3_backend_name;
    std::string p2p_listen_endpoint;
    std::string master_endpoint;
};

// High-level ergonomic SDK Client wrapping KVCacheEngine.
class Client {
public:
    // 1. Open from structured ClientOptions.
    static StatusOr<std::unique_ptr<Client>> Open(const ClientOptions& opts = {});

    // 2. Open from semicolon/newline-separated DSL string:
    //    e.g. "memory=auto:20%;disks=/tmp/nvme0,/tmp/nvme1;remote=s3://127.0.0.1:9100/kv"
    static StatusOr<std::unique_ptr<Client>> Open(std::string_view dsl);

    // 3. Open from environment variables:
    //    KVCACHE_CONFIG (full DSL) or KVCACHE_MEMORY / KVCACHE_DISKS / KVCACHE_DISK_QUOTA /
    //    KVCACHE_SHM / KVCACHE_REMOTE / KVCACHE_MASTER / KVCACHE_COMPRESSION.
    static StatusOr<std::unique_ptr<Client>> OpenFromEnv();

    // 4. Open from a simple key=value configuration file.
    static StatusOr<std::unique_ptr<Client>> OpenFromFile(const std::string& file_path);

    ~Client();

    Client(const Client&) = delete;
    Client& operator=(const Client&) = delete;

    // --- Ergonomic String-Key Read/Write APIs (zero BlockKey/BufferHandle boilerplate) ---
    Status Put(std::string_view key, const void* data, std::size_t len);
    Status Put(std::string_view key, std::span<const std::byte> data);
    Status PutStr(std::string_view key, std::string_view value);

    StatusOr<std::vector<std::byte>> Get(std::string_view key, Tier* out_tier = nullptr);
    StatusOr<std::string> GetStr(std::string_view key, Tier* out_tier = nullptr);
    StatusOr<std::size_t> GetInto(std::string_view key, void* dst, std::size_t dst_cap,
                                  Tier* out_tier = nullptr);

    // Zero-copy read returning pinned L1 slab handle directly.
    StatusOr<BufferHandle> GetZeroCopy(std::string_view key, Tier* out_tier = nullptr);

    bool Exists(std::string_view key);
    std::size_t MatchPrefix(std::span<const std::string_view> prefix_keys);
    void EvictL1(std::string_view key);

    Status Flush(std::uint32_t timeout_ms = 5000);
    EngineStats Stats() const;
    std::string ExportPrometheus() const;
    const ResolvedResources& Resources() const noexcept { return resources_; }
    KVCacheEngine& Engine() noexcept { return *engine_; }

private:
    Client(std::unique_ptr<KVCacheEngine> engine, ResolvedResources resources);
    std::unique_ptr<KVCacheEngine> engine_;
    ResolvedResources resources_;
};

// Parses DSL string ("memory=8GiB;disks=/d1,/d2;...") into ClientOptions.
StatusOr<ClientOptions> ParseClientOptionsDsl(std::string_view dsl);

}  // namespace kvcache
