#pragma once

#include "kvcache/metrics.hpp"
#include "kvcache/types.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace kvcache {

// Location of a cached block residing on a peer inference node's L1/L2 memory.
struct RemoteBlockLocation {
    std::string node_id;
    std::string endpoint;         // "host:port" for P2P TCP or RDMA OOB/CM
    Tier tier = Tier::kL1Memory;
    std::uint64_t remote_addr = 0;
    std::uint32_t rkey = 0;       // RDMA MR remote key (when RDMA enabled)
    std::size_t byte_length = 0;
    std::uint64_t expire_ms = 0;
};

struct BlockRegistration {
    BlockKey key;
    RemoteBlockLocation loc;
};

// Compressed contiguous prefix segment record: commits to `block_count` contiguous
// Merkle-chained blocks `[head_key .. tail_key]` stored at `base_loc.remote_addr + i * stride_bytes`.
// Compresses kvcache_master RAM & registration RPC traffic by 16x-128x at 1000+ node scale!
struct PrefixSegmentRegistration {
    BlockKey head_key;
    BlockKey tail_key;
    std::uint32_t block_count = 0;
    std::uint32_t stride_bytes = 0;
    RemoteBlockLocation base_loc;
};

// Cluster-wide block location directory SPI (in-memory, single-master, or consistent-hash
// sharded multi-master cluster `"http://s0a,http://s0b|http://s1a,http://s1b|..."`).
class IClusterDirectory {
public:
    virtual ~IClusterDirectory() = default;

    virtual std::size_t NumShards() const noexcept { return 1; }

    virtual Status RegisterBlock(const BlockKey& key, const RemoteBlockLocation& loc,
                                 std::uint32_t lease_ttl_ms = 60000) = 0;

    virtual Status BatchRegisterBlocks(std::span<const BlockRegistration> items,
                                       std::uint32_t lease_ttl_ms = 60000) {
        Status first_err = Status::Ok();
        for (const auto& item : items) {
            Status s = RegisterBlock(item.key, item.loc, lease_ttl_ms);
            if (!s.ok() && first_err.ok()) first_err = s;
        }
        return first_err;
    }

    // Registers an entire contiguous prefix segment (e.g. 32 or 64 blocks) as ONE compact record!
    virtual Status RegisterPrefixSegment(const PrefixSegmentRegistration& seg,
                                         std::uint32_t lease_ttl_ms = 60000) {
        (void)seg;
        (void)lease_ttl_ms;
        return Status::NotSupported("RegisterPrefixSegment not supported by this directory");
    }

    virtual Status UnregisterPrefixSegment(const BlockKey& head_key,
                                           const BlockKey& tail_key,
                                           const std::string& node_id) {
        (void)head_key;
        (void)tail_key;
        (void)node_id;
        return Status::Ok();
    }

    virtual StatusOr<std::vector<PrefixSegmentRegistration>> LookupPrefixSegment(
        const BlockKey& head_key,
        const BlockKey& tail_key,
        std::uint32_t block_count) {
        (void)head_key;
        (void)tail_key;
        (void)block_count;
        return std::vector<PrefixSegmentRegistration>{};
    }

    virtual Status UnregisterBlock(const BlockKey& key, const std::string& node_id) = 0;

    virtual Status BatchUnregisterBlocks(std::span<const BlockKey> keys,
                                         const std::string& node_id) {
        Status first_err = Status::Ok();
        for (const auto& k : keys) {
            Status s = UnregisterBlock(k, node_id);
            if (!s.ok() && first_err.ok()) first_err = s;
        }
        return first_err;
    }

    virtual StatusOr<std::vector<RemoteBlockLocation>> Lookup(const BlockKey& key) = 0;

    virtual StatusOr<std::vector<std::vector<RemoteBlockLocation>>> BatchLookup(
        std::span<const BlockKey> keys) = 0;

    // Optional node liveness / heartbeat / cache-aware cluster routing hooks.
    virtual Status SendHeartbeat(const NodeRoutingProfile& profile,
                                 std::uint32_t lease_ttl_ms = 15000) {
        (void)profile;
        (void)lease_ttl_ms;
        return Status::Ok();
    }

    virtual Status NodeLeave(const std::string& node_id) {
        (void)node_id;
        return Status::Ok();
    }

    virtual StatusOr<RoutingDecision> RoutePrefix(std::span<const BlockKey> prefix_keys) {
        (void)prefix_keys;
        return Status::NotSupported("RoutePrefix not supported by this directory");
    }
};

// RDMA Memory Region descriptor & slab pool registration hook (caches ibv_mr per slab).
struct RdmaMemoryRegion {
    void* addr = nullptr;
    std::size_t length = 0;
    std::uint32_t lkey = 0;
    std::uint32_t rkey = 0;
    void* mr_handle = nullptr;
};

class IRdmaMemoryRegistrar {
public:
    virtual ~IRdmaMemoryRegistrar() = default;
    virtual StatusOr<RdmaMemoryRegion> RegisterMemory(void* addr, std::size_t length) = 0;
    virtual void DeregisterMemory(const RdmaMemoryRegion& mr) = 0;
    virtual std::size_t RegisteredSlabCount() const noexcept { return 0; }
};

// Pre-registered remote memory window exported by a Decode node so a Prefill node
// can stream layer-by-layer KV slices directly into Decode's L1 slab via RDMA WRITE / P2P!
struct TransferTargetDescriptor {
    std::string node_id;
    std::string endpoint;
    std::uint64_t target_id = 0;
    std::uint64_t remote_addr = 0;
    std::uint32_t rkey = 0;
    std::size_t capacity = 0;

    std::string ToWireString() const;
    static StatusOr<TransferTargetDescriptor> FromWireString(std::string_view wire);
};

struct PushBlockItem {
    BlockKey key;
    BufferHandle buffer;
};

// Peer-to-peer block fetch & Prefill-Decode disaggregation push transport
// (TCP Multi-Stream / RDMA One-Sided Verbs READ & WRITE).
class IP2PTransport {
public:
    using LocalBlockProvider = std::function<std::optional<BufferHandle>(const BlockKey&)>;
    using IncomingBlockHandler =
        std::function<Status(const BlockKey&, const void* data, std::size_t len)>;
    using TargetCommitHandler = std::function<Status(const BlockKey&, BufferHandle)>;

    virtual ~IP2PTransport() = default;

    virtual std::string ListenEndpoint() const = 0;
    virtual bool SupportsRdma() const noexcept = 0;

    virtual std::shared_ptr<IRdmaMemoryRegistrar> MemoryRegistrar() const noexcept {
        return nullptr;
    }

    virtual void SetIncomingBlockHandler(IncomingBlockHandler handler) { (void)handler; }
    virtual void SetTargetCommitHandler(TargetCommitHandler handler) { (void)handler; }

    virtual Status StartServer(LocalBlockProvider provider) = 0;
    virtual void StopServer() = 0;

    // Pull: Fetches a block directly from a peer's L1 DRAM into caller's BufferHandle.
    virtual Status FetchRemote(const RemoteBlockLocation& loc,
                               const BlockKey& key,
                               BufferHandle dst,
                               std::size_t* out_len) = 0;

    // Pull Contiguous Segment: Fetches `total_bytes = block_count * stride_bytes` starting at
    // `base_loc.remote_addr` pinned by `head_key`'s contiguous slab in ONE DMA / stream read!
    virtual Status FetchRemoteSegment(const RemoteBlockLocation& base_loc,
                                      const BlockKey& head_key,
                                      std::size_t total_bytes,
                                      BufferHandle dst) {
        RemoteBlockLocation seg_loc = base_loc;
        seg_loc.byte_length = total_bytes;
        std::size_t actual = 0;
        Status s = FetchRemote(seg_loc, head_key, dst, &actual);
        if (!s.ok()) return s;
        if (actual < total_bytes) {
            return Status::IoError("FetchRemoteSegment returned fewer bytes than segment size");
        }
        return Status::Ok();
    }

    // P/D Disaggregation Push (Keyed): Prefill pushes block(s) directly into Decode peer's L1 DRAM.
    virtual Status PushRemote(const std::string& peer_endpoint,
                              const BlockKey& key,
                              const BufferHandle& src) {
        (void)peer_endpoint;
        (void)key;
        (void)src;
        return Status::NotSupported("PushRemote not supported by this P2P transport");
    }

    virtual Status BatchPushRemote(const std::string& peer_endpoint,
                                   std::span<const PushBlockItem> items) {
        Status first_err = Status::Ok();
        for (const auto& item : items) {
            Status s = PushRemote(peer_endpoint, item.key, item.buffer);
            if (!s.ok() && first_err.ok()) first_err = s;
        }
        return first_err;
    }

    // P/D Disaggregation One-Sided Target Write (Zero-Allocation Decode Handoff):
    virtual StatusOr<TransferTargetDescriptor> ExportReceiveTarget(
        const std::string& node_id, BufferHandle target_buf) {
        (void)node_id;
        (void)target_buf;
        return Status::NotSupported("ExportReceiveTarget not supported by this transport");
    }

    virtual Status UnexportReceiveTarget(std::uint64_t target_id) {
        (void)target_id;
        return Status::Ok();
    }

    virtual Status WriteRemoteTarget(const TransferTargetDescriptor& target,
                                     std::size_t remote_offset,
                                     const void* src_data,
                                     std::size_t len,
                                     const BlockKey* commit_key = nullptr) {
        (void)target;
        (void)remote_offset;
        (void)src_data;
        (void)len;
        (void)commit_key;
        return Status::NotSupported("WriteRemoteTarget not supported by this transport");
    }
};

// Authoritative per-shard leader lease & monotonic fencing token backed by FStore KV or FHA.
struct ShardLeaderLease {
    std::uint32_t shard_id = 0;
    std::uint64_t config_epoch = 1;       // Cluster shard-map epoch
    std::uint64_t term = 0;               // Strictly monotonic fencing term per shard election
    std::string leader_id;                // Winning master instance ID
    std::string leader_endpoint;          // Winning master HTTP URL ("http://host:port")
    std::uint64_t lease_deadline_ns = 0;  // Local steady_clock deadline for lock-free hot-path fencing
    bool is_leader = false;
};

// Strongly-consistent cluster-wide master shard map stored in FStore KV / FHA directory.
struct ClusterShardTopology {
    std::uint64_t config_epoch = 1;
    std::uint32_t num_shards = 1;
    // Active leader HTTP endpoint for each shard `[0 .. num_shards - 1]` (empty if shard electing).
    std::vector<std::string> shard_leaders;
};

// Pluggable consensus coordinator for kvcache_master leader election, split-brain lease fencing,
// and dynamic multi-shard topology discovery (supports FStore FMeta KV & FStore 5-Voter FHA).
class IMasterCoordinator {
public:
    virtual ~IMasterCoordinator() = default;

    virtual std::string ModeName() const = 0;

    // Campaigns for leadership of `shard_id` or renews an active leader lease.
    // Also registers `(shard_id -> candidate_endpoint)` in the cluster topology when elected.
    virtual StatusOr<ShardLeaderLease> CampaignOrRenew(
        std::uint32_t shard_id,
        std::uint32_t total_shards,
        const std::string& candidate_id,
        const std::string& candidate_endpoint,
        std::uint32_t lease_ttl_ms) = 0;

    // Voluntarily revokes leadership of `shard_id` if currently held by `candidate_id`.
    virtual Status StepDown(std::uint32_t shard_id, const std::string& candidate_id) = 0;

    // Reads the current authoritative cluster shard topology `(config_epoch, shard_leaders)`.
    virtual StatusOr<ClusterShardTopology> FetchTopology() = 0;

    // Atomically advances `config_epoch` and updates `num_shards` for online master shard scaling.
    virtual Status PublishShardCount(std::uint32_t new_num_shards) = 0;
};

// Creates an FStore-backed MasterCoordinator from URI:
//   - "fstore-kv://host:port/pool"                              (Native FStore FMeta KV Lease + CAS)
//   - "fstore-kv:///local/coord/dir"                            (Multi-process atomic FStore-KV local store)
//   - "fstore-fha://host:port/group?voters=h1:p,h2:p,h3:p,h4:p,h5:p[&bootstrap=1]"
//                                                               (Dynamic libfstore_c.so 5-Voter FHA Express Lane)
//   - "fstore-fha:///local/coord/dir"                           (Multi-process 5-voter FHA read-window store)
StatusOr<std::shared_ptr<IMasterCoordinator>> CreateMasterCoordinator(
    const std::string& coordinator_uri);

struct DirectoryServerConfig {
    std::string bind_host = "127.0.0.1";
    std::uint16_t bind_port = 0;          // 0 = ephemeral OS-assigned port
    std::uint32_t default_lease_ttl_ms = 15000;
    double router_load_penalty_weight = 4.0;
    std::string state_file;               // Optional snapshot persistence path across restarts
    // Optional HA peer replica endpoints (e.g. {"http://10.0.0.2:9200"}) for master-to-master
    // background anti-entropy delta/snapshot convergence after restarts or network partitions.
    std::vector<std::string> peer_endpoints;
    std::uint32_t peer_sync_interval_ms = 500;  // 0 = manual SyncFromPeersOnce() only

    // Optional FStore KV / FHA Leader Election & Shard Topology Discovery:
    std::string master_id;                      // Auto-generated if empty
    std::uint32_t shard_id = 0;                 // Shard index `[0 .. total_shards - 1]`
    std::uint32_t total_shards = 1;             // Initial shard count published to coordinator
    std::string coordinator_uri;                // e.g. "fstore-kv://..." or "fstore-fha://..."
    std::uint32_t leader_lease_ttl_ms = 3000;   // Consensus leader lease window TTL
    std::shared_ptr<IMasterCoordinator> coordinator; // Optional pre-built coordinator instance
};

// 64-shard concurrent HTTP distributed coordinator server
// (manages node heartbeats/leases, sharded block directory, batch registration,
// FStore KV/FHA leader election & fencing, anti-entropy peer replication, and routing).
class ClusterDirectoryServer {
public:
    static StatusOr<std::unique_ptr<ClusterDirectoryServer>> Start(
        const DirectoryServerConfig& cfg = {});

    ~ClusterDirectoryServer();

    ClusterDirectoryServer(const ClusterDirectoryServer&) = delete;
    ClusterDirectoryServer& operator=(const ClusterDirectoryServer&) = delete;

    std::string Endpoint() const;  // e.g. "http://127.0.0.1:9200"
    std::uint16_t Port() const noexcept;
    std::uint64_t MutationSeq() const noexcept;
    bool IsLeader() const noexcept;
    std::uint64_t CurrentTerm() const noexcept;
    std::uint64_t ConfigEpoch() const noexcept;
    std::string CurrentLeaderEndpoint() const;
    Status StepDown();
    Status TickCoordinatorOnce();
    void SetCoordinatorPaused(bool paused) noexcept;
    Status SyncFromPeersOnce();
    void Stop();

private:
    struct Impl;
    explicit ClusterDirectoryServer(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

struct RdmaTransportOptions {
    std::string bind_host = "127.0.0.1";
    std::uint16_t bind_port = 0;
    std::string preferred_device;          // e.g. "mlx5_0"; empty = auto-select active NIC
    std::uint8_t ib_port = 1;
    int gid_index = 0;
    bool enable_soft_rdma_fallback = true; // Verified Soft-RDMA MR engine when hardware NIC absent
};

// Factories:
std::shared_ptr<IClusterDirectory> CreateInMemoryClusterDirectory();

// HTTP client speaking to ClusterDirectoryServer / kvcache_master.
StatusOr<std::shared_ptr<IClusterDirectory>> CreateHttpClusterDirectory(
    const std::string& master_endpoint,
    std::uint32_t timeout_ms = 3000);

StatusOr<std::shared_ptr<IP2PTransport>> CreateTcpP2PTransport(
    const std::string& bind_host = "127.0.0.1",
    std::uint16_t bind_port = 0);

// RDMA Verbs One-Sided READ/WRITE transport (dynamic libibverbs loader on Linux +
// multi-NIC active port discovery + MR-validated Soft-RDMA engine fallback).
StatusOr<std::shared_ptr<IP2PTransport>> CreateRdmaP2PTransport(
    const RdmaTransportOptions& opts = {});

// Returns true if a hardware InfiniBand / RoCEv2 NIC with active port is detected via libibverbs.
bool ProbeHardwareRdmaAvailable(std::string* out_device_name = nullptr);

}  // namespace kvcache
