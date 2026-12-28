#pragma once

#include "kvcache/metrics.hpp"
#include "kvcache/types.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace kvcache {

// Location of a cached block residing on a peer inference node's L1/L2 memory.
struct RemoteBlockLocation {
    std::string node_id;
    std::string endpoint;         // "host:port" for P2P TCP or RDMA CM
    Tier tier = Tier::kL1Memory;
    std::uint64_t remote_addr = 0;
    std::uint32_t rkey = 0;       // RDMA MR remote key (when RDMA enabled)
    std::size_t byte_length = 0;
    std::uint64_t expire_ms = 0;
};

// Cluster-wide block location directory SPI (in-memory or distributed HTTP master).
class IClusterDirectory {
public:
    virtual ~IClusterDirectory() = default;

    virtual Status RegisterBlock(const BlockKey& key, const RemoteBlockLocation& loc,
                                 std::uint32_t lease_ttl_ms = 60000) = 0;

    virtual Status UnregisterBlock(const BlockKey& key, const std::string& node_id) = 0;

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

// Peer-to-peer block fetch transport (TCP zero-copy / RDMA One-Sided Read).
class IP2PTransport {
public:
    using LocalBlockProvider = std::function<std::optional<BufferHandle>(const BlockKey&)>;

    virtual ~IP2PTransport() = default;

    virtual std::string ListenEndpoint() const = 0;
    virtual bool SupportsRdma() const noexcept = 0;

    virtual Status StartServer(LocalBlockProvider provider) = 0;
    virtual void StopServer() = 0;

    // Fetches a block directly from a peer's L1 DRAM into caller's BufferHandle.
    virtual Status FetchRemote(const RemoteBlockLocation& loc,
                               const BlockKey& key,
                               BufferHandle dst,
                               std::size_t* out_len) = 0;
};

struct DirectoryServerConfig {
    std::string bind_host = "127.0.0.1";
    std::uint16_t bind_port = 0;          // 0 = ephemeral OS-assigned port
    std::uint32_t default_lease_ttl_ms = 15000;
    double router_load_penalty_weight = 4.0;
    std::string state_file;               // Optional snapshot persistence path across restarts
};

// Lightweight standalone/embeddable HTTP distributed coordinator server
// (manages node heartbeats/leases, block directory, and cache-aware routing).
class ClusterDirectoryServer {
public:
    static StatusOr<std::unique_ptr<ClusterDirectoryServer>> Start(
        const DirectoryServerConfig& cfg = {});

    ~ClusterDirectoryServer();

    ClusterDirectoryServer(const ClusterDirectoryServer&) = delete;
    ClusterDirectoryServer& operator=(const ClusterDirectoryServer&) = delete;

    std::string Endpoint() const;  // e.g. "http://127.0.0.1:9200"
    std::uint16_t Port() const noexcept;
    void Stop();

private:
    struct Impl;
    explicit ClusterDirectoryServer(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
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

}  // namespace kvcache
