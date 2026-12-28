#pragma once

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

// Cluster-wide block location directory SPI (in-memory or FStore FMeta backed).
class IClusterDirectory {
public:
    virtual ~IClusterDirectory() = default;

    virtual Status RegisterBlock(const BlockKey& key, const RemoteBlockLocation& loc,
                                 std::uint32_t lease_ttl_ms = 60000) = 0;

    virtual Status UnregisterBlock(const BlockKey& key, const std::string& node_id) = 0;

    virtual StatusOr<std::vector<RemoteBlockLocation>> Lookup(const BlockKey& key) = 0;

    virtual StatusOr<std::vector<std::vector<RemoteBlockLocation>>> BatchLookup(
        std::span<const BlockKey> keys) = 0;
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

// Factories:
std::shared_ptr<IClusterDirectory> CreateInMemoryClusterDirectory();

StatusOr<std::shared_ptr<IP2PTransport>> CreateTcpP2PTransport(
    const std::string& bind_host = "127.0.0.1",
    std::uint16_t bind_port = 0);

}  // namespace kvcache
