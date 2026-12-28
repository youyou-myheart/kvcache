#pragma once

#include "kvcache/config.hpp"
#include "kvcache/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace kvcache {

struct BackendCapabilities {
    bool supports_batch_exists = false;
    bool supports_range_read = false;
    bool supports_zero_copy_iobuf = false;
    bool supports_ttl_gc = false;
    std::size_t optimal_pack_bytes = 4ULL * 1024ULL * 1024ULL;
};

struct IoContext {
    std::uint32_t timeout_ms = 5000;
    std::uint8_t priority = 1;  // 0 = highest (Prefill critical), 3 = background
};

struct GetRequest {
    BlockKey key;
    BufferHandle dst;
    std::size_t* out_len = nullptr;
};

struct PutOptions {
    std::uint8_t priority = 1;
    std::uint32_t ttl_seconds = 0;  // 0 = backend default
};

struct PutRequest {
    BlockKey key;
    BufferHandle src;
    PutOptions opts;
};

// Pluggable L3 shared storage backend SPI.
class IStorageBackend {
public:
    virtual ~IStorageBackend() = default;

    virtual std::string Name() const = 0;
    virtual BackendCapabilities Capabilities() const = 0;

    virtual StatusOr<std::vector<bool>> BatchExists(
        std::span<const BlockKey> keys, const IoContext& ctx = {}) = 0;

    virtual Status Get(
        const BlockKey& key, BufferHandle dst, std::size_t* out_len,
        const IoContext& ctx = {}) = 0;

    virtual std::vector<Status> BatchGet(
        std::span<const GetRequest> reqs, const IoContext& ctx = {});

    virtual Status Put(
        const BlockKey& key, BufferHandle src, const PutOptions& opts = {},
        const IoContext& ctx = {}) = 0;

    virtual std::vector<Status> BatchPut(
        std::span<const PutRequest> reqs, const IoContext& ctx = {});

    virtual Status Delete(const BlockKey& key, const IoContext& ctx = {}) = 0;
};

// Built-in backend factories:
std::shared_ptr<IStorageBackend> CreateMemoryBackend(
    std::size_t max_bytes = 1024ULL * 1024ULL * 1024ULL);

StatusOr<std::shared_ptr<IStorageBackend>> CreateFStoreBlobBackend(const FStoreBlobConfig& cfg);

StatusOr<std::shared_ptr<IStorageBackend>> CreateObjectStoreBackend(const ObjectStoreConfig& cfg);

enum class CompositeWriteMode : std::uint8_t {
    kPrimaryOnly = 0,
    kAllTiers = 1,
};

// Composes multiple L3 backends (e.g., L3a = FStore Blob hot pool, L3b = S3/fos cold pool).
std::shared_ptr<IStorageBackend> CreateCompositeBackend(
    std::vector<std::shared_ptr<IStorageBackend>> backends,
    CompositeWriteMode write_mode = CompositeWriteMode::kPrimaryOnly,
    bool promote_on_fallback_hit = true);

}  // namespace kvcache
