#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kvcache {

enum class StatusCode : std::uint8_t {
    kOk = 0,
    kNotFound = 1,
    kInvalidArgument = 2,
    kResourceExhausted = 3,
    kIoError = 4,
    kCorrupted = 5,
    kUnavailable = 6,
    kTimeout = 7,
    kNotSupported = 8,
    kInternal = 9,
};

class Status {
public:
    Status() = default;
    Status(StatusCode code, std::string msg = {})
        : code_(code), message_(std::move(msg)) {}

    static Status Ok() { return {}; }
    static Status NotFound(std::string msg = {}) { return {StatusCode::kNotFound, std::move(msg)}; }
    static Status InvalidArgument(std::string msg) { return {StatusCode::kInvalidArgument, std::move(msg)}; }
    static Status ResourceExhausted(std::string msg) { return {StatusCode::kResourceExhausted, std::move(msg)}; }
    static Status IoError(std::string msg) { return {StatusCode::kIoError, std::move(msg)}; }
    static Status Corrupted(std::string msg) { return {StatusCode::kCorrupted, std::move(msg)}; }
    static Status Unavailable(std::string msg) { return {StatusCode::kUnavailable, std::move(msg)}; }
    static Status Timeout(std::string msg) { return {StatusCode::kTimeout, std::move(msg)}; }
    static Status NotSupported(std::string msg) { return {StatusCode::kNotSupported, std::move(msg)}; }
    static Status Internal(std::string msg) { return {StatusCode::kInternal, std::move(msg)}; }

    bool ok() const noexcept { return code_ == StatusCode::kOk; }
    bool IsNotFound() const noexcept { return code_ == StatusCode::kNotFound; }
    StatusCode code() const noexcept { return code_; }
    const std::string& message() const noexcept { return message_; }

private:
    StatusCode code_ = StatusCode::kOk;
    std::string message_;
};

template <typename T>
class StatusOr {
public:
    StatusOr(Status status) : status_(std::move(status)) {}
    StatusOr(T value) : status_(Status::Ok()), value_(std::move(value)) {}

    bool ok() const noexcept { return status_.ok(); }
    const Status& status() const noexcept { return status_; }
    T& value() & { return *value_; }
    const T& value() const& { return *value_; }
    T&& value() && { return std::move(*value_); }

private:
    Status status_;
    std::optional<T> value_;
};

enum class Tier : std::uint8_t {
    kNone = 0,
    kL1Memory = 1,
    kL2Nvme = 2,
    kL3Backend = 3,
    kPeerL1 = 4,      // Remote peer node L1 DRAM via P2P / RDMA
    kShmL1 = 5,       // Same-host multi-process POSIX shared memory L1
};

// 256-bit immutable content-addressed KVCache block key.
struct BlockKey {
    std::array<std::uint8_t, 32> bytes{};

    bool operator==(const BlockKey& other) const noexcept = default;
    bool operator!=(const BlockKey& other) const noexcept = default;
    bool operator<(const BlockKey& other) const noexcept {
        return std::memcmp(bytes.data(), other.bytes.data(), bytes.size()) < 0;
    }

    std::uint64_t FastHash64() const noexcept {
        std::uint64_t h = 0;
        std::memcpy(&h, bytes.data(), sizeof(h));
        return h;
    }

    std::string ToHex() const;
    static std::optional<BlockKey> FromHex(std::string_view hex);
};

struct BlockKeyHash {
    std::size_t operator()(const BlockKey& k) const noexcept {
        return static_cast<std::size_t>(k.FastHash64());
    }
};

struct PrefixKeyParams {
    std::string_view namespace_id;
    std::string_view model_id;
    std::string_view kv_layout_sig;
    std::uint16_t layer_group_id = 0xFFFF;  // 0xFFFF = full-layer aggregate block
    std::optional<BlockKey> parent_key;
    std::span<const std::int32_t> token_ids;
};

// Deterministic 256-bit content-addressed key for a prefix block.
BlockKey ComputePrefixBlockKey(const PrefixKeyParams& params);

// Position-independent RAG document chunk key parameters (CacheBlend-style):
// Hashes namespace + model + layout + layer_group + chunk tokens WITHOUT parent_key or
// absolute prompt offset so reordered RAG chunks [Doc B, Doc A] hit anywhere in context.
struct ChunkKeyParams {
    std::string_view namespace_id;
    std::string_view model_id;
    std::string_view kv_layout_sig;
    std::uint16_t layer_group_id = 0xFFFF;
    std::span<const std::int32_t> token_ids;
};

BlockKey ComputeChunkBlockKey(const ChunkKeyParams& params);

// Derives a recurrent/SSM/Mamba state checkpoint key cryptographically bound to an exact
// prefix Merkle tail key and state tag (for Hybrid Mamba-Transformer / SWA checkpoints).
BlockKey ComputeHybridStateKey(const BlockKey& prefix_tail_key,
                               std::string_view state_tag = "mamba_ssm_v1");

// Convenience: hash arbitrary string/bytes into a BlockKey (useful for tests/custom keys).
BlockKey HashBytesToBlockKey(std::span<const std::byte> data);
BlockKey HashStringToBlockKey(std::string_view s);

// Zero-copy aligned buffer backing descriptor (aligned with FFS BufferBacking).
struct BufferBacking {
    void* base = nullptr;
    std::size_t capacity = 0;
    std::size_t alignment = 4096;
    bool cuda_pinned = false;
    std::uint32_t rdma_lkey = 0;
    std::uint32_t rdma_rkey = 0;
    std::uint64_t dma_addr = 0;
    std::int32_t io_uring_buf_id = -1;
    std::int32_t shm_fd = -1;
    std::function<void(void*)> deleter;

    ~BufferBacking() {
        if (base && deleter) {
            deleter(base);
            base = nullptr;
        }
    }
};

// Reference-counted zero-copy buffer handle. Holding a BufferHandle pins the
// underlying memory against slab reuse until all handles are released.
class BufferHandle {
public:
    BufferHandle() = default;
    BufferHandle(std::shared_ptr<BufferBacking> backing, std::size_t offset, std::size_t length)
        : backing_(std::move(backing)), offset_(offset), length_(length) {}

    bool empty() const noexcept { return !backing_ || length_ == 0; }
    std::size_t size() const noexcept { return length_; }
    std::size_t capacity() const noexcept {
        return backing_ ? (backing_->capacity - offset_) : 0;
    }
    std::size_t offset() const noexcept { return offset_; }

    std::byte* data() noexcept {
        if (!backing_ || !backing_->base) return nullptr;
        return static_cast<std::byte*>(backing_->base) + offset_;
    }
    const std::byte* data() const noexcept {
        if (!backing_ || !backing_->base) return nullptr;
        return static_cast<const std::byte*>(backing_->base) + offset_;
    }

    std::span<std::byte> mutable_span() noexcept { return {data(), length_}; }
    std::span<const std::byte> span() const noexcept { return {data(), length_}; }

    BufferHandle Slice(std::size_t sub_offset, std::size_t sub_length) const {
        if (!backing_ || sub_offset > length_) return {};
        const std::size_t clamped = std::min(sub_length, length_ - sub_offset);
        return BufferHandle(backing_, offset_ + sub_offset, clamped);
    }

    const BufferBacking* backing() const noexcept { return backing_.get(); }
    bool cuda_pinned() const noexcept { return backing_ && backing_->cuda_pinned; }
    bool rdma_registered() const noexcept { return backing_ && backing_->rdma_lkey != 0; }

private:
    std::shared_ptr<BufferBacking> backing_;
    std::size_t offset_ = 0;
    std::size_t length_ = 0;
};

class IBufferPool {
public:
    virtual ~IBufferPool() = default;
    virtual StatusOr<BufferHandle> Allocate(std::size_t bytes) = 0;
    virtual std::size_t Alignment() const noexcept = 0;
    virtual std::size_t CapacityBytes() const noexcept = 0;
    virtual std::size_t UsedBytes() const noexcept = 0;
};

struct EngineStats {
    std::uint64_t l1_hits = 0;
    std::uint64_t shm_hits = 0;
    std::uint64_t peer_p2p_hits = 0;
    std::uint64_t l2_hits = 0;
    std::uint64_t l3_hits = 0;
    std::uint64_t misses = 0;
    std::uint64_t l1_used_bytes = 0;
    std::uint64_t l1_pinned_bytes = 0;
    std::uint64_t l1_entries = 0;
    std::uint64_t l1_evictions = 0;
    std::uint64_t l2_used_bytes = 0;
    std::uint64_t l2_entries = 0;
    std::uint64_t l2_reclaims = 0;
    std::uint64_t l2_reinsertions = 0;
    std::uint64_t l2_writes = 0;
    std::uint64_t l3_writes = 0;
    std::uint64_t l3_batch_flushes = 0;
    std::uint64_t l3_coalesced_gets = 0;
    std::uint64_t dir_batch_registrations = 0;
    std::uint64_t dir_segment_registrations = 0;
    std::uint64_t peer_segment_hits = 0;
    std::uint64_t p2p_pushes = 0;
    std::uint64_t p2p_direct_target_writes = 0;
    std::uint64_t rdma_registered_slabs = 0;
    std::uint64_t write_dropped = 0;
    std::uint64_t crc_mismatches = 0;
    std::uint64_t singleflight_dedup = 0;
    std::uint64_t negative_cache_hits = 0;
    std::uint64_t compressed_bytes_saved = 0;
    std::uint64_t async_batch_gets = 0;
    bool l2_direct_io_active = false;
    bool l2_io_uring_active = false;
    bool l3_circuit_open = false;
};

}  // namespace kvcache
