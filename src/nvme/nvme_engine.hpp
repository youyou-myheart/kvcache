#pragma once

#include "kvcache/config.hpp"
#include "kvcache/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace kvcache::internal {

// Internal interface for local L2 NVMe storage engines.
class INvmeEngine {
public:
    virtual ~INvmeEngine() = default;

    virtual bool Exists(const BlockKey& key) const = 0;

    // Reads block into caller-supplied aligned BufferHandle (allocated via pool).
    virtual StatusOr<BufferHandle> Get(const BlockKey& key, IBufferPool& pool) = 0;

    // Batched read across multi-disk stripes / Linux io_uring SQE batch submission.
    virtual std::vector<StatusOr<BufferHandle>> BatchGet(
        std::span<const BlockKey> keys, IBufferPool& pool) {
        std::vector<StatusOr<BufferHandle>> out;
        out.reserve(keys.size());
        for (const auto& k : keys) {
            out.push_back(Get(k, pool));
        }
        return out;
    }

    virtual Status Put(const BlockKey& key, const BufferHandle& buf) = 0;

    // Batched write across multi-disk stripes / Linux io_uring SQE batch submission.
    virtual Status BatchPut(
        std::span<const std::pair<BlockKey, BufferHandle>> items) {
        Status first_err = Status::Ok();
        for (const auto& [k, b] : items) {
            Status s = Put(k, b);
            if (!s.ok() && first_err.ok()) first_err = s;
        }
        return first_err;
    }

    virtual Status Remove(const BlockKey& key) = 0;

    virtual std::uint64_t UsedBytes() const noexcept = 0;
    virtual std::uint64_t EntryCount() const noexcept = 0;
    virtual std::uint64_t ReclaimCount() const noexcept = 0;
    virtual std::uint64_t ReinsertionCount() const noexcept { return 0; }
    virtual bool DirectIoActive() const noexcept { return false; }
    virtual bool IoUringActive() const noexcept { return false; }
};

StatusOr<std::unique_ptr<INvmeEngine>> CreateLogSegmentNvmeEngine(const L2Config& cfg);
StatusOr<std::unique_ptr<INvmeEngine>> CreateDirFileNvmeEngine(const L2Config& cfg);

}  // namespace kvcache::internal
