#pragma once

#include "kvcache/config.hpp"
#include "kvcache/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace kvcache::internal {

// Internal interface for local L2 NVMe storage engines.
class INvmeEngine {
public:
    virtual ~INvmeEngine() = default;

    virtual bool Exists(const BlockKey& key) const = 0;

    // Reads block into caller-supplied aligned BufferHandle (allocated via pool).
    virtual StatusOr<BufferHandle> Get(const BlockKey& key, IBufferPool& pool) = 0;

    virtual Status Put(const BlockKey& key, const BufferHandle& buf) = 0;
    virtual Status Remove(const BlockKey& key) = 0;

    virtual std::uint64_t UsedBytes() const noexcept = 0;
    virtual std::uint64_t EntryCount() const noexcept = 0;
    virtual std::uint64_t ReclaimCount() const noexcept = 0;
    virtual std::uint64_t ReinsertionCount() const noexcept { return 0; }
};

StatusOr<std::unique_ptr<INvmeEngine>> CreateLogSegmentNvmeEngine(const L2Config& cfg);
StatusOr<std::unique_ptr<INvmeEngine>> CreateDirFileNvmeEngine(const L2Config& cfg);

}  // namespace kvcache::internal
