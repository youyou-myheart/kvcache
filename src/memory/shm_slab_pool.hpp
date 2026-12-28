#pragma once

#include "kvcache/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace kvcache::internal {

// Same-host multi-process shared-memory L1 DRAM pool backed by mmap(MAP_SHARED).
// Uses an inter-process atomic ring-slot table with sequence-lock (seqlock)
// protection so multiple inference workers on an 8-GPU host share hot prefix KV
// blocks without duplicating DRAM.
class ShmMemoryTier {
public:
    static StatusOr<std::unique_ptr<ShmMemoryTier>> Open(
        const std::string& shm_name,
        std::size_t max_bytes,
        std::size_t slot_bytes);

    ~ShmMemoryTier();

    ShmMemoryTier(const ShmMemoryTier&) = delete;
    ShmMemoryTier& operator=(const ShmMemoryTier&) = delete;

    bool Exists(const BlockKey& key) const;
    StatusOr<BufferHandle> Get(const BlockKey& key, IBufferPool& pool) const;
    Status Put(const BlockKey& key, const BufferHandle& buf);

    std::string BackingPath() const { return backing_path_; }
    static void Unlink(const std::string& shm_name);

private:
    ShmMemoryTier() = default;

    std::string backing_path_;
    int fd_ = -1;
    void* map_base_ = nullptr;
    std::size_t map_size_ = 0;
    std::size_t num_slots_ = 0;
    std::size_t slot_bytes_ = 0;
};

}  // namespace kvcache::internal
