#include "memory/shm_slab_pool.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace kvcache::internal {
namespace {

constexpr std::uint64_t kShmMagic = 0x4B5653484D303031ULL;  // "KVSHM001"

struct ShmSlotMeta {
    std::atomic<std::uint64_t> seq;   // Even = stable, Odd = writer in progress
    std::uint32_t valid;
    std::uint32_t payload_len;
    std::uint8_t key[32];
};

struct ShmHeader {
    std::atomic<std::uint64_t> magic;
    std::atomic<std::uint64_t> init_done;
    std::uint64_t num_slots;
    std::uint64_t slot_bytes;
    std::atomic<std::uint64_t> write_cursor;
    std::atomic<std::uint32_t> write_lock;
    std::uint32_t reserved;
};

std::string ResolveShmPath(const std::string& name) {
    std::string clean;
    for (char c : name) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') || c == '_' || c == '-') {
            clean.push_back(c);
        } else {
            clean.push_back('_');
        }
    }
    if (clean.empty()) clean = "default";
#if defined(__linux__)
    std::error_code ec;
    if (std::filesystem::exists("/dev/shm", ec)) {
        return "/dev/shm/kvcache_shm_" + clean;
    }
#endif
    return (std::filesystem::temp_directory_path() / ("kvcache_shm_" + clean)).string();
}

void AcquireSpin(std::atomic<std::uint32_t>& lk) {
    while (lk.exchange(1, std::memory_order_acquire) != 0) {
        // Yield lightly under contention.
    }
}

void ReleaseSpin(std::atomic<std::uint32_t>& lk) {
    lk.store(0, std::memory_order_release);
}

}  // namespace

StatusOr<std::unique_ptr<ShmMemoryTier>> ShmMemoryTier::Open(
    const std::string& shm_name,
    std::size_t max_bytes,
    std::size_t slot_bytes) {
    if (shm_name.empty()) {
        return Status::InvalidArgument("shm_name cannot be empty");
    }
    const std::size_t eff_slot = std::max<std::size_t>(slot_bytes, 4096);
    const std::size_t eff_slots = std::max<std::size_t>(max_bytes / eff_slot, 4);

    const std::size_t meta_bytes = sizeof(ShmHeader) + eff_slots * sizeof(ShmSlotMeta);
    const std::size_t aligned_meta = ((meta_bytes + 4095) / 4096) * 4096;
    const std::size_t total_size = aligned_meta + eff_slots * eff_slot;

    const std::string path = ResolveShmPath(shm_name);
    int fd = ::open(path.c_str(), O_RDWR | O_CREAT, 0644);
    if (fd < 0) {
        return Status::IoError("failed to open SHM backing file: " + path);
    }

    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        return Status::IoError("fstat failed on SHM file");
    }

    bool created_fresh = (static_cast<std::size_t>(st.st_size) < total_size);
    if (created_fresh) {
        if (::ftruncate(fd, static_cast<off_t>(total_size)) != 0) {
            ::close(fd);
            return Status::IoError("ftruncate failed on SHM file");
        }
    }

    void* base = ::mmap(nullptr, total_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) {
        ::close(fd);
        return Status::IoError("mmap MAP_SHARED failed on SHM file");
    }

    auto* hdr = reinterpret_cast<ShmHeader*>(base);
    if (hdr->magic.load(std::memory_order_acquire) != kShmMagic) {
        hdr->num_slots = eff_slots;
        hdr->slot_bytes = eff_slot;
        hdr->write_cursor.store(0, std::memory_order_relaxed);
        hdr->write_lock.store(0, std::memory_order_relaxed);
        auto* slots = reinterpret_cast<ShmSlotMeta*>(
            static_cast<std::uint8_t*>(base) + sizeof(ShmHeader));
        for (std::size_t i = 0; i < eff_slots; ++i) {
            slots[i].seq.store(0, std::memory_order_relaxed);
            slots[i].valid = 0;
            slots[i].payload_len = 0;
        }
        hdr->init_done.store(1, std::memory_order_release);
        hdr->magic.store(kShmMagic, std::memory_order_release);
    }

    auto tier = std::unique_ptr<ShmMemoryTier>(new ShmMemoryTier());
    tier->backing_path_ = path;
    tier->fd_ = fd;
    tier->map_base_ = base;
    tier->map_size_ = total_size;
    tier->num_slots_ = static_cast<std::size_t>(hdr->num_slots);
    tier->slot_bytes_ = static_cast<std::size_t>(hdr->slot_bytes);
    return tier;
}

ShmMemoryTier::~ShmMemoryTier() {
    if (map_base_ && map_base_ != MAP_FAILED) {
        ::munmap(map_base_, map_size_);
    }
    if (fd_ >= 0) {
        ::close(fd_);
    }
}

void ShmMemoryTier::Unlink(const std::string& shm_name) {
    std::error_code ec;
    std::filesystem::remove(ResolveShmPath(shm_name), ec);
}

bool ShmMemoryTier::Exists(const BlockKey& key) const {
    auto* slots = reinterpret_cast<const ShmSlotMeta*>(
        static_cast<const std::uint8_t*>(map_base_) + sizeof(ShmHeader));
    for (std::size_t i = 0; i < num_slots_; ++i) {
        const std::uint64_t s1 = slots[i].seq.load(std::memory_order_acquire);
        if ((s1 & 1u) != 0) continue;
        const bool match = (slots[i].valid != 0 &&
                            std::memcmp(slots[i].key, key.bytes.data(), 32) == 0);
        std::atomic_thread_fence(std::memory_order_acquire);
        const std::uint64_t s2 = slots[i].seq.load(std::memory_order_acquire);
        if (s1 == s2 && match) return true;
    }
    return false;
}

StatusOr<BufferHandle> ShmMemoryTier::Get(const BlockKey& key, IBufferPool& pool) const {
    const std::size_t meta_bytes = sizeof(ShmHeader) + num_slots_ * sizeof(ShmSlotMeta);
    const std::size_t data_base_off = ((meta_bytes + 4095) / 4096) * 4096;
    auto* slots = reinterpret_cast<const ShmSlotMeta*>(
        static_cast<const std::uint8_t*>(map_base_) + sizeof(ShmHeader));
    const auto* data_base = static_cast<const std::byte*>(map_base_) + data_base_off;

    for (std::size_t i = 0; i < num_slots_; ++i) {
        for (int retry = 0; retry < 3; ++retry) {
            const std::uint64_t s1 = slots[i].seq.load(std::memory_order_acquire);
            if ((s1 & 1u) != 0) continue;
            if (slots[i].valid == 0 ||
                std::memcmp(slots[i].key, key.bytes.data(), 32) != 0) {
                break;
            }
            const std::size_t len = slots[i].payload_len;
            if (len == 0 || len > slot_bytes_) break;

            auto buf_or = pool.Allocate(len);
            if (!buf_or.ok()) return buf_or.status();
            BufferHandle buf = std::move(buf_or).value();
            std::memcpy(buf.data(), data_base + i * slot_bytes_, len);

            std::atomic_thread_fence(std::memory_order_acquire);
            const std::uint64_t s2 = slots[i].seq.load(std::memory_order_acquire);
            if (s1 == s2) {
                return buf;
            }
        }
    }
    return Status::NotFound("key not in SHM L1 pool");
}

Status ShmMemoryTier::Put(const BlockKey& key, const BufferHandle& buf) {
    if (buf.empty()) return Status::InvalidArgument("empty buffer");
    if (buf.size() > slot_bytes_) {
        return Status::ResourceExhausted("block exceeds SHM slot_bytes");
    }

    auto* hdr = reinterpret_cast<ShmHeader*>(map_base_);
    const std::size_t meta_bytes = sizeof(ShmHeader) + num_slots_ * sizeof(ShmSlotMeta);
    const std::size_t data_base_off = ((meta_bytes + 4095) / 4096) * 4096;
    auto* slots = reinterpret_cast<ShmSlotMeta*>(
        static_cast<std::uint8_t*>(map_base_) + sizeof(ShmHeader));
    auto* data_base = static_cast<std::byte*>(map_base_) + data_base_off;

    AcquireSpin(hdr->write_lock);
    // Avoid duplicate insertion if peer already populated it.
    for (std::size_t i = 0; i < num_slots_; ++i) {
        if (slots[i].valid != 0 && std::memcmp(slots[i].key, key.bytes.data(), 32) == 0) {
            ReleaseSpin(hdr->write_lock);
            return Status::Ok();
        }
    }

    const std::size_t idx =
        static_cast<std::size_t>(hdr->write_cursor.fetch_add(1, std::memory_order_relaxed)) %
        num_slots_;

    auto& slot = slots[idx];
    const std::uint64_t seq = slot.seq.load(std::memory_order_relaxed);
    slot.seq.store(seq + 1, std::memory_order_release);  // Mark odd (writing)

    std::memcpy(data_base + idx * slot_bytes_, buf.data(), buf.size());
    std::memcpy(slot.key, key.bytes.data(), 32);
    slot.payload_len = static_cast<std::uint32_t>(buf.size());
    slot.valid = 1;

    slot.seq.store(seq + 2, std::memory_order_release);  // Mark even (stable)
    ReleaseSpin(hdr->write_lock);
    return Status::Ok();
}

}  // namespace kvcache::internal
