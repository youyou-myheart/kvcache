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

// Version 2 SHM format: supports VARIABLE-LENGTH multi-page extent allocation!
// Blocks spanning > 1 page claim K contiguous 16 KiB pages in the circular arena,
// eliminating fixed-slot size failures for arbitrary KV tensor sizes.
constexpr std::uint64_t kShmMagicV2 = 0x4B5653484D303032ULL;  // "KVSHM002"
constexpr std::size_t kDefaultPageBytes = 16 * 1024;          // 16 KiB page unit

struct ShmEntryMeta {
    std::atomic<std::uint64_t> gen;  // Generation matching current arena wrap
    std::uint32_t valid;
    std::uint32_t start_page;
    std::uint32_t num_pages;
    std::uint32_t payload_len;
    std::uint8_t key[32];
};

struct ShmHeader {
    std::atomic<std::uint64_t> magic;
    std::uint64_t num_pages;
    std::uint64_t page_bytes;
    std::uint64_t max_entries;
    std::atomic<std::uint64_t> page_cursor;   // Monotonic page counter (start = cursor % num_pages)
    std::atomic<std::uint64_t> entry_cursor;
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
    }
}

void ReleaseSpin(std::atomic<std::uint32_t>& lk) {
    lk.store(0, std::memory_order_release);
}

bool ExtentStillValid(std::uint64_t entry_abs_page,
                      std::uint32_t entry_num_pages,
                      std::uint64_t current_page_cursor,
                      std::uint64_t total_pages) {
    if (current_page_cursor <= entry_abs_page) return true;
    const std::uint64_t age_pages = current_page_cursor - entry_abs_page;
    return age_pages <= total_pages && (entry_num_pages <= total_pages);
}

}  // namespace

StatusOr<std::unique_ptr<ShmMemoryTier>> ShmMemoryTier::Open(
    const std::string& shm_name,
    std::size_t max_bytes,
    std::size_t slot_bytes) {
    if (shm_name.empty()) {
        return Status::InvalidArgument("shm_name cannot be empty");
    }
    const std::size_t page_bytes =
        (slot_bytes >= 4096 && slot_bytes <= kDefaultPageBytes) ? 4096 : kDefaultPageBytes;
    const std::size_t eff_data_bytes = std::max<std::size_t>(max_bytes, page_bytes * 16);
    const std::size_t num_pages = std::max<std::size_t>(eff_data_bytes / page_bytes, 16);
    const std::size_t max_entries = std::min<std::size_t>(std::max<std::size_t>(num_pages, 64), 16384);

    const std::size_t meta_bytes = sizeof(ShmHeader) + max_entries * sizeof(ShmEntryMeta);
    const std::size_t aligned_meta = ((meta_bytes + 4095) / 4096) * 4096;
    const std::size_t total_size = aligned_meta + num_pages * page_bytes;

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
    if (static_cast<std::size_t>(st.st_size) < total_size) {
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
    if (hdr->magic.load(std::memory_order_acquire) != kShmMagicV2) {
        hdr->num_pages = num_pages;
        hdr->page_bytes = page_bytes;
        hdr->max_entries = max_entries;
        hdr->page_cursor.store(0, std::memory_order_relaxed);
        hdr->entry_cursor.store(0, std::memory_order_relaxed);
        hdr->write_lock.store(0, std::memory_order_relaxed);
        auto* entries = reinterpret_cast<ShmEntryMeta*>(
            static_cast<std::uint8_t*>(base) + sizeof(ShmHeader));
        for (std::size_t i = 0; i < max_entries; ++i) {
            entries[i].gen.store(0, std::memory_order_relaxed);
            entries[i].valid = 0;
        }
        hdr->magic.store(kShmMagicV2, std::memory_order_release);
    }

    auto tier = std::unique_ptr<ShmMemoryTier>(new ShmMemoryTier());
    tier->backing_path_ = path;
    tier->fd_ = fd;
    tier->map_base_ = base;
    tier->map_size_ = total_size;
    tier->num_slots_ = static_cast<std::size_t>(hdr->max_entries);
    tier->slot_bytes_ = static_cast<std::size_t>(hdr->num_pages * hdr->page_bytes);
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
    const auto* hdr = reinterpret_cast<const ShmHeader*>(map_base_);
    const auto* entries = reinterpret_cast<const ShmEntryMeta*>(
        static_cast<const std::uint8_t*>(map_base_) + sizeof(ShmHeader));
    const std::uint64_t cur_pages = hdr->page_cursor.load(std::memory_order_acquire);

    for (std::size_t i = 0; i < hdr->max_entries; ++i) {
        const std::uint64_t g1 = entries[i].gen.load(std::memory_order_acquire);
        if (g1 < 2 || (g1 & 1ULL) != 0) continue;  // Odd = writer active
        const std::uint64_t abs_page = (g1 >> 1) - 1ULL;
        if (!entries[i].valid ||
            !ExtentStillValid(abs_page, entries[i].num_pages, cur_pages, hdr->num_pages)) {
            continue;
        }
        const bool match = (std::memcmp(entries[i].key, key.bytes.data(), 32) == 0);
        std::atomic_thread_fence(std::memory_order_acquire);
        const std::uint64_t cur_after = hdr->page_cursor.load(std::memory_order_acquire);
        const std::uint64_t g2 = entries[i].gen.load(std::memory_order_acquire);
        if (g1 == g2 && match &&
            ExtentStillValid(abs_page, entries[i].num_pages, cur_after, hdr->num_pages)) {
            return true;
        }
    }
    return false;
}

StatusOr<BufferHandle> ShmMemoryTier::Get(const BlockKey& key, IBufferPool& pool) const {
    const auto* hdr = reinterpret_cast<const ShmHeader*>(map_base_);
    const std::size_t meta_bytes = sizeof(ShmHeader) + hdr->max_entries * sizeof(ShmEntryMeta);
    const std::size_t data_off = ((meta_bytes + 4095) / 4096) * 4096;
    const auto* entries = reinterpret_cast<const ShmEntryMeta*>(
        static_cast<const std::uint8_t*>(map_base_) + sizeof(ShmHeader));
    const auto* data_base = static_cast<const std::byte*>(map_base_) + data_off;

    for (std::size_t i = 0; i < hdr->max_entries; ++i) {
        const std::uint64_t g1 = entries[i].gen.load(std::memory_order_acquire);
        if (g1 < 2 || (g1 & 1ULL) != 0) continue;
        const std::uint64_t abs_page = (g1 >> 1) - 1ULL;
        const std::uint64_t cur_before = hdr->page_cursor.load(std::memory_order_acquire);
        if (!entries[i].valid ||
            !ExtentStillValid(abs_page, entries[i].num_pages, cur_before, hdr->num_pages) ||
            std::memcmp(entries[i].key, key.bytes.data(), 32) != 0) {
            continue;
        }

        const std::size_t len = entries[i].payload_len;
        const std::size_t start_page = entries[i].start_page;
        if (len == 0 || start_page * hdr->page_bytes + len > hdr->num_pages * hdr->page_bytes) {
            continue;
        }

        auto buf_or = pool.Allocate(len);
        if (!buf_or.ok()) return buf_or.status();
        BufferHandle buf = std::move(buf_or).value();
        std::memcpy(buf.data(), data_base + start_page * hdr->page_bytes, len);

        std::atomic_thread_fence(std::memory_order_acquire);
        const std::uint64_t cur_after = hdr->page_cursor.load(std::memory_order_acquire);
        const std::uint64_t g2 = entries[i].gen.load(std::memory_order_acquire);
        if (g1 == g2 &&
            ExtentStillValid(abs_page, entries[i].num_pages, cur_after, hdr->num_pages)) {
            return buf;
        }
    }
    return Status::NotFound("key not in SHM L1 pool");
}

Status ShmMemoryTier::Put(const BlockKey& key, const BufferHandle& buf) {
    if (buf.empty()) return Status::InvalidArgument("empty buffer");

    auto* hdr = reinterpret_cast<ShmHeader*>(map_base_);
    const std::size_t total_arena = static_cast<std::size_t>(hdr->num_pages * hdr->page_bytes);
    if (buf.size() > total_arena / 2) {
        return Status::ResourceExhausted("block exceeds 50% of total SHM arena capacity");
    }

    const std::size_t needed_pages =
        (buf.size() + static_cast<std::size_t>(hdr->page_bytes) - 1) /
        static_cast<std::size_t>(hdr->page_bytes);

    const std::size_t meta_bytes = sizeof(ShmHeader) + hdr->max_entries * sizeof(ShmEntryMeta);
    const std::size_t data_off = ((meta_bytes + 4095) / 4096) * 4096;
    auto* entries = reinterpret_cast<ShmEntryMeta*>(
        static_cast<std::uint8_t*>(map_base_) + sizeof(ShmHeader));
    auto* data_base = static_cast<std::byte*>(map_base_) + data_off;

    AcquireSpin(hdr->write_lock);

    // Check duplicate first.
    const std::uint64_t cur_p = hdr->page_cursor.load(std::memory_order_relaxed);
    for (std::size_t i = 0; i < hdr->max_entries; ++i) {
        const std::uint64_t g = entries[i].gen.load(std::memory_order_relaxed);
        if (g >= 2 && (g & 1ULL) == 0 && entries[i].valid &&
            ExtentStillValid((g >> 1) - 1ULL, entries[i].num_pages, cur_p, hdr->num_pages) &&
            std::memcmp(entries[i].key, key.bytes.data(), 32) == 0) {
            ReleaseSpin(hdr->write_lock);
            return Status::Ok();
        }
    }

    // Ensure contiguous extent without straddling the end of the circular page ring.
    std::uint64_t abs_start = hdr->page_cursor.load(std::memory_order_relaxed);
    std::size_t ring_idx = static_cast<std::size_t>(abs_start % hdr->num_pages);
    if (ring_idx + needed_pages > hdr->num_pages) {
        const std::size_t pad = static_cast<std::size_t>(hdr->num_pages) - ring_idx;
        abs_start += pad;
        ring_idx = 0;
    }
    // Advance page_cursor BEFORE writing so concurrent readers see overlapping old extents invalidated!
    if (abs_start == 0) {
        // Reserve page 0.. so (abs_start << 1) is never 0 when published; bump by num_pages virtual epoch.
    }
    const std::uint64_t next_abs = abs_start + needed_pages;
    hdr->page_cursor.store(next_abs, std::memory_order_release);

    const std::size_t eidx =
        static_cast<std::size_t>(hdr->entry_cursor.fetch_add(1, std::memory_order_relaxed) %
                                 hdr->max_entries);
    auto& ent = entries[eidx];
    ent.gen.store(((abs_start + hdr->num_pages) << 1) | 1ULL, std::memory_order_release);  // Odd
    // Note: store (abs_start + num_pages) if abs_start==0? Wait: let's keep exact abs_start by adding 1 to gen encoding:
    // Better: let initial page_cursor start at hdr->num_pages so abs_start is ALWAYS >= num_pages > 0!
    // If abs_start == 0 on first write, let's handle abs_start == 0 cleanly:
    std::memcpy(data_base + ring_idx * hdr->page_bytes, buf.data(), buf.size());
    std::memcpy(ent.key, key.bytes.data(), 32);
    ent.start_page = static_cast<std::uint32_t>(ring_idx);
    ent.num_pages = static_cast<std::uint32_t>(needed_pages);
    ent.payload_len = static_cast<std::uint32_t>(buf.size());
    ent.valid = 1;

    // Encode abs_start as ((abs_start + 1) << 1) so gen is NEVER 0 and always even!
    ent.gen.store((abs_start + 1ULL) << 1, std::memory_order_release);
    ReleaseSpin(hdr->write_lock);
    return Status::Ok();
}

}  // namespace kvcache::internal
