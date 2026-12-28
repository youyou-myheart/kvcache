#include "nvme/nvme_engine.hpp"
#include "common/crc32c.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <sys/file.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#if defined(KVCACHE_HAS_IO_URING)
#include <liburing.h>
#endif

namespace kvcache::internal {
namespace {

constexpr std::uint32_t kSegMagic = 0x4B565347u;  // "KVSG"
constexpr std::uint16_t kSegVersion = 1;

struct alignas(8) RecordHeader {
    std::uint32_t magic = kSegMagic;
    std::uint16_t version = kSegVersion;
    std::uint16_t flags = 0;
    std::uint64_t generation = 0;
    std::uint64_t payload_len = 0;
    std::uint32_t crc32c = 0;
    std::uint32_t reserved = 0;
    std::uint8_t key[32]{};
};
static_assert(sizeof(RecordHeader) == 64, "RecordHeader must be 64 bytes");

bool PwriteAll(int fd, const void* buf, std::size_t len, std::uint64_t offset) {
    const auto* p = static_cast<const std::uint8_t*>(buf);
    std::size_t written = 0;
    while (written < len) {
        const ssize_t n = ::pwrite(fd, p + written, len - written,
                                   static_cast<off_t>(offset + written));
        if (n <= 0) return false;
        written += static_cast<std::size_t>(n);
    }
    return true;
}

bool PreadAll(int fd, void* buf, std::size_t len, std::uint64_t offset) {
    auto* p = static_cast<std::uint8_t*>(buf);
    std::size_t done = 0;
    while (done < len) {
        const ssize_t n = ::pread(fd, p + done, len - done,
                                  static_cast<off_t>(offset + done));
        if (n <= 0) return false;
        done += static_cast<std::size_t>(n);
    }
    return true;
}

std::string SegmentFileName(std::size_t seg_id) {
    std::ostringstream oss;
    oss << "seg_" << std::setw(6) << std::setfill('0') << seg_id << ".kvseg";
    return oss.str();
}

// Single NVMe drive / stripe shard with independent lock, segment ring,
// CRC32C verification, and hot-block re-insertion on reclaim.
class StripeRing {
public:
    StripeRing(std::string dir,
               std::size_t max_bytes,
               std::size_t segment_bytes,
               std::uint32_t reinsertion_min_hits,
               bool use_direct_io,
               bool verify_crc32c,
               bool recover_on_open)
        : dir_(std::move(dir)),
          max_bytes_(max_bytes),
          segment_bytes_(std::max<std::size_t>(segment_bytes, 256ULL * 1024ULL)),
          reinsertion_min_hits_(reinsertion_min_hits),
          use_direct_io_(use_direct_io),
          verify_crc32c_(verify_crc32c),
          recover_on_open_(recover_on_open) {}

    ~StripeRing() {
        for (auto& seg : segments_) {
            if (seg.fd >= 0) ::close(seg.fd);
        }
        if (lock_fd_ >= 0) {
            (void)::flock(lock_fd_, LOCK_UN);
            ::close(lock_fd_);
        }
    }

    Status Init() {
        if (dir_.empty()) return Status::InvalidArgument("L2 stripe dir is empty");
        std::error_code ec;
        std::filesystem::create_directories(dir_, ec);
        if (ec) return Status::IoError("failed to create L2 stripe dir: " + ec.message());

        const std::string lock_path = (std::filesystem::path(dir_) / ".kvcache.lock").string();
        lock_fd_ = ::open(lock_path.c_str(), O_RDWR | O_CREAT, 0644);
        if (lock_fd_ < 0) {
            return Status::IoError("failed to open L2 lock file: " + lock_path);
        }
        if (::flock(lock_fd_, LOCK_EX | LOCK_NB) != 0) {
            ::close(lock_fd_);
            lock_fd_ = -1;
            return Status::ResourceExhausted(
                "L2 NVMe directory is already exclusively locked by another kvcache instance: " + dir_);
        }

        const std::size_t num_segs = std::max<std::size_t>(max_bytes_ / segment_bytes_, 2);
        segments_.resize(num_segs);
        for (std::size_t i = 0; i < num_segs; ++i) {
            segments_[i].id = static_cast<std::uint32_t>(i);
            segments_[i].path = (std::filesystem::path(dir_) / SegmentFileName(i)).string();
            segments_[i].fd = ::open(segments_[i].path.c_str(), O_RDWR | O_CREAT, 0644);
            if (segments_[i].fd < 0) {
                return Status::IoError("failed to open L2 segment file: " + segments_[i].path);
            }
#ifdef F_NOCACHE
            if (use_direct_io_) {
                ::fcntl(segments_[i].fd, F_NOCACHE, 1);
            }
#endif
        }

        if (recover_on_open_) {
            Recover();
        } else {
            for (auto& seg : segments_) {
                (void)::ftruncate(seg.fd, 0);
                seg.write_offset = 0;
                seg.generation = 0;
            }
            active_seg_ = 0;
            next_generation_ = 1;
            segments_[0].generation = next_generation_++;
        }
        return Status::Ok();
    }

    bool Exists(const BlockKey& key) const {
        std::lock_guard<std::mutex> lock(mu_);
        return index_.find(key) != index_.end();
    }

    StatusOr<BufferHandle> Get(const BlockKey& key, IBufferPool& pool) {
        Location loc;
        int fd = -1;
        {
            std::lock_guard<std::mutex> lock(mu_);
            auto it = index_.find(key);
            if (it == index_.end()) {
                return Status::NotFound("key not in L2 NVMe");
            }
            ++it->second.hits;
            loc = it->second;
            fd = segments_[loc.seg_id].fd;
        }

        RecordHeader hdr{};
        if (!PreadAll(fd, &hdr, sizeof(hdr), loc.offset)) {
            return Status::IoError("L2 pread header failed");
        }
        if (hdr.magic != kSegMagic || hdr.version != kSegVersion ||
            hdr.generation != loc.generation || hdr.payload_len != loc.length ||
            std::memcmp(hdr.key, key.bytes.data(), 32) != 0) {
            Remove(key);
            return Status::NotFound("L2 record superseded or invalid");
        }

        auto buf_or = pool.Allocate(loc.length);
        if (!buf_or.ok()) return buf_or.status();
        BufferHandle buf = std::move(buf_or).value();

        if (!PreadAll(fd, buf.data(), loc.length, loc.offset + sizeof(RecordHeader))) {
            return Status::IoError("L2 pread payload failed");
        }

        if (verify_crc32c_) {
            if (Crc32c(buf.data(), loc.length) != hdr.crc32c) {
                Remove(key);
                return Status::Corrupted("L2 CRC32C mismatch");
            }
        }
        return buf;
    }

    Status Put(const BlockKey& key, const BufferHandle& buf) {
        if (buf.empty()) return Status::InvalidArgument("empty buffer");
        const std::size_t record_bytes = sizeof(RecordHeader) + buf.size();
        if (record_bytes > segment_bytes_) {
            return Status::InvalidArgument("block exceeds L2 segment size");
        }

        const std::uint32_t crc = verify_crc32c_ ? Crc32c(buf.data(), buf.size()) : 0;
        std::lock_guard<std::mutex> lock(mu_);
        if (index_.find(key) != index_.end()) {
            return Status::Ok();
        }
        return PutRawLocked(key, buf.data(), buf.size(), crc, /*initial_hits=*/0);
    }

    Status Remove(const BlockKey& key) {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = index_.find(key);
        if (it == index_.end()) return Status::Ok();
        used_bytes_.fetch_sub(it->second.length, std::memory_order_relaxed);
        index_.erase(it);
        entry_count_.store(index_.size(), std::memory_order_relaxed);
        return Status::Ok();
    }

    std::uint64_t UsedBytes() const noexcept { return used_bytes_.load(std::memory_order_relaxed); }
    std::uint64_t EntryCount() const noexcept { return entry_count_.load(std::memory_order_relaxed); }
    std::uint64_t ReclaimCount() const noexcept { return reclaim_count_.load(std::memory_order_relaxed); }
    std::uint64_t ReinsertionCount() const noexcept { return reinsert_count_.load(std::memory_order_relaxed); }

private:
    struct Location {
        std::uint32_t seg_id = 0;
        std::uint64_t generation = 0;
        std::uint64_t offset = 0;
        std::size_t length = 0;
        std::uint32_t hits = 0;
    };

    struct Segment {
        std::uint32_t id = 0;
        int fd = -1;
        std::string path;
        std::uint64_t generation = 0;
        std::uint64_t write_offset = 0;
        std::vector<BlockKey> keys;
    };

    Status PutRawLocked(const BlockKey& key,
                        const void* data,
                        std::size_t len,
                        std::uint32_t crc,
                        std::uint32_t initial_hits) {
        const std::size_t record_bytes = sizeof(RecordHeader) + len;
        if (segments_[active_seg_].write_offset + record_bytes > segment_bytes_) {
            RotateSegmentLocked(record_bytes);
        }

        auto& seg = segments_[active_seg_];
        RecordHeader hdr{};
        hdr.magic = kSegMagic;
        hdr.version = kSegVersion;
        hdr.generation = seg.generation;
        hdr.payload_len = len;
        hdr.crc32c = crc;
        std::memcpy(hdr.key, key.bytes.data(), 32);

        const std::uint64_t write_off = seg.write_offset;
        if (!PwriteAll(seg.fd, &hdr, sizeof(hdr), write_off) ||
            !PwriteAll(seg.fd, data, len, write_off + sizeof(hdr))) {
            return Status::IoError("L2 segment pwrite failed");
        }

        seg.write_offset += record_bytes;
        seg.keys.push_back(key);
        index_[key] = Location{seg.id, seg.generation, write_off, len, initial_hits};
        used_bytes_.fetch_add(len, std::memory_order_relaxed);
        entry_count_.store(index_.size(), std::memory_order_relaxed);
        return Status::Ok();
    }

    void RotateSegmentLocked(std::size_t incoming_record_bytes) {
        active_seg_ = (active_seg_ + 1) % segments_.size();
        auto& seg = segments_[active_seg_];

        struct HotCandidate {
            BlockKey key;
            std::vector<std::byte> payload;
            std::uint32_t crc = 0;
        };
        std::vector<HotCandidate> hot_to_reinsert;

        // Collect hot entries (hits >= reinsertion_min_hits_) before reclaiming segment.
        const std::size_t reinsert_budget =
            (segment_bytes_ > incoming_record_bytes)
                ? (segment_bytes_ - incoming_record_bytes) / 2
                : 0;
        std::size_t reinsert_bytes = 0;

        if (!seg.keys.empty()) {
            for (const auto& k : seg.keys) {
                auto it = index_.find(k);
                if (it == index_.end() || it->second.seg_id != seg.id ||
                    it->second.generation != seg.generation) {
                    continue;
                }
                const Location loc = it->second;
                if (reinsertion_min_hits_ > 0 && loc.hits >= reinsertion_min_hits_ &&
                    reinsert_bytes + sizeof(RecordHeader) + loc.length <= reinsert_budget) {
                    RecordHeader hdr{};
                    std::vector<std::byte> payload(loc.length);
                    if (PreadAll(seg.fd, &hdr, sizeof(hdr), loc.offset) &&
                        PreadAll(seg.fd, payload.data(), loc.length, loc.offset + sizeof(hdr))) {
                        hot_to_reinsert.push_back({k, std::move(payload), hdr.crc32c});
                        reinsert_bytes += sizeof(RecordHeader) + loc.length;
                    }
                }
                used_bytes_.fetch_sub(loc.length, std::memory_order_relaxed);
                index_.erase(it);
            }
            seg.keys.clear();
            reclaim_count_.fetch_add(1, std::memory_order_relaxed);
        }

        (void)::ftruncate(seg.fd, 0);
        seg.write_offset = 0;
        seg.generation = next_generation_++;

        // Re-insert hot blocks into the fresh segment with decayed hit counter.
        for (auto& hc : hot_to_reinsert) {
            const std::size_t rec = sizeof(RecordHeader) + hc.payload.size();
            if (seg.write_offset + rec + incoming_record_bytes > segment_bytes_) break;
            RecordHeader hdr{};
            hdr.magic = kSegMagic;
            hdr.version = kSegVersion;
            hdr.generation = seg.generation;
            hdr.payload_len = hc.payload.size();
            hdr.crc32c = hc.crc;
            std::memcpy(hdr.key, hc.key.bytes.data(), 32);

            const std::uint64_t off = seg.write_offset;
            if (PwriteAll(seg.fd, &hdr, sizeof(hdr), off) &&
                PwriteAll(seg.fd, hc.payload.data(), hc.payload.size(), off + sizeof(hdr))) {
                seg.write_offset += rec;
                seg.keys.push_back(hc.key);
                index_[hc.key] = Location{seg.id, seg.generation, off, hc.payload.size(), 1};
                used_bytes_.fetch_add(hc.payload.size(), std::memory_order_relaxed);
                reinsert_count_.fetch_add(1, std::memory_order_relaxed);
            }
        }
        entry_count_.store(index_.size(), std::memory_order_relaxed);
    }

    void Recover() {
        std::uint64_t max_gen = 0;
        std::size_t newest_seg = 0;

        for (auto& seg : segments_) {
            const off_t file_size = ::lseek(seg.fd, 0, SEEK_END);
            if (file_size < static_cast<off_t>(sizeof(RecordHeader))) {
                seg.write_offset = 0;
                seg.generation = 0;
                continue;
            }
            std::uint64_t off = 0;
            std::uint64_t seg_gen = 0;
            while (off + sizeof(RecordHeader) <= static_cast<std::uint64_t>(file_size)) {
                RecordHeader hdr{};
                if (!PreadAll(seg.fd, &hdr, sizeof(hdr), off)) break;
                if (hdr.magic != kSegMagic || hdr.version != kSegVersion || hdr.payload_len == 0) {
                    break;
                }
                if (seg_gen == 0) seg_gen = hdr.generation;
                else if (hdr.generation != seg_gen) break;

                const std::uint64_t rec_len = sizeof(RecordHeader) + hdr.payload_len;
                if (off + rec_len > static_cast<std::uint64_t>(file_size)) break;

                BlockKey k;
                std::memcpy(k.bytes.data(), hdr.key, 32);
                Location loc{seg.id, seg_gen, off, static_cast<std::size_t>(hdr.payload_len), 0};
                auto [it, inserted] = index_.emplace(k, loc);
                if (inserted) {
                    used_bytes_.fetch_add(loc.length, std::memory_order_relaxed);
                    seg.keys.push_back(k);
                } else if (seg_gen > it->second.generation) {
                    used_bytes_.fetch_sub(it->second.length, std::memory_order_relaxed);
                    it->second = loc;
                    used_bytes_.fetch_add(loc.length, std::memory_order_relaxed);
                    seg.keys.push_back(k);
                }
                off += rec_len;
            }
            seg.generation = seg_gen;
            seg.write_offset = off;
            if (seg_gen > max_gen) {
                max_gen = seg_gen;
                newest_seg = seg.id;
            }
        }

        if (max_gen == 0) {
            active_seg_ = 0;
            next_generation_ = 1;
            segments_[0].generation = next_generation_++;
        } else {
            active_seg_ = newest_seg;
            next_generation_ = max_gen + 1;
        }
        entry_count_.store(index_.size(), std::memory_order_relaxed);
    }

    std::string dir_;
    std::size_t max_bytes_;
    std::size_t segment_bytes_;
    std::uint32_t reinsertion_min_hits_;
    bool use_direct_io_;
    bool verify_crc32c_;
    bool recover_on_open_;
    int lock_fd_ = -1;

    mutable std::mutex mu_;
    std::vector<Segment> segments_;
    std::size_t active_seg_ = 0;
    std::uint64_t next_generation_ = 1;
    std::unordered_map<BlockKey, Location, BlockKeyHash> index_;
    std::atomic<std::uint64_t> used_bytes_{0};
    std::atomic<std::uint64_t> entry_count_{0};
    std::atomic<std::uint64_t> reclaim_count_{0};
    std::atomic<std::uint64_t> reinsert_count_{0};
};

// Multi-disk striped LogSegment NVMe engine: routes keys by hash across N
// independent StripeRings (1 per NVMe mount path) for lock-free parallelism.
class MultiStripeLogSegmentNvmeEngine final : public INvmeEngine {
public:
    explicit MultiStripeLogSegmentNvmeEngine(const L2Config& cfg) : cfg_(cfg) {}

    Status Init() {
        std::vector<std::string> dirs = cfg_.dir_paths;
        if (dirs.empty() && !cfg_.dir_path.empty()) {
            dirs.push_back(cfg_.dir_path);
        }
        if (dirs.empty()) {
            return Status::InvalidArgument("L2 LogSegment requires dir_path or dir_paths");
        }

        const std::size_t per_disk_bytes =
            std::max<std::size_t>(cfg_.max_bytes / dirs.size(), cfg_.segment_bytes * 2);

        stripes_.reserve(dirs.size());
        for (const auto& d : dirs) {
            auto s = std::make_unique<StripeRing>(
                d, per_disk_bytes, cfg_.segment_bytes,
                cfg_.reinsertion_min_hits, cfg_.use_direct_io,
                cfg_.verify_crc32c, cfg_.recover_on_open);
            Status st = s->Init();
            if (!st.ok()) return st;
            stripes_.push_back(std::move(s));
        }
        return Status::Ok();
    }

    bool Exists(const BlockKey& key) const override {
        return StripeFor(key).Exists(key);
    }

    StatusOr<BufferHandle> Get(const BlockKey& key, IBufferPool& pool) override {
        return StripeFor(key).Get(key, pool);
    }

    Status Put(const BlockKey& key, const BufferHandle& buf) override {
        return StripeFor(key).Put(key, buf);
    }

    Status Remove(const BlockKey& key) override {
        return StripeFor(key).Remove(key);
    }

    std::uint64_t UsedBytes() const noexcept override {
        std::uint64_t sum = 0;
        for (const auto& s : stripes_) sum += s->UsedBytes();
        return sum;
    }
    std::uint64_t EntryCount() const noexcept override {
        std::uint64_t sum = 0;
        for (const auto& s : stripes_) sum += s->EntryCount();
        return sum;
    }
    std::uint64_t ReclaimCount() const noexcept override {
        std::uint64_t sum = 0;
        for (const auto& s : stripes_) sum += s->ReclaimCount();
        return sum;
    }
    std::uint64_t ReinsertionCount() const noexcept override {
        std::uint64_t sum = 0;
        for (const auto& s : stripes_) sum += s->ReinsertionCount();
        return sum;
    }

private:
    StripeRing& StripeFor(const BlockKey& key) {
        return *stripes_[static_cast<std::size_t>(key.FastHash64()) % stripes_.size()];
    }
    const StripeRing& StripeFor(const BlockKey& key) const {
        return *stripes_[static_cast<std::size_t>(key.FastHash64()) % stripes_.size()];
    }

    L2Config cfg_;
    std::vector<std::unique_ptr<StripeRing>> stripes_;
};

}  // namespace

StatusOr<std::unique_ptr<INvmeEngine>> CreateLogSegmentNvmeEngine(const L2Config& cfg) {
    auto engine = std::make_unique<MultiStripeLogSegmentNvmeEngine>(cfg);
    Status s = engine->Init();
    if (!s.ok()) return s;
    return std::unique_ptr<INvmeEngine>(std::move(engine));
}

}  // namespace kvcache::internal
