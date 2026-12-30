#include "nvme/nvme_engine.hpp"
#include "common/crc32c.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <future>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <sys/file.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#if defined(__linux__) && __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#define KVCACHE_NATIVE_LINUX_IO_URING 1
#endif

namespace kvcache::internal {
namespace {

constexpr std::uint32_t kSegMagic = 0x4B565347u;  // "KVSG"
constexpr std::uint16_t kSegVersion = 1;
constexpr std::uint16_t kFlagAligned4K = 0x0001u;
constexpr std::size_t kDirectIoAlign = 4096;

constexpr std::size_t AlignUp4K(std::size_t n) noexcept {
    return (n + (kDirectIoAlign - 1)) & ~(kDirectIoAlign - 1);
}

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

// 4KiB page-aligned DMA buffer required by O_DIRECT / io_uring / F_NOCACHE.
class AlignedIoBuffer {
public:
    AlignedIoBuffer() = default;
    explicit AlignedIoBuffer(std::size_t bytes) { Reset(bytes); }

    ~AlignedIoBuffer() {
        if (ptr_) std::free(ptr_);
    }

    AlignedIoBuffer(const AlignedIoBuffer&) = delete;
    AlignedIoBuffer& operator=(const AlignedIoBuffer&) = delete;

    AlignedIoBuffer(AlignedIoBuffer&& other) noexcept
        : ptr_(other.ptr_), size_(other.size_) {
        other.ptr_ = nullptr;
        other.size_ = 0;
    }

    AlignedIoBuffer& operator=(AlignedIoBuffer&& other) noexcept {
        if (this != &other) {
            if (ptr_) std::free(ptr_);
            ptr_ = other.ptr_;
            size_ = other.size_;
            other.ptr_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    bool Reset(std::size_t bytes) {
        if (ptr_) {
            std::free(ptr_);
            ptr_ = nullptr;
            size_ = 0;
        }
        if (bytes == 0) return true;
        const std::size_t alloc_bytes = AlignUp4K(bytes);
        void* raw = nullptr;
        if (::posix_memalign(&raw, kDirectIoAlign, alloc_bytes) != 0 || !raw) {
            return false;
        }
        ptr_ = static_cast<std::byte*>(raw);
        size_ = bytes;
        return true;
    }

    std::byte* data() noexcept { return ptr_; }
    const std::byte* data() const noexcept { return ptr_; }
    std::size_t size() const noexcept { return size_; }
    bool valid() const noexcept { return ptr_ != nullptr; }

private:
    std::byte* ptr_ = nullptr;
    std::size_t size_ = 0;
};

bool PwriteAll(int fd, const void* buf, std::size_t len, std::uint64_t offset) {
    const auto* p = static_cast<const std::uint8_t*>(buf);
    std::size_t written = 0;
    while (written < len) {
        const ssize_t n = ::pwrite(fd, p + written, len - written,
                                   static_cast<off_t>(offset + written));
        if (n < 0 && errno == EINTR) continue;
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
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        done += static_cast<std::size_t>(n);
    }
    return true;
}

void AdviseDontNeed(int fd, std::uint64_t offset, std::size_t len) {
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
    (void)::posix_fadvise(fd, static_cast<off_t>(offset), static_cast<off_t>(len),
                          POSIX_FADV_DONTNEED);
#else
    (void)fd;
    (void)offset;
    (void)len;
#endif
}

struct BatchIoOp {
    bool is_write = false;
    int fd = -1;
    void* buf = nullptr;
    std::size_t len = 0;
    std::uint64_t offset = 0;
    bool ok = false;
};

// Zero-dependency native Linux io_uring SQ/CQ batch submission queue (3FS USRBIO style).
// Gracefully degrades to pread/pwrite on macOS or seccomp-restricted containers.
class NativeBatchIoExecutor {
public:
    NativeBatchIoExecutor() { TryInit(); }
    ~NativeBatchIoExecutor() { Shutdown(); }

    bool IsIoUringActive() const noexcept { return active_; }

    void ExecuteBatch(std::span<BatchIoOp> ops) {
        if (ops.empty()) return;
#if defined(KVCACHE_NATIVE_LINUX_IO_URING)
        if (active_ && ops.size() > 1) {
            std::lock_guard<std::mutex> lk(ring_mu_);
            std::size_t cursor = 0;
            while (cursor < ops.size()) {
                const std::size_t chunk = std::min<std::size_t>(ops.size() - cursor, sq_entries_);
                if (!SubmitChunkLocked(ops.subspan(cursor, chunk))) {
                    // Fallback any incomplete ops in this chunk via pread/pwrite.
                    for (std::size_t i = 0; i < chunk; ++i) {
                        auto& op = ops[cursor + i];
                        if (!op.ok) {
                            op.ok = op.is_write
                                        ? PwriteAll(op.fd, op.buf, op.len, op.offset)
                                        : PreadAll(op.fd, op.buf, op.len, op.offset);
                        }
                    }
                }
                cursor += chunk;
            }
            return;
        }
#endif
        for (auto& op : ops) {
            op.ok = op.is_write
                        ? PwriteAll(op.fd, op.buf, op.len, op.offset)
                        : PreadAll(op.fd, op.buf, op.len, op.offset);
        }
    }

private:
    void TryInit() {
#if defined(KVCACHE_NATIVE_LINUX_IO_URING) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
        struct io_uring_params params;
        std::memset(&params, 0, sizeof(params));
        const int fd = static_cast<int>(::syscall(__NR_io_uring_setup, 64u, &params));
        if (fd < 0) return;

        sq_ring_sz_ = params.sq_off.array + params.sq_entries * sizeof(unsigned);
        cq_ring_sz_ = params.cq_off.cqes + params.cq_entries * sizeof(struct io_uring_cqe);
        const bool single_mmap = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;
        if (single_mmap) {
            sq_ring_sz_ = std::max(sq_ring_sz_, cq_ring_sz_);
            cq_ring_sz_ = sq_ring_sz_;
        }

        sq_ptr_ = ::mmap(nullptr, sq_ring_sz_, PROT_READ | PROT_WRITE,
                         MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
        if (sq_ptr_ == MAP_FAILED) {
            sq_ptr_ = nullptr;
            ::close(fd);
            return;
        }
        if (single_mmap) {
            cq_ptr_ = sq_ptr_;
        } else {
            cq_ptr_ = ::mmap(nullptr, cq_ring_sz_, PROT_READ | PROT_WRITE,
                             MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
            if (cq_ptr_ == MAP_FAILED) {
                cq_ptr_ = nullptr;
                ::munmap(sq_ptr_, sq_ring_sz_);
                sq_ptr_ = nullptr;
                ::close(fd);
                return;
            }
        }

        sqes_sz_ = params.sq_entries * sizeof(struct io_uring_sqe);
        void* sqe_map = ::mmap(nullptr, sqes_sz_, PROT_READ | PROT_WRITE,
                               MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
        if (sqe_map == MAP_FAILED) {
            if (cq_ptr_ && cq_ptr_ != sq_ptr_) ::munmap(cq_ptr_, cq_ring_sz_);
            ::munmap(sq_ptr_, sq_ring_sz_);
            sq_ptr_ = nullptr;
            cq_ptr_ = nullptr;
            ::close(fd);
            return;
        }

        ring_fd_ = fd;
        sq_entries_ = params.sq_entries;
        auto* sbase = static_cast<std::uint8_t*>(sq_ptr_);
        auto* cbase = static_cast<std::uint8_t*>(cq_ptr_);
        sq_head_ = reinterpret_cast<unsigned*>(sbase + params.sq_off.head);
        sq_tail_ = reinterpret_cast<unsigned*>(sbase + params.sq_off.tail);
        sq_mask_ = reinterpret_cast<unsigned*>(sbase + params.sq_off.ring_mask);
        sq_array_ = reinterpret_cast<unsigned*>(sbase + params.sq_off.array);
        sqes_ = static_cast<struct io_uring_sqe*>(sqe_map);

        cq_head_ = reinterpret_cast<unsigned*>(cbase + params.cq_off.head);
        cq_tail_ = reinterpret_cast<unsigned*>(cbase + params.cq_off.tail);
        cq_mask_ = reinterpret_cast<unsigned*>(cbase + params.cq_off.ring_mask);
        cqes_ = reinterpret_cast<struct io_uring_cqe*>(cbase + params.cq_off.cqes);
        active_ = true;
#endif
    }

    void Shutdown() {
#if defined(KVCACHE_NATIVE_LINUX_IO_URING)
        if (sqes_) {
            ::munmap(sqes_, sqes_sz_);
            sqes_ = nullptr;
        }
        if (cq_ptr_ && cq_ptr_ != sq_ptr_) {
            ::munmap(cq_ptr_, cq_ring_sz_);
        }
        if (sq_ptr_) {
            ::munmap(sq_ptr_, sq_ring_sz_);
        }
        cq_ptr_ = nullptr;
        sq_ptr_ = nullptr;
        if (ring_fd_ >= 0) {
            ::close(ring_fd_);
            ring_fd_ = -1;
        }
        active_ = false;
#endif
    }

#if defined(KVCACHE_NATIVE_LINUX_IO_URING) && defined(__NR_io_uring_enter)
    bool SubmitChunkLocked(std::span<BatchIoOp> chunk) {
        unsigned tail = *sq_tail_;
        const unsigned mask = *sq_mask_;
        for (std::size_t i = 0; i < chunk.size(); ++i) {
            const unsigned idx = tail & mask;
            struct io_uring_sqe* sqe = &sqes_[idx];
            std::memset(sqe, 0, sizeof(*sqe));
            sqe->opcode = chunk[i].is_write ? IORING_OP_WRITE : IORING_OP_READ;
            sqe->fd = chunk[i].fd;
            sqe->off = chunk[i].offset;
            sqe->addr = reinterpret_cast<std::uint64_t>(chunk[i].buf);
            sqe->len = static_cast<std::uint32_t>(chunk[i].len);
            sqe->user_data = i;
            sq_array_[idx] = idx;
            ++tail;
        }
        std::atomic_thread_fence(std::memory_order_release);
        *sq_tail_ = tail;

        const unsigned n = static_cast<unsigned>(chunk.size());
        const int ret = static_cast<int>(
            ::syscall(__NR_io_uring_enter, ring_fd_, n, n, IORING_ENTER_GETEVENTS, nullptr, 0));
        if (ret < 0) return false;

        std::atomic_thread_fence(std::memory_order_acquire);
        unsigned chead = *cq_head_;
        const unsigned cmask = *cq_mask_;
        std::size_t reaped = 0;
        while (chead != *cq_tail_) {
            const struct io_uring_cqe& cqe = cqes_[chead & cmask];
            const std::size_t idx = static_cast<std::size_t>(cqe.user_data);
            if (idx < chunk.size() && cqe.res == static_cast<std::int32_t>(chunk[idx].len)) {
                chunk[idx].ok = true;
            }
            ++chead;
            ++reaped;
        }
        std::atomic_thread_fence(std::memory_order_release);
        *cq_head_ = chead;

        bool all_ok = (reaped == chunk.size());
        for (const auto& op : chunk) {
            if (!op.ok) all_ok = false;
        }
        return all_ok;
    }

    std::mutex ring_mu_;
    int ring_fd_ = -1;
    unsigned sq_entries_ = 0;
    std::size_t sq_ring_sz_ = 0;
    std::size_t cq_ring_sz_ = 0;
    std::size_t sqes_sz_ = 0;
    void* sq_ptr_ = nullptr;
    void* cq_ptr_ = nullptr;
    unsigned* sq_head_ = nullptr;
    unsigned* sq_tail_ = nullptr;
    unsigned* sq_mask_ = nullptr;
    unsigned* sq_array_ = nullptr;
    struct io_uring_sqe* sqes_ = nullptr;
    unsigned* cq_head_ = nullptr;
    unsigned* cq_tail_ = nullptr;
    unsigned* cq_mask_ = nullptr;
    struct io_uring_cqe* cqes_ = nullptr;
#endif
    bool active_ = false;
};

std::string SegmentFileName(std::size_t seg_id) {
    std::ostringstream oss;
    oss << "seg_" << std::setw(6) << std::setfill('0') << seg_id << ".kvseg";
    return oss.str();
}

// Single NVMe drive / stripe shard with independent lock, segment ring,
// 4KiB Direct I/O (O_DIRECT / F_NOCACHE), io_uring batch execution,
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
          segment_bytes_(AlignUp4K(std::max<std::size_t>(segment_bytes, 256ULL * 1024ULL))),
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
            int flags = O_RDWR | O_CREAT;
            bool opened_with_odirect = false;
#if defined(O_DIRECT)
            if (use_direct_io_) {
                segments_[i].fd = ::open(segments_[i].path.c_str(), flags | O_DIRECT, 0644);
                if (segments_[i].fd >= 0) {
                    // Verify the underlying filesystem (e.g. XFS/ext4 vs tmpfs) permits 4KiB O_DIRECT writes.
                    const off_t cur_sz = ::lseek(segments_[i].fd, 0, SEEK_END);
                    if (cur_sz == 0) {
                        AlignedIoBuffer probe(kDirectIoAlign);
                        std::memset(probe.data(), 0, kDirectIoAlign);
                        if (::pwrite(segments_[i].fd, probe.data(), kDirectIoAlign, 0) ==
                            static_cast<ssize_t>(kDirectIoAlign)) {
                            (void)::ftruncate(segments_[i].fd, 0);
                            opened_with_odirect = true;
                        } else {
                            ::close(segments_[i].fd);
                            segments_[i].fd = -1;
                        }
                    } else {
                        opened_with_odirect = true;
                    }
                }
            }
#endif
            if (segments_[i].fd < 0) {
                segments_[i].fd = ::open(segments_[i].path.c_str(), flags, 0644);
            }
            if (segments_[i].fd < 0) {
                return Status::IoError("failed to open L2 segment file: " + segments_[i].path);
            }
            if (opened_with_odirect) {
                os_direct_active_ = true;
            }
#ifdef F_NOCACHE
            if (use_direct_io_) {
                if (::fcntl(segments_[i].fd, F_NOCACHE, 1) == 0) {
                    os_direct_active_ = true;
                }
            }
#endif
            if (use_direct_io_) {
                direct_aligned_mode_ = true;
            }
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

        const std::size_t raw_bytes = sizeof(RecordHeader) + loc.length;
        const std::size_t io_bytes = loc.aligned_4k ? AlignUp4K(raw_bytes) : raw_bytes;
        AlignedIoBuffer staging(io_bytes);
        if (!staging.valid()) {
            return Status::ResourceExhausted("failed to allocate 4KiB aligned L2 read buffer");
        }

        BatchIoOp op{/*is_write=*/false, fd, staging.data(), io_bytes, loc.offset, false};
        io_exec_.ExecuteBatch({&op, 1});
        if (!op.ok) {
            return Status::IoError("L2 single-syscall aligned read failed");
        }
        if (use_direct_io_ && !os_direct_active_) {
            AdviseDontNeed(fd, loc.offset, io_bytes);
        }

        return DecodeAndValidateRecord(key, loc, staging.data(), pool);
    }

    std::vector<StatusOr<BufferHandle>> BatchGet(
        std::span<const BlockKey> keys, IBufferPool& pool) {
        std::vector<StatusOr<BufferHandle>> results(
            keys.size(), Status::NotFound("key not in L2 NVMe"));
        if (keys.empty()) return results;

        struct ReadPlan {
            std::size_t result_idx = 0;
            BlockKey key;
            Location loc;
            int fd = -1;
            std::size_t io_bytes = 0;
            AlignedIoBuffer staging;
        };
        std::vector<ReadPlan> plans;
        plans.reserve(keys.size());

        {
            std::lock_guard<std::mutex> lock(mu_);
            for (std::size_t i = 0; i < keys.size(); ++i) {
                auto it = index_.find(keys[i]);
                if (it == index_.end()) continue;
                ++it->second.hits;
                ReadPlan p;
                p.result_idx = i;
                p.key = keys[i];
                p.loc = it->second;
                p.fd = segments_[p.loc.seg_id].fd;
                const std::size_t raw_bytes = sizeof(RecordHeader) + p.loc.length;
                p.io_bytes = p.loc.aligned_4k ? AlignUp4K(raw_bytes) : raw_bytes;
                if (!p.staging.Reset(p.io_bytes)) {
                    results[i] = Status::ResourceExhausted("L2 BatchGet aligned alloc failed");
                    continue;
                }
                plans.push_back(std::move(p));
            }
        }

        if (plans.empty()) return results;

        std::vector<BatchIoOp> ops;
        ops.reserve(plans.size());
        for (auto& p : plans) {
            ops.push_back(BatchIoOp{/*is_write=*/false, p.fd, p.staging.data(),
                                    p.io_bytes, p.loc.offset, false});
        }
        io_exec_.ExecuteBatch(ops);

        for (std::size_t i = 0; i < plans.size(); ++i) {
            auto& p = plans[i];
            if (!ops[i].ok) {
                results[p.result_idx] = Status::IoError("L2 BatchGet read I/O failed");
                continue;
            }
            if (use_direct_io_ && !os_direct_active_) {
                AdviseDontNeed(p.fd, p.loc.offset, p.io_bytes);
            }
            results[p.result_idx] = DecodeAndValidateRecord(
                p.key, p.loc, p.staging.data(), pool);
        }
        return results;
    }

    Status Put(const BlockKey& key, const BufferHandle& buf) {
        if (buf.empty()) return Status::InvalidArgument("empty buffer");
        const std::size_t stride = RecordStride(buf.size());
        if (stride > segment_bytes_) {
            return Status::InvalidArgument("block exceeds L2 segment size");
        }

        const std::uint32_t crc = verify_crc32c_ ? Crc32c(buf.data(), buf.size()) : 0;
        std::lock_guard<std::mutex> lock(mu_);
        if (index_.find(key) != index_.end()) {
            return Status::Ok();
        }
        return PutRawLocked(key, buf.data(), buf.size(), crc, /*initial_hits=*/0);
    }

    Status BatchPut(std::span<const std::pair<BlockKey, BufferHandle>> items) {
        if (items.empty()) return Status::Ok();
        struct PreppedWrite {
            BlockKey key;
            const std::byte* src = nullptr;
            std::size_t len = 0;
            std::size_t stride = 0;
            std::uint32_t crc = 0;
        };
        std::vector<PreppedWrite> prepped;
        prepped.reserve(items.size());
        for (const auto& [k, b] : items) {
            if (b.empty()) return Status::InvalidArgument("empty buffer in L2 BatchPut");
            const std::size_t stride = RecordStride(b.size());
            if (stride > segment_bytes_) {
                return Status::InvalidArgument("block exceeds L2 segment size");
            }
            const std::uint32_t crc = verify_crc32c_ ? Crc32c(b.data(), b.size()) : 0;
            prepped.push_back(PreppedWrite{k, b.data(), b.size(), stride, crc});
        }

        std::lock_guard<std::mutex> lock(mu_);
        struct StagedOp {
            PreppedWrite meta;
            std::uint32_t seg_id = 0;
            std::uint64_t seg_gen = 0;
            int fd = -1;
            std::uint64_t write_off = 0;
            AlignedIoBuffer buf;
        };
        std::vector<StagedOp> staged;
        staged.reserve(prepped.size());

        auto flush_staged = [&]() -> Status {
            if (staged.empty()) return Status::Ok();
            std::vector<BatchIoOp> ops;
            ops.reserve(staged.size());
            for (auto& st : staged) {
                ops.push_back(BatchIoOp{/*is_write=*/true, st.fd, st.buf.data(),
                                        st.meta.stride, st.write_off, false});
            }
            io_exec_.ExecuteBatch(ops);
            Status err = Status::Ok();
            for (std::size_t i = 0; i < staged.size(); ++i) {
                const auto& st = staged[i];
                if (!ops[i].ok) {
                    if (err.ok()) err = Status::IoError("L2 BatchPut io_uring/pwrite failed");
                    continue;
                }
                if (use_direct_io_ && !os_direct_active_) {
                    AdviseDontNeed(st.fd, st.write_off, st.meta.stride);
                }
                segments_[st.seg_id].keys.push_back(st.meta.key);
                index_[st.meta.key] = Location{
                    st.seg_id, st.seg_gen, st.write_off, st.meta.len, 0, direct_aligned_mode_};
                used_bytes_.fetch_add(st.meta.len, std::memory_order_relaxed);
            }
            entry_count_.store(index_.size(), std::memory_order_relaxed);
            staged.clear();
            return err;
        };

        std::unordered_map<BlockKey, bool, BlockKeyHash> seen_in_batch;
        for (const auto& pw : prepped) {
            if (index_.find(pw.key) != index_.end() || seen_in_batch.count(pw.key) > 0) {
                continue;
            }
            seen_in_batch[pw.key] = true;

            if (segments_[active_seg_].write_offset + pw.stride > segment_bytes_) {
                Status fs = flush_staged();
                if (!fs.ok()) return fs;
                RotateSegmentLocked(pw.stride);
            }

            auto& seg = segments_[active_seg_];
            StagedOp sop;
            sop.meta = pw;
            sop.seg_id = seg.id;
            sop.seg_gen = seg.generation;
            sop.fd = seg.fd;
            sop.write_off = seg.write_offset;
            if (!PackRecordToAlignedBuffer(
                    pw.key, pw.src, pw.len, pw.crc, seg.generation, sop.buf)) {
                return Status::ResourceExhausted("failed to allocate L2 aligned write buffer");
            }
            seg.write_offset += pw.stride;
            staged.push_back(std::move(sop));
        }
        return flush_staged();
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
    bool DirectIoActive() const noexcept { return direct_aligned_mode_; }
    bool IoUringActive() const noexcept { return io_exec_.IsIoUringActive(); }

private:
    struct Location {
        std::uint32_t seg_id = 0;
        std::uint64_t generation = 0;
        std::uint64_t offset = 0;
        std::size_t length = 0;
        std::uint32_t hits = 0;
        bool aligned_4k = false;
    };

    struct Segment {
        std::uint32_t id = 0;
        int fd = -1;
        std::string path;
        std::uint64_t generation = 0;
        std::uint64_t write_offset = 0;
        std::vector<BlockKey> keys;
    };

    std::size_t RecordStride(std::size_t payload_len) const noexcept {
        const std::size_t raw = sizeof(RecordHeader) + payload_len;
        return direct_aligned_mode_ ? AlignUp4K(raw) : raw;
    }

    bool PackRecordToAlignedBuffer(const BlockKey& key,
                                   const void* data,
                                   std::size_t len,
                                   std::uint32_t crc,
                                   std::uint64_t generation,
                                   AlignedIoBuffer& out_buf) const {
        const std::size_t raw = sizeof(RecordHeader) + len;
        const std::size_t stride = RecordStride(len);
        if (!out_buf.Reset(stride)) return false;

        RecordHeader hdr{};
        hdr.magic = kSegMagic;
        hdr.version = kSegVersion;
        hdr.flags = direct_aligned_mode_ ? kFlagAligned4K : 0;
        hdr.generation = generation;
        hdr.payload_len = len;
        hdr.crc32c = crc;
        std::memcpy(hdr.key, key.bytes.data(), 32);

        std::memcpy(out_buf.data(), &hdr, sizeof(hdr));
        std::memcpy(out_buf.data() + sizeof(hdr), data, len);
        if (stride > raw) {
            std::memset(out_buf.data() + raw, 0, stride - raw);
        }
        return true;
    }

    StatusOr<BufferHandle> DecodeAndValidateRecord(const BlockKey& key,
                                                   const Location& loc,
                                                   const std::byte* staging,
                                                   IBufferPool& pool) {
        RecordHeader hdr{};
        std::memcpy(&hdr, staging, sizeof(hdr));
        if (hdr.magic != kSegMagic || hdr.version != kSegVersion ||
            hdr.generation != loc.generation || hdr.payload_len != loc.length ||
            std::memcmp(hdr.key, key.bytes.data(), 32) != 0) {
            Remove(key);
            return Status::NotFound("L2 record superseded or invalid");
        }

        const std::byte* payload_ptr = staging + sizeof(RecordHeader);
        if (verify_crc32c_) {
            if (Crc32c(payload_ptr, loc.length) != hdr.crc32c) {
                Remove(key);
                return Status::Corrupted("L2 CRC32C mismatch");
            }
        }

        auto buf_or = pool.Allocate(loc.length);
        if (!buf_or.ok()) return buf_or.status();
        BufferHandle buf = std::move(buf_or).value();
        std::memcpy(buf.data(), payload_ptr, loc.length);
        return buf;
    }

    Status PutRawLocked(const BlockKey& key,
                        const void* data,
                        std::size_t len,
                        std::uint32_t crc,
                        std::uint32_t initial_hits) {
        const std::size_t stride = RecordStride(len);
        if (segments_[active_seg_].write_offset + stride > segment_bytes_) {
            RotateSegmentLocked(stride);
        }

        auto& seg = segments_[active_seg_];
        AlignedIoBuffer staging;
        if (!PackRecordToAlignedBuffer(key, data, len, crc, seg.generation, staging)) {
            return Status::ResourceExhausted("L2 aligned staging allocation failed");
        }

        const std::uint64_t write_off = seg.write_offset;
        BatchIoOp op{/*is_write=*/true, seg.fd, staging.data(), stride, write_off, false};
        io_exec_.ExecuteBatch({&op, 1});
        if (!op.ok) {
            return Status::IoError("L2 segment aligned pwrite failed");
        }
        if (use_direct_io_ && !os_direct_active_) {
            AdviseDontNeed(seg.fd, write_off, stride);
        }

        seg.write_offset += stride;
        seg.keys.push_back(key);
        index_[key] = Location{seg.id, seg.generation, write_off, len,
                               initial_hits, direct_aligned_mode_};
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
                const std::size_t cand_stride = RecordStride(loc.length);
                if (reinsertion_min_hits_ > 0 && loc.hits >= reinsertion_min_hits_ &&
                    reinsert_bytes + cand_stride <= reinsert_budget) {
                    const std::size_t raw_bytes = sizeof(RecordHeader) + loc.length;
                    const std::size_t io_bytes = loc.aligned_4k ? AlignUp4K(raw_bytes) : raw_bytes;
                    AlignedIoBuffer rbuf(io_bytes);
                    if (rbuf.valid() && PreadAll(seg.fd, rbuf.data(), io_bytes, loc.offset)) {
                        RecordHeader hdr{};
                        std::memcpy(&hdr, rbuf.data(), sizeof(hdr));
                        std::vector<std::byte> payload(loc.length);
                        std::memcpy(payload.data(), rbuf.data() + sizeof(RecordHeader), loc.length);
                        hot_to_reinsert.push_back({k, std::move(payload), hdr.crc32c});
                        reinsert_bytes += cand_stride;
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

        for (auto& hc : hot_to_reinsert) {
            const std::size_t stride = RecordStride(hc.payload.size());
            if (seg.write_offset + stride + incoming_record_bytes > segment_bytes_) break;
            AlignedIoBuffer wbuf;
            if (!PackRecordToAlignedBuffer(
                    hc.key, hc.payload.data(), hc.payload.size(), hc.crc, seg.generation, wbuf)) {
                break;
            }
            const std::uint64_t off = seg.write_offset;
            if (PwriteAll(seg.fd, wbuf.data(), stride, off)) {
                seg.write_offset += stride;
                seg.keys.push_back(hc.key);
                index_[hc.key] = Location{
                    seg.id, seg.generation, off, hc.payload.size(), 1, direct_aligned_mode_};
                used_bytes_.fetch_add(hc.payload.size(), std::memory_order_relaxed);
                reinsert_count_.fetch_add(1, std::memory_order_relaxed);
            }
        }
        entry_count_.store(index_.size(), std::memory_order_relaxed);
    }

    void Recover() {
        std::uint64_t max_gen = 0;
        std::size_t newest_seg = 0;
        AlignedIoBuffer page_buf(kDirectIoAlign);

        for (auto& seg : segments_) {
            const off_t file_size = ::lseek(seg.fd, 0, SEEK_END);
            if (file_size < static_cast<off_t>(sizeof(RecordHeader))) {
                seg.write_offset = 0;
                seg.generation = 0;
                continue;
            }
            std::uint64_t off = 0;
            std::uint64_t seg_gen = 0;
            const auto ufile_size = static_cast<std::uint64_t>(file_size);

            while (off + sizeof(RecordHeader) <= ufile_size) {
                RecordHeader hdr{};
                if ((off % kDirectIoAlign == 0) && (off + kDirectIoAlign <= ufile_size) &&
                    page_buf.valid()) {
                    if (!PreadAll(seg.fd, page_buf.data(), kDirectIoAlign, off)) break;
                    std::memcpy(&hdr, page_buf.data(), sizeof(hdr));
                } else if (!os_direct_active_) {
                    if (!PreadAll(seg.fd, &hdr, sizeof(hdr), off)) break;
                } else {
                    break;
                }

                if (hdr.magic != kSegMagic || hdr.version != kSegVersion || hdr.payload_len == 0) {
                    break;
                }
                if (seg_gen == 0) seg_gen = hdr.generation;
                else if (hdr.generation != seg_gen) break;

                const bool rec_aligned = (hdr.flags & kFlagAligned4K) != 0;
                const std::uint64_t raw_rec = sizeof(RecordHeader) + hdr.payload_len;
                const std::uint64_t rec_stride = rec_aligned ? AlignUp4K(raw_rec) : raw_rec;
                if (off + raw_rec > ufile_size) break;

                BlockKey k;
                std::memcpy(k.bytes.data(), hdr.key, 32);
                Location loc{seg.id, seg_gen, off,
                             static_cast<std::size_t>(hdr.payload_len), 0, rec_aligned};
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
                off += rec_stride;
                if (off > ufile_size) off = ufile_size;
            }
            if (direct_aligned_mode_) {
                off = AlignUp4K(off);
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
    bool direct_aligned_mode_ = false;
    bool os_direct_active_ = false;
    int lock_fd_ = -1;
    NativeBatchIoExecutor io_exec_;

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
// independent StripeRings (1 per NVMe mount path) with parallel stripe & io_uring batching.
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

    std::vector<StatusOr<BufferHandle>> BatchGet(
        std::span<const BlockKey> keys, IBufferPool& pool) override {
        if (keys.size() <= 1) {
            return INvmeEngine::BatchGet(keys, pool);
        }
        if (stripes_.size() == 1) {
            return stripes_[0]->BatchGet(keys, pool);
        }

        std::vector<std::vector<BlockKey>> stripe_keys(stripes_.size());
        std::vector<std::vector<std::size_t>> stripe_orig_idx(stripes_.size());
        for (std::size_t i = 0; i < keys.size(); ++i) {
            const std::size_t sid = StripeIdx(keys[i]);
            stripe_keys[sid].push_back(keys[i]);
            stripe_orig_idx[sid].push_back(i);
        }

        std::vector<StatusOr<BufferHandle>> out(
            keys.size(), Status::NotFound("key not in L2 NVMe"));
        for (std::size_t s = 0; s < stripes_.size(); ++s) {
            if (stripe_keys[s].empty()) continue;
            auto sres = stripes_[s]->BatchGet(stripe_keys[s], pool);
            for (std::size_t j = 0; j < sres.size(); ++j) {
                out[stripe_orig_idx[s][j]] = std::move(sres[j]);
            }
        }
        return out;
    }

    Status Put(const BlockKey& key, const BufferHandle& buf) override {
        return StripeFor(key).Put(key, buf);
    }

    Status BatchPut(std::span<const std::pair<BlockKey, BufferHandle>> items) override {
        if (items.size() <= 1) {
            return INvmeEngine::BatchPut(items);
        }
        if (stripes_.size() == 1) {
            return stripes_[0]->BatchPut(items);
        }

        std::vector<std::vector<std::pair<BlockKey, BufferHandle>>> by_stripe(stripes_.size());
        for (const auto& kv : items) {
            by_stripe[StripeIdx(kv.first)].push_back(kv);
        }
        Status first_err = Status::Ok();
        for (std::size_t s = 0; s < stripes_.size(); ++s) {
            if (by_stripe[s].empty()) continue;
            Status st = stripes_[s]->BatchPut(by_stripe[s]);
            if (!st.ok() && first_err.ok()) first_err = st;
        }
        return first_err;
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
    bool DirectIoActive() const noexcept override {
        return !stripes_.empty() && stripes_[0]->DirectIoActive();
    }
    bool IoUringActive() const noexcept override {
        return !stripes_.empty() && stripes_[0]->IoUringActive();
    }

private:
    std::size_t StripeIdx(const BlockKey& key) const noexcept {
        return static_cast<std::size_t>(key.FastHash64()) % stripes_.size();
    }
    StripeRing& StripeFor(const BlockKey& key) {
        return *stripes_[StripeIdx(key)];
    }
    const StripeRing& StripeFor(const BlockKey& key) const {
        return *stripes_[StripeIdx(key)];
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
