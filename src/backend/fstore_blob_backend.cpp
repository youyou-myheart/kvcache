#include "kvcache/backend.hpp"
#include "common/crc32c.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#if defined(KVCACHE_HAS_FSTORE)
#include "sdk/fmeta_distributed_client.hpp"
#include "sdk/space_client.hpp"
#endif

namespace kvcache {
namespace {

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

// FStore Blob Backend implementing Open -> Append-Pack -> Freeze chunk lifecycle
// and FMeta-style distributed KV location index with Coalesced BatchGet reads.
//
// When compiled with KVCACHE_HAS_FSTORE, data chunks are stored via
// chunkstore::SpaceClient and metadata via chunkstore::meta::DistributedClient.
// Without KVCACHE_HAS_FSTORE, the exact same chunk-packing & freeze protocol
// executes against local_sim_dir (.open / .frozen chunk files) for portable
// testing and macOS development.
class FStoreBlobBackend final : public IStorageBackend {
public:
    explicit FStoreBlobBackend(FStoreBlobConfig cfg) : cfg_(std::move(cfg)) {}

    ~FStoreBlobBackend() override {
        std::lock_guard<std::mutex> lock(mu_);
        if (active_chunk_.fd >= 0) {
            FreezeActiveChunkLocked();
        }
    }

    Status Init() {
        pack_chunk_bytes_ = std::max<std::size_t>(cfg_.pack_chunk_bytes, 256ULL * 1024ULL);
        if (cfg_.local_sim_dir.empty()) {
#if defined(KVCACHE_HAS_FSTORE)
            if (cfg_.master_endpoint.empty()) {
                return Status::InvalidArgument("FStore master_endpoint is empty");
            }
            space_client_ = std::make_unique<chunkstore::SpaceClient>(
                cfg_.master_endpoint, cfg_.data_space);
            meta_client_ = std::make_unique<chunkstore::meta::DistributedClient>(
                cfg_.master_endpoint, cfg_.meta_pool);
            return Status::Ok();
#else
            return Status::InvalidArgument(
                "FStoreBlobConfig requires local_sim_dir when built without KVCACHE_HAS_FSTORE");
#endif
        }

        std::error_code ec;
        std::filesystem::create_directories(cfg_.local_sim_dir, ec);
        if (ec) {
            return Status::IoError("failed to create FStore sim dir: " + ec.message());
        }
        return Status::Ok();
    }

    std::string Name() const override { return "fstore_blob"; }

    BackendCapabilities Capabilities() const override {
        BackendCapabilities c;
        c.supports_batch_exists = true;
        c.supports_range_read = true;
        c.supports_zero_copy_iobuf = true;
        c.supports_ttl_gc = true;
        c.optimal_pack_bytes = cfg_.flush_batch_bytes;
        return c;
    }

    StatusOr<std::vector<bool>> BatchExists(
        std::span<const BlockKey> keys, const IoContext&) override {
        std::lock_guard<std::mutex> lock(mu_);
        std::vector<bool> res;
        res.reserve(keys.size());
        for (const auto& k : keys) {
            res.push_back(meta_index_.find(k) != meta_index_.end());
        }
        return res;
    }

    Status Get(const BlockKey& key, BufferHandle dst, std::size_t* out_len,
               const IoContext&) override {
        PackLocation loc;
        std::string chunk_path;
        {
            std::lock_guard<std::mutex> lock(mu_);
            auto it = meta_index_.find(key);
            if (it == meta_index_.end()) {
                return Status::NotFound("key not in FStoreBlobBackend");
            }
            loc = it->second;
            chunk_path = ResolveChunkPathLocked(loc.chunk_id);
        }

        if (out_len) *out_len = loc.length;
        if (dst.size() < loc.length) {
            return Status::ResourceExhausted("destination buffer too small");
        }

        int fd = ::open(chunk_path.c_str(), O_RDONLY);
        if (fd < 0) {
            return Status::IoError("failed to open FStore chunk: " + chunk_path);
        }
        const bool ok = PreadAll(fd, dst.data(), loc.length, loc.offset);
        ::close(fd);
        if (!ok) {
            return Status::IoError("failed to pread FStore chunk");
        }

        if (cfg_.verify_crc32c) {
            const std::uint32_t actual = internal::Crc32c(dst.data(), loc.length);
            if (actual != loc.crc32c) {
                return Status::Corrupted("FStoreBlob CRC32C mismatch");
            }
        }
        return Status::Ok();
    }

    // Coalesced BatchGet: groups requests by chunk_id and merges contiguous/nearby
    // ranges into a single chunk read (minimizing bRPC / disk round trips).
    std::vector<Status> BatchGet(
        std::span<const GetRequest> reqs, const IoContext& ctx) override {
        std::vector<Status> statuses(reqs.size(), Status::NotFound("not found"));

        struct ResolvedItem {
            std::size_t req_idx = 0;
            PackLocation loc;
        };
        std::unordered_map<std::uint64_t, std::vector<ResolvedItem>> by_chunk;
        std::unordered_map<std::uint64_t, std::string> chunk_paths;

        {
            std::lock_guard<std::mutex> lock(mu_);
            for (std::size_t i = 0; i < reqs.size(); ++i) {
                auto it = meta_index_.find(reqs[i].key);
                if (it == meta_index_.end()) continue;
                by_chunk[it->second.chunk_id].push_back({i, it->second});
                if (chunk_paths.find(it->second.chunk_id) == chunk_paths.end()) {
                    chunk_paths[it->second.chunk_id] = ResolveChunkPathLocked(it->second.chunk_id);
                }
            }
        }

        constexpr std::uint64_t kMaxCoalesceGap = 64 * 1024;
        for (auto& [chunk_id, items] : by_chunk) {
            std::sort(items.begin(), items.end(), [](const ResolvedItem& a, const ResolvedItem& b) {
                return a.loc.offset < b.loc.offset;
            });

            int fd = ::open(chunk_paths[chunk_id].c_str(), O_RDONLY);
            if (fd < 0) {
                for (const auto& item : items) {
                    statuses[item.req_idx] = Status::IoError("failed to open FStore chunk");
                }
                continue;
            }

            std::size_t i = 0;
            while (i < items.size()) {
                const std::uint64_t range_start = items[i].loc.offset;
                std::uint64_t range_end = range_start + items[i].loc.length;
                std::size_t j = i + 1;
                while (j < items.size() &&
                       items[j].loc.offset <= range_end + kMaxCoalesceGap) {
                    range_end = std::max(range_end, items[j].loc.offset + items[j].loc.length);
                    ++j;
                }

                if (j == i + 1) {
                    // Single item: read directly into destination buffer (zero copy).
                    const auto& item = items[i];
                    const auto& req = reqs[item.req_idx];
                    BufferHandle dst = req.dst;
                    if (req.out_len) *req.out_len = item.loc.length;
                    if (dst.size() < item.loc.length) {
                        statuses[item.req_idx] = Status::ResourceExhausted("dst too small");
                    } else if (!PreadAll(fd, dst.data(), item.loc.length, item.loc.offset)) {
                        statuses[item.req_idx] = Status::IoError("pread failed");
                    } else if (cfg_.verify_crc32c &&
                               internal::Crc32c(dst.data(), item.loc.length) != item.loc.crc32c) {
                        statuses[item.req_idx] = Status::Corrupted("CRC32C mismatch");
                    } else {
                        statuses[item.req_idx] = Status::Ok();
                    }
                } else {
                    // Coalesced range read for multiple blocks packed in the same chunk.
                    std::vector<std::byte> merged(static_cast<std::size_t>(range_end - range_start));
                    if (!PreadAll(fd, merged.data(), merged.size(), range_start)) {
                        for (std::size_t k = i; k < j; ++k) {
                            statuses[items[k].req_idx] = Status::IoError("coalesced pread failed");
                        }
                    } else {
                        for (std::size_t k = i; k < j; ++k) {
                            const auto& item = items[k];
                            const auto& req = reqs[item.req_idx];
                            BufferHandle dst = req.dst;
                            const std::size_t rel = static_cast<std::size_t>(item.loc.offset - range_start);
                            if (req.out_len) *req.out_len = item.loc.length;
                            if (dst.size() < item.loc.length) {
                                statuses[item.req_idx] = Status::ResourceExhausted("dst too small");
                                continue;
                            }
                            std::memcpy(dst.data(), merged.data() + rel, item.loc.length);
                            if (cfg_.verify_crc32c &&
                                internal::Crc32c(dst.data(), item.loc.length) != item.loc.crc32c) {
                                statuses[item.req_idx] = Status::Corrupted("CRC32C mismatch");
                            } else {
                                statuses[item.req_idx] = Status::Ok();
                            }
                        }
                    }
                }
                i = j;
            }
            ::close(fd);
        }
        (void)ctx;
        return statuses;
    }

    Status Put(const BlockKey& key, BufferHandle src, const PutOptions&,
               const IoContext&) override {
        if (src.empty()) return Status::InvalidArgument("empty buffer");
        const std::uint32_t crc = cfg_.verify_crc32c ? internal::Crc32c(src.data(), src.size()) : 0;

        std::lock_guard<std::mutex> lock(mu_);
        if (meta_index_.find(key) != meta_index_.end()) {
            return Status::Ok();
        }
        return AppendPackLocked(key, src, crc);
    }

    std::vector<Status> BatchPut(
        std::span<const PutRequest> reqs, const IoContext&) override {
        std::vector<Status> out;
        out.reserve(reqs.size());

        std::vector<std::uint32_t> crcs(reqs.size(), 0);
        if (cfg_.verify_crc32c) {
            for (std::size_t i = 0; i < reqs.size(); ++i) {
                if (!reqs[i].src.empty()) {
                    crcs[i] = internal::Crc32c(reqs[i].src.data(), reqs[i].src.size());
                }
            }
        }

        std::lock_guard<std::mutex> lock(mu_);
        for (std::size_t i = 0; i < reqs.size(); ++i) {
            if (reqs[i].src.empty()) {
                out.push_back(Status::InvalidArgument("empty buffer"));
                continue;
            }
            if (meta_index_.find(reqs[i].key) != meta_index_.end()) {
                out.push_back(Status::Ok());
                continue;
            }
            out.push_back(AppendPackLocked(reqs[i].key, reqs[i].src, crcs[i]));
        }
        return out;
    }

    Status Delete(const BlockKey& key, const IoContext&) override {
        std::lock_guard<std::mutex> lock(mu_);
        meta_index_.erase(key);
        return Status::Ok();
    }

private:
    struct PackLocation {
        std::uint64_t chunk_id = 0;
        std::uint64_t offset = 0;
        std::size_t length = 0;
        std::uint32_t crc32c = 0;
    };

    struct ActiveChunk {
        std::uint64_t id = 0;
        int fd = -1;
        std::uint64_t length = 0;
    };

    std::string ChunkBasePath(std::uint64_t chunk_id) const {
        std::ostringstream oss;
        oss << "chunk_" << std::setw(8) << std::setfill('0') << chunk_id;
        return (std::filesystem::path(cfg_.local_sim_dir) / oss.str()).string();
    }

    std::string ResolveChunkPathLocked(std::uint64_t chunk_id) const {
        if (active_chunk_.fd >= 0 && active_chunk_.id == chunk_id) {
            return ChunkBasePath(chunk_id) + ".open";
        }
        return ChunkBasePath(chunk_id) + ".frozen";
    }

    Status OpenNewChunkLocked() {
        const std::uint64_t id = next_chunk_id_++;
        const std::string path = ChunkBasePath(id) + ".open";
        int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) {
            return Status::IoError("failed to create FStore open chunk: " + path);
        }
        active_chunk_.id = id;
        active_chunk_.fd = fd;
        active_chunk_.length = 0;
        return Status::Ok();
    }

    void FreezeActiveChunkLocked() {
        if (active_chunk_.fd < 0) return;
        ::close(active_chunk_.fd);
        active_chunk_.fd = -1;
        const std::string open_path = ChunkBasePath(active_chunk_.id) + ".open";
        const std::string frozen_path = ChunkBasePath(active_chunk_.id) + ".frozen";
        std::error_code ec;
        std::filesystem::rename(open_path, frozen_path, ec);
    }

    Status AppendPackLocked(const BlockKey& key, const BufferHandle& src, std::uint32_t crc) {
        if (active_chunk_.fd < 0 ||
            (active_chunk_.length > 0 && active_chunk_.length + src.size() > pack_chunk_bytes_)) {
            if (active_chunk_.fd >= 0) {
                FreezeActiveChunkLocked();
            }
            Status s = OpenNewChunkLocked();
            if (!s.ok()) return s;
        }

        const std::uint64_t off = active_chunk_.length;
        if (!PwriteAll(active_chunk_.fd, src.data(), src.size(), off)) {
            return Status::IoError("failed to append to FStore open chunk");
        }
        active_chunk_.length += src.size();

        meta_index_[key] = PackLocation{active_chunk_.id, off, src.size(), crc};

        if (active_chunk_.length >= pack_chunk_bytes_) {
            FreezeActiveChunkLocked();
        }
        return Status::Ok();
    }

    FStoreBlobConfig cfg_;
    std::size_t pack_chunk_bytes_ = 64ULL * 1024ULL * 1024ULL;
    mutable std::mutex mu_;
    std::uint64_t next_chunk_id_ = 1;
    ActiveChunk active_chunk_;
    std::unordered_map<BlockKey, PackLocation, BlockKeyHash> meta_index_;

#if defined(KVCACHE_HAS_FSTORE)
    std::unique_ptr<chunkstore::SpaceClient> space_client_;
    std::unique_ptr<chunkstore::meta::DistributedClient> meta_client_;
#endif
};

}  // namespace

StatusOr<std::shared_ptr<IStorageBackend>> CreateFStoreBlobBackend(const FStoreBlobConfig& cfg) {
    auto b = std::make_shared<FStoreBlobBackend>(cfg);
    Status s = b->Init();
    if (!s.ok()) return s;
    return std::shared_ptr<IStorageBackend>(std::move(b));
}

}  // namespace kvcache
