#include "kvcache/backend.hpp"
#include "common/crc32c.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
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

std::uint64_t NowSeconds() {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count());
}

// Binary metadata value stored in FStore FMeta DistributedClient per BlockKey.
struct MetaValueWire {
    std::uint64_t offset = 0;
    std::uint64_t length = 0;
    std::uint32_t crc32c = 0;
    std::uint32_t expire_sec = 0;
    std::uint32_t chunk_id_len = 0;
};

// FStore Blob Backend implementing Open -> Append-Pack -> Freeze chunk lifecycle,
// FMeta-style distributed KV location index with `allow_stale` reads,
// Coalesced BatchGet reads, and time-bucketed chunk TTL GC.
class FStoreBlobBackend final : public IStorageBackend {
public:
    explicit FStoreBlobBackend(FStoreBlobConfig cfg) : cfg_(std::move(cfg)) {}

    ~FStoreBlobBackend() override {
        std::lock_guard<std::mutex> lock(mu_);
        if (active_chunk_.fd >= 0) {
            FreezeActiveChunkLocked();
        }
#if defined(KVCACHE_HAS_FSTORE)
        if (native_active_chunk_.has_value() && native_active_len_ > 0) {
            try {
                native_active_chunk_->freeze(native_active_len_);
            } catch (...) {
            }
        }
#endif
    }

    Status Init() {
        pack_chunk_bytes_ = std::max<std::size_t>(cfg_.pack_chunk_bytes, 256ULL * 1024ULL);
        if (cfg_.local_sim_dir.empty()) {
#if defined(KVCACHE_HAS_FSTORE)
            if (cfg_.master_endpoint.empty()) {
                return Status::InvalidArgument("FStore master_endpoint is empty");
            }
            use_native_fstore_ = true;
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

    std::string Name() const override { return use_native_fstore_ ? "fstore_blob_native" : "fstore_blob"; }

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
#if defined(KVCACHE_HAS_FSTORE)
        if (use_native_fstore_) {
            std::vector<bool> res;
            res.reserve(keys.size());
            const std::uint64_t now = NowSeconds();
            for (const auto& k : keys) {
                auto v = meta_client_->Get("kv/" + k.ToHex(), cfg_.allow_stale_meta_read);
                if (!v.has_value() || v->size() < sizeof(MetaValueWire)) {
                    res.push_back(false);
                    continue;
                }
                MetaValueWire w{};
                std::memcpy(&w, v->data(), sizeof(w));
                res.push_back(w.expire_sec == 0 || w.expire_sec > now);
            }
            return res;
        }
#endif
        std::lock_guard<std::mutex> lock(mu_);
        SweepExpiredLocked();
        std::vector<bool> res;
        res.reserve(keys.size());
        for (const auto& k : keys) {
            res.push_back(meta_index_.find(k) != meta_index_.end());
        }
        return res;
    }

    Status Get(const BlockKey& key, BufferHandle dst, std::size_t* out_len,
               const IoContext&) override {
#if defined(KVCACHE_HAS_FSTORE)
        if (use_native_fstore_) {
            return GetNativeFStore(key, dst, out_len);
        }
#endif
        PackLocation loc;
        std::string chunk_path;
        {
            std::lock_guard<std::mutex> lock(mu_);
            SweepExpiredLocked();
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
        if (!ok) return Status::IoError("failed to pread FStore chunk");

        if (cfg_.verify_crc32c && internal::Crc32c(dst.data(), loc.length) != loc.crc32c) {
            return Status::Corrupted("FStoreBlob CRC32C mismatch");
        }
        return Status::Ok();
    }

    std::vector<Status> BatchGet(
        std::span<const GetRequest> reqs, const IoContext& ctx) override {
        if (use_native_fstore_) {
            return IStorageBackend::BatchGet(reqs, ctx);
        }

        std::vector<Status> statuses(reqs.size(), Status::NotFound("not found"));
        struct ResolvedItem {
            std::size_t req_idx = 0;
            PackLocation loc;
        };
        std::unordered_map<std::uint64_t, std::vector<ResolvedItem>> by_chunk;
        std::unordered_map<std::uint64_t, std::string> chunk_paths;

        {
            std::lock_guard<std::mutex> lock(mu_);
            SweepExpiredLocked();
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

    Status Put(const BlockKey& key, BufferHandle src, const PutOptions& opts,
               const IoContext&) override {
        if (src.empty()) return Status::InvalidArgument("empty buffer");
        const std::uint32_t crc = cfg_.verify_crc32c ? internal::Crc32c(src.data(), src.size()) : 0;
        const std::uint32_t ttl = opts.ttl_seconds > 0 ? opts.ttl_seconds : cfg_.chunk_ttl_seconds;
        const std::uint64_t expire_sec = ttl > 0 ? (NowSeconds() + ttl) : 0;

#if defined(KVCACHE_HAS_FSTORE)
        if (use_native_fstore_) {
            return PutNativeFStore(key, src, crc, static_cast<std::uint32_t>(expire_sec));
        }
#endif
        std::lock_guard<std::mutex> lock(mu_);
        SweepExpiredLocked();
        if (meta_index_.find(key) != meta_index_.end()) return Status::Ok();
        return AppendPackLocked(key, src, crc, expire_sec);
    }

    std::vector<Status> BatchPut(
        std::span<const PutRequest> reqs, const IoContext& ctx) override {
        if (use_native_fstore_) {
            return IStorageBackend::BatchPut(reqs, ctx);
        }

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

        const std::uint64_t now = NowSeconds();
        std::lock_guard<std::mutex> lock(mu_);
        SweepExpiredLocked();
        for (std::size_t i = 0; i < reqs.size(); ++i) {
            if (reqs[i].src.empty()) {
                out.push_back(Status::InvalidArgument("empty buffer"));
                continue;
            }
            if (meta_index_.find(reqs[i].key) != meta_index_.end()) {
                out.push_back(Status::Ok());
                continue;
            }
            const std::uint32_t ttl =
                reqs[i].opts.ttl_seconds > 0 ? reqs[i].opts.ttl_seconds : cfg_.chunk_ttl_seconds;
            const std::uint64_t exp = ttl > 0 ? (now + ttl) : 0;
            out.push_back(AppendPackLocked(reqs[i].key, reqs[i].src, crcs[i], exp));
        }
        return out;
    }

    Status Delete(const BlockKey& key, const IoContext&) override {
#if defined(KVCACHE_HAS_FSTORE)
        if (use_native_fstore_) {
            try {
                meta_client_->Delete("kv/" + key.ToHex());
                return Status::Ok();
            } catch (const std::exception& e) {
                return Status::IoError(e.what());
            }
        }
#endif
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
        std::uint64_t expire_sec = 0;
    };

    struct ActiveChunk {
        std::uint64_t id = 0;
        int fd = -1;
        std::uint64_t length = 0;
        std::uint64_t max_expire_sec = 0;
        std::vector<BlockKey> keys;
    };

    struct FrozenChunkMeta {
        std::uint64_t chunk_id = 0;
        std::uint64_t max_expire_sec = 0;
        std::vector<BlockKey> keys;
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

    void SweepExpiredLocked() {
        if (frozen_chunks_.empty()) return;
        const std::uint64_t now = NowSeconds();
        std::vector<FrozenChunkMeta> kept;
        kept.reserve(frozen_chunks_.size());
        for (auto& fc : frozen_chunks_) {
            if (fc.max_expire_sec > 0 && fc.max_expire_sec <= now) {
                for (const auto& k : fc.keys) {
                    auto it = meta_index_.find(k);
                    if (it != meta_index_.end() && it->second.chunk_id == fc.chunk_id) {
                        meta_index_.erase(it);
                    }
                }
                std::error_code ec;
                std::filesystem::remove(ChunkBasePath(fc.chunk_id) + ".frozen", ec);
            } else {
                kept.push_back(std::move(fc));
            }
        }
        frozen_chunks_ = std::move(kept);
    }

    Status OpenNewChunkLocked() {
        const std::uint64_t id = next_chunk_id_++;
        const std::string path = ChunkBasePath(id) + ".open";
        int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) return Status::IoError("failed to create FStore open chunk: " + path);
        active_chunk_.id = id;
        active_chunk_.fd = fd;
        active_chunk_.length = 0;
        active_chunk_.max_expire_sec = 0;
        active_chunk_.keys.clear();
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
        frozen_chunks_.push_back({active_chunk_.id, active_chunk_.max_expire_sec,
                                  std::move(active_chunk_.keys)});
        active_chunk_.keys.clear();
    }

    Status AppendPackLocked(const BlockKey& key,
                            const BufferHandle& src,
                            std::uint32_t crc,
                            std::uint64_t expire_sec) {
        if (active_chunk_.fd < 0 ||
            (active_chunk_.length > 0 && active_chunk_.length + src.size() > pack_chunk_bytes_)) {
            if (active_chunk_.fd >= 0) FreezeActiveChunkLocked();
            Status s = OpenNewChunkLocked();
            if (!s.ok()) return s;
        }

        const std::uint64_t off = active_chunk_.length;
        if (!PwriteAll(active_chunk_.fd, src.data(), src.size(), off)) {
            return Status::IoError("failed to append to FStore open chunk");
        }
        active_chunk_.length += src.size();
        active_chunk_.keys.push_back(key);
        if (expire_sec > active_chunk_.max_expire_sec) {
            active_chunk_.max_expire_sec = expire_sec;
        }

        meta_index_[key] = PackLocation{active_chunk_.id, off, src.size(), crc, expire_sec};
        if (active_chunk_.length >= pack_chunk_bytes_) {
            FreezeActiveChunkLocked();
        }
        return Status::Ok();
    }

#if defined(KVCACHE_HAS_FSTORE)
    Status PutNativeFStore(const BlockKey& key,
                           const BufferHandle& src,
                           std::uint32_t crc,
                           std::uint32_t expire_sec) {
        try {
            std::lock_guard<std::mutex> lock(mu_);
            if (!native_active_chunk_.has_value() ||
                (native_active_len_ > 0 && native_active_len_ + src.size() > pack_chunk_bytes_)) {
                if (native_active_chunk_.has_value() && native_active_len_ > 0) {
                    native_active_chunk_->freeze(native_active_len_);
                }
                auto created = space_client_->create_blob(1);
                native_active_chunk_ = created.chunks.at(0);
                native_active_chunk_->create();
                native_active_len_ = 0;
            }

            const std::uint64_t off = native_active_len_;
            std::string_view payload(reinterpret_cast<const char*>(src.data()), src.size());
            native_active_chunk_->append(off, payload, 5000);
            native_active_len_ += src.size();

            const std::string& cid = native_active_chunk_->id();
            MetaValueWire w{off, src.size(), crc, expire_sec, static_cast<std::uint32_t>(cid.size())};
            std::string val(sizeof(w) + cid.size(), '\0');
            std::memcpy(val.data(), &w, sizeof(w));
            std::memcpy(val.data() + sizeof(w), cid.data(), cid.size());
            meta_client_->Put("kv/" + key.ToHex(), val);

            if (native_active_len_ >= pack_chunk_bytes_) {
                native_active_chunk_->freeze(native_active_len_);
                native_active_chunk_.reset();
                native_active_len_ = 0;
            }
            return Status::Ok();
        } catch (const std::exception& e) {
            return Status::IoError(std::string("FStore native put failed: ") + e.what());
        }
    }

    Status GetNativeFStore(const BlockKey& key, BufferHandle dst, std::size_t* out_len) {
        try {
            auto v = meta_client_->Get("kv/" + key.ToHex(), cfg_.allow_stale_meta_read);
            if (!v.has_value()) return Status::NotFound("key not in FMeta");
            if (v->size() < sizeof(MetaValueWire)) return Status::Corrupted("FMeta value truncated");

            MetaValueWire w{};
            std::memcpy(&w, v->data(), sizeof(w));
            if (w.expire_sec > 0 && w.expire_sec <= NowSeconds()) {
                return Status::NotFound("key expired in FMeta");
            }
            if (out_len) *out_len = w.length;
            if (dst.size() < w.length) return Status::ResourceExhausted("dst too small");

            std::string cid(v->data() + sizeof(w), w.chunk_id_len);
            auto chunk = space_client_->open_chunk(cid);
            butil::IOBuf io_buf = chunk.read(w.offset, w.length);
            if (io_buf.size() != w.length) return Status::Corrupted("FStore short read");
            io_buf.copy_to(dst.data(), w.length);

            if (cfg_.verify_crc32c && internal::Crc32c(dst.data(), w.length) != w.crc32c) {
                return Status::Corrupted("FStore native CRC32C mismatch");
            }
            return Status::Ok();
        } catch (const std::exception& e) {
            return Status::IoError(std::string("FStore native get failed: ") + e.what());
        }
    }
#endif

    FStoreBlobConfig cfg_;
    bool use_native_fstore_ = false;
    std::size_t pack_chunk_bytes_ = 64ULL * 1024ULL * 1024ULL;
    mutable std::mutex mu_;
    std::uint64_t next_chunk_id_ = 1;
    ActiveChunk active_chunk_;
    std::vector<FrozenChunkMeta> frozen_chunks_;
    std::unordered_map<BlockKey, PackLocation, BlockKeyHash> meta_index_;

#if defined(KVCACHE_HAS_FSTORE)
    std::unique_ptr<chunkstore::SpaceClient> space_client_;
    std::unique_ptr<chunkstore::meta::DistributedClient> meta_client_;
    std::optional<chunkstore::SpaceChunk> native_active_chunk_;
    std::uint64_t native_active_len_ = 0;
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
