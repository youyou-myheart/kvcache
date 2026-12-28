#include "nvme/nvme_engine.hpp"
#include "common/crc32c.hpp"

#include <atomic>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <fstream>
#include <mutex>
#include <sys/file.h>
#include <unistd.h>
#include <unordered_map>

namespace kvcache::internal {
namespace {

constexpr std::uint32_t kDirMagic = 0x4B564446u;  // "KVDF"

struct DirFileHeader {
    std::uint32_t magic = kDirMagic;
    std::uint32_t crc32c = 0;
    std::uint64_t payload_len = 0;
};

class DirFileNvmeEngine final : public INvmeEngine {
public:
    explicit DirFileNvmeEngine(const L2Config& cfg) : cfg_(cfg) {}

    ~DirFileNvmeEngine() override {
        if (lock_fd_ >= 0) {
            (void)::flock(lock_fd_, LOCK_UN);
            ::close(lock_fd_);
        }
    }

    Status Init() {
        if (cfg_.dir_path.empty()) {
            return Status::InvalidArgument("L2 DirFile dir_path is empty");
        }
        std::error_code ec;
        std::filesystem::create_directories(cfg_.dir_path, ec);
        if (ec) {
            return Status::IoError("failed to create L2 dir: " + ec.message());
        }
        const std::string lock_path = (std::filesystem::path(cfg_.dir_path) / ".kvcache.lock").string();
        lock_fd_ = ::open(lock_path.c_str(), O_RDWR | O_CREAT, 0644);
        if (lock_fd_ < 0) {
            return Status::IoError("failed to open L2 dir lock file: " + lock_path);
        }
        if (::flock(lock_fd_, LOCK_EX | LOCK_NB) != 0) {
            ::close(lock_fd_);
            lock_fd_ = -1;
            return Status::ResourceExhausted(
                "L2 directory is already exclusively locked by another kvcache instance: " + cfg_.dir_path);
        }
        return Status::Ok();
    }

    bool Exists(const BlockKey& key) const override {
        std::error_code ec;
        return std::filesystem::exists(PathFor(key), ec);
    }

    StatusOr<BufferHandle> Get(const BlockKey& key, IBufferPool& pool) override {
        const auto path = PathFor(key);
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs.is_open()) {
            return Status::NotFound("key not found in L2 dir cache");
        }
        DirFileHeader hdr{};
        ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!ifs || hdr.magic != kDirMagic || hdr.payload_len == 0) {
            Remove(key);
            return Status::Corrupted("L2 dir file header corrupted");
        }
        auto buf_or = pool.Allocate(hdr.payload_len);
        if (!buf_or.ok()) return buf_or.status();
        BufferHandle buf = std::move(buf_or).value();

        ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(hdr.payload_len));
        if (!ifs) {
            Remove(key);
            return Status::Corrupted("L2 dir file truncated");
        }
        if (cfg_.verify_crc32c) {
            if (Crc32c(buf.data(), hdr.payload_len) != hdr.crc32c) {
                Remove(key);
                return Status::Corrupted("L2 dir file CRC32C mismatch");
            }
        }
        return buf;
    }

    Status Put(const BlockKey& key, const BufferHandle& buf) override {
        if (buf.empty()) return Status::InvalidArgument("empty buffer");
        const auto final_path = PathFor(key);
        std::error_code ec;
        if (std::filesystem::exists(final_path, ec)) {
            return Status::Ok();
        }
        std::filesystem::create_directories(final_path.parent_path(), ec);
        if (ec) {
            return Status::IoError("failed to create shard subdir: " + ec.message());
        }

        const std::uint64_t seq = tmp_seq_.fetch_add(1, std::memory_order_relaxed);
        const auto tmp_path = final_path.string() + ".tmp." + std::to_string(seq);

        DirFileHeader hdr{};
        hdr.magic = kDirMagic;
        hdr.crc32c = cfg_.verify_crc32c ? Crc32c(buf.data(), buf.size()) : 0;
        hdr.payload_len = buf.size();

        {
            std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
            if (!ofs.is_open()) {
                return Status::IoError("failed to open temp file for L2 dir put");
            }
            ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
            ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
            if (!ofs) {
                std::filesystem::remove(tmp_path, ec);
                return Status::IoError("failed writing L2 dir temp file");
            }
        }

        std::filesystem::rename(tmp_path, final_path, ec);
        if (ec) {
            std::filesystem::remove(tmp_path, ec);
            return Status::IoError("failed atomic rename in L2 dir put");
        }

        used_bytes_.fetch_add(buf.size(), std::memory_order_relaxed);
        entry_count_.fetch_add(1, std::memory_order_relaxed);
        return Status::Ok();
    }

    Status Remove(const BlockKey& key) override {
        std::error_code ec;
        const auto p = PathFor(key);
        const auto sz = std::filesystem::file_size(p, ec);
        if (std::filesystem::remove(p, ec)) {
            if (!ec && sz > sizeof(DirFileHeader)) {
                used_bytes_.fetch_sub(sz - sizeof(DirFileHeader), std::memory_order_relaxed);
            }
            if (entry_count_.load(std::memory_order_relaxed) > 0) {
                entry_count_.fetch_sub(1, std::memory_order_relaxed);
            }
        }
        return Status::Ok();
    }

    std::uint64_t UsedBytes() const noexcept override {
        return used_bytes_.load(std::memory_order_relaxed);
    }
    std::uint64_t EntryCount() const noexcept override {
        return entry_count_.load(std::memory_order_relaxed);
    }
    std::uint64_t ReclaimCount() const noexcept override { return 0; }

private:
    std::filesystem::path PathFor(const BlockKey& key) const {
        const std::string hex = key.ToHex();
        return std::filesystem::path(cfg_.dir_path) / hex.substr(0, 2) / (hex + ".kv");
    }

    L2Config cfg_;
    int lock_fd_ = -1;
    std::atomic<std::uint64_t> tmp_seq_{1};
    std::atomic<std::uint64_t> used_bytes_{0};
    std::atomic<std::uint64_t> entry_count_{0};
};

}  // namespace

StatusOr<std::unique_ptr<INvmeEngine>> CreateDirFileNvmeEngine(const L2Config& cfg) {
    auto engine = std::make_unique<DirFileNvmeEngine>(cfg);
    Status s = engine->Init();
    if (!s.ok()) return s;
    return std::unique_ptr<INvmeEngine>(std::move(engine));
}

}  // namespace kvcache::internal
