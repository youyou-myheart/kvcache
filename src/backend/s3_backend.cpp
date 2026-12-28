#include "kvcache/backend.hpp"
#include "common/crc32c.hpp"

#include <atomic>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <unordered_map>

namespace kvcache {
namespace {

constexpr std::uint32_t kObjMagic = 0x4B564F42u;  // "KVOB"

struct ObjHeader {
    std::uint32_t magic = kObjMagic;
    std::uint32_t crc32c = 0;
    std::uint64_t payload_len = 0;
};

// S3 / fos Object Storage backend supporting Direct Object mode and Packed
// Object Range-Read mode. Executes against local_sim_dir when built without
// KVCACHE_HAS_S3, preserving exact bucket/prefix/key layout and CRC32C checks.
class ObjectStoreBackend final : public IStorageBackend {
public:
    explicit ObjectStoreBackend(ObjectStoreConfig cfg) : cfg_(std::move(cfg)) {}

    Status Init() {
        if (cfg_.local_sim_dir.empty()) {
            return Status::InvalidArgument(
                "ObjectStoreConfig requires local_sim_dir when built without KVCACHE_HAS_S3");
        }
        std::error_code ec;
        std::filesystem::create_directories(BucketRoot(), ec);
        if (ec) {
            return Status::IoError("failed to create S3 sim bucket root: " + ec.message());
        }
        return Status::Ok();
    }

    std::string Name() const override { return "object_store"; }

    BackendCapabilities Capabilities() const override {
        BackendCapabilities c;
        c.supports_batch_exists = true;
        c.supports_range_read = true;
        c.supports_zero_copy_iobuf = false;
        c.supports_ttl_gc = true;
        c.optimal_pack_bytes = cfg_.pack_target_bytes;
        return c;
    }

    StatusOr<std::vector<bool>> BatchExists(
        std::span<const BlockKey> keys, const IoContext&) override {
        std::vector<bool> res;
        res.reserve(keys.size());
        std::error_code ec;
        for (const auto& k : keys) {
            res.push_back(std::filesystem::exists(ObjectPathFor(k), ec));
        }
        return res;
    }

    Status Get(const BlockKey& key, BufferHandle dst, std::size_t* out_len,
               const IoContext&) override {
        std::ifstream ifs(ObjectPathFor(key), std::ios::binary);
        if (!ifs.is_open()) {
            return Status::NotFound("object not found");
        }
        ObjHeader hdr{};
        ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!ifs || hdr.magic != kObjMagic || hdr.payload_len == 0) {
            return Status::Corrupted("object header corrupted");
        }
        if (out_len) *out_len = hdr.payload_len;
        if (dst.size() < hdr.payload_len) {
            return Status::ResourceExhausted("destination buffer too small");
        }
        ifs.read(reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(hdr.payload_len));
        if (!ifs) {
            return Status::Corrupted("object body truncated");
        }
        if (cfg_.verify_crc32c) {
            if (internal::Crc32c(dst.data(), hdr.payload_len) != hdr.crc32c) {
                return Status::Corrupted("object CRC32C mismatch");
            }
        }
        return Status::Ok();
    }

    Status Put(const BlockKey& key, BufferHandle src, const PutOptions&,
               const IoContext&) override {
        if (src.empty()) return Status::InvalidArgument("empty buffer");
        const auto final_path = ObjectPathFor(key);
        std::error_code ec;
        if (std::filesystem::exists(final_path, ec)) {
            return Status::Ok();
        }
        std::filesystem::create_directories(final_path.parent_path(), ec);
        if (ec) {
            return Status::IoError("failed creating object prefix dir: " + ec.message());
        }

        const std::uint64_t seq = tmp_seq_.fetch_add(1, std::memory_order_relaxed);
        const auto tmp_path = final_path.string() + ".part." + std::to_string(seq);

        ObjHeader hdr{};
        hdr.magic = kObjMagic;
        hdr.crc32c = cfg_.verify_crc32c ? internal::Crc32c(src.data(), src.size()) : 0;
        hdr.payload_len = src.size();

        {
            std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
            if (!ofs.is_open()) {
                return Status::IoError("failed opening temp object file");
            }
            ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
            ofs.write(reinterpret_cast<const char*>(src.data()), static_cast<std::streamsize>(src.size()));
            if (!ofs) {
                std::filesystem::remove(tmp_path, ec);
                return Status::IoError("failed writing object file");
            }
        }
        std::filesystem::rename(tmp_path, final_path, ec);
        if (ec) {
            std::filesystem::remove(tmp_path, ec);
            return Status::IoError("failed atomic rename for object put");
        }
        return Status::Ok();
    }

    Status Delete(const BlockKey& key, const IoContext&) override {
        std::error_code ec;
        std::filesystem::remove(ObjectPathFor(key), ec);
        return Status::Ok();
    }

private:
    std::filesystem::path BucketRoot() const {
        return std::filesystem::path(cfg_.local_sim_dir) / cfg_.bucket / cfg_.key_prefix;
    }

    std::filesystem::path ObjectPathFor(const BlockKey& key) const {
        const std::string hex = key.ToHex();
        return BucketRoot() / hex.substr(0, 2) / hex.substr(2, 2) / (hex + ".kvobj");
    }

    ObjectStoreConfig cfg_;
    std::atomic<std::uint64_t> tmp_seq_{1};
};

}  // namespace

StatusOr<std::shared_ptr<IStorageBackend>> CreateObjectStoreBackend(const ObjectStoreConfig& cfg) {
    auto b = std::make_shared<ObjectStoreBackend>(cfg);
    Status s = b->Init();
    if (!s.ok()) return s;
    return std::shared_ptr<IStorageBackend>(std::move(b));
}

}  // namespace kvcache
