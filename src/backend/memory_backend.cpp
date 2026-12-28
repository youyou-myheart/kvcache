#include "kvcache/backend.hpp"

#include <cstring>
#include <list>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace kvcache {

std::vector<Status> IStorageBackend::BatchGet(
    std::span<const GetRequest> reqs, const IoContext& ctx) {
    std::vector<Status> out;
    out.reserve(reqs.size());
    for (const auto& r : reqs) {
        out.push_back(Get(r.key, r.dst, r.out_len, ctx));
    }
    return out;
}

std::vector<Status> IStorageBackend::BatchPut(
    std::span<const PutRequest> reqs, const IoContext& ctx) {
    std::vector<Status> out;
    out.reserve(reqs.size());
    for (const auto& r : reqs) {
        out.push_back(Put(r.key, r.src, r.opts, ctx));
    }
    return out;
}

namespace {

class MemoryBackend final : public IStorageBackend {
public:
    explicit MemoryBackend(std::size_t max_bytes) : max_bytes_(max_bytes) {}

    std::string Name() const override { return "memory"; }

    BackendCapabilities Capabilities() const override {
        BackendCapabilities c;
        c.supports_batch_exists = true;
        c.supports_range_read = true;
        c.supports_zero_copy_iobuf = false;
        c.supports_ttl_gc = false;
        c.optimal_pack_bytes = 1024 * 1024;
        return c;
    }

    StatusOr<std::vector<bool>> BatchExists(
        std::span<const BlockKey> keys, const IoContext&) override {
        std::lock_guard<std::mutex> lock(mu_);
        std::vector<bool> res;
        res.reserve(keys.size());
        for (const auto& k : keys) {
            res.push_back(index_.find(k) != index_.end());
        }
        return res;
    }

    Status Get(const BlockKey& key, BufferHandle dst, std::size_t* out_len,
               const IoContext&) override {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = index_.find(key);
        if (it == index_.end()) {
            return Status::NotFound("key not in memory backend");
        }
        lru_.splice(lru_.begin(), lru_, it->second);
        const auto& bytes = it->second->data;
        if (out_len) *out_len = bytes.size();
        if (dst.size() < bytes.size()) {
            return Status::ResourceExhausted("destination buffer too small");
        }
        std::memcpy(dst.data(), bytes.data(), bytes.size());
        return Status::Ok();
    }

    Status Put(const BlockKey& key, BufferHandle src, const PutOptions&,
               const IoContext&) override {
        if (src.empty()) return Status::InvalidArgument("empty buffer");
        std::lock_guard<std::mutex> lock(mu_);
        if (index_.find(key) != index_.end()) {
            return Status::Ok();
        }
        if (src.size() > max_bytes_) {
            return Status::ResourceExhausted("block exceeds memory backend max_bytes");
        }
        while (used_bytes_ + src.size() > max_bytes_ && !lru_.empty()) {
            auto& tail = lru_.back();
            used_bytes_ -= tail.data.size();
            index_.erase(tail.key);
            lru_.pop_back();
        }

        Entry e;
        e.key = key;
        e.data.resize(src.size());
        std::memcpy(e.data.data(), src.data(), src.size());
        used_bytes_ += e.data.size();
        lru_.push_front(std::move(e));
        index_[key] = lru_.begin();
        return Status::Ok();
    }

    Status Delete(const BlockKey& key, const IoContext&) override {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = index_.find(key);
        if (it == index_.end()) return Status::Ok();
        used_bytes_ -= it->second->data.size();
        lru_.erase(it->second);
        index_.erase(it);
        return Status::Ok();
    }

private:
    struct Entry {
        BlockKey key;
        std::vector<std::byte> data;
    };

    std::size_t max_bytes_;
    std::size_t used_bytes_ = 0;
    mutable std::mutex mu_;
    std::list<Entry> lru_;
    std::unordered_map<BlockKey, std::list<Entry>::iterator, BlockKeyHash> index_;
};

}  // namespace

std::shared_ptr<IStorageBackend> CreateMemoryBackend(std::size_t max_bytes) {
    return std::make_shared<MemoryBackend>(max_bytes);
}

}  // namespace kvcache
