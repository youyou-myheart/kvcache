#include "kvcache/distributed.hpp"

#include <algorithm>
#include <chrono>
#include <mutex>
#include <unordered_map>

namespace kvcache {
namespace {

std::uint64_t NowMs() {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

class InMemoryClusterDirectory final : public IClusterDirectory {
public:
    Status RegisterBlock(const BlockKey& key,
                         const RemoteBlockLocation& loc,
                         std::uint32_t lease_ttl_ms) override {
        std::lock_guard<std::mutex> lock(mu_);
        auto& list = table_[key];
        const std::uint64_t now = NowMs();
        const std::uint64_t expire = now + lease_ttl_ms;

        // Prune expired entries and update existing node entry if present.
        list.erase(std::remove_if(list.begin(), list.end(), [&](const RemoteBlockLocation& e) {
                       return e.expire_ms <= now || e.node_id == loc.node_id;
                   }),
                   list.end());

        RemoteBlockLocation copy = loc;
        copy.expire_ms = expire;
        list.push_back(std::move(copy));
        return Status::Ok();
    }

    Status UnregisterBlock(const BlockKey& key, const std::string& node_id) override {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = table_.find(key);
        if (it == table_.end()) return Status::Ok();
        auto& list = it->second;
        list.erase(std::remove_if(list.begin(), list.end(), [&](const RemoteBlockLocation& e) {
                       return e.node_id == node_id;
                   }),
                   list.end());
        if (list.empty()) table_.erase(it);
        return Status::Ok();
    }

    StatusOr<std::vector<RemoteBlockLocation>> Lookup(const BlockKey& key) override {
        std::lock_guard<std::mutex> lock(mu_);
        return LookupLocked(key, NowMs());
    }

    StatusOr<std::vector<std::vector<RemoteBlockLocation>>> BatchLookup(
        std::span<const BlockKey> keys) override {
        std::lock_guard<std::mutex> lock(mu_);
        const std::uint64_t now = NowMs();
        std::vector<std::vector<RemoteBlockLocation>> res;
        res.reserve(keys.size());
        for (const auto& k : keys) {
            res.push_back(LookupLocked(k, now));
        }
        return res;
    }

private:
    std::vector<RemoteBlockLocation> LookupLocked(const BlockKey& key, std::uint64_t now) {
        auto it = table_.find(key);
        if (it == table_.end()) return {};
        auto& list = it->second;
        list.erase(std::remove_if(list.begin(), list.end(), [&](const RemoteBlockLocation& e) {
                       return e.expire_ms <= now;
                   }),
                   list.end());
        if (list.empty()) {
            table_.erase(it);
            return {};
        }
        return list;
    }

    mutable std::mutex mu_;
    std::unordered_map<BlockKey, std::vector<RemoteBlockLocation>, BlockKeyHash> table_;
};

}  // namespace

std::shared_ptr<IClusterDirectory> CreateInMemoryClusterDirectory() {
    return std::make_shared<InMemoryClusterDirectory>();
}

}  // namespace kvcache
