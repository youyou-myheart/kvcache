#include "kvcache/distributed.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <mutex>
#include <shared_mutex>
#include <sstream>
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
        BlockRegistration reg{key, loc};
        return BatchRegisterBlocks({&reg, 1}, lease_ttl_ms);
    }

    Status BatchRegisterBlocks(std::span<const BlockRegistration> items,
                               std::uint32_t lease_ttl_ms) override {
        const std::uint64_t now = NowMs();
        const std::uint64_t expire = now + lease_ttl_ms;
        for (const auto& item : items) {
            auto& shard = shards_[ShardFor(item.key)];
            std::unique_lock<std::shared_mutex> lock(shard.mu);
            auto& list = shard.table[item.key];
            list.erase(std::remove_if(list.begin(), list.end(),
                                      [&](const RemoteBlockLocation& e) {
                                          return e.expire_ms <= now || e.node_id == item.loc.node_id;
                                      }),
                       list.end());
            RemoteBlockLocation copy = item.loc;
            copy.expire_ms = expire;
            list.push_back(std::move(copy));
        }
        return Status::Ok();
    }

    Status RegisterPrefixSegment(const PrefixSegmentRegistration& seg,
                                 std::uint32_t lease_ttl_ms) override {
        if (seg.block_count == 0 || seg.stride_bytes == 0) {
            return Status::InvalidArgument("invalid PrefixSegmentRegistration count/stride");
        }
        const std::uint64_t now = NowMs();
        auto& shard = shards_[ShardFor(seg.head_key)];
        std::unique_lock<std::shared_mutex> lock(shard.mu);
        auto& list = shard.segments[seg.head_key];
        list.erase(std::remove_if(list.begin(), list.end(),
                                  [&](const PrefixSegmentRegistration& e) {
                                      return e.base_loc.expire_ms <= now ||
                                             (e.base_loc.node_id == seg.base_loc.node_id &&
                                              e.tail_key == seg.tail_key &&
                                              e.block_count == seg.block_count);
                                  }),
                   list.end());
        PrefixSegmentRegistration copy = seg;
        copy.base_loc.expire_ms = now + lease_ttl_ms;
        list.push_back(std::move(copy));
        return Status::Ok();
    }

    Status UnregisterPrefixSegment(const BlockKey& head_key,
                                   const BlockKey& tail_key,
                                   const std::string& node_id) override {
        auto& shard = shards_[ShardFor(head_key)];
        std::unique_lock<std::shared_mutex> lock(shard.mu);
        auto it = shard.segments.find(head_key);
        if (it == shard.segments.end()) return Status::Ok();
        auto& list = it->second;
        list.erase(std::remove_if(list.begin(), list.end(),
                                  [&](const PrefixSegmentRegistration& e) {
                                      return e.base_loc.node_id == node_id && e.tail_key == tail_key;
                                  }),
                   list.end());
        if (list.empty()) shard.segments.erase(it);
        return Status::Ok();
    }

    StatusOr<std::vector<PrefixSegmentRegistration>> LookupPrefixSegment(
        const BlockKey& head_key,
        const BlockKey& tail_key,
        std::uint32_t block_count) override {
        const std::uint64_t now = NowMs();
        auto& shard = shards_[ShardFor(head_key)];
        std::shared_lock<std::shared_mutex> lock(shard.mu);
        auto it = shard.segments.find(head_key);
        if (it == shard.segments.end()) return std::vector<PrefixSegmentRegistration>{};
        std::vector<PrefixSegmentRegistration> out;
        for (const auto& e : it->second) {
            if (e.base_loc.expire_ms > now &&
                e.tail_key == tail_key &&
                e.block_count == block_count) {
                out.push_back(e);
            }
        }
        return out;
    }

    Status UnregisterBlock(const BlockKey& key, const std::string& node_id) override {
        return BatchUnregisterBlocks({&key, 1}, node_id);
    }

    Status BatchUnregisterBlocks(std::span<const BlockKey> keys,
                                 const std::string& node_id) override {
        for (const auto& key : keys) {
            auto& shard = shards_[ShardFor(key)];
            std::unique_lock<std::shared_mutex> lock(shard.mu);
            auto it = shard.table.find(key);
            if (it == shard.table.end()) continue;
            auto& list = it->second;
            list.erase(std::remove_if(list.begin(), list.end(),
                                      [&](const RemoteBlockLocation& e) {
                                          return e.node_id == node_id;
                                      }),
                       list.end());
            if (list.empty()) shard.table.erase(it);
        }
        return Status::Ok();
    }

    StatusOr<std::vector<RemoteBlockLocation>> Lookup(const BlockKey& key) override {
        const std::uint64_t now = NowMs();
        return LookupKey(key, now);
    }

    StatusOr<std::vector<std::vector<RemoteBlockLocation>>> BatchLookup(
        std::span<const BlockKey> keys) override {
        const std::uint64_t now = NowMs();
        std::vector<std::vector<RemoteBlockLocation>> res;
        res.reserve(keys.size());
        for (const auto& k : keys) {
            res.push_back(LookupKey(k, now));
        }
        return res;
    }

private:
    struct Shard {
        mutable std::shared_mutex mu;
        std::unordered_map<BlockKey, std::vector<RemoteBlockLocation>, BlockKeyHash> table;
        std::unordered_map<BlockKey, std::vector<PrefixSegmentRegistration>, BlockKeyHash> segments;
    };

    static constexpr std::size_t kNumShards = 64;

    static std::size_t ShardFor(const BlockKey& key) noexcept {
        return static_cast<std::size_t>(key.FastHash64()) % kNumShards;
    }

    std::vector<RemoteBlockLocation> LookupKey(const BlockKey& key, std::uint64_t now) {
        auto& shard = shards_[ShardFor(key)];
        std::shared_lock<std::shared_mutex> lock(shard.mu);
        auto it = shard.table.find(key);
        if (it == shard.table.end()) return {};
        std::vector<RemoteBlockLocation> live;
        live.reserve(it->second.size());
        for (const auto& loc : it->second) {
            if (loc.expire_ms > now) live.push_back(loc);
        }
        return live;
    }

    std::array<Shard, kNumShards> shards_;
};

}  // namespace

std::string TransferTargetDescriptor::ToWireString() const {
    std::ostringstream oss;
    oss << "kvtarget1|" << node_id << "|" << endpoint << "|" << target_id << "|"
        << remote_addr << "|" << rkey << "|" << capacity;
    return oss.str();
}

StatusOr<TransferTargetDescriptor> TransferTargetDescriptor::FromWireString(std::string_view wire) {
    std::vector<std::string> parts;
    std::string cur;
    for (char c : wire) {
        if (c == '|') {
            parts.push_back(std::move(cur));
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    parts.push_back(std::move(cur));
    if (parts.size() != 7 || parts[0] != "kvtarget1") {
        return Status::InvalidArgument("malformed TransferTargetDescriptor wire token");
    }
    TransferTargetDescriptor d;
    d.node_id = parts[1];
    d.endpoint = parts[2];
    try {
        d.target_id = std::stoull(parts[3]);
        d.remote_addr = std::stoull(parts[4]);
        d.rkey = static_cast<std::uint32_t>(std::stoul(parts[5]));
        d.capacity = std::stoull(parts[6]);
    } catch (...) {
        return Status::InvalidArgument("invalid numeric field in TransferTargetDescriptor");
    }
    if (d.endpoint.empty() || d.capacity == 0) {
        return Status::InvalidArgument("incomplete TransferTargetDescriptor");
    }
    return d;
}

std::shared_ptr<IClusterDirectory> CreateInMemoryClusterDirectory() {
    return std::make_shared<InMemoryClusterDirectory>();
}

}  // namespace kvcache
