#include "kvcache/distributed.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <cstring>
#include <future>
#include <memory>
#include <mutex>
#include <netdb.h>
#include <netinet/tcp.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace kvcache {
namespace {

std::uint64_t SteadyMs() noexcept {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

struct ParsedMaster {
    std::string host;
    std::uint16_t port = 9200;
    std::string host_header;
};

bool ParseSingleEndpoint(const std::string& ep, ParsedMaster* out) {
    std::string rest = ep;
    while (!rest.empty() && (rest.front() == ' ' || rest.front() == '\r' || rest.front() == '\n')) {
        rest.erase(rest.begin());
    }
    while (!rest.empty() && (rest.back() == ' ' || rest.back() == '\r' || rest.back() == '\n')) {
        rest.pop_back();
    }
    if (rest.rfind("http://", 0) == 0) rest = rest.substr(7);
    else if (rest.rfind("https://", 0) == 0) rest = rest.substr(8);
    auto slash = rest.find('/');
    if (slash != std::string::npos) rest = rest.substr(0, slash);
    if (rest.empty()) return false;

    out->host_header = rest;
    auto colon = rest.rfind(':');
    if (colon != std::string::npos) {
        out->host = rest.substr(0, colon);
        out->port = static_cast<std::uint16_t>(std::stoi(rest.substr(colon + 1)));
    } else {
        out->host = rest;
        out->port = 9200;
    }
    return !out->host.empty();
}

std::vector<std::vector<ParsedMaster>> ParseShardedTopology(const std::string& spec) {
    std::vector<std::vector<ParsedMaster>> shards;
    std::istringstream shard_ss(spec);
    std::string shard_part;
    while (std::getline(shard_ss, shard_part, '|')) {
        std::vector<ParsedMaster> replicas;
        std::istringstream rep_ss(shard_part);
        std::string item;
        while (std::getline(rep_ss, item, ',')) {
            ParsedMaster m;
            if (ParseSingleEndpoint(item, &m)) replicas.push_back(std::move(m));
        }
        if (!replicas.empty()) shards.push_back(std::move(replicas));
    }
    return shards;
}

std::uint64_t SplitMix64(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

bool SendAll(int fd, const void* data, std::size_t len) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    std::size_t done = 0;
    int flags = 0;
#ifdef MSG_NOSIGNAL
    flags |= MSG_NOSIGNAL;
#endif
    while (done < len) {
        const ssize_t n = ::send(fd, p + done, len - done, flags);
        if (n <= 0) return false;
        done += static_cast<std::size_t>(n);
    }
    return true;
}

struct HttpReply {
    int status_code = 0;
    std::uint64_t remote_epoch = 0;
    std::string redirect_location;
    std::string body;
};

std::string ExtractHttpHeader(const std::string& hdrs, const std::string& lower_name) {
    std::istringstream iss(hdrs);
    std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        auto colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string key = line.substr(0, colon);
        for (char& c : key) {
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        }
        if (key == lower_name) {
            std::string val = line.substr(colon + 1);
            while (!val.empty() && val.front() == ' ') val.erase(val.begin());
            return val;
        }
    }
    return {};
}

std::vector<RemoteBlockLocation> ParseLocationLine(const std::string& line) {
    std::vector<RemoteBlockLocation> locs;
    if (line.empty()) return locs;
    std::istringstream ss(line);
    std::string item;
    while (std::getline(ss, item, ';')) {
        if (item.empty()) continue;
        std::vector<std::string> fields;
        std::istringstream fs(item);
        std::string f;
        while (std::getline(fs, f, '|')) fields.push_back(f);
        if (fields.size() < 6) continue;
        RemoteBlockLocation loc;
        loc.node_id = fields[0];
        loc.endpoint = fields[1];
        loc.tier = static_cast<Tier>(std::stoi(fields[2]));
        loc.remote_addr = std::stoull(fields[3]);
        loc.rkey = static_cast<std::uint32_t>(std::stoul(fields[4]));
        loc.byte_length = std::stoull(fields[5]);
        locs.push_back(std::move(loc));
    }
    return locs;
}

// 128-Virtual-Node Consistent-Hash Sharded + Multi-Replica HA Failover +
// FStore KV/FHA Dynamic Topology Discovery & HTTP 307 Leader-Redirect Directory Client.
class HttpClusterDirectory final : public IClusterDirectory {
public:
    static constexpr std::size_t kVirtualNodesPerShard = 128;

    HttpClusterDirectory(std::vector<std::vector<ParsedMaster>> shard_topologies,
                         std::uint32_t timeout_ms,
                         std::shared_ptr<IMasterCoordinator> coordinator = nullptr,
                         std::uint64_t initial_epoch = 1)
        : timeout_ms_(timeout_ms), coordinator_(std::move(coordinator)) {
        InstallTopologyLocked(std::move(shard_topologies), initial_epoch);
        last_refresh_ms_.store(SteadyMs(), std::memory_order_relaxed);
    }

    ~HttpClusterDirectory() override {
        std::lock_guard<std::mutex> lk(pool_mu_);
        for (auto& [k, vec] : conn_pool_) {
            for (int fd : vec) ::close(fd);
        }
        conn_pool_.clear();
    }

    std::size_t NumShards() const noexcept override {
        if (coordinator_) {
            const_cast<HttpClusterDirectory*>(this)->MaybeRefreshFromCoordinator(/*force=*/false);
        }
        std::lock_guard<std::mutex> lk(topo_mu_);
        return current_topo_ ? current_topo_->shards.size() : 1;
    }

    Status RegisterBlock(const BlockKey& key,
                         const RemoteBlockLocation& loc,
                         std::uint32_t lease_ttl_ms) override {
        auto topo = GetTopology();
        const std::size_t s = topo->ShardForKey(key);
        std::ostringstream body;
        body << "key=" << key.ToHex() << "\n"
             << "node_id=" << loc.node_id << "\n"
             << "endpoint=" << loc.endpoint << "\n"
             << "tier=" << static_cast<int>(loc.tier) << "\n"
             << "remote_addr=" << loc.remote_addr << "\n"
             << "rkey=" << loc.rkey << "\n"
             << "byte_length=" << loc.byte_length << "\n"
             << "ttl_ms=" << lease_ttl_ms << "\n";
        return SendShardMutation(*topo, s, "/v1/block/register", body.str());
    }

    Status BatchRegisterBlocks(std::span<const BlockRegistration> items,
                               std::uint32_t lease_ttl_ms) override {
        if (items.empty()) return Status::Ok();
        if (items.size() == 1) {
            return RegisterBlock(items[0].key, items[0].loc, lease_ttl_ms);
        }

        auto topo = GetTopology();
        std::vector<std::vector<const BlockRegistration*>> per_shard(topo->shards.size());
        std::size_t touched = 0;
        for (const auto& item : items) {
            const std::size_t s = topo->ShardForKey(item.key);
            if (per_shard[s].empty()) ++touched;
            per_shard[s].push_back(&item);
        }

        auto send_shard = [&](std::size_t s) -> Status {
            std::ostringstream body;
            std::string prev_node;
            std::string prev_ep;
            int prev_tier = -1;
            for (const auto* it : per_shard[s]) {
                const int t = static_cast<int>(it->loc.tier);
                if (it->loc.node_id != prev_node || it->loc.endpoint != prev_ep || t != prev_tier) {
                    body << "@H\t" << it->loc.node_id << "\t" << it->loc.endpoint << "\t"
                         << t << "\t" << lease_ttl_ms << "\n";
                    prev_node = it->loc.node_id;
                    prev_ep = it->loc.endpoint;
                    prev_tier = t;
                }
                body << it->key.ToHex() << "\t" << it->loc.remote_addr << "\t"
                     << it->loc.rkey << "\t" << it->loc.byte_length << "\n";
            }
            return SendShardMutation(*topo, s, "/v1/block/batch_register", body.str());
        };

        if (touched <= 1) {
            for (std::size_t s = 0; s < topo->shards.size(); ++s) {
                if (!per_shard[s].empty()) return send_shard(s);
            }
            return Status::Ok();
        }

        std::vector<std::future<Status>> futs;
        futs.reserve(touched);
        for (std::size_t s = 0; s < topo->shards.size(); ++s) {
            if (per_shard[s].empty()) continue;
            futs.push_back(std::async(std::launch::async, [&, s] { return send_shard(s); }));
        }
        Status first_err = Status::Ok();
        for (auto& f : futs) {
            Status st = f.get();
            if (!st.ok() && first_err.ok()) first_err = st;
        }
        return first_err;
    }

    Status RegisterPrefixSegment(const PrefixSegmentRegistration& seg,
                                 std::uint32_t lease_ttl_ms) override {
        auto topo = GetTopology();
        const std::size_t s = topo->ShardForKey(seg.head_key);
        std::ostringstream body;
        body << "head_key=" << seg.head_key.ToHex() << "\n"
             << "tail_key=" << seg.tail_key.ToHex() << "\n"
             << "block_count=" << seg.block_count << "\n"
             << "stride_bytes=" << seg.stride_bytes << "\n"
             << "node_id=" << seg.base_loc.node_id << "\n"
             << "endpoint=" << seg.base_loc.endpoint << "\n"
             << "tier=" << static_cast<int>(seg.base_loc.tier) << "\n"
             << "remote_addr=" << seg.base_loc.remote_addr << "\n"
             << "rkey=" << seg.base_loc.rkey << "\n"
             << "byte_length=" << seg.base_loc.byte_length << "\n"
             << "ttl_ms=" << lease_ttl_ms << "\n";
        return SendShardMutation(*topo, s, "/v1/segment/register", body.str());
    }

    Status UnregisterPrefixSegment(const BlockKey& head_key,
                                   const BlockKey& tail_key,
                                   const std::string& node_id) override {
        auto topo = GetTopology();
        const std::size_t s = topo->ShardForKey(head_key);
        std::ostringstream body;
        body << "head_key=" << head_key.ToHex() << "\n"
             << "tail_key=" << tail_key.ToHex() << "\n"
             << "node_id=" << node_id << "\n";
        return SendShardMutation(*topo, s, "/v1/segment/unregister", body.str());
    }

    StatusOr<std::vector<PrefixSegmentRegistration>> LookupPrefixSegment(
        const BlockKey& head_key,
        const BlockKey& tail_key,
        std::uint32_t block_count) override {
        auto topo = GetTopology();
        const std::size_t s = topo->ShardForKey(head_key);
        std::ostringstream body;
        body << "head_key=" << head_key.ToHex() << "\n"
             << "tail_key=" << tail_key.ToHex() << "\n"
             << "block_count=" << block_count << "\n";

        auto r = RequestShardWithFailover(*topo, s, "POST", "/v1/segment/lookup", body.str());
        if (!r.ok()) return r.status();
        if (r.value().status_code != 200) {
            return Status::IoError("kvcache-master segment lookup returned HTTP " +
                                   std::to_string(r.value().status_code));
        }

        std::vector<PrefixSegmentRegistration> out;
        std::istringstream iss(r.value().body);
        std::string line;
        while (std::getline(iss, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            std::vector<std::string> fields;
            std::istringstream fs(line);
            std::string f;
            while (std::getline(fs, f, '|')) fields.push_back(f);
            if (fields.size() < 8) continue;

            PrefixSegmentRegistration seg;
            seg.head_key = head_key;
            seg.tail_key = tail_key;
            seg.base_loc.node_id = fields[0];
            seg.base_loc.endpoint = fields[1];
            seg.base_loc.tier = static_cast<Tier>(std::stoi(fields[2]));
            seg.base_loc.remote_addr = std::stoull(fields[3]);
            seg.base_loc.rkey = static_cast<std::uint32_t>(std::stoul(fields[4]));
            seg.base_loc.byte_length = std::stoull(fields[5]);
            seg.block_count = static_cast<std::uint32_t>(std::stoul(fields[6]));
            seg.stride_bytes = static_cast<std::uint32_t>(std::stoul(fields[7]));
            out.push_back(std::move(seg));
        }
        return out;
    }

    Status UnregisterBlock(const BlockKey& key, const std::string& node_id) override {
        auto topo = GetTopology();
        const std::size_t s = topo->ShardForKey(key);
        std::ostringstream body;
        body << "key=" << key.ToHex() << "\n"
             << "node_id=" << node_id << "\n";
        return SendShardMutation(*topo, s, "/v1/block/unregister", body.str());
    }

    Status BatchUnregisterBlocks(std::span<const BlockKey> keys,
                                 const std::string& node_id) override {
        if (keys.empty()) return Status::Ok();
        if (keys.size() == 1) return UnregisterBlock(keys[0], node_id);

        auto topo = GetTopology();
        std::vector<std::vector<const BlockKey*>> per_shard(topo->shards.size());
        for (const auto& k : keys) {
            per_shard[topo->ShardForKey(k)].push_back(&k);
        }
        Status first_err = Status::Ok();
        for (std::size_t s = 0; s < topo->shards.size(); ++s) {
            if (per_shard[s].empty()) continue;
            std::ostringstream body;
            body << "node_id=" << node_id << "\n";
            for (const auto* k : per_shard[s]) body << k->ToHex() << "\n";
            Status st = SendShardMutation(*topo, s, "/v1/block/batch_unregister", body.str());
            if (!st.ok() && first_err.ok()) first_err = st;
        }
        return first_err;
    }

    StatusOr<std::vector<RemoteBlockLocation>> Lookup(const BlockKey& key) override {
        auto r = BatchLookup({&key, 1});
        if (!r.ok()) return r.status();
        if (r.value().empty()) return std::vector<RemoteBlockLocation>{};
        return std::move(r.value()[0]);
    }

    StatusOr<std::vector<std::vector<RemoteBlockLocation>>> BatchLookup(
        std::span<const BlockKey> keys) override {
        if (keys.empty()) return std::vector<std::vector<RemoteBlockLocation>>{};

        auto topo = GetTopology();
        std::vector<std::vector<std::size_t>> shard_orig_indices(topo->shards.size());
        std::size_t touched = 0;
        for (std::size_t i = 0; i < keys.size(); ++i) {
            const std::size_t s = topo->ShardForKey(keys[i]);
            if (shard_orig_indices[s].empty()) ++touched;
            shard_orig_indices[s].push_back(i);
        }

        auto query_shard = [&](std::size_t s)
            -> StatusOr<std::vector<std::vector<RemoteBlockLocation>>> {
            std::ostringstream body;
            for (std::size_t idx : shard_orig_indices[s]) {
                body << keys[idx].ToHex() << "\n";
            }
            auto r = RequestShardWithFailover(*topo, s, "POST", "/v1/block/lookup", body.str());
            if (!r.ok()) return r.status();
            if (r.value().status_code != 200) {
                return Status::IoError("kvcache-master lookup returned HTTP " +
                                       std::to_string(r.value().status_code));
            }
            std::vector<std::vector<RemoteBlockLocation>> sub;
            sub.reserve(shard_orig_indices[s].size());
            std::istringstream iss(r.value().body);
            std::string line;
            while (std::getline(iss, line) && sub.size() < shard_orig_indices[s].size()) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                sub.push_back(ParseLocationLine(line));
            }
            while (sub.size() < shard_orig_indices[s].size()) sub.emplace_back();
            return sub;
        };

        std::vector<std::vector<RemoteBlockLocation>> out(keys.size());
        if (touched == 1) {
            for (std::size_t s = 0; s < topo->shards.size(); ++s) {
                if (shard_orig_indices[s].empty()) continue;
                auto sub_or = query_shard(s);
                if (!sub_or.ok()) return sub_or.status();
                auto& sub = sub_or.value();
                for (std::size_t j = 0; j < shard_orig_indices[s].size(); ++j) {
                    out[shard_orig_indices[s][j]] = std::move(sub[j]);
                }
            }
            return out;
        }

        std::vector<std::pair<std::size_t,
                              std::future<StatusOr<std::vector<std::vector<RemoteBlockLocation>>>>>>
            futs;
        futs.reserve(touched);
        for (std::size_t s = 0; s < topo->shards.size(); ++s) {
            if (shard_orig_indices[s].empty()) continue;
            futs.emplace_back(
                s, std::async(std::launch::async, [&, s] { return query_shard(s); }));
        }

        for (auto& [s, fut] : futs) {
            auto sub_or = fut.get();
            if (!sub_or.ok()) return sub_or.status();
            auto& sub = sub_or.value();
            for (std::size_t j = 0; j < shard_orig_indices[s].size(); ++j) {
                out[shard_orig_indices[s][j]] = std::move(sub[j]);
            }
        }
        return out;
    }

    Status SendHeartbeat(const NodeRoutingProfile& profile,
                         std::uint32_t lease_ttl_ms) override {
        auto topo = GetTopology();
        std::ostringstream body;
        body << "node_id=" << profile.node_id << "\n"
             << "endpoint=" << profile.endpoint << "\n"
             << "load=" << profile.load_factor << "\n"
             << "ttl_ms=" << lease_ttl_ms << "\n";
        const std::string payload = body.str();
        Status first_err = Status::Ok();
        for (std::size_t s = 0; s < topo->shards.size(); ++s) {
            Status st = SendShardMutation(*topo, s, "/v1/node/heartbeat", payload);
            if (!st.ok() && first_err.ok()) first_err = st;
        }
        return first_err;
    }

    Status NodeLeave(const std::string& node_id) override {
        auto topo = GetTopology();
        const std::string payload = "node_id=" + node_id + "\n";
        Status first_err = Status::Ok();
        for (std::size_t s = 0; s < topo->shards.size(); ++s) {
            Status st = SendShardMutation(*topo, s, "/v1/node/leave", payload);
            if (!st.ok() && first_err.ok()) first_err = st;
        }
        return first_err;
    }

    StatusOr<RoutingDecision> RoutePrefix(std::span<const BlockKey> prefix_keys) override {
        auto topo = GetTopology();
        if (topo->shards.size() == 1) {
            return RouteSingleShard(*topo, 0, prefix_keys);
        }
        return RouteMultiShard(*topo, prefix_keys);
    }

private:
    struct ShardGroup {
        mutable std::mutex rep_mu;
        std::vector<ParsedMaster> replicas;
        std::atomic<std::size_t> active_idx{0};
    };

    struct RingPoint {
        std::uint64_t hash = 0;
        std::size_t shard_idx = 0;
        bool operator<(const RingPoint& o) const noexcept {
            return hash != o.hash ? (hash < o.hash) : (shard_idx < o.shard_idx);
        }
    };

    struct TopologyView {
        std::uint64_t config_epoch = 1;
        std::vector<std::shared_ptr<ShardGroup>> shards;
        std::vector<RingPoint> ring;

        std::size_t ShardForKey(const BlockKey& key) const noexcept {
            if (shards.size() <= 1) return 0;
            const std::uint64_t h = SplitMix64(key.FastHash64());
            auto it = std::lower_bound(
                ring.begin(), ring.end(), RingPoint{h, 0},
                [](const RingPoint& a, const RingPoint& b) { return a.hash < b.hash; });
            if (it == ring.end()) it = ring.begin();
            return it->shard_idx;
        }
    };

    void InstallTopologyLocked(std::vector<std::vector<ParsedMaster>> shard_topologies,
                               std::uint64_t epoch) {
        auto view = std::make_shared<TopologyView>();
        view->config_epoch = epoch;
        if (shard_topologies.empty()) {
            shard_topologies.emplace_back();
        }
        view->shards.reserve(shard_topologies.size());
        for (auto& reps : shard_topologies) {
            auto sg = std::make_shared<ShardGroup>();
            sg->replicas = std::move(reps);
            view->shards.push_back(std::move(sg));
        }
        view->ring.reserve(view->shards.size() * kVirtualNodesPerShard);
        for (std::size_t s = 0; s < view->shards.size(); ++s) {
            for (std::size_t v = 0; v < kVirtualNodesPerShard; ++v) {
                const std::uint64_t seed = (static_cast<std::uint64_t>(s) << 32) | v;
                view->ring.push_back(RingPoint{SplitMix64(seed), s});
            }
        }
        std::sort(view->ring.begin(), view->ring.end());
        current_topo_ = std::move(view);
    }

    void MaybeRefreshFromCoordinator(bool force) {
        if (!coordinator_) return;
        const std::uint64_t now = SteadyMs();
        if (!force) {
            const std::uint64_t prev = last_refresh_ms_.load(std::memory_order_relaxed);
            if (now < prev + 250) return;
            std::uint64_t expected = prev;
            if (!last_refresh_ms_.compare_exchange_strong(expected, now, std::memory_order_relaxed)) {
                return;
            }
        } else {
            last_refresh_ms_.store(now, std::memory_order_relaxed);
        }

        auto ct_or = coordinator_->FetchTopology();
        if (!ct_or.ok()) return;
        const auto& ct = ct_or.value();

        std::vector<std::vector<ParsedMaster>> new_shards(std::max<std::uint32_t>(1u, ct.num_shards));
        for (std::size_t i = 0; i < ct.shard_leaders.size() && i < new_shards.size(); ++i) {
            ParsedMaster pm;
            if (!ct.shard_leaders[i].empty() && ParseSingleEndpoint(ct.shard_leaders[i], &pm)) {
                new_shards[i].push_back(std::move(pm));
            }
        }

        std::lock_guard<std::mutex> lk(topo_mu_);
        bool changed = !current_topo_ ||
                       (ct.config_epoch != current_topo_->config_epoch) ||
                       (new_shards.size() != current_topo_->shards.size());
        if (!changed && current_topo_) {
            for (std::size_t i = 0; i < new_shards.size(); ++i) {
                std::lock_guard<std::mutex> rlk(current_topo_->shards[i]->rep_mu);
                const auto& cur_reps = current_topo_->shards[i]->replicas;
                if (new_shards[i].empty()) continue;
                if (cur_reps.empty() || cur_reps[0].host_header != new_shards[i][0].host_header) {
                    changed = true;
                    break;
                }
            }
        }
        if (changed) {
            InstallTopologyLocked(std::move(new_shards), ct.config_epoch);
        }
    }

    std::shared_ptr<TopologyView> GetTopology() {
        if (coordinator_) {
            MaybeRefreshFromCoordinator(/*force=*/false);
        }
        std::lock_guard<std::mutex> lk(topo_mu_);
        return current_topo_;
    }

    static void PromoteRedirectedLeader(ShardGroup& sg, const ParsedMaster& target) {
        std::lock_guard<std::mutex> lk(sg.rep_mu);
        for (std::size_t i = 0; i < sg.replicas.size(); ++i) {
            if (sg.replicas[i].host_header == target.host_header) {
                sg.active_idx.store(i, std::memory_order_relaxed);
                return;
            }
        }
        sg.replicas.insert(sg.replicas.begin(), target);
        sg.active_idx.store(0, std::memory_order_relaxed);
    }

    StatusOr<RoutingDecision> RouteSingleShard(const TopologyView& topo,
                                               std::size_t shard_idx,
                                               std::span<const BlockKey> prefix_keys) {
        std::ostringstream body;
        for (const auto& k : prefix_keys) body << k.ToHex() << "\n";

        auto r = RequestShardWithFailover(topo, shard_idx, "POST", "/v1/route", body.str());
        if (!r.ok()) return r.status();
        if (r.value().status_code == 503) {
            return Status::Unavailable("no live inference nodes in kvcache-master");
        }
        if (r.value().status_code != 200) {
            return Status::IoError("kvcache-master route returned HTTP " +
                                   std::to_string(r.value().status_code));
        }

        std::unordered_map<std::string, std::string> kv;
        std::istringstream iss(r.value().body);
        std::string line;
        while (std::getline(iss, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            auto eq = line.find('=');
            if (eq != std::string::npos) kv[line.substr(0, eq)] = line.substr(eq + 1);
        }
        RoutingDecision dec;
        dec.node_id = kv["node_id"];
        dec.endpoint = kv["endpoint"];
        dec.estimated_prefix_hits = kv.count("hits") ? std::stoull(kv["hits"]) : 0;
        dec.score = kv.count("score") ? std::stod(kv["score"]) : 0.0;
        return dec;
    }

    StatusOr<RoutingDecision> RouteMultiShard(const TopologyView& topo,
                                              std::span<const BlockKey> prefix_keys) {
        std::optional<HttpReply> nodes_rep;
        Status last_err = Status::Unavailable("all kvcache-master shards unreachable");
        for (std::size_t s = 0; s < topo.shards.size(); ++s) {
            auto r = RequestShardWithFailover(topo, s, "GET", "/v1/nodes", "");
            if (r.ok() && r.value().status_code == 200) {
                nodes_rep = std::move(r.value());
                break;
            }
            if (!r.ok()) last_err = r.status();
        }
        if (!nodes_rep.has_value()) return last_err;

        struct NodeState {
            std::string endpoint;
            double load = 0.0;
            std::size_t hits = 0;
            double affinity = 0.0;
            bool active = true;
        };
        std::unordered_map<std::string, NodeState> nodes;
        {
            std::istringstream iss(nodes_rep->body);
            std::string line;
            while (std::getline(iss, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.empty()) continue;
                std::vector<std::string> cols;
                std::istringstream ls(line);
                std::string c;
                while (std::getline(ls, c, '\t')) cols.push_back(c);
                if (cols.size() >= 3) {
                    NodeState st;
                    st.endpoint = cols[1];
                    st.load = std::stod(cols[2]);
                    nodes.emplace(cols[0], std::move(st));
                }
            }
        }
        if (nodes.empty()) {
            return Status::Unavailable("no live inference nodes in sharded kvcache-master");
        }

        if (prefix_keys.size() > 1) {
            auto segs_or = LookupPrefixSegment(
                prefix_keys.front(),
                prefix_keys.back(),
                static_cast<std::uint32_t>(prefix_keys.size()));
            if (segs_or.ok()) {
                for (const auto& seg : segs_or.value()) {
                    auto nit = nodes.find(seg.base_loc.node_id);
                    if (nit != nodes.end()) {
                        const double w =
                            (seg.base_loc.tier == Tier::kL1Memory || seg.base_loc.tier == Tier::kShmL1)
                                ? 2.0
                                : (seg.base_loc.tier == Tier::kL2Nvme ? 1.0 : 0.3);
                        nit->second.hits = seg.block_count;
                        nit->second.affinity = w * seg.block_count;
                    }
                }
            }
        }

        if (!prefix_keys.empty()) {
            auto locs_or = BatchLookup(prefix_keys);
            if (locs_or.ok()) {
                const auto& per_step = locs_or.value();
                for (std::size_t step = 0; step < per_step.size(); ++step) {
                    std::unordered_map<std::string, Tier> step_holders;
                    for (const auto& loc : per_step[step]) {
                        step_holders[loc.node_id] = loc.tier;
                    }
                    bool any_active = false;
                    for (auto& [nid, st] : nodes) {
                        if (!st.active) continue;
                        if (st.hits > step) {
                            any_active = true;
                            continue;
                        }
                        auto hit = step_holders.find(nid);
                        if (hit == step_holders.end()) {
                            st.active = false;
                            continue;
                        }
                        ++st.hits;
                        if (hit->second == Tier::kL1Memory || hit->second == Tier::kShmL1) {
                            st.affinity += 2.0;
                        } else if (hit->second == Tier::kL2Nvme) {
                            st.affinity += 1.0;
                        } else {
                            st.affinity += 0.3;
                        }
                        any_active = true;
                    }
                    if (!any_active) break;
                }
            }
        }

        bool has_best = false;
        RoutingDecision best;
        constexpr double kLoadPenalty = 4.0;
        for (const auto& [nid, st] : nodes) {
            const double score = st.affinity - kLoadPenalty * st.load;
            if (!has_best || score > best.score) {
                has_best = true;
                best.node_id = nid;
                best.endpoint = st.endpoint;
                best.estimated_prefix_hits = st.hits;
                best.score = score;
            }
        }
        return best;
    }

    int AcquireConn(const ParsedMaster& ep, bool* reused) {
        {
            std::lock_guard<std::mutex> lk(pool_mu_);
            auto it = conn_pool_.find(ep.host_header);
            if (it != conn_pool_.end() && !it->second.empty()) {
                int fd = it->second.back();
                it->second.pop_back();
                *reused = true;
                return fd;
            }
        }
        *reused = false;

        struct addrinfo hints{};
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        struct addrinfo* res = nullptr;
        const std::string port_str = std::to_string(ep.port);
        if (::getaddrinfo(ep.host.c_str(), port_str.c_str(), &hints, &res) != 0 || !res) {
            return -1;
        }
        int fd = -1;
        for (auto* p = res; p != nullptr; p = p->ai_next) {
            fd = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
            if (fd < 0) continue;
            int one = 1;
            ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
            ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
            struct timeval tv{};
            tv.tv_sec = static_cast<long>(timeout_ms_ / 1000);
            tv.tv_usec = static_cast<int>((timeout_ms_ % 1000) * 1000);
            ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
            if (::connect(fd, p->ai_addr, p->ai_addrlen) == 0) break;
            ::close(fd);
            fd = -1;
        }
        ::freeaddrinfo(res);
        return fd;
    }

    void ReleaseConn(const ParsedMaster& ep, int fd) {
        if (fd < 0) return;
        std::lock_guard<std::mutex> lk(pool_mu_);
        auto& vec = conn_pool_[ep.host_header];
        if (vec.size() < 4) {
            vec.push_back(fd);
            return;
        }
        ::close(fd);
    }

    StatusOr<HttpReply> RequestSingle(const ParsedMaster& ep,
                                      const std::string& method,
                                      const std::string& uri,
                                      const std::string& body) {
        for (int attempt = 0; attempt < 2; ++attempt) {
            bool reused = false;
            int fd = AcquireConn(ep, &reused);
            if (fd < 0) {
                return Status::Unavailable("failed to connect to kvcache-master: " + ep.host_header);
            }

            std::ostringstream req;
            req << method << " " << uri << " HTTP/1.1\r\n"
                << "Host: " << ep.host_header << "\r\n"
                << "Content-Type: text/plain\r\n"
                << "Content-Length: " << body.size() << "\r\n"
                << "Connection: keep-alive\r\n\r\n"
                << body;
            const std::string wire = req.str();
            if (!SendAll(fd, wire.data(), wire.size())) {
                ::close(fd);
                if (reused && attempt == 0) continue;
                return Status::IoError("failed sending request to kvcache-master");
            }

            std::string raw;
            char buf[4096];
            std::size_t hdr_end = std::string::npos;
            std::size_t content_len = 0;
            bool recv_err = false;
            std::string hdrs;

            while (hdr_end == std::string::npos || raw.size() < hdr_end + 4 + content_len) {
                const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                if (n <= 0) {
                    recv_err = true;
                    break;
                }
                raw.append(buf, static_cast<std::size_t>(n));
                if (hdr_end == std::string::npos) {
                    hdr_end = raw.find("\r\n\r\n");
                    if (hdr_end != std::string::npos) {
                        hdrs = raw.substr(0, hdr_end);
                        const std::string clen_str = ExtractHttpHeader(hdrs, "content-length");
                        if (!clen_str.empty()) content_len = std::stoull(clen_str);
                    }
                }
            }

            if (recv_err || hdr_end == std::string::npos) {
                ::close(fd);
                if (reused && attempt == 0) continue;
                return Status::IoError("failed receiving reply from kvcache-master");
            }

            ReleaseConn(ep, fd);
            const std::size_t sp1 = raw.find(' ');
            if (sp1 == std::string::npos || sp1 + 4 > hdr_end) {
                return Status::IoError("malformed HTTP status line from kvcache-master");
            }
            HttpReply reply;
            reply.status_code = std::stoi(raw.substr(sp1 + 1, 3));
            reply.redirect_location = ExtractHttpHeader(hdrs, "location");
            const std::string ep_str = ExtractHttpHeader(hdrs, "x-kvcache-epoch");
            if (!ep_str.empty()) reply.remote_epoch = std::stoull(ep_str);
            reply.body = raw.substr(hdr_end + 4, content_len);
            return reply;
        }
        return Status::Unavailable("kvcache-master request failed");
    }

    Status SendShardMutation(const TopologyView& topo,
                             std::size_t shard_idx,
                             const std::string& uri,
                             const std::string& body) {
        if (coordinator_) {
            auto r = RequestShardWithFailover(topo, shard_idx, "POST", uri, body);
            if (!r.ok()) return r.status();
            if (r.value().status_code == 200) return Status::Ok();
            return Status::Unavailable("kvcache-master leader rejected mutation with HTTP " +
                                       std::to_string(r.value().status_code));
        }

        ShardGroup& sg = *topo.shards[shard_idx];
        std::vector<ParsedMaster> reps;
        {
            std::lock_guard<std::mutex> lk(sg.rep_mu);
            reps = sg.replicas;
        }

        bool any_ok = false;
        Status last_err = Status::Unavailable("no replicas configured in shard");
        for (const auto& rep : reps) {
            auto r = RequestSingle(rep, "POST", uri, body);
            if (r.ok()) {
                if (r.value().status_code == 200) {
                    any_ok = true;
                } else if (r.value().status_code == 307 && !r.value().redirect_location.empty()) {
                    ParsedMaster target;
                    if (ParseSingleEndpoint(r.value().redirect_location, &target)) {
                        PromoteRedirectedLeader(sg, target);
                        auto r2 = RequestSingle(target, "POST", uri, body);
                        if (r2.ok() && r2.value().status_code == 200) {
                            any_ok = true;
                            continue;
                        }
                    }
                    last_err = Status::Unavailable("HTTP 307 redirect not resolved");
                } else {
                    last_err = Status::IoError("HTTP " + std::to_string(r.value().status_code));
                }
            } else {
                last_err = r.status();
            }
        }
        return any_ok ? Status::Ok() : last_err;
    }

    StatusOr<HttpReply> RequestShardWithFailover(const TopologyView& topo,
                                                 std::size_t shard_idx,
                                                 const std::string& method,
                                                 const std::string& uri,
                                                 const std::string& body) {
        for (int refresh_attempt = 0; refresh_attempt < 2; ++refresh_attempt) {
            std::shared_ptr<ShardGroup> sg_ptr;
            if (refresh_attempt == 0) {
                sg_ptr = topo.shards[shard_idx];
            } else {
                if (!coordinator_) break;
                MaybeRefreshFromCoordinator(/*force=*/true);
                auto latest = GetTopology();
                if (shard_idx >= latest->shards.size()) break;
                sg_ptr = latest->shards[shard_idx];
            }

            std::vector<ParsedMaster> reps;
            {
                std::lock_guard<std::mutex> lk(sg_ptr->rep_mu);
                reps = sg_ptr->replicas;
            }
            if (reps.empty() && coordinator_ && refresh_attempt == 0) {
                continue;
            }

            const std::size_t start = sg_ptr->active_idx.load(std::memory_order_relaxed);
            Status last_err = Status::Unavailable("all replicas in kvcache-master shard unreachable");
            for (std::size_t off = 0; off < reps.size(); ++off) {
                const std::size_t idx = (start + off) % reps.size();
                auto r = RequestSingle(reps[idx], method, uri, body);
                if (!r.ok()) {
                    last_err = r.status();
                    continue;
                }
                if (r.value().remote_epoch > topo.config_epoch && coordinator_) {
                    MaybeRefreshFromCoordinator(/*force=*/true);
                }
                if (r.value().status_code == 307 && !r.value().redirect_location.empty()) {
                    ParsedMaster redirected;
                    if (ParseSingleEndpoint(r.value().redirect_location, &redirected)) {
                        PromoteRedirectedLeader(*sg_ptr, redirected);
                        auto r2 = RequestSingle(redirected, method, uri, body);
                        if (r2.ok() && r2.value().status_code != 307 &&
                            !(coordinator_ && r2.value().status_code == 503 &&
                              r2.value().body.find("fenced_") != std::string::npos)) {
                            return r2;
                        }
                    }
                    last_err = Status::Unavailable("redirected leader unavailable");
                    continue;
                }
                if (r.value().status_code == 503 &&
                    r.value().body.find("fenced_") != std::string::npos) {
                    last_err = Status::Unavailable("replica fenced (lease expired)");
                    continue;
                }
                if (off > 0) sg_ptr->active_idx.store(idx, std::memory_order_relaxed);
                return r;
            }
            if (!coordinator_) return last_err;
        }
        return Status::Unavailable("no elected kvcache-master leader reachable for shard " +
                                   std::to_string(shard_idx));
    }

    std::uint32_t timeout_ms_;
    std::shared_ptr<IMasterCoordinator> coordinator_;
    mutable std::mutex topo_mu_;
    std::shared_ptr<TopologyView> current_topo_;
    std::atomic<std::uint64_t> last_refresh_ms_{0};
    std::mutex pool_mu_;
    std::unordered_map<std::string, std::vector<int>> conn_pool_;
};

}  // namespace

StatusOr<std::shared_ptr<IClusterDirectory>> CreateHttpClusterDirectory(
    const std::string& master_endpoint, std::uint32_t timeout_ms) {
    std::string trimmed = master_endpoint;
    while (!trimmed.empty() && trimmed.front() == ' ') trimmed.erase(trimmed.begin());
    while (!trimmed.empty() && trimmed.back() == ' ') trimmed.pop_back();

    // Dynamic FStore KV / FHA Consensus Topology Discovery Mode!
    if (trimmed.rfind("fstore-kv://", 0) == 0 || trimmed.rfind("fstore-fha://", 0) == 0) {
        auto coord_or = CreateMasterCoordinator(trimmed);
        if (!coord_or.ok()) return coord_or.status();
        auto coord = std::move(coord_or).value();

        auto topo_or = coord->FetchTopology();
        if (!topo_or.ok()) return topo_or.status();
        const auto& ct = topo_or.value();

        std::vector<std::vector<ParsedMaster>> init_shards(std::max<std::uint32_t>(1u, ct.num_shards));
        for (std::size_t i = 0; i < ct.shard_leaders.size() && i < init_shards.size(); ++i) {
            ParsedMaster pm;
            if (!ct.shard_leaders[i].empty() && ParseSingleEndpoint(ct.shard_leaders[i], &pm)) {
                init_shards[i].push_back(std::move(pm));
            }
        }
        return std::shared_ptr<IClusterDirectory>(
            std::make_shared<HttpClusterDirectory>(
                std::move(init_shards), timeout_ms, std::move(coord), ct.config_epoch));
    }

    auto shards = ParseShardedTopology(trimmed);
    if (shards.empty()) {
        return Status::InvalidArgument("invalid master_endpoint: " + master_endpoint);
    }
    return std::shared_ptr<IClusterDirectory>(
        std::make_shared<HttpClusterDirectory>(std::move(shards), timeout_ms));
}

}  // namespace kvcache
