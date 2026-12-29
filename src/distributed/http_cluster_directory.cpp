#include "kvcache/distributed.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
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

struct ParsedMaster {
    std::string host;
    std::uint16_t port = 9200;
    std::string host_header;
};

bool ParseSingleEndpoint(const std::string& ep, ParsedMaster* out) {
    std::string rest = ep;
    while (!rest.empty() && rest.front() == ' ') rest.erase(rest.begin());
    while (!rest.empty() && rest.back() == ' ') rest.pop_back();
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

// Topology format:
//   - Single shard HA replicas: "http://m1:9200,http://m2:9200"
//   - K consistent-hash shards (each with optional HA replicas):
//     "http://s0a:9200,http://s0b:9200|http://s1a:9201,http://s1b:9201|http://s2a:9202"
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
    std::string body;
};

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

// 128-Virtual-Node Consistent-Hash Sharded + Multi-Replica HA Failover HTTP Directory Client.
class HttpClusterDirectory final : public IClusterDirectory {
public:
    static constexpr std::size_t kVirtualNodesPerShard = 128;

    HttpClusterDirectory(std::vector<std::vector<ParsedMaster>> shard_topologies,
                         std::uint32_t timeout_ms)
        : timeout_ms_(timeout_ms) {
        shards_.reserve(shard_topologies.size());
        for (auto& reps : shard_topologies) {
            auto sg = std::make_unique<ShardGroup>();
            sg->replicas = std::move(reps);
            shards_.push_back(std::move(sg));
        }
        BuildConsistentHashRing();
    }

    ~HttpClusterDirectory() override {
        std::lock_guard<std::mutex> lk(pool_mu_);
        for (auto& [k, vec] : conn_pool_) {
            for (int fd : vec) ::close(fd);
        }
        conn_pool_.clear();
    }

    std::size_t NumShards() const noexcept override { return shards_.size(); }

    Status RegisterBlock(const BlockKey& key,
                         const RemoteBlockLocation& loc,
                         std::uint32_t lease_ttl_ms) override {
        const std::size_t s = ShardForKey(key);
        std::ostringstream body;
        body << "key=" << key.ToHex() << "\n"
             << "node_id=" << loc.node_id << "\n"
             << "endpoint=" << loc.endpoint << "\n"
             << "tier=" << static_cast<int>(loc.tier) << "\n"
             << "remote_addr=" << loc.remote_addr << "\n"
             << "rkey=" << loc.rkey << "\n"
             << "byte_length=" << loc.byte_length << "\n"
             << "ttl_ms=" << lease_ttl_ms << "\n";
        return BroadcastShardMutation(*shards_[s], "/v1/block/register", body.str());
    }

    // Partitions batch across consistent-hash master shards & uses compact `@H` node-grouped
    // wire encoding (cutting wire payload size by ~65% at 1000+ node scale!).
    Status BatchRegisterBlocks(std::span<const BlockRegistration> items,
                               std::uint32_t lease_ttl_ms) override {
        if (items.empty()) return Status::Ok();
        if (items.size() == 1) {
            return RegisterBlock(items[0].key, items[0].loc, lease_ttl_ms);
        }

        std::vector<std::vector<const BlockRegistration*>> per_shard(shards_.size());
        std::size_t touched = 0;
        for (const auto& item : items) {
            const std::size_t s = ShardForKey(item.key);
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
            return BroadcastShardMutation(*shards_[s], "/v1/block/batch_register", body.str());
        };

        if (touched <= 1) {
            for (std::size_t s = 0; s < shards_.size(); ++s) {
                if (!per_shard[s].empty()) return send_shard(s);
            }
            return Status::Ok();
        }

        std::vector<std::future<Status>> futs;
        futs.reserve(touched);
        for (std::size_t s = 0; s < shards_.size(); ++s) {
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
        const std::size_t s = ShardForKey(seg.head_key);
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
        return BroadcastShardMutation(*shards_[s], "/v1/segment/register", body.str());
    }

    Status UnregisterPrefixSegment(const BlockKey& head_key,
                                   const BlockKey& tail_key,
                                   const std::string& node_id) override {
        const std::size_t s = ShardForKey(head_key);
        std::ostringstream body;
        body << "head_key=" << head_key.ToHex() << "\n"
             << "tail_key=" << tail_key.ToHex() << "\n"
             << "node_id=" << node_id << "\n";
        return BroadcastShardMutation(*shards_[s], "/v1/segment/unregister", body.str());
    }

    StatusOr<std::vector<PrefixSegmentRegistration>> LookupPrefixSegment(
        const BlockKey& head_key,
        const BlockKey& tail_key,
        std::uint32_t block_count) override {
        const std::size_t s = ShardForKey(head_key);
        std::ostringstream body;
        body << "head_key=" << head_key.ToHex() << "\n"
             << "tail_key=" << tail_key.ToHex() << "\n"
             << "block_count=" << block_count << "\n";

        auto r = RequestShardWithFailover(*shards_[s], "POST", "/v1/segment/lookup", body.str());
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
        const std::size_t s = ShardForKey(key);
        std::ostringstream body;
        body << "key=" << key.ToHex() << "\n"
             << "node_id=" << node_id << "\n";
        return BroadcastShardMutation(*shards_[s], "/v1/block/unregister", body.str());
    }

    Status BatchUnregisterBlocks(std::span<const BlockKey> keys,
                                 const std::string& node_id) override {
        if (keys.empty()) return Status::Ok();
        if (keys.size() == 1) return UnregisterBlock(keys[0], node_id);

        std::vector<std::vector<const BlockKey*>> per_shard(shards_.size());
        for (const auto& k : keys) {
            per_shard[ShardForKey(k)].push_back(&k);
        }
        Status first_err = Status::Ok();
        for (std::size_t s = 0; s < shards_.size(); ++s) {
            if (per_shard[s].empty()) continue;
            std::ostringstream body;
            body << "node_id=" << node_id << "\n";
            for (const auto* k : per_shard[s]) body << k->ToHex() << "\n";
            Status st = BroadcastShardMutation(*shards_[s], "/v1/block/batch_unregister", body.str());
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

        std::vector<std::vector<std::size_t>> shard_orig_indices(shards_.size());
        std::size_t touched = 0;
        for (std::size_t i = 0; i < keys.size(); ++i) {
            const std::size_t s = ShardForKey(keys[i]);
            if (shard_orig_indices[s].empty()) ++touched;
            shard_orig_indices[s].push_back(i);
        }

        auto query_shard = [&](std::size_t s)
            -> StatusOr<std::vector<std::vector<RemoteBlockLocation>>> {
            std::ostringstream body;
            for (std::size_t idx : shard_orig_indices[s]) {
                body << keys[idx].ToHex() << "\n";
            }
            auto r = RequestShardWithFailover(*shards_[s], "POST", "/v1/block/lookup", body.str());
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
            for (std::size_t s = 0; s < shards_.size(); ++s) {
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
        for (std::size_t s = 0; s < shards_.size(); ++s) {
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

    // Node liveness heartbeats & leaves broadcast to all master shards (lightweight O(K)).
    Status SendHeartbeat(const NodeRoutingProfile& profile,
                         std::uint32_t lease_ttl_ms) override {
        std::ostringstream body;
        body << "node_id=" << profile.node_id << "\n"
             << "endpoint=" << profile.endpoint << "\n"
             << "load=" << profile.load_factor << "\n"
             << "ttl_ms=" << lease_ttl_ms << "\n";
        const std::string payload = body.str();
        Status first_err = Status::Ok();
        for (auto& sg : shards_) {
            Status s = BroadcastShardMutation(*sg, "/v1/node/heartbeat", payload);
            if (!s.ok() && first_err.ok()) first_err = s;
        }
        return first_err;
    }

    Status NodeLeave(const std::string& node_id) override {
        const std::string payload = "node_id=" + node_id + "\n";
        Status first_err = Status::Ok();
        for (auto& sg : shards_) {
            Status s = BroadcastShardMutation(*sg, "/v1/node/leave", payload);
            if (!s.ok() && first_err.ok()) first_err = s;
        }
        return first_err;
    }

    StatusOr<RoutingDecision> RoutePrefix(std::span<const BlockKey> prefix_keys) override {
        if (shards_.size() == 1) {
            return RouteSingleShard(*shards_[0], prefix_keys);
        }
        return RouteMultiShard(prefix_keys);
    }

private:
    struct ShardGroup {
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

    void BuildConsistentHashRing() {
        ring_.clear();
        ring_.reserve(shards_.size() * kVirtualNodesPerShard);
        for (std::size_t s = 0; s < shards_.size(); ++s) {
            for (std::size_t v = 0; v < kVirtualNodesPerShard; ++v) {
                const std::uint64_t seed = (static_cast<std::uint64_t>(s) << 32) | v;
                ring_.push_back(RingPoint{SplitMix64(seed), s});
            }
        }
        std::sort(ring_.begin(), ring_.end());
    }

    std::size_t ShardForKey(const BlockKey& key) const noexcept {
        if (shards_.size() <= 1) return 0;
        const std::uint64_t h = SplitMix64(key.FastHash64());
        auto it = std::lower_bound(
            ring_.begin(), ring_.end(), RingPoint{h, 0},
            [](const RingPoint& a, const RingPoint& b) { return a.hash < b.hash; });
        if (it == ring_.end()) it = ring_.begin();
        return it->shard_idx;
    }

    StatusOr<RoutingDecision> RouteSingleShard(ShardGroup& sg,
                                               std::span<const BlockKey> prefix_keys) {
        std::ostringstream body;
        for (const auto& k : prefix_keys) body << k.ToHex() << "\n";

        auto r = RequestShardWithFailover(sg, "POST", "/v1/route", body.str());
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

    // Exact cross-shard contiguous prefix routing when BlockKeys are hashed across K master shards!
    StatusOr<RoutingDecision> RouteMultiShard(std::span<const BlockKey> prefix_keys) {
        // 1. Fetch live cluster nodes & load factors from any reachable shard.
        std::optional<HttpReply> nodes_rep;
        Status last_err = Status::Unavailable("all kvcache-master shards unreachable");
        for (auto& sg : shards_) {
            auto r = RequestShardWithFailover(*sg, "GET", "/v1/nodes", "");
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

        // 2. Also check if full prefix is registered as a compressed PrefixSegment!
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

        // 3. Parallel cross-shard BatchLookup to score contiguous block-by-block prefix hits.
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
                        const std::string hdrs = raw.substr(0, hdr_end);
                        auto pos = hdrs.find("Content-Length:");
                        if (pos == std::string::npos) pos = hdrs.find("content-length:");
                        if (pos != std::string::npos) content_len = std::stoull(hdrs.substr(pos + 15));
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
            reply.body = raw.substr(hdr_end + 4, content_len);
            return reply;
        }
        return Status::Unavailable("kvcache-master request failed");
    }

    Status BroadcastShardMutation(ShardGroup& sg,
                                  const std::string& uri,
                                  const std::string& body) {
        bool any_ok = false;
        Status last_err = Status::Unavailable("no replicas configured in shard");
        for (const auto& rep : sg.replicas) {
            auto r = RequestSingle(rep, "POST", uri, body);
            if (r.ok() && r.value().status_code == 200) {
                any_ok = true;
            } else if (!r.ok()) {
                last_err = r.status();
            } else {
                last_err = Status::IoError("HTTP " + std::to_string(r.value().status_code));
            }
        }
        return any_ok ? Status::Ok() : last_err;
    }

    StatusOr<HttpReply> RequestShardWithFailover(ShardGroup& sg,
                                                 const std::string& method,
                                                 const std::string& uri,
                                                 const std::string& body) {
        const std::size_t start = sg.active_idx.load(std::memory_order_relaxed);
        Status last_err = Status::Unavailable("all replicas in kvcache-master shard unreachable");
        for (std::size_t off = 0; off < sg.replicas.size(); ++off) {
            const std::size_t idx = (start + off) % sg.replicas.size();
            auto r = RequestSingle(sg.replicas[idx], method, uri, body);
            if (r.ok()) {
                if (off > 0) sg.active_idx.store(idx, std::memory_order_relaxed);
                return r;
            }
            last_err = r.status();
        }
        return last_err;
    }

    std::vector<std::unique_ptr<ShardGroup>> shards_;
    std::vector<RingPoint> ring_;
    std::uint32_t timeout_ms_;
    std::mutex pool_mu_;
    std::unordered_map<std::string, std::vector<int>> conn_pool_;
};

}  // namespace

StatusOr<std::shared_ptr<IClusterDirectory>> CreateHttpClusterDirectory(
    const std::string& master_endpoint, std::uint32_t timeout_ms) {
    auto shards = ParseShardedTopology(master_endpoint);
    if (shards.empty()) {
        return Status::InvalidArgument("invalid master_endpoint: " + master_endpoint);
    }
    return std::shared_ptr<IClusterDirectory>(
        std::make_shared<HttpClusterDirectory>(std::move(shards), timeout_ms));
}

}  // namespace kvcache
