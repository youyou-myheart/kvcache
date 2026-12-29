#include "kvcache/distributed.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <shared_mutex>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace kvcache {
namespace {

std::uint64_t NowMs() {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

bool SendAll(int fd, const void* buf, std::size_t len) {
    const auto* p = static_cast<const std::uint8_t*>(buf);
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

std::unordered_map<std::string, std::string> ParseKvLines(const std::string& body) {
    std::unordered_map<std::string, std::string> kv;
    std::istringstream iss(body);
    std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        kv[line.substr(0, eq)] = line.substr(eq + 1);
    }
    return kv;
}

std::vector<std::string> ParseLines(const std::string& body) {
    std::vector<std::string> lines;
    std::istringstream iss(body);
    std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) lines.push_back(line);
    }
    return lines;
}

std::vector<std::string> SplitTabs(const std::string& line) {
    std::vector<std::string> cols;
    std::istringstream ss(line);
    std::string c;
    while (std::getline(ss, c, '\t')) cols.push_back(c);
    return cols;
}

}  // namespace

// 64-Shard Lock-Hierarchy-Free Distributed Directory Server:
// - `nodes_mu` (shared_mutex): protects `nodes` map of shared_ptr<NodeEntry>
// - `shards[64]` (shared_mutex per shard): concurrent lock-free/shared-read block lookups
// - `NodeEntry::entry_mu` (mutex): protects per-node block reverse index
// - `snapshot_mu` (mutex): serializes optional state_file persistence
// No two locks above are ever nested!
struct ClusterDirectoryServer::Impl {
    static constexpr std::size_t kNumShards = 64;

    DirectoryServerConfig cfg;
    std::atomic<int> listen_fd{-1};
    std::uint16_t actual_port = 0;
    std::atomic<bool> running{false};
    std::thread accept_thread;

    struct NodeEntry {
        std::string node_id;
        mutable std::mutex entry_mu;
        std::string endpoint;
        std::atomic<double> load_factor{0.0};
        std::atomic<std::uint64_t> expire_ms{0};
        std::unordered_map<BlockKey, Tier, BlockKeyHash> blocks;
    };

    struct BlockShard {
        mutable std::shared_mutex mu;
        std::unordered_map<BlockKey, std::vector<RemoteBlockLocation>, BlockKeyHash> index;
    };

    mutable std::shared_mutex nodes_mu;
    std::unordered_map<std::string, std::shared_ptr<NodeEntry>> nodes;
    std::array<BlockShard, kNumShards> shards;
    std::mutex snapshot_mu;

    std::atomic<std::uint64_t> last_reap_ms{0};
    std::atomic<std::uint64_t> registrations_total{0};
    std::atomic<std::uint64_t> batch_registrations_total{0};
    std::atomic<std::uint64_t> lookups_total{0};
    std::atomic<std::uint64_t> routes_total{0};
    std::atomic<std::uint64_t> reaped_nodes_total{0};
    std::atomic<std::uint64_t> rr_counter{0};

    static std::size_t ShardFor(const BlockKey& k) noexcept {
        return static_cast<std::size_t>(k.FastHash64()) % kNumShards;
    }

    std::shared_ptr<NodeEntry> GetOrCreateNode(const std::string& node_id,
                                               const std::string& endpoint,
                                               std::uint64_t min_expire_ms) {
        std::shared_ptr<NodeEntry> entry;
        {
            std::shared_lock<std::shared_mutex> slk(nodes_mu);
            auto it = nodes.find(node_id);
            if (it != nodes.end()) entry = it->second;
        }
        if (!entry) {
            std::unique_lock<std::shared_mutex> ulk(nodes_mu);
            auto& slot = nodes[node_id];
            if (!slot) {
                slot = std::make_shared<NodeEntry>();
                slot->node_id = node_id;
            }
            entry = slot;
        }

        std::uint64_t cur_exp = entry->expire_ms.load(std::memory_order_relaxed);
        while (cur_exp < min_expire_ms &&
               !entry->expire_ms.compare_exchange_weak(cur_exp, min_expire_ms)) {
        }
        if (!endpoint.empty()) {
            std::lock_guard<std::mutex> elk(entry->entry_mu);
            entry->endpoint = endpoint;
        }
        return entry;
    }

    void RemoveNodeBlocksFromShards(const std::string& node_id,
                                    const std::vector<BlockKey>& keys) {
        std::array<std::vector<BlockKey>, kNumShards> grouped;
        for (const auto& k : keys) {
            grouped[ShardFor(k)].push_back(k);
        }
        for (std::size_t s = 0; s < kNumShards; ++s) {
            if (grouped[s].empty()) continue;
            std::unique_lock<std::shared_mutex> slk(shards[s].mu);
            for (const auto& k : grouped[s]) {
                auto bit = shards[s].index.find(k);
                if (bit == shards[s].index.end()) continue;
                auto& vec = bit->second;
                vec.erase(std::remove_if(vec.begin(), vec.end(),
                                         [&](const RemoteBlockLocation& loc) {
                                             return loc.node_id == node_id;
                                         }),
                          vec.end());
                if (vec.empty()) shards[s].index.erase(bit);
            }
        }
    }

    void RemoveNodeById(const std::string& node_id) {
        std::shared_ptr<NodeEntry> victim;
        {
            std::unique_lock<std::shared_mutex> ulk(nodes_mu);
            auto it = nodes.find(node_id);
            if (it == nodes.end()) return;
            victim = std::move(it->second);
            nodes.erase(it);
        }
        std::vector<BlockKey> victim_keys;
        {
            std::lock_guard<std::mutex> elk(victim->entry_mu);
            victim_keys.reserve(victim->blocks.size());
            for (const auto& [k, _tier] : victim->blocks) victim_keys.push_back(k);
            victim->blocks.clear();
        }
        RemoveNodeBlocksFromShards(node_id, victim_keys);
    }

    void MaybePruneExpired(std::uint64_t now, bool force = false) {
        if (!force) {
            const std::uint64_t prev = last_reap_ms.load(std::memory_order_relaxed);
            if (now < prev + 100) return;
            std::uint64_t expected = prev;
            if (!last_reap_ms.compare_exchange_strong(expected, now, std::memory_order_relaxed)) {
                return;
            }
        } else {
            last_reap_ms.store(now, std::memory_order_relaxed);
        }

        std::vector<std::string> dead_ids;
        {
            std::shared_lock<std::shared_mutex> slk(nodes_mu);
            for (const auto& [nid, entry] : nodes) {
                if (entry->expire_ms.load(std::memory_order_relaxed) <= now) {
                    dead_ids.push_back(nid);
                }
            }
        }
        for (const auto& nid : dead_ids) {
            // Re-verify expiration before removal in case a heartbeat raced in!
            bool still_expired = false;
            {
                std::shared_lock<std::shared_mutex> slk(nodes_mu);
                auto it = nodes.find(nid);
                if (it != nodes.end() &&
                    it->second->expire_ms.load(std::memory_order_relaxed) <= now) {
                    still_expired = true;
                }
            }
            if (still_expired) {
                RemoveNodeById(nid);
                reaped_nodes_total.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }

    void SaveStateSnapshot() {
        if (cfg.state_file.empty()) return;
        std::vector<std::tuple<std::string, std::string, double>> snap_nodes;
        {
            std::shared_lock<std::shared_mutex> slk(nodes_mu);
            snap_nodes.reserve(nodes.size());
            for (const auto& [nid, entry] : nodes) {
                std::string ep;
                {
                    std::lock_guard<std::mutex> elk(entry->entry_mu);
                    ep = entry->endpoint;
                }
                snap_nodes.emplace_back(
                    nid, std::move(ep), entry->load_factor.load(std::memory_order_relaxed));
            }
        }

        std::ostringstream content;
        for (const auto& [nid, ep, load] : snap_nodes) {
            content << "N\t" << nid << "\t" << ep << "\t" << load << "\n";
        }
        for (std::size_t s = 0; s < kNumShards; ++s) {
            std::shared_lock<std::shared_mutex> slk(shards[s].mu);
            for (const auto& [key, vec] : shards[s].index) {
                const std::string hex = key.ToHex();
                for (const auto& loc : vec) {
                    content << "B\t" << hex << "\t" << loc.node_id << "\t" << loc.endpoint << "\t"
                            << static_cast<int>(loc.tier) << "\t" << loc.remote_addr << "\t"
                            << loc.rkey << "\t" << loc.byte_length << "\n";
                }
            }
        }

        std::lock_guard<std::mutex> flk(snapshot_mu);
        const std::string tmp = cfg.state_file + ".tmp";
        std::ofstream ofs(tmp, std::ios::trunc);
        if (!ofs.is_open()) return;
        const std::string data = content.str();
        ofs.write(data.data(), static_cast<std::streamsize>(data.size()));
        ofs.close();
        std::error_code ec;
        std::filesystem::rename(tmp, cfg.state_file, ec);
    }

    void LoadStateSnapshot() {
        if (cfg.state_file.empty() || !std::filesystem::exists(cfg.state_file)) return;
        std::ifstream ifs(cfg.state_file);
        if (!ifs.is_open()) return;

        const std::uint64_t now = NowMs();
        const std::uint64_t exp = now + cfg.default_lease_ttl_ms;
        std::string line;
        while (std::getline(ifs, line)) {
            const auto cols = SplitTabs(line);
            if (cols.empty()) continue;
            if (cols[0] == "N" && cols.size() >= 4) {
                auto ne = GetOrCreateNode(cols[1], cols[2], exp);
                ne->load_factor.store(std::stod(cols[3]), std::memory_order_relaxed);
            } else if (cols[0] == "B" && cols.size() >= 8) {
                auto k = BlockKey::FromHex(cols[1]);
                if (!k.has_value()) continue;
                RemoteBlockLocation loc;
                loc.node_id = cols[2];
                loc.endpoint = cols[3];
                loc.tier = static_cast<Tier>(std::stoi(cols[4]));
                loc.remote_addr = std::stoull(cols[5]);
                loc.rkey = static_cast<std::uint32_t>(std::stoul(cols[6]));
                loc.byte_length = std::stoull(cols[7]);
                loc.expire_ms = exp;

                auto ne = GetOrCreateNode(loc.node_id, loc.endpoint, exp);
                {
                    std::lock_guard<std::mutex> elk(ne->entry_mu);
                    ne->blocks[*k] = loc.tier;
                }
                auto& shard = shards[ShardFor(*k)];
                std::unique_lock<std::shared_mutex> slk(shard.mu);
                shard.index[*k].push_back(std::move(loc));
            }
        }
    }

    void ApplyBatchRegistrations(const std::vector<BlockRegistration>& regs, std::uint64_t now) {
        if (regs.empty()) return;

        // 1. Update node entries & reverse block tables per node_id (flat locking).
        std::unordered_map<std::string, std::vector<const BlockRegistration*>> by_node;
        for (const auto& r : regs) {
            by_node[r.loc.node_id].push_back(&r);
        }
        for (const auto& [nid, items] : by_node) {
            std::uint64_t max_exp = 0;
            std::string ep;
            for (const auto* item : items) {
                if (item->loc.expire_ms > max_exp) max_exp = item->loc.expire_ms;
                if (!item->loc.endpoint.empty()) ep = item->loc.endpoint;
            }
            auto ne = GetOrCreateNode(nid, ep, max_exp);
            std::lock_guard<std::mutex> elk(ne->entry_mu);
            for (const auto* item : items) {
                ne->blocks[item->key] = item->loc.tier;
            }
        }

        // 2. Group by shard (0..63) so each affected shard lock is taken once!
        std::array<std::vector<const BlockRegistration*>, kNumShards> by_shard;
        for (const auto& r : regs) {
            by_shard[ShardFor(r.key)].push_back(&r);
        }
        for (std::size_t s = 0; s < kNumShards; ++s) {
            if (by_shard[s].empty()) continue;
            std::unique_lock<std::shared_mutex> slk(shards[s].mu);
            for (const auto* item : by_shard[s]) {
                auto& vec = shards[s].index[item->key];
                vec.erase(std::remove_if(vec.begin(), vec.end(),
                                         [&](const RemoteBlockLocation& e) {
                                             return e.expire_ms <= now ||
                                                    e.node_id == item->loc.node_id;
                                         }),
                          vec.end());
                vec.push_back(item->loc);
            }
        }
        registrations_total.fetch_add(regs.size(), std::memory_order_relaxed);
    }

    std::string BuildHttpResponse(int status_code, const std::string& reason,
                                  const std::string& body,
                                  bool keep_alive = false) {
        std::ostringstream oss;
        oss << "HTTP/1.1 " << status_code << " " << reason << "\r\n"
            << "Content-Type: text/plain; charset=utf-8\r\n"
            << "Content-Length: " << body.size() << "\r\n"
            << "Connection: " << (keep_alive ? "keep-alive" : "close") << "\r\n\r\n"
            << body;
        return oss.str();
    }

    std::string HandleRequest(const std::string& method,
                              const std::string& uri,
                              const std::string& body,
                              bool keep_alive) {
        if (method == "GET" && uri == "/healthz") {
            return BuildHttpResponse(200, "OK", "ok\n", keep_alive);
        }

        if (method == "GET" && uri == "/metrics") {
            MaybePruneExpired(NowMs(), /*force=*/true);
            std::size_t live_nodes = 0;
            {
                std::shared_lock<std::shared_mutex> nlk(nodes_mu);
                live_nodes = nodes.size();
            }
            std::size_t total_blocks = 0;
            for (std::size_t s = 0; s < kNumShards; ++s) {
                std::shared_lock<std::shared_mutex> slk(shards[s].mu);
                total_blocks += shards[s].index.size();
            }
            std::ostringstream m;
            m << "# HELP kvcache_master_live_nodes Number of healthy registered inference nodes.\n"
              << "# TYPE kvcache_master_live_nodes gauge\n"
              << "kvcache_master_live_nodes " << live_nodes << "\n"
              << "# HELP kvcache_master_registered_blocks Distinct BlockKeys tracked across 64 directory shards.\n"
              << "# TYPE kvcache_master_registered_blocks gauge\n"
              << "kvcache_master_registered_blocks " << total_blocks << "\n"
              << "# HELP kvcache_master_registrations_total Total block registrations.\n"
              << "# TYPE kvcache_master_registrations_total counter\n"
              << "kvcache_master_registrations_total " << registrations_total.load() << "\n"
              << "# HELP kvcache_master_batch_registrations_total Total batched block registration RPCs.\n"
              << "# TYPE kvcache_master_batch_registrations_total counter\n"
              << "kvcache_master_batch_registrations_total " << batch_registrations_total.load() << "\n"
              << "# HELP kvcache_master_lookups_total Total batch lookup requests.\n"
              << "# TYPE kvcache_master_lookups_total counter\n"
              << "kvcache_master_lookups_total " << lookups_total.load() << "\n"
              << "# HELP kvcache_master_routes_total Total cache-aware route requests.\n"
              << "# TYPE kvcache_master_routes_total counter\n"
              << "kvcache_master_routes_total " << routes_total.load() << "\n"
              << "# HELP kvcache_master_reaped_nodes_total Expired/dead nodes reaped.\n"
              << "# TYPE kvcache_master_reaped_nodes_total counter\n"
              << "kvcache_master_reaped_nodes_total " << reaped_nodes_total.load() << "\n";
            return BuildHttpResponse(200, "OK", m.str(), keep_alive);
        }

        if (method == "GET" && uri == "/v1/nodes") {
            const std::uint64_t now = NowMs();
            MaybePruneExpired(now, /*force=*/true);
            std::vector<std::shared_ptr<NodeEntry>> snap;
            {
                std::shared_lock<std::shared_mutex> nlk(nodes_mu);
                snap.reserve(nodes.size());
                for (const auto& [_, e] : nodes) snap.push_back(e);
            }
            std::ostringstream out;
            for (const auto& entry : snap) {
                std::string ep;
                {
                    std::lock_guard<std::mutex> elk(entry->entry_mu);
                    ep = entry->endpoint;
                }
                const std::uint64_t exp = entry->expire_ms.load(std::memory_order_relaxed);
                const std::uint64_t rem = exp > now ? (exp - now) : 0;
                out << entry->node_id << "\t" << ep << "\t"
                    << entry->load_factor.load(std::memory_order_relaxed) << "\t" << rem << "\n";
            }
            return BuildHttpResponse(200, "OK", out.str(), keep_alive);
        }

        if (method == "POST" && uri == "/v1/node/heartbeat") {
            auto kv = ParseKvLines(body);
            const std::string node_id = kv["node_id"];
            if (node_id.empty()) {
                return BuildHttpResponse(400, "Bad Request", "missing node_id\n", keep_alive);
            }
            const std::uint32_t ttl =
                kv.count("ttl_ms") ? static_cast<std::uint32_t>(std::stoul(kv["ttl_ms"]))
                                   : cfg.default_lease_ttl_ms;
            const double load = kv.count("load") ? std::stod(kv["load"]) : 0.0;
            const std::uint64_t now = NowMs();
            const std::uint64_t exp = now + (ttl > 0 ? ttl : cfg.default_lease_ttl_ms);

            MaybePruneExpired(now);
            auto entry = GetOrCreateNode(node_id, kv["endpoint"], exp);
            entry->expire_ms.store(exp, std::memory_order_relaxed);
            entry->load_factor.store(load, std::memory_order_relaxed);
            SaveStateSnapshot();
            return BuildHttpResponse(200, "OK", "ok\n", keep_alive);
        }

        if (method == "POST" && uri == "/v1/node/leave") {
            auto kv = ParseKvLines(body);
            const std::string node_id = kv["node_id"];
            if (node_id.empty()) {
                return BuildHttpResponse(400, "Bad Request", "missing node_id\n", keep_alive);
            }
            RemoveNodeById(node_id);
            SaveStateSnapshot();
            return BuildHttpResponse(200, "OK", "ok\n", keep_alive);
        }

        if (method == "POST" && uri == "/v1/block/register") {
            auto kv = ParseKvLines(body);
            auto key_opt = BlockKey::FromHex(kv["key"]);
            const std::string node_id = kv["node_id"];
            if (!key_opt.has_value() || node_id.empty()) {
                return BuildHttpResponse(400, "Bad Request", "missing key or node_id\n", keep_alive);
            }
            const std::uint32_t ttl =
                kv.count("ttl_ms") ? static_cast<std::uint32_t>(std::stoul(kv["ttl_ms"]))
                                   : cfg.default_lease_ttl_ms;
            const std::uint64_t now = NowMs();
            const std::uint64_t exp = now + (ttl > 0 ? ttl : cfg.default_lease_ttl_ms);

            BlockRegistration reg;
            reg.key = *key_opt;
            reg.loc.node_id = node_id;
            reg.loc.endpoint = kv["endpoint"];
            reg.loc.tier = static_cast<Tier>(kv.count("tier") ? std::stoi(kv["tier"]) : 1);
            reg.loc.remote_addr = kv.count("remote_addr") ? std::stoull(kv["remote_addr"]) : 0;
            reg.loc.rkey = kv.count("rkey") ? static_cast<std::uint32_t>(std::stoul(kv["rkey"])) : 0;
            reg.loc.byte_length = kv.count("byte_length") ? std::stoull(kv["byte_length"]) : 0;
            reg.loc.expire_ms = exp;

            MaybePruneExpired(now);
            ApplyBatchRegistrations({reg}, now);
            SaveStateSnapshot();
            return BuildHttpResponse(200, "OK", "ok\n", keep_alive);
        }

        if (method == "POST" && uri == "/v1/block/batch_register") {
            const auto lines = ParseLines(body);
            const std::uint64_t now = NowMs();
            std::vector<BlockRegistration> regs;
            regs.reserve(lines.size());
            for (const auto& ln : lines) {
                const auto cols = SplitTabs(ln);
                if (cols.size() < 7) continue;
                auto key_opt = BlockKey::FromHex(cols[0]);
                if (!key_opt.has_value() || cols[1].empty()) continue;
                const std::uint32_t ttl =
                    (cols.size() >= 8) ? static_cast<std::uint32_t>(std::stoul(cols[7]))
                                       : cfg.default_lease_ttl_ms;
                BlockRegistration reg;
                reg.key = *key_opt;
                reg.loc.node_id = cols[1];
                reg.loc.endpoint = cols[2];
                reg.loc.tier = static_cast<Tier>(std::stoi(cols[3]));
                reg.loc.remote_addr = std::stoull(cols[4]);
                reg.loc.rkey = static_cast<std::uint32_t>(std::stoul(cols[5]));
                reg.loc.byte_length = std::stoull(cols[6]);
                reg.loc.expire_ms = now + (ttl > 0 ? ttl : cfg.default_lease_ttl_ms);
                regs.push_back(std::move(reg));
            }
            MaybePruneExpired(now);
            ApplyBatchRegistrations(regs, now);
            batch_registrations_total.fetch_add(1, std::memory_order_relaxed);
            SaveStateSnapshot();
            return BuildHttpResponse(200, "OK", "ok\n", keep_alive);
        }

        if (method == "POST" && uri == "/v1/block/unregister") {
            auto kv = ParseKvLines(body);
            auto key_opt = BlockKey::FromHex(kv["key"]);
            const std::string node_id = kv["node_id"];
            if (!key_opt.has_value() || node_id.empty()) {
                return BuildHttpResponse(400, "Bad Request", "missing key or node_id\n", keep_alive);
            }
            std::shared_ptr<NodeEntry> ne;
            {
                std::shared_lock<std::shared_mutex> slk(nodes_mu);
                auto it = nodes.find(node_id);
                if (it != nodes.end()) ne = it->second;
            }
            if (ne) {
                std::lock_guard<std::mutex> elk(ne->entry_mu);
                ne->blocks.erase(*key_opt);
            }
            RemoveNodeBlocksFromShards(node_id, {*key_opt});
            SaveStateSnapshot();
            return BuildHttpResponse(200, "OK", "ok\n", keep_alive);
        }

        if (method == "POST" && uri == "/v1/block/batch_unregister") {
            const auto lines = ParseLines(body);
            if (lines.empty() || lines[0].rfind("node_id=", 0) != 0) {
                return BuildHttpResponse(400, "Bad Request", "missing node_id header\n", keep_alive);
            }
            const std::string node_id = lines[0].substr(8);
            std::vector<BlockKey> keys;
            keys.reserve(lines.size() - 1);
            for (std::size_t i = 1; i < lines.size(); ++i) {
                if (auto k = BlockKey::FromHex(lines[i]); k.has_value()) {
                    keys.push_back(*k);
                }
            }
            std::shared_ptr<NodeEntry> ne;
            {
                std::shared_lock<std::shared_mutex> slk(nodes_mu);
                auto it = nodes.find(node_id);
                if (it != nodes.end()) ne = it->second;
            }
            if (ne) {
                std::lock_guard<std::mutex> elk(ne->entry_mu);
                for (const auto& k : keys) ne->blocks.erase(k);
            }
            RemoveNodeBlocksFromShards(node_id, keys);
            SaveStateSnapshot();
            return BuildHttpResponse(200, "OK", "ok\n", keep_alive);
        }

        // Pure shared-lock 64-shard concurrent read path!
        if (method == "POST" && uri == "/v1/block/lookup") {
            const auto hex_keys = ParseLines(body);
            const std::uint64_t now = NowMs();
            lookups_total.fetch_add(1, std::memory_order_relaxed);
            const std::uint64_t rr = rr_counter.fetch_add(1, std::memory_order_relaxed);
            MaybePruneExpired(now);

            // Snapshot live node load factors once under shared_lock (flat locking!).
            std::unordered_map<std::string, double> live_loads;
            {
                std::shared_lock<std::shared_mutex> nlk(nodes_mu);
                live_loads.reserve(nodes.size());
                for (const auto& [nid, entry] : nodes) {
                    if (entry->expire_ms.load(std::memory_order_relaxed) > now) {
                        live_loads.emplace(nid, entry->load_factor.load(std::memory_order_relaxed));
                    }
                }
            }

            std::ostringstream out;
            for (const auto& h : hex_keys) {
                auto key_opt = BlockKey::FromHex(h);
                if (!key_opt.has_value()) {
                    out << "\n";
                    continue;
                }
                const auto& shard = shards[ShardFor(*key_opt)];
                std::vector<RemoteBlockLocation> live_locs;
                {
                    std::shared_lock<std::shared_mutex> slk(shard.mu);
                    auto bit = shard.index.find(*key_opt);
                    if (bit != shard.index.end()) {
                        live_locs.reserve(bit->second.size());
                        for (const auto& loc : bit->second) {
                            if (loc.expire_ms > now && live_loads.find(loc.node_id) != live_loads.end()) {
                                live_locs.push_back(loc);
                            }
                        }
                    }
                }
                if (live_locs.empty()) {
                    out << "\n";
                    continue;
                }

                std::vector<const RemoteBlockLocation*> ordered;
                ordered.reserve(live_locs.size());
                for (std::size_t i = 0; i < live_locs.size(); ++i) {
                    ordered.push_back(&live_locs[(i + rr) % live_locs.size()]);
                }
                std::stable_sort(ordered.begin(), ordered.end(),
                                 [&live_loads](const RemoteBlockLocation* a,
                                               const RemoteBlockLocation* b) {
                                     return live_loads[a->node_id] < live_loads[b->node_id];
                                 });

                bool first = true;
                for (const auto* loc : ordered) {
                    if (!first) out << ";";
                    first = false;
                    out << loc->node_id << "|" << loc->endpoint << "|"
                        << static_cast<int>(loc->tier) << "|" << loc->remote_addr << "|"
                        << loc->rkey << "|" << loc->byte_length;
                }
                out << "\n";
            }
            return BuildHttpResponse(200, "OK", out.str(), keep_alive);
        }

        if (method == "POST" && uri == "/v1/route") {
            const auto hex_keys = ParseLines(body);
            std::vector<BlockKey> prefix_keys;
            prefix_keys.reserve(hex_keys.size());
            for (const auto& h : hex_keys) {
                auto k = BlockKey::FromHex(h);
                if (k.has_value()) prefix_keys.push_back(*k);
            }
            routes_total.fetch_add(1, std::memory_order_relaxed);

            const std::uint64_t now = NowMs();
            MaybePruneExpired(now, /*force=*/true);

            std::vector<std::shared_ptr<NodeEntry>> live_nodes;
            {
                std::shared_lock<std::shared_mutex> nlk(nodes_mu);
                live_nodes.reserve(nodes.size());
                for (const auto& [_, entry] : nodes) {
                    if (entry->expire_ms.load(std::memory_order_relaxed) > now) {
                        live_nodes.push_back(entry);
                    }
                }
            }
            if (live_nodes.empty()) {
                return BuildHttpResponse(503, "Service Unavailable", "no live nodes\n", keep_alive);
            }

            bool has_best = false;
            RoutingDecision best;
            for (const auto& nentry : live_nodes) {
                std::size_t hits = 0;
                double affinity = 0.0;
                std::string ep;
                {
                    std::lock_guard<std::mutex> elk(nentry->entry_mu);
                    ep = nentry->endpoint;
                    for (const auto& k : prefix_keys) {
                        auto it = nentry->blocks.find(k);
                        if (it == nentry->blocks.end()) break;
                        ++hits;
                        if (it->second == Tier::kL1Memory || it->second == Tier::kShmL1) affinity += 2.0;
                        else if (it->second == Tier::kL2Nvme) affinity += 1.0;
                        else affinity += 0.3;
                    }
                }
                const double load = nentry->load_factor.load(std::memory_order_relaxed);
                const double score = affinity - cfg.router_load_penalty_weight * load;
                if (!has_best || score > best.score) {
                    has_best = true;
                    best.node_id = nentry->node_id;
                    best.endpoint = std::move(ep);
                    best.estimated_prefix_hits = hits;
                    best.score = score;
                }
            }

            std::ostringstream out;
            out << std::fixed << std::setprecision(4)
                << "node_id=" << best.node_id << "\n"
                << "endpoint=" << best.endpoint << "\n"
                << "hits=" << best.estimated_prefix_hits << "\n"
                << "score=" << best.score << "\n";
            return BuildHttpResponse(200, "OK", out.str(), keep_alive);
        }

        return BuildHttpResponse(404, "Not Found", "unknown endpoint\n", keep_alive);
    }

    void HandleClient(int client_fd) {
        int one = 1;
        ::setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
        ::setsockopt(client_fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
        std::string buffer;
        char chunk[4096];

        while (running.load(std::memory_order_acquire)) {
            std::size_t hdr_end = buffer.find("\r\n\r\n");
            std::size_t content_len = 0;
            if (hdr_end != std::string::npos) {
                const std::string hdrs = buffer.substr(0, hdr_end);
                auto pos = hdrs.find("Content-Length:");
                if (pos == std::string::npos) pos = hdrs.find("content-length:");
                if (pos != std::string::npos) content_len = std::stoull(hdrs.substr(pos + 15));
            }

            while (hdr_end == std::string::npos || buffer.size() < hdr_end + 4 + content_len) {
                struct pollfd pfd{};
                pfd.fd = client_fd;
                pfd.events = POLLIN;
                const int pr = ::poll(&pfd, 1, 50);
                if (pr == 0) {
                    if (!running.load(std::memory_order_acquire)) return;
                    continue;
                }
                if (pr < 0) return;
                const ssize_t n = ::recv(client_fd, chunk, sizeof(chunk), 0);
                if (n <= 0) return;
                buffer.append(chunk, static_cast<std::size_t>(n));
                if (hdr_end == std::string::npos) {
                    hdr_end = buffer.find("\r\n\r\n");
                    if (hdr_end != std::string::npos) {
                        const std::string hdrs = buffer.substr(0, hdr_end);
                        auto pos = hdrs.find("Content-Length:");
                        if (pos == std::string::npos) pos = hdrs.find("content-length:");
                        if (pos != std::string::npos) content_len = std::stoull(hdrs.substr(pos + 15));
                    }
                }
            }

            const std::string hdrs = buffer.substr(0, hdr_end);
            const std::string body = buffer.substr(hdr_end + 4, content_len);
            buffer.erase(0, hdr_end + 4 + content_len);

            const bool keep_alive =
                (hdrs.find("Connection: close") == std::string::npos &&
                 hdrs.find("connection: close") == std::string::npos);

            std::istringstream line_ss(hdrs);
            std::string method, uri, ver;
            line_ss >> method >> uri >> ver;

            const std::string resp = HandleRequest(method, uri, body, keep_alive);
            if (!SendAll(client_fd, resp.data(), resp.size()) || !keep_alive) {
                return;
            }
        }
    }

    std::mutex srv_mu;
    std::vector<int> active_fds;
    std::vector<std::thread> client_threads;

    void AcceptLoop() {
        const int fd = listen_fd.load(std::memory_order_acquire);
        while (running.load(std::memory_order_acquire)) {
            struct pollfd pfd{};
            pfd.fd = fd;
            pfd.events = POLLIN;
            if (::poll(&pfd, 1, 20) <= 0) continue;
            if (!running.load(std::memory_order_acquire)) break;

            struct sockaddr_in peer{};
            socklen_t len = sizeof(peer);
            int client_fd = ::accept(fd, reinterpret_cast<struct sockaddr*>(&peer), &len);
            if (client_fd < 0) continue;

            std::lock_guard<std::mutex> lk(srv_mu);
            active_fds.push_back(client_fd);
            client_threads.emplace_back([this, client_fd] {
                HandleClient(client_fd);
                {
                    std::lock_guard<std::mutex> lk2(srv_mu);
                    active_fds.erase(
                        std::remove(active_fds.begin(), active_fds.end(), client_fd),
                        active_fds.end());
                }
                ::close(client_fd);
            });
        }
    }
};

ClusterDirectoryServer::ClusterDirectoryServer(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

ClusterDirectoryServer::~ClusterDirectoryServer() {
    Stop();
}

StatusOr<std::unique_ptr<ClusterDirectoryServer>> ClusterDirectoryServer::Start(
    const DirectoryServerConfig& cfg) {
    auto impl = std::make_unique<Impl>();
    impl->cfg = cfg;
    impl->LoadStateSnapshot();

    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return Status::IoError("failed to create directory server socket");

    int one = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(cfg.bind_port);
    if (::inet_pton(AF_INET, cfg.bind_host.c_str(), &addr.sin_addr) != 1) {
        ::close(fd);
        return Status::InvalidArgument("invalid bind_host: " + cfg.bind_host);
    }
    if (::bind(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return Status::IoError("failed to bind directory server on " + cfg.bind_host);
    }
    if (::listen(fd, 128) != 0) {
        ::close(fd);
        return Status::IoError("failed to listen on directory server");
    }

    socklen_t len = sizeof(addr);
    if (::getsockname(fd, reinterpret_cast<struct sockaddr*>(&addr), &len) == 0) {
        impl->actual_port = ntohs(addr.sin_port);
    }

    impl->listen_fd.store(fd, std::memory_order_release);
    impl->running.store(true, std::memory_order_release);
    impl->accept_thread = std::thread([raw = impl.get()] { raw->AcceptLoop(); });
    return std::unique_ptr<ClusterDirectoryServer>(new ClusterDirectoryServer(std::move(impl)));
}

std::string ClusterDirectoryServer::Endpoint() const {
    return "http://" + impl_->cfg.bind_host + ":" + std::to_string(impl_->actual_port);
}

std::uint16_t ClusterDirectoryServer::Port() const noexcept {
    return impl_->actual_port;
}

void ClusterDirectoryServer::Stop() {
    if (!impl_) return;
    if (impl_->running.exchange(false, std::memory_order_acq_rel)) {
        if (impl_->accept_thread.joinable()) {
            impl_->accept_thread.join();
        }
        std::vector<std::thread> workers;
        {
            std::lock_guard<std::mutex> lk(impl_->srv_mu);
            for (int cfd : impl_->active_fds) {
                ::shutdown(cfd, SHUT_RDWR);
            }
            workers = std::move(impl_->client_threads);
        }
        for (auto& t : workers) {
            if (t.joinable()) t.join();
        }
    }
    const int fd = impl_->listen_fd.exchange(-1, std::memory_order_acq_rel);
    if (fd >= 0) {
        ::close(fd);
    }
}

}  // namespace kvcache
