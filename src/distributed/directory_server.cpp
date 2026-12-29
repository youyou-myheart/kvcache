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
#include <limits>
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

// 1000+-Node Scalable 64-Shard Distributed Directory Server:
// 1. Node-Slot Interning (`uint32_t slot_id`): eliminates two 24-byte `std::string`s
//    (`node_id` + `endpoint`) from every replica record (32-byte POD `CompactReplicaLoc`!).
// 2. Zero Reverse-Hash-Map Overhead: eliminates per-node `unordered_map<BlockKey, Tier>`
//    (~72 bytes/block saved!); `/v1/route` probes prefix keys in O(|prefix|) across shards.
// 3. Merkle-Chained Contiguous Prefix Segments (`CompactSegmentLoc`): stores 32-128 contiguous
//    KV blocks in ONE single 64-byte record, compressing Master RAM & RPCs by 32x-128x!
struct ClusterDirectoryServer::Impl {
    static constexpr std::size_t kNumShards = 64;

    DirectoryServerConfig cfg;
    std::atomic<int> listen_fd{-1};
    std::uint16_t actual_port = 0;
    std::atomic<bool> running{false};
    std::thread accept_thread;

    struct NodeEntry {
        std::uint32_t slot_id = 0;
        std::string node_id;
        mutable std::mutex ep_mu;
        std::string endpoint;
        std::atomic<double> load_factor{0.0};
        std::atomic<std::uint64_t> expire_ms{0};
        std::atomic<bool> alive{true};
    };

    // 32-byte flat POD replica location (vs ~104B + heap strings in naive RemoteBlockLocation).
    struct CompactReplicaLoc {
        std::uint64_t remote_addr = 0;
        std::uint64_t expire_ms = 0;
        std::uint32_t node_slot = 0;
        std::uint32_t rkey = 0;
        std::uint32_t byte_length = 0;
        Tier tier = Tier::kL1Memory;
    };

    // 64-byte flat POD representing an entire contiguous prefix segment `[head_key .. tail_key]`.
    struct CompactSegmentLoc {
        BlockKey tail_key{};
        std::uint64_t base_remote_addr = 0;
        std::uint64_t expire_ms = 0;
        std::uint32_t node_slot = 0;
        std::uint32_t rkey = 0;
        std::uint32_t block_count = 0;
        std::uint32_t stride_bytes = 0;
        std::uint32_t per_block_bytes = 0;
        Tier tier = Tier::kL1Memory;
    };

    struct BlockShard {
        mutable std::shared_mutex mu;
        std::unordered_map<BlockKey, std::vector<CompactReplicaLoc>, BlockKeyHash> index;
        std::unordered_map<BlockKey, std::vector<CompactSegmentLoc>, BlockKeyHash> segments;
    };

    mutable std::shared_mutex nodes_mu;
    std::unordered_map<std::string, std::shared_ptr<NodeEntry>> nodes_by_id;
    std::vector<std::shared_ptr<NodeEntry>> slots_table{nullptr};  // 1-indexed by `slot_id`
    std::array<BlockShard, kNumShards> shards;
    std::mutex snapshot_mu;

    std::atomic<std::uint64_t> last_reap_ms{0};
    std::atomic<std::uint64_t> registrations_total{0};
    std::atomic<std::uint64_t> batch_registrations_total{0};
    std::atomic<std::uint64_t> segment_registrations_total{0};
    std::atomic<std::uint64_t> lookups_total{0};
    std::atomic<std::uint64_t> routes_total{0};
    std::atomic<std::uint64_t> reaped_nodes_total{0};
    std::atomic<std::uint64_t> rr_counter{0};

    static std::size_t ShardFor(const BlockKey& k) noexcept {
        return static_cast<std::size_t>(k.FastHash64()) % kNumShards;
    }

    struct LiveNodeSnap {
        std::uint32_t slot_id = 0;
        std::string node_id;
        std::string endpoint;
        double load_factor = 0.0;
    };

    std::unordered_map<std::uint32_t, LiveNodeSnap> SnapshotLiveNodesBySlot(std::uint64_t now) {
        std::vector<std::shared_ptr<NodeEntry>> entries;
        {
            std::shared_lock<std::shared_mutex> nlk(nodes_mu);
            entries.reserve(nodes_by_id.size());
            for (const auto& [_, e] : nodes_by_id) {
                if (e->alive.load(std::memory_order_acquire) &&
                    e->expire_ms.load(std::memory_order_relaxed) > now) {
                    entries.push_back(e);
                }
            }
        }
        std::unordered_map<std::uint32_t, LiveNodeSnap> out;
        out.reserve(entries.size());
        for (const auto& e : entries) {
            LiveNodeSnap s;
            s.slot_id = e->slot_id;
            s.node_id = e->node_id;
            {
                std::lock_guard<std::mutex> lk(e->ep_mu);
                s.endpoint = e->endpoint;
            }
            s.load_factor = e->load_factor.load(std::memory_order_relaxed);
            out.emplace(s.slot_id, std::move(s));
        }
        return out;
    }

    std::shared_ptr<NodeEntry> GetOrCreateNode(const std::string& node_id,
                                               const std::string& endpoint,
                                               std::uint64_t min_expire_ms) {
        std::shared_ptr<NodeEntry> entry;
        {
            std::shared_lock<std::shared_mutex> slk(nodes_mu);
            auto it = nodes_by_id.find(node_id);
            if (it != nodes_by_id.end()) entry = it->second;
        }
        if (!entry) {
            std::unique_lock<std::shared_mutex> ulk(nodes_mu);
            auto it = nodes_by_id.find(node_id);
            if (it != nodes_by_id.end()) {
                entry = it->second;
            } else {
                entry = std::make_shared<NodeEntry>();
                entry->slot_id = static_cast<std::uint32_t>(slots_table.size());
                entry->node_id = node_id;
                slots_table.push_back(entry);
                nodes_by_id.emplace(node_id, entry);
            }
        }

        std::uint64_t cur_exp = entry->expire_ms.load(std::memory_order_relaxed);
        while (cur_exp < min_expire_ms &&
               !entry->expire_ms.compare_exchange_weak(cur_exp, min_expire_ms)) {
        }
        if (!endpoint.empty()) {
            std::lock_guard<std::mutex> elk(entry->ep_mu);
            entry->endpoint = endpoint;
        }
        return entry;
    }

    std::uint32_t FindNodeSlot(const std::string& node_id) {
        std::shared_lock<std::shared_mutex> slk(nodes_mu);
        auto it = nodes_by_id.find(node_id);
        return (it != nodes_by_id.end()) ? it->second->slot_id : 0;
    }

    void PurgeDeadSlotFromShards(std::uint32_t dead_slot) {
        if (dead_slot == 0) return;
        for (std::size_t s = 0; s < kNumShards; ++s) {
            std::unique_lock<std::shared_mutex> slk(shards[s].mu);
            for (auto it = shards[s].index.begin(); it != shards[s].index.end();) {
                auto& vec = it->second;
                vec.erase(std::remove_if(vec.begin(), vec.end(),
                                         [dead_slot](const CompactReplicaLoc& loc) {
                                             return loc.node_slot == dead_slot;
                                         }),
                          vec.end());
                if (vec.empty()) it = shards[s].index.erase(it);
                else ++it;
            }
            for (auto it = shards[s].segments.begin(); it != shards[s].segments.end();) {
                auto& vec = it->second;
                vec.erase(std::remove_if(vec.begin(), vec.end(),
                                         [dead_slot](const CompactSegmentLoc& seg) {
                                             return seg.node_slot == dead_slot;
                                         }),
                          vec.end());
                if (vec.empty()) it = shards[s].segments.erase(it);
                else ++it;
            }
        }
    }

    void RemoveNodeBlocksFromShards(std::uint32_t slot_id, const std::vector<BlockKey>& keys) {
        if (slot_id == 0 || keys.empty()) return;
        std::array<std::vector<BlockKey>, kNumShards> grouped;
        for (const auto& k : keys) grouped[ShardFor(k)].push_back(k);

        for (std::size_t s = 0; s < kNumShards; ++s) {
            if (grouped[s].empty()) continue;
            std::unique_lock<std::shared_mutex> slk(shards[s].mu);
            for (const auto& k : grouped[s]) {
                auto bit = shards[s].index.find(k);
                if (bit == shards[s].index.end()) continue;
                auto& vec = bit->second;
                vec.erase(std::remove_if(vec.begin(), vec.end(),
                                         [slot_id](const CompactReplicaLoc& loc) {
                                             return loc.node_slot == slot_id;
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
            auto it = nodes_by_id.find(node_id);
            if (it == nodes_by_id.end()) return;
            victim = std::move(it->second);
            victim->alive.store(false, std::memory_order_release);
            nodes_by_id.erase(it);
        }
        PurgeDeadSlotFromShards(victim->slot_id);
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
            for (const auto& [nid, entry] : nodes_by_id) {
                if (entry->expire_ms.load(std::memory_order_relaxed) <= now) {
                    dead_ids.push_back(nid);
                }
            }
        }
        for (const auto& nid : dead_ids) {
            bool still_expired = false;
            {
                std::shared_lock<std::shared_mutex> slk(nodes_mu);
                auto it = nodes_by_id.find(nid);
                if (it != nodes_by_id.end() &&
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
        const std::uint64_t now = NowMs();
        const auto live_slots = SnapshotLiveNodesBySlot(now);

        std::ostringstream content;
        for (const auto& [_, snap] : live_slots) {
            content << "N\t" << snap.node_id << "\t" << snap.endpoint << "\t"
                    << snap.load_factor << "\n";
        }
        for (std::size_t s = 0; s < kNumShards; ++s) {
            std::shared_lock<std::shared_mutex> slk(shards[s].mu);
            for (const auto& [key, vec] : shards[s].index) {
                const std::string hex = key.ToHex();
                for (const auto& loc : vec) {
                    auto nit = live_slots.find(loc.node_slot);
                    if (nit == live_slots.end()) continue;
                    content << "B\t" << hex << "\t" << nit->second.node_id << "\t"
                            << nit->second.endpoint << "\t" << static_cast<int>(loc.tier) << "\t"
                            << loc.remote_addr << "\t" << loc.rkey << "\t"
                            << loc.byte_length << "\n";
                }
            }
            for (const auto& [head_k, vec] : shards[s].segments) {
                const std::string head_hex = head_k.ToHex();
                for (const auto& seg : vec) {
                    auto nit = live_slots.find(seg.node_slot);
                    if (nit == live_slots.end()) continue;
                    content << "S\t" << head_hex << "\t" << seg.tail_key.ToHex() << "\t"
                            << seg.block_count << "\t" << seg.stride_bytes << "\t"
                            << nit->second.node_id << "\t" << nit->second.endpoint << "\t"
                            << static_cast<int>(seg.tier) << "\t" << seg.base_remote_addr << "\t"
                            << seg.rkey << "\t" << seg.per_block_bytes << "\n";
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
                auto ne = GetOrCreateNode(cols[2], cols[3], exp);
                CompactReplicaLoc cloc;
                cloc.node_slot = ne->slot_id;
                cloc.tier = static_cast<Tier>(std::stoi(cols[4]));
                cloc.remote_addr = std::stoull(cols[5]);
                cloc.rkey = static_cast<std::uint32_t>(std::stoul(cols[6]));
                cloc.byte_length = static_cast<std::uint32_t>(
                    std::min<std::uint64_t>(std::stoull(cols[7]), std::numeric_limits<std::uint32_t>::max()));
                cloc.expire_ms = exp;

                auto& shard = shards[ShardFor(*k)];
                std::unique_lock<std::shared_mutex> slk(shard.mu);
                shard.index[*k].push_back(cloc);
            } else if (cols[0] == "S" && cols.size() >= 11) {
                auto hk = BlockKey::FromHex(cols[1]);
                auto tk = BlockKey::FromHex(cols[2]);
                if (!hk.has_value() || !tk.has_value()) continue;
                auto ne = GetOrCreateNode(cols[5], cols[6], exp);
                CompactSegmentLoc cseg;
                cseg.tail_key = *tk;
                cseg.block_count = static_cast<std::uint32_t>(std::stoul(cols[3]));
                cseg.stride_bytes = static_cast<std::uint32_t>(std::stoul(cols[4]));
                cseg.node_slot = ne->slot_id;
                cseg.tier = static_cast<Tier>(std::stoi(cols[7]));
                cseg.base_remote_addr = std::stoull(cols[8]);
                cseg.rkey = static_cast<std::uint32_t>(std::stoul(cols[9]));
                cseg.per_block_bytes = static_cast<std::uint32_t>(std::stoul(cols[10]));
                cseg.expire_ms = exp;

                auto& shard = shards[ShardFor(*hk)];
                std::unique_lock<std::shared_mutex> slk(shard.mu);
                shard.segments[*hk].push_back(cseg);
            }
        }
    }

    struct ResolvedCompactItem {
        BlockKey key;
        CompactReplicaLoc loc;
    };

    void ApplyBatchRegistrations(const std::vector<BlockRegistration>& regs, std::uint64_t now) {
        if (regs.empty()) return;

        // 1. Resolve/intern each distinct node_id ONCE into its compact 32-bit `slot_id`.
        std::unordered_map<std::string, std::uint32_t> slot_cache;
        std::unordered_map<std::string, std::pair<std::string, std::uint64_t>> node_meta;
        for (const auto& r : regs) {
            auto& m = node_meta[r.loc.node_id];
            if (!r.loc.endpoint.empty()) m.first = r.loc.endpoint;
            if (r.loc.expire_ms > m.second) m.second = r.loc.expire_ms;
        }
        for (const auto& [nid, meta] : node_meta) {
            auto ne = GetOrCreateNode(nid, meta.first, meta.second);
            slot_cache.emplace(nid, ne->slot_id);
        }

        // 2. Group compact 32-byte POD entries by shard (0..63) — 1 lock acquisition per shard!
        std::array<std::vector<ResolvedCompactItem>, kNumShards> by_shard;
        for (const auto& r : regs) {
            CompactReplicaLoc cloc;
            cloc.remote_addr = r.loc.remote_addr;
            cloc.expire_ms = r.loc.expire_ms;
            cloc.node_slot = slot_cache[r.loc.node_id];
            cloc.rkey = r.loc.rkey;
            cloc.byte_length = static_cast<std::uint32_t>(
                std::min<std::uint64_t>(r.loc.byte_length, std::numeric_limits<std::uint32_t>::max()));
            cloc.tier = r.loc.tier;
            by_shard[ShardFor(r.key)].push_back(ResolvedCompactItem{r.key, cloc});
        }

        for (std::size_t s = 0; s < kNumShards; ++s) {
            if (by_shard[s].empty()) continue;
            std::unique_lock<std::shared_mutex> slk(shards[s].mu);
            for (const auto& item : by_shard[s]) {
                auto& vec = shards[s].index[item.key];
                vec.erase(std::remove_if(vec.begin(), vec.end(),
                                         [&](const CompactReplicaLoc& e) {
                                             return e.expire_ms <= now ||
                                                    e.node_slot == item.loc.node_slot;
                                         }),
                          vec.end());
                vec.push_back(item.loc);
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
            const std::uint64_t now = NowMs();
            MaybePruneExpired(now, /*force=*/true);
            std::size_t live_nodes = 0;
            {
                std::shared_lock<std::shared_mutex> nlk(nodes_mu);
                live_nodes = nodes_by_id.size();
            }
            std::size_t total_blocks = 0;
            std::size_t total_replicas = 0;
            std::size_t total_segments = 0;
            std::size_t segment_logical_blocks = 0;
            for (std::size_t s = 0; s < kNumShards; ++s) {
                std::shared_lock<std::shared_mutex> slk(shards[s].mu);
                total_blocks += shards[s].index.size();
                for (const auto& [_, vec] : shards[s].index) {
                    total_replicas += vec.size();
                }
                for (const auto& [_, svec] : shards[s].segments) {
                    for (const auto& seg : svec) {
                        if (seg.expire_ms > now) {
                            ++total_segments;
                            segment_logical_blocks += seg.block_count;
                        }
                    }
                }
            }
            const std::size_t est_bytes =
                live_nodes * 128 +
                total_blocks * (sizeof(BlockKey) + 24) +
                total_replicas * sizeof(CompactReplicaLoc) +
                total_segments * (sizeof(BlockKey) + sizeof(CompactSegmentLoc) + 24);

            std::ostringstream m;
            m << "# HELP kvcache_master_live_nodes Number of healthy registered inference nodes.\n"
              << "# TYPE kvcache_master_live_nodes gauge\n"
              << "kvcache_master_live_nodes " << live_nodes << "\n"
              << "# HELP kvcache_master_registered_blocks Distinct BlockKeys tracked across 64 directory shards.\n"
              << "# TYPE kvcache_master_registered_blocks gauge\n"
              << "kvcache_master_registered_blocks " << total_blocks << "\n"
              << "# HELP kvcache_master_registered_segments Compressed contiguous prefix segment entries.\n"
              << "# TYPE kvcache_master_registered_segments gauge\n"
              << "kvcache_master_registered_segments " << total_segments << "\n"
              << "# HELP kvcache_master_segment_logical_blocks Logical KV blocks represented by compressed prefix segments.\n"
              << "# TYPE kvcache_master_segment_logical_blocks gauge\n"
              << "kvcache_master_segment_logical_blocks " << segment_logical_blocks << "\n"
              << "# HELP kvcache_master_estimated_index_bytes Estimated in-memory directory index footprint in bytes.\n"
              << "# TYPE kvcache_master_estimated_index_bytes gauge\n"
              << "kvcache_master_estimated_index_bytes " << est_bytes << "\n"
              << "# HELP kvcache_master_registrations_total Total block registrations.\n"
              << "# TYPE kvcache_master_registrations_total counter\n"
              << "kvcache_master_registrations_total " << registrations_total.load() << "\n"
              << "# HELP kvcache_master_batch_registrations_total Total batched block registration RPCs.\n"
              << "# TYPE kvcache_master_batch_registrations_total counter\n"
              << "kvcache_master_batch_registrations_total " << batch_registrations_total.load() << "\n"
              << "# HELP kvcache_master_segment_registrations_total Total prefix segment registration RPCs.\n"
              << "# TYPE kvcache_master_segment_registrations_total counter\n"
              << "kvcache_master_segment_registrations_total " << segment_registrations_total.load() << "\n"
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
                snap.reserve(nodes_by_id.size());
                for (const auto& [_, e] : nodes_by_id) snap.push_back(e);
            }
            std::ostringstream out;
            for (const auto& entry : snap) {
                std::string ep;
                {
                    std::lock_guard<std::mutex> elk(entry->ep_mu);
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

        // Accepts both compact node-grouped batches (`@H\tnode_id\tendpoint\ttier\tttl_ms` +
        // `<hex>\t<addr>\t<rkey>\t<len>`) and legacy 8-column TSV lines!
        if (method == "POST" && uri == "/v1/block/batch_register") {
            const auto lines = ParseLines(body);
            const std::uint64_t now = NowMs();
            std::vector<BlockRegistration> regs;
            regs.reserve(lines.size());

            std::string cur_node;
            std::string cur_ep;
            Tier cur_tier = Tier::kL1Memory;
            std::uint64_t cur_exp = now + cfg.default_lease_ttl_ms;

            for (const auto& ln : lines) {
                const auto cols = SplitTabs(ln);
                if (cols.empty()) continue;
                if (cols[0] == "@H" && cols.size() >= 5) {
                    cur_node = cols[1];
                    cur_ep = cols[2];
                    cur_tier = static_cast<Tier>(std::stoi(cols[3]));
                    const std::uint32_t ttl = static_cast<std::uint32_t>(std::stoul(cols[4]));
                    cur_exp = now + (ttl > 0 ? ttl : cfg.default_lease_ttl_ms);
                    continue;
                }
                if (cols.size() == 4 && !cur_node.empty()) {
                    auto key_opt = BlockKey::FromHex(cols[0]);
                    if (!key_opt.has_value()) continue;
                    BlockRegistration reg;
                    reg.key = *key_opt;
                    reg.loc.node_id = cur_node;
                    reg.loc.endpoint = cur_ep;
                    reg.loc.tier = cur_tier;
                    reg.loc.remote_addr = std::stoull(cols[1]);
                    reg.loc.rkey = static_cast<std::uint32_t>(std::stoul(cols[2]));
                    reg.loc.byte_length = std::stoull(cols[3]);
                    reg.loc.expire_ms = cur_exp;
                    regs.push_back(std::move(reg));
                } else if (cols.size() >= 7) {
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
            }
            MaybePruneExpired(now);
            ApplyBatchRegistrations(regs, now);
            batch_registrations_total.fetch_add(1, std::memory_order_relaxed);
            SaveStateSnapshot();
            return BuildHttpResponse(200, "OK", "ok\n", keep_alive);
        }

        // Merkle-Chained Contiguous Prefix Segment Registration (1 record = 32..128 blocks!)
        if (method == "POST" && uri == "/v1/segment/register") {
            auto kv = ParseKvLines(body);
            auto head_opt = BlockKey::FromHex(kv["head_key"]);
            auto tail_opt = BlockKey::FromHex(kv["tail_key"]);
            const std::string node_id = kv["node_id"];
            const std::uint32_t count =
                kv.count("block_count") ? static_cast<std::uint32_t>(std::stoul(kv["block_count"])) : 0;
            const std::uint32_t stride =
                kv.count("stride_bytes") ? static_cast<std::uint32_t>(std::stoul(kv["stride_bytes"])) : 0;
            if (!head_opt.has_value() || !tail_opt.has_value() || node_id.empty() ||
                count == 0 || stride == 0) {
                return BuildHttpResponse(400, "Bad Request", "invalid segment fields\n", keep_alive);
            }
            const std::uint32_t ttl =
                kv.count("ttl_ms") ? static_cast<std::uint32_t>(std::stoul(kv["ttl_ms"]))
                                   : cfg.default_lease_ttl_ms;
            const std::uint64_t now = NowMs();
            const std::uint64_t exp = now + (ttl > 0 ? ttl : cfg.default_lease_ttl_ms);

            MaybePruneExpired(now);
            auto ne = GetOrCreateNode(node_id, kv["endpoint"], exp);

            CompactSegmentLoc cseg;
            cseg.tail_key = *tail_opt;
            cseg.base_remote_addr = kv.count("remote_addr") ? std::stoull(kv["remote_addr"]) : 0;
            cseg.expire_ms = exp;
            cseg.node_slot = ne->slot_id;
            cseg.rkey = kv.count("rkey") ? static_cast<std::uint32_t>(std::stoul(kv["rkey"])) : 0;
            cseg.block_count = count;
            cseg.stride_bytes = stride;
            cseg.per_block_bytes =
                kv.count("byte_length") ? static_cast<std::uint32_t>(std::stoul(kv["byte_length"])) : stride;
            cseg.tier = static_cast<Tier>(kv.count("tier") ? std::stoi(kv["tier"]) : 1);

            auto& shard = shards[ShardFor(*head_opt)];
            {
                std::unique_lock<std::shared_mutex> slk(shard.mu);
                auto& vec = shard.segments[*head_opt];
                vec.erase(std::remove_if(vec.begin(), vec.end(),
                                         [&](const CompactSegmentLoc& e) {
                                             return e.expire_ms <= now ||
                                                    (e.node_slot == cseg.node_slot &&
                                                     e.tail_key == cseg.tail_key &&
                                                     e.block_count == cseg.block_count);
                                         }),
                          vec.end());
                vec.push_back(cseg);
            }
            segment_registrations_total.fetch_add(1, std::memory_order_relaxed);
            SaveStateSnapshot();
            return BuildHttpResponse(200, "OK", "ok\n", keep_alive);
        }

        if (method == "POST" && uri == "/v1/segment/unregister") {
            auto kv = ParseKvLines(body);
            auto head_opt = BlockKey::FromHex(kv["head_key"]);
            auto tail_opt = BlockKey::FromHex(kv["tail_key"]);
            const std::uint32_t slot = FindNodeSlot(kv["node_id"]);
            if (!head_opt.has_value() || !tail_opt.has_value()) {
                return BuildHttpResponse(400, "Bad Request", "missing head_key/tail_key\n", keep_alive);
            }
            if (slot != 0) {
                auto& shard = shards[ShardFor(*head_opt)];
                std::unique_lock<std::shared_mutex> slk(shard.mu);
                auto it = shard.segments.find(*head_opt);
                if (it != shard.segments.end()) {
                    auto& vec = it->second;
                    vec.erase(std::remove_if(vec.begin(), vec.end(),
                                             [&](const CompactSegmentLoc& e) {
                                                 return e.node_slot == slot && e.tail_key == *tail_opt;
                                             }),
                              vec.end());
                    if (vec.empty()) shard.segments.erase(it);
                }
            }
            SaveStateSnapshot();
            return BuildHttpResponse(200, "OK", "ok\n", keep_alive);
        }

        if (method == "POST" && uri == "/v1/segment/lookup") {
            auto kv = ParseKvLines(body);
            auto head_opt = BlockKey::FromHex(kv["head_key"]);
            auto tail_opt = BlockKey::FromHex(kv["tail_key"]);
            const std::uint32_t count =
                kv.count("block_count") ? static_cast<std::uint32_t>(std::stoul(kv["block_count"])) : 0;
            if (!head_opt.has_value() || !tail_opt.has_value() || count == 0) {
                return BuildHttpResponse(400, "Bad Request", "invalid segment lookup\n", keep_alive);
            }
            const std::uint64_t now = NowMs();
            lookups_total.fetch_add(1, std::memory_order_relaxed);
            MaybePruneExpired(now);
            auto live_slots = SnapshotLiveNodesBySlot(now);

            const auto& shard = shards[ShardFor(*head_opt)];
            std::vector<CompactSegmentLoc> hits;
            {
                std::shared_lock<std::shared_mutex> slk(shard.mu);
                auto it = shard.segments.find(*head_opt);
                if (it != shard.segments.end()) {
                    for (const auto& e : it->second) {
                        if (e.expire_ms > now &&
                            e.block_count == count &&
                            e.tail_key == *tail_opt &&
                            live_slots.find(e.node_slot) != live_slots.end()) {
                            hits.push_back(e);
                        }
                    }
                }
            }
            std::sort(hits.begin(), hits.end(),
                      [&live_slots](const CompactSegmentLoc& a, const CompactSegmentLoc& b) {
                          return live_slots[a.node_slot].load_factor <
                                 live_slots[b.node_slot].load_factor;
                      });

            std::ostringstream out;
            for (const auto& h : hits) {
                const auto& ns = live_slots[h.node_slot];
                out << ns.node_id << "|" << ns.endpoint << "|" << static_cast<int>(h.tier) << "|"
                    << h.base_remote_addr << "|" << h.rkey << "|" << h.per_block_bytes << "|"
                    << h.block_count << "|" << h.stride_bytes << "\n";
            }
            return BuildHttpResponse(200, "OK", out.str(), keep_alive);
        }

        if (method == "POST" && uri == "/v1/block/unregister") {
            auto kv = ParseKvLines(body);
            auto key_opt = BlockKey::FromHex(kv["key"]);
            const std::string node_id = kv["node_id"];
            if (!key_opt.has_value() || node_id.empty()) {
                return BuildHttpResponse(400, "Bad Request", "missing key or node_id\n", keep_alive);
            }
            RemoveNodeBlocksFromShards(FindNodeSlot(node_id), {*key_opt});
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
            RemoveNodeBlocksFromShards(FindNodeSlot(node_id), keys);
            SaveStateSnapshot();
            return BuildHttpResponse(200, "OK", "ok\n", keep_alive);
        }

        // Pure shared-lock 64-shard concurrent read path over 32-byte CompactReplicaLoc!
        if (method == "POST" && uri == "/v1/block/lookup") {
            const auto hex_keys = ParseLines(body);
            const std::uint64_t now = NowMs();
            lookups_total.fetch_add(1, std::memory_order_relaxed);
            const std::uint64_t rr = rr_counter.fetch_add(1, std::memory_order_relaxed);
            MaybePruneExpired(now);

            auto live_slots = SnapshotLiveNodesBySlot(now);

            std::ostringstream out;
            for (const auto& h : hex_keys) {
                auto key_opt = BlockKey::FromHex(h);
                if (!key_opt.has_value()) {
                    out << "\n";
                    continue;
                }
                const auto& shard = shards[ShardFor(*key_opt)];
                std::vector<CompactReplicaLoc> live_locs;
                {
                    std::shared_lock<std::shared_mutex> slk(shard.mu);
                    auto bit = shard.index.find(*key_opt);
                    if (bit != shard.index.end()) {
                        live_locs.reserve(bit->second.size());
                        for (const auto& loc : bit->second) {
                            if (loc.expire_ms > now &&
                                live_slots.find(loc.node_slot) != live_slots.end()) {
                                live_locs.push_back(loc);
                            }
                        }
                    }
                }
                if (live_locs.empty()) {
                    out << "\n";
                    continue;
                }

                std::vector<const CompactReplicaLoc*> ordered;
                ordered.reserve(live_locs.size());
                for (std::size_t i = 0; i < live_locs.size(); ++i) {
                    ordered.push_back(&live_locs[(i + rr) % live_locs.size()]);
                }
                std::stable_sort(ordered.begin(), ordered.end(),
                                 [&live_slots](const CompactReplicaLoc* a,
                                               const CompactReplicaLoc* b) {
                                     return live_slots[a->node_slot].load_factor <
                                            live_slots[b->node_slot].load_factor;
                                 });

                bool first = true;
                for (const auto* loc : ordered) {
                    const auto& ns = live_slots[loc->node_slot];
                    if (!first) out << ";";
                    first = false;
                    out << ns.node_id << "|" << ns.endpoint << "|"
                        << static_cast<int>(loc->tier) << "|" << loc->remote_addr << "|"
                        << loc->rkey << "|" << loc->byte_length;
                }
                out << "\n";
            }
            return BuildHttpResponse(200, "OK", out.str(), keep_alive);
        }

        // O(|prefix_keys|) shard-probing route path (no per-node reverse hash table needed!).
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
            auto live_slots = SnapshotLiveNodesBySlot(now);
            if (live_slots.empty()) {
                return BuildHttpResponse(503, "Service Unavailable", "no live nodes\n", keep_alive);
            }

            struct PrefixTrack {
                std::size_t hits = 0;
                double affinity = 0.0;
                bool active = true;  // Contiguous prefix chain still unbroken
            };
            std::unordered_map<std::uint32_t, PrefixTrack> tracks;
            tracks.reserve(live_slots.size());
            for (const auto& [slot, _] : live_slots) {
                tracks.emplace(slot, PrefixTrack{});
            }

            for (std::size_t step = 0; step < prefix_keys.size(); ++step) {
                const BlockKey& k = prefix_keys[step];
                const auto& shard = shards[ShardFor(k)];
                std::unordered_map<std::uint32_t, Tier> step_holders;
                {
                    std::shared_lock<std::shared_mutex> slk(shard.mu);
                    auto bit = shard.index.find(k);
                    if (bit != shard.index.end()) {
                        for (const auto& loc : bit->second) {
                            if (loc.expire_ms > now) {
                                step_holders[loc.node_slot] = loc.tier;
                            }
                        }
                    }
                    // Also credit contiguous prefix segments starting at step 0!
                    if (step == 0 && prefix_keys.size() > 1) {
                        auto sit = shard.segments.find(k);
                        if (sit != shard.segments.end()) {
                            for (const auto& seg : sit->second) {
                                if (seg.expire_ms > now &&
                                    seg.block_count <= prefix_keys.size() &&
                                    prefix_keys[seg.block_count - 1] == seg.tail_key) {
                                    auto tit = tracks.find(seg.node_slot);
                                    if (tit != tracks.end() && tit->second.hits < seg.block_count) {
                                        const double w =
                                            (seg.tier == Tier::kL1Memory || seg.tier == Tier::kShmL1)
                                                ? 2.0
                                                : (seg.tier == Tier::kL2Nvme ? 1.0 : 0.3);
                                        tit->second.hits = seg.block_count;
                                        tit->second.affinity = w * seg.block_count;
                                    }
                                }
                            }
                        }
                    }
                }

                bool any_active = false;
                for (auto& [slot, tr] : tracks) {
                    if (!tr.active) continue;
                    if (tr.hits > step) {
                        // Already credited via PrefixSegment!
                        any_active = true;
                        continue;
                    }
                    auto hit = step_holders.find(slot);
                    if (hit == step_holders.end()) {
                        tr.active = false;
                        continue;
                    }
                    ++tr.hits;
                    if (hit->second == Tier::kL1Memory || hit->second == Tier::kShmL1) tr.affinity += 2.0;
                    else if (hit->second == Tier::kL2Nvme) tr.affinity += 1.0;
                    else tr.affinity += 0.3;
                    any_active = true;
                }
                if (!any_active) break;
            }

            bool has_best = false;
            RoutingDecision best;
            for (const auto& [slot, snap] : live_slots) {
                const auto& tr = tracks[slot];
                const double score = tr.affinity - cfg.router_load_penalty_weight * snap.load_factor;
                if (!has_best || score > best.score) {
                    has_best = true;
                    best.node_id = snap.node_id;
                    best.endpoint = snap.endpoint;
                    best.estimated_prefix_hits = tr.hits;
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
        static constexpr std::size_t kMaxHttpHeaderBytes = 64 * 1024;
        static constexpr std::size_t kMaxHttpBodyBytes = 64ULL * 1024ULL * 1024ULL;
        int one = 1;
        ::setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
        ::setsockopt(client_fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
        std::string buffer;
        char chunk[4096];

        auto parse_clen = [](const std::string& hdrs, std::size_t* out_len) -> bool {
            auto pos = hdrs.find("Content-Length:");
            if (pos == std::string::npos) pos = hdrs.find("content-length:");
            if (pos == std::string::npos) {
                *out_len = 0;
                return true;
            }
            try {
                *out_len = std::stoull(hdrs.substr(pos + 15));
                return *out_len <= kMaxHttpBodyBytes;
            } catch (...) {
                return false;
            }
        };

        while (running.load(std::memory_order_acquire)) {
            std::size_t hdr_end = buffer.find("\r\n\r\n");
            std::size_t content_len = 0;
            if (hdr_end != std::string::npos) {
                if (hdr_end > kMaxHttpHeaderBytes ||
                    !parse_clen(buffer.substr(0, hdr_end), &content_len)) {
                    return;
                }
            }

            while (hdr_end == std::string::npos || buffer.size() < hdr_end + 4 + content_len) {
                if (hdr_end == std::string::npos && buffer.size() > kMaxHttpHeaderBytes) {
                    return;
                }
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
                        if (hdr_end > kMaxHttpHeaderBytes ||
                            !parse_clen(buffer.substr(0, hdr_end), &content_len)) {
                            return;
                        }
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

            std::string resp;
            try {
                resp = HandleRequest(method, uri, body, keep_alive);
            } catch (...) {
                resp = BuildHttpResponse(400, "Bad Request", "malformed request payload\n", false);
                (void)SendAll(client_fd, resp.data(), resp.size());
                return;
            }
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
