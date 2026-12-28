#include "kvcache/distributed.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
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

}  // namespace

struct ClusterDirectoryServer::Impl {
    DirectoryServerConfig cfg;
    std::atomic<int> listen_fd{-1};
    std::uint16_t actual_port = 0;
    std::atomic<bool> running{false};
    std::thread accept_thread;

    struct NodeEntry {
        NodeRoutingProfile profile;
        std::uint64_t expire_ms = 0;
        std::unordered_map<BlockKey, Tier, BlockKeyHash> blocks;
    };

    mutable std::mutex mu;
    std::unordered_map<std::string, NodeEntry> nodes;
    std::unordered_map<BlockKey, std::vector<RemoteBlockLocation>, BlockKeyHash> block_index;
    std::unordered_map<BlockKey, std::uint64_t, BlockKeyHash> block_heat;

    std::atomic<std::uint64_t> registrations_total{0};
    std::atomic<std::uint64_t> lookups_total{0};
    std::atomic<std::uint64_t> routes_total{0};
    std::atomic<std::uint64_t> reaped_nodes_total{0};
    std::atomic<std::uint64_t> rr_counter{0};

    void SaveStateSnapshotLocked() {
        if (cfg.state_file.empty()) return;
        const std::string tmp = cfg.state_file + ".tmp";
        std::ofstream ofs(tmp, std::ios::trunc);
        if (!ofs.is_open()) return;

        for (const auto& [nid, nentry] : nodes) {
            ofs << "N\t" << nid << "\t" << nentry.profile.endpoint << "\t"
                << nentry.profile.load_factor << "\n";
        }
        for (const auto& [key, vec] : block_index) {
            const std::string hex = key.ToHex();
            for (const auto& loc : vec) {
                ofs << "B\t" << hex << "\t" << loc.node_id << "\t" << loc.endpoint << "\t"
                    << static_cast<int>(loc.tier) << "\t" << loc.remote_addr << "\t"
                    << loc.rkey << "\t" << loc.byte_length << "\n";
            }
        }
        ofs.close();
        std::error_code ec;
        std::filesystem::rename(tmp, cfg.state_file, ec);
    }

    void LoadStateSnapshotLocked() {
        if (cfg.state_file.empty() || !std::filesystem::exists(cfg.state_file)) return;
        std::ifstream ifs(cfg.state_file);
        if (!ifs.is_open()) return;

        const std::uint64_t now = NowMs();
        const std::uint64_t exp = now + cfg.default_lease_ttl_ms;
        std::string line;
        while (std::getline(ifs, line)) {
            std::vector<std::string> cols;
            std::istringstream ss(line);
            std::string c;
            while (std::getline(ss, c, '\t')) cols.push_back(c);
            if (cols.empty()) continue;
            if (cols[0] == "N" && cols.size() >= 4) {
                auto& ne = nodes[cols[1]];
                ne.profile.node_id = cols[1];
                ne.profile.endpoint = cols[2];
                ne.profile.load_factor = std::stod(cols[3]);
                ne.expire_ms = exp;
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
                nodes[loc.node_id].profile.node_id = loc.node_id;
                if (!loc.endpoint.empty()) nodes[loc.node_id].profile.endpoint = loc.endpoint;
                nodes[loc.node_id].expire_ms = exp;
                nodes[loc.node_id].blocks[*k] = loc.tier;
                block_index[*k].push_back(std::move(loc));
            }
        }
    }

    void PruneExpiredLocked(std::uint64_t now) {
        std::vector<std::string> dead_nodes;
        for (const auto& [nid, entry] : nodes) {
            if (entry.expire_ms <= now) dead_nodes.push_back(nid);
        }
        for (const auto& nid : dead_nodes) {
            RemoveNodeLocked(nid);
            reaped_nodes_total.fetch_add(1, std::memory_order_relaxed);
        }
    }

    void RemoveNodeLocked(const std::string& node_id) {
        auto nit = nodes.find(node_id);
        if (nit == nodes.end()) return;
        for (const auto& [k, _tier] : nit->second.blocks) {
            auto bit = block_index.find(k);
            if (bit == block_index.end()) continue;
            auto& vec = bit->second;
            vec.erase(std::remove_if(vec.begin(), vec.end(), [&](const RemoteBlockLocation& loc) {
                          return loc.node_id == node_id;
                      }),
                      vec.end());
            if (vec.empty()) {
                block_index.erase(bit);
                block_heat.erase(k);
            }
        }
        nodes.erase(nit);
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
            std::size_t live_nodes = 0;
            std::size_t total_blocks = 0;
            {
                std::lock_guard<std::mutex> lock(mu);
                PruneExpiredLocked(NowMs());
                live_nodes = nodes.size();
                total_blocks = block_index.size();
            }
            std::ostringstream m;
            m << "# HELP kvcache_master_live_nodes Number of healthy registered inference nodes.\n"
              << "# TYPE kvcache_master_live_nodes gauge\n"
              << "kvcache_master_live_nodes " << live_nodes << "\n"
              << "# HELP kvcache_master_registered_blocks Distinct BlockKeys tracked in cluster directory.\n"
              << "# TYPE kvcache_master_registered_blocks gauge\n"
              << "kvcache_master_registered_blocks " << total_blocks << "\n"
              << "# HELP kvcache_master_registrations_total Total block registrations.\n"
              << "# TYPE kvcache_master_registrations_total counter\n"
              << "kvcache_master_registrations_total " << registrations_total.load() << "\n"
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
            std::ostringstream out;
            const std::uint64_t now = NowMs();
            std::lock_guard<std::mutex> lock(mu);
            PruneExpiredLocked(now);
            for (const auto& [nid, entry] : nodes) {
                const std::uint64_t rem = entry.expire_ms > now ? (entry.expire_ms - now) : 0;
                out << nid << "\t" << entry.profile.endpoint << "\t"
                    << entry.profile.load_factor << "\t" << rem << "\n";
            }
            return BuildHttpResponse(200, "OK", out.str(), keep_alive);
        }

        if (method == "POST" && uri == "/v1/node/heartbeat") {
            auto kv = ParseKvLines(body);
            const std::string node_id = kv["node_id"];
            if (node_id.empty()) return BuildHttpResponse(400, "Bad Request", "missing node_id\n", keep_alive);
            const std::uint32_t ttl =
                kv.count("ttl_ms") ? static_cast<std::uint32_t>(std::stoul(kv["ttl_ms"]))
                                   : cfg.default_lease_ttl_ms;
            const double load = kv.count("load") ? std::stod(kv["load"]) : 0.0;
            const std::uint64_t now = NowMs();

            std::lock_guard<std::mutex> lock(mu);
            PruneExpiredLocked(now);
            auto& entry = nodes[node_id];
            entry.profile.node_id = node_id;
            if (!kv["endpoint"].empty()) entry.profile.endpoint = kv["endpoint"];
            entry.profile.load_factor = load;
            entry.expire_ms = now + (ttl > 0 ? ttl : cfg.default_lease_ttl_ms);
            SaveStateSnapshotLocked();
            return BuildHttpResponse(200, "OK", "ok\n", keep_alive);
        }

        if (method == "POST" && uri == "/v1/node/leave") {
            auto kv = ParseKvLines(body);
            const std::string node_id = kv["node_id"];
            if (node_id.empty()) return BuildHttpResponse(400, "Bad Request", "missing node_id\n", keep_alive);
            std::lock_guard<std::mutex> lock(mu);
            RemoveNodeLocked(node_id);
            SaveStateSnapshotLocked();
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

            RemoteBlockLocation loc;
            loc.node_id = node_id;
            loc.endpoint = kv["endpoint"];
            loc.tier = static_cast<Tier>(kv.count("tier") ? std::stoi(kv["tier"]) : 1);
            loc.remote_addr = kv.count("remote_addr") ? std::stoull(kv["remote_addr"]) : 0;
            loc.rkey = kv.count("rkey") ? static_cast<std::uint32_t>(std::stoul(kv["rkey"])) : 0;
            loc.byte_length = kv.count("byte_length") ? std::stoull(kv["byte_length"]) : 0;
            loc.expire_ms = exp;

            std::lock_guard<std::mutex> lock(mu);
            PruneExpiredLocked(now);
            auto& nentry = nodes[node_id];
            nentry.profile.node_id = node_id;
            if (!loc.endpoint.empty()) nentry.profile.endpoint = loc.endpoint;
            if (nentry.expire_ms < exp) nentry.expire_ms = exp;
            nentry.blocks[*key_opt] = loc.tier;

            auto& vec = block_index[*key_opt];
            vec.erase(std::remove_if(vec.begin(), vec.end(), [&](const RemoteBlockLocation& e) {
                          return e.expire_ms <= now || e.node_id == node_id;
                      }),
                      vec.end());
            vec.push_back(std::move(loc));
            registrations_total.fetch_add(1, std::memory_order_relaxed);
            SaveStateSnapshotLocked();
            return BuildHttpResponse(200, "OK", "ok\n", keep_alive);
        }

        if (method == "POST" && uri == "/v1/block/unregister") {
            auto kv = ParseKvLines(body);
            auto key_opt = BlockKey::FromHex(kv["key"]);
            const std::string node_id = kv["node_id"];
            if (!key_opt.has_value() || node_id.empty()) {
                return BuildHttpResponse(400, "Bad Request", "missing key or node_id\n", keep_alive);
            }
            std::lock_guard<std::mutex> lock(mu);
            auto nit = nodes.find(node_id);
            if (nit != nodes.end()) nit->second.blocks.erase(*key_opt);
            auto bit = block_index.find(*key_opt);
            if (bit != block_index.end()) {
                auto& vec = bit->second;
                vec.erase(std::remove_if(vec.begin(), vec.end(), [&](const RemoteBlockLocation& e) {
                              return e.node_id == node_id;
                          }),
                          vec.end());
                if (vec.empty()) {
                    block_index.erase(bit);
                    block_heat.erase(*key_opt);
                }
            }
            SaveStateSnapshotLocked();
            return BuildHttpResponse(200, "OK", "ok\n", keep_alive);
        }

        if (method == "POST" && uri == "/v1/block/lookup") {
            const auto hex_keys = ParseLines(body);
            const std::uint64_t now = NowMs();
            lookups_total.fetch_add(1, std::memory_order_relaxed);
            const std::uint64_t rr = rr_counter.fetch_add(1, std::memory_order_relaxed);

            std::ostringstream out;
            std::lock_guard<std::mutex> lock(mu);
            PruneExpiredLocked(now);
            for (const auto& h : hex_keys) {
                auto key_opt = BlockKey::FromHex(h);
                if (!key_opt.has_value()) {
                    out << "\n";
                    continue;
                }
                auto bit = block_index.find(*key_opt);
                if (bit == block_index.end()) {
                    out << "\n";
                    continue;
                }
                auto& vec = bit->second;
                vec.erase(std::remove_if(vec.begin(), vec.end(), [&](const RemoteBlockLocation& e) {
                              return e.expire_ms <= now || nodes.find(e.node_id) == nodes.end();
                          }),
                          vec.end());
                if (vec.empty()) {
                    out << "\n";
                    continue;
                }

                // Track heat and order peers by lowest load + round-robin offset
                // so hot System Prompt replicas share NIC bandwidth evenly!
                ++block_heat[*key_opt];
                std::vector<const RemoteBlockLocation*> ordered;
                ordered.reserve(vec.size());
                for (std::size_t i = 0; i < vec.size(); ++i) {
                    ordered.push_back(&vec[(i + rr) % vec.size()]);
                }
                std::stable_sort(ordered.begin(), ordered.end(),
                                 [this](const RemoteBlockLocation* a, const RemoteBlockLocation* b) {
                                     return nodes[a->node_id].profile.load_factor <
                                            nodes[b->node_id].profile.load_factor;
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
            std::lock_guard<std::mutex> lock(mu);
            PruneExpiredLocked(now);
            if (nodes.empty()) {
                return BuildHttpResponse(503, "Service Unavailable", "no live nodes\n", keep_alive);
            }

            bool has_best = false;
            RoutingDecision best;
            for (const auto& [nid, nentry] : nodes) {
                std::size_t hits = 0;
                double affinity = 0.0;
                for (const auto& k : prefix_keys) {
                    auto it = nentry.blocks.find(k);
                    if (it == nentry.blocks.end()) break;
                    ++hits;
                    if (it->second == Tier::kL1Memory || it->second == Tier::kShmL1) affinity += 2.0;
                    else if (it->second == Tier::kL2Nvme) affinity += 1.0;
                    else affinity += 0.3;
                }
                const double score =
                    affinity - cfg.router_load_penalty_weight * nentry.profile.load_factor;
                if (!has_best || score > best.score) {
                    has_best = true;
                    best.node_id = nentry.profile.node_id;
                    best.endpoint = nentry.profile.endpoint;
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

    // Supports persistent HTTP/1.1 Keep-Alive requests on a single socket!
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
    {
        std::lock_guard<std::mutex> lk(impl->mu);
        impl->LoadStateSnapshotLocked();
    }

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
