#include "kvcache/distributed.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <cstring>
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
#include <unordered_set>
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
    while (done < len) {
        const ssize_t n = ::send(fd, p + done, len - done, 0);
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

    std::atomic<std::uint64_t> registrations_total{0};
    std::atomic<std::uint64_t> lookups_total{0};
    std::atomic<std::uint64_t> routes_total{0};
    std::atomic<std::uint64_t> reaped_nodes_total{0};

    void PruneExpiredLocked(std::uint64_t now) {
        std::vector<std::string> dead_nodes;
        for (const auto& [nid, entry] : nodes) {
            if (entry.expire_ms <= now) {
                dead_nodes.push_back(nid);
            }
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
            if (vec.empty()) block_index.erase(bit);
        }
        nodes.erase(nit);
    }

    std::string BuildHttpResponse(int status_code, const std::string& reason,
                                  const std::string& body,
                                  const std::string& content_type = "text/plain; charset=utf-8") {
        std::ostringstream oss;
        oss << "HTTP/1.1 " << status_code << " " << reason << "\r\n"
            << "Content-Type: " << content_type << "\r\n"
            << "Content-Length: " << body.size() << "\r\n"
            << "Connection: close\r\n\r\n"
            << body;
        return oss.str();
    }

    std::string HandleRequest(const std::string& method,
                              const std::string& uri,
                              const std::string& body) {
        if (method == "GET" && uri == "/healthz") {
            return BuildHttpResponse(200, "OK", "ok\n");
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
            return BuildHttpResponse(200, "OK", m.str());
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
            return BuildHttpResponse(200, "OK", out.str());
        }

        if (method == "POST" && uri == "/v1/node/heartbeat") {
            auto kv = ParseKvLines(body);
            const std::string node_id = kv["node_id"];
            if (node_id.empty()) return BuildHttpResponse(400, "Bad Request", "missing node_id\n");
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
            return BuildHttpResponse(200, "OK", "ok\n");
        }

        if (method == "POST" && uri == "/v1/node/leave") {
            auto kv = ParseKvLines(body);
            const std::string node_id = kv["node_id"];
            if (node_id.empty()) return BuildHttpResponse(400, "Bad Request", "missing node_id\n");
            std::lock_guard<std::mutex> lock(mu);
            RemoveNodeLocked(node_id);
            return BuildHttpResponse(200, "OK", "ok\n");
        }

        if (method == "POST" && uri == "/v1/block/register") {
            auto kv = ParseKvLines(body);
            auto key_opt = BlockKey::FromHex(kv["key"]);
            const std::string node_id = kv["node_id"];
            if (!key_opt.has_value() || node_id.empty()) {
                return BuildHttpResponse(400, "Bad Request", "missing key or node_id\n");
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
            return BuildHttpResponse(200, "OK", "ok\n");
        }

        if (method == "POST" && uri == "/v1/block/unregister") {
            auto kv = ParseKvLines(body);
            auto key_opt = BlockKey::FromHex(kv["key"]);
            const std::string node_id = kv["node_id"];
            if (!key_opt.has_value() || node_id.empty()) {
                return BuildHttpResponse(400, "Bad Request", "missing key or node_id\n");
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
                if (vec.empty()) block_index.erase(bit);
            }
            return BuildHttpResponse(200, "OK", "ok\n");
        }

        if (method == "POST" && uri == "/v1/block/lookup") {
            const auto hex_keys = ParseLines(body);
            const std::uint64_t now = NowMs();
            lookups_total.fetch_add(1, std::memory_order_relaxed);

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
                bool first = true;
                for (const auto& loc : vec) {
                    if (!first) out << ";";
                    first = false;
                    out << loc.node_id << "|" << loc.endpoint << "|"
                        << static_cast<int>(loc.tier) << "|" << loc.remote_addr << "|"
                        << loc.rkey << "|" << loc.byte_length;
                }
                out << "\n";
            }
            return BuildHttpResponse(200, "OK", out.str());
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
                return BuildHttpResponse(503, "Service Unavailable", "no live nodes\n");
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
            return BuildHttpResponse(200, "OK", out.str());
        }

        return BuildHttpResponse(404, "Not Found", "unknown endpoint\n");
    }

    void HandleClient(int client_fd) {
        int one = 1;
        ::setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        struct timeval tv{};
        tv.tv_sec = 5;
        ::setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(client_fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

        std::string req;
        char buf[4096];
        std::size_t hdr_end = std::string::npos;
        std::size_t content_len = 0;
        while (true) {
            const ssize_t n = ::recv(client_fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            req.append(buf, static_cast<std::size_t>(n));
            if (hdr_end == std::string::npos) {
                hdr_end = req.find("\r\n\r\n");
                if (hdr_end != std::string::npos) {
                    const std::string hdrs = req.substr(0, hdr_end);
                    auto pos = hdrs.find("Content-Length:");
                    if (pos == std::string::npos) pos = hdrs.find("content-length:");
                    if (pos != std::string::npos) {
                        content_len = std::stoull(hdrs.substr(pos + 15));
                    }
                }
            }
            if (hdr_end != std::string::npos && req.size() >= hdr_end + 4 + content_len) {
                break;
            }
        }
        if (hdr_end == std::string::npos) return;

        std::istringstream line_ss(req.substr(0, hdr_end));
        std::string method, uri, ver;
        line_ss >> method >> uri >> ver;
        const std::string body =
            (req.size() >= hdr_end + 4) ? req.substr(hdr_end + 4, content_len) : "";

        const std::string resp = HandleRequest(method, uri, body);
        (void)SendAll(client_fd, resp.data(), resp.size());
    }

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
            HandleClient(client_fd);
            ::close(client_fd);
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
    }
    const int fd = impl_->listen_fd.exchange(-1, std::memory_order_acq_rel);
    if (fd >= 0) {
        ::close(fd);
    }
}

}  // namespace kvcache
