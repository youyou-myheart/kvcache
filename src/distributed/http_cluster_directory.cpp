#include "kvcache/distributed.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <cstring>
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

std::vector<ParsedMaster> ParseEndpointList(const std::string& csv) {
    std::vector<ParsedMaster> list;
    std::istringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        ParsedMaster m;
        if (ParseSingleEndpoint(item, &m)) list.push_back(std::move(m));
    }
    return list;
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

// Persistent Keep-Alive + Multi-Master HA Failover HTTP Directory Client.
class HttpClusterDirectory final : public IClusterDirectory {
public:
    HttpClusterDirectory(std::vector<ParsedMaster> masters, std::uint32_t timeout_ms)
        : masters_(std::move(masters)), timeout_ms_(timeout_ms) {}

    ~HttpClusterDirectory() override {
        std::lock_guard<std::mutex> lk(pool_mu_);
        for (auto& [k, vec] : conn_pool_) {
            for (int fd : vec) ::close(fd);
        }
        conn_pool_.clear();
    }

    Status RegisterBlock(const BlockKey& key,
                         const RemoteBlockLocation& loc,
                         std::uint32_t lease_ttl_ms) override {
        std::ostringstream body;
        body << "key=" << key.ToHex() << "\n"
             << "node_id=" << loc.node_id << "\n"
             << "endpoint=" << loc.endpoint << "\n"
             << "tier=" << static_cast<int>(loc.tier) << "\n"
             << "remote_addr=" << loc.remote_addr << "\n"
             << "rkey=" << loc.rkey << "\n"
             << "byte_length=" << loc.byte_length << "\n"
             << "ttl_ms=" << lease_ttl_ms << "\n";
        return BroadcastMutation("/v1/block/register", body.str());
    }

    Status BatchRegisterBlocks(std::span<const BlockRegistration> items,
                               std::uint32_t lease_ttl_ms) override {
        if (items.empty()) return Status::Ok();
        if (items.size() == 1) {
            return RegisterBlock(items[0].key, items[0].loc, lease_ttl_ms);
        }
        std::ostringstream body;
        for (const auto& item : items) {
            body << item.key.ToHex() << "\t"
                 << item.loc.node_id << "\t"
                 << item.loc.endpoint << "\t"
                 << static_cast<int>(item.loc.tier) << "\t"
                 << item.loc.remote_addr << "\t"
                 << item.loc.rkey << "\t"
                 << item.loc.byte_length << "\t"
                 << lease_ttl_ms << "\n";
        }
        return BroadcastMutation("/v1/block/batch_register", body.str());
    }

    Status UnregisterBlock(const BlockKey& key, const std::string& node_id) override {
        std::ostringstream body;
        body << "key=" << key.ToHex() << "\n"
             << "node_id=" << node_id << "\n";
        return BroadcastMutation("/v1/block/unregister", body.str());
    }

    Status BatchUnregisterBlocks(std::span<const BlockKey> keys,
                                 const std::string& node_id) override {
        if (keys.empty()) return Status::Ok();
        if (keys.size() == 1) {
            return UnregisterBlock(keys[0], node_id);
        }
        std::ostringstream body;
        body << "node_id=" << node_id << "\n";
        for (const auto& k : keys) {
            body << k.ToHex() << "\n";
        }
        return BroadcastMutation("/v1/block/batch_unregister", body.str());
    }

    StatusOr<std::vector<RemoteBlockLocation>> Lookup(const BlockKey& key) override {
        auto r = BatchLookup({&key, 1});
        if (!r.ok()) return r.status();
        if (r.value().empty()) return std::vector<RemoteBlockLocation>{};
        return std::move(r.value()[0]);
    }

    StatusOr<std::vector<std::vector<RemoteBlockLocation>>> BatchLookup(
        std::span<const BlockKey> keys) override {
        std::ostringstream body;
        for (const auto& k : keys) body << k.ToHex() << "\n";

        auto r = PostWithFailover("/v1/block/lookup", body.str());
        if (!r.ok()) return r.status();
        if (r.value().status_code != 200) {
            return Status::IoError("kvcache-master lookup returned HTTP " +
                                   std::to_string(r.value().status_code));
        }

        std::vector<std::vector<RemoteBlockLocation>> out;
        out.reserve(keys.size());
        std::istringstream iss(r.value().body);
        std::string line;
        while (std::getline(iss, line) && out.size() < keys.size()) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            out.push_back(ParseLocationLine(line));
        }
        while (out.size() < keys.size()) out.emplace_back();
        return out;
    }

    Status SendHeartbeat(const NodeRoutingProfile& profile,
                         std::uint32_t lease_ttl_ms) override {
        std::ostringstream body;
        body << "node_id=" << profile.node_id << "\n"
             << "endpoint=" << profile.endpoint << "\n"
             << "load=" << profile.load_factor << "\n"
             << "ttl_ms=" << lease_ttl_ms << "\n";
        return BroadcastMutation("/v1/node/heartbeat", body.str());
    }

    Status NodeLeave(const std::string& node_id) override {
        return BroadcastMutation("/v1/node/leave", "node_id=" + node_id + "\n");
    }

    StatusOr<RoutingDecision> RoutePrefix(std::span<const BlockKey> prefix_keys) override {
        std::ostringstream body;
        for (const auto& k : prefix_keys) body << k.ToHex() << "\n";

        auto r = PostWithFailover("/v1/route", body.str());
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

private:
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

    StatusOr<HttpReply> PostSingle(const ParsedMaster& ep,
                                   const std::string& uri,
                                   const std::string& body) {
        for (int attempt = 0; attempt < 2; ++attempt) {
            bool reused = false;
            int fd = AcquireConn(ep, &reused);
            if (fd < 0) {
                return Status::Unavailable("failed to connect to kvcache-master: " + ep.host_header);
            }

            std::ostringstream req;
            req << "POST " << uri << " HTTP/1.1\r\n"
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

    // Replicates state mutations across all configured HA masters; succeeds if >= 1 master acks!
    Status BroadcastMutation(const std::string& uri, const std::string& body) {
        bool any_ok = false;
        Status last_err = Status::Unavailable("no masters configured");
        for (std::size_t i = 0; i < masters_.size(); ++i) {
            auto r = PostSingle(masters_[i], uri, body);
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

    // Queries active primary master; automatically fails over to standby masters on failure!
    StatusOr<HttpReply> PostWithFailover(const std::string& uri, const std::string& body) {
        const std::size_t start = active_idx_.load(std::memory_order_relaxed);
        Status last_err = Status::Unavailable("all kvcache-masters unreachable");
        for (std::size_t off = 0; off < masters_.size(); ++off) {
            const std::size_t idx = (start + off) % masters_.size();
            auto r = PostSingle(masters_[idx], uri, body);
            if (r.ok()) {
                if (off > 0) active_idx_.store(idx, std::memory_order_relaxed);
                return r;
            }
            last_err = r.status();
        }
        return last_err;
    }

    std::vector<ParsedMaster> masters_;
    std::uint32_t timeout_ms_;
    std::atomic<std::size_t> active_idx_{0};
    std::mutex pool_mu_;
    std::unordered_map<std::string, std::vector<int>> conn_pool_;
};

}  // namespace

StatusOr<std::shared_ptr<IClusterDirectory>> CreateHttpClusterDirectory(
    const std::string& master_endpoint, std::uint32_t timeout_ms) {
    auto list = ParseEndpointList(master_endpoint);
    if (list.empty()) {
        return Status::InvalidArgument("invalid master_endpoint: " + master_endpoint);
    }
    return std::shared_ptr<IClusterDirectory>(
        std::make_shared<HttpClusterDirectory>(std::move(list), timeout_ms));
}

}  // namespace kvcache
