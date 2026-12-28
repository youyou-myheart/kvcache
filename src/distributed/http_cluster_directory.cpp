#include "kvcache/distributed.hpp"

#include <arpa/inet.h>
#include <cstring>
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

bool ParseEndpoint(const std::string& ep, ParsedMaster* out) {
    std::string rest = ep;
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

bool SendAll(int fd, const void* data, std::size_t len) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    std::size_t done = 0;
    while (done < len) {
        const ssize_t n = ::send(fd, p + done, len - done, 0);
        if (n <= 0) return false;
        done += static_cast<std::size_t>(n);
    }
    return true;
}

struct HttpReply {
    int status_code = 0;
    std::string body;
};

StatusOr<HttpReply> HttpPost(const ParsedMaster& ep,
                             const std::string& uri,
                             const std::string& body,
                             std::uint32_t timeout_ms) {
    struct addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo* res = nullptr;
    const std::string port_str = std::to_string(ep.port);
    if (::getaddrinfo(ep.host.c_str(), port_str.c_str(), &hints, &res) != 0 || !res) {
        return Status::Unavailable("failed to resolve kvcache-master host: " + ep.host);
    }

    int fd = -1;
    for (auto* p = res; p != nullptr; p = p->ai_next) {
        fd = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (fd < 0) continue;
        int one = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        struct timeval tv{};
        tv.tv_sec = static_cast<long>(timeout_ms / 1000);
        tv.tv_usec = static_cast<int>((timeout_ms % 1000) * 1000);
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        if (::connect(fd, p->ai_addr, p->ai_addrlen) == 0) break;
        ::close(fd);
        fd = -1;
    }
    ::freeaddrinfo(res);
    if (fd < 0) {
        return Status::Unavailable("failed to connect to kvcache-master: " + ep.host_header);
    }

    std::ostringstream req;
    req << "POST " << uri << " HTTP/1.1\r\n"
        << "Host: " << ep.host_header << "\r\n"
        << "Content-Type: text/plain\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    const std::string wire = req.str();
    if (!SendAll(fd, wire.data(), wire.size())) {
        ::close(fd);
        return Status::IoError("failed sending request to kvcache-master");
    }

    std::string raw;
    char buf[4096];
    while (true) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n < 0) {
            ::close(fd);
            return Status::IoError("failed receiving reply from kvcache-master");
        }
        if (n == 0) break;
        raw.append(buf, static_cast<std::size_t>(n));
    }
    ::close(fd);

    const std::size_t hdr_end = raw.find("\r\n\r\n");
    if (hdr_end == std::string::npos) {
        return Status::IoError("malformed HTTP response from kvcache-master");
    }
    const std::size_t sp1 = raw.find(' ');
    if (sp1 == std::string::npos || sp1 + 4 > hdr_end) {
        return Status::IoError("malformed HTTP status line from kvcache-master");
    }

    HttpReply reply;
    reply.status_code = std::stoi(raw.substr(sp1 + 1, 3));
    reply.body = raw.substr(hdr_end + 4);
    return reply;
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

class HttpClusterDirectory final : public IClusterDirectory {
public:
    HttpClusterDirectory(ParsedMaster ep, std::uint32_t timeout_ms)
        : ep_(std::move(ep)), timeout_ms_(timeout_ms) {}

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
        auto r = HttpPost(ep_, "/v1/block/register", body.str(), timeout_ms_);
        if (!r.ok()) return r.status();
        return r.value().status_code == 200
            ? Status::Ok()
            : Status::IoError("kvcache-master register returned HTTP " +
                              std::to_string(r.value().status_code));
    }

    Status UnregisterBlock(const BlockKey& key, const std::string& node_id) override {
        std::ostringstream body;
        body << "key=" << key.ToHex() << "\n"
             << "node_id=" << node_id << "\n";
        auto r = HttpPost(ep_, "/v1/block/unregister", body.str(), timeout_ms_);
        if (!r.ok()) return r.status();
        return r.value().status_code == 200 ? Status::Ok() : Status::IoError("unregister failed");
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
        for (const auto& k : keys) {
            body << k.ToHex() << "\n";
        }
        auto r = HttpPost(ep_, "/v1/block/lookup", body.str(), timeout_ms_);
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
        while (out.size() < keys.size()) {
            out.emplace_back();
        }
        return out;
    }

    Status SendHeartbeat(const NodeRoutingProfile& profile,
                         std::uint32_t lease_ttl_ms) override {
        std::ostringstream body;
        body << "node_id=" << profile.node_id << "\n"
             << "endpoint=" << profile.endpoint << "\n"
             << "load=" << profile.load_factor << "\n"
             << "ttl_ms=" << lease_ttl_ms << "\n";
        auto r = HttpPost(ep_, "/v1/node/heartbeat", body.str(), timeout_ms_);
        if (!r.ok()) return r.status();
        return r.value().status_code == 200 ? Status::Ok() : Status::IoError("heartbeat failed");
    }

    Status NodeLeave(const std::string& node_id) override {
        auto r = HttpPost(ep_, "/v1/node/leave", "node_id=" + node_id + "\n", timeout_ms_);
        if (!r.ok()) return r.status();
        return r.value().status_code == 200 ? Status::Ok() : Status::IoError("node leave failed");
    }

    StatusOr<RoutingDecision> RoutePrefix(std::span<const BlockKey> prefix_keys) override {
        std::ostringstream body;
        for (const auto& k : prefix_keys) {
            body << k.ToHex() << "\n";
        }
        auto r = HttpPost(ep_, "/v1/route", body.str(), timeout_ms_);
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
    ParsedMaster ep_;
    std::uint32_t timeout_ms_;
};

}  // namespace

StatusOr<std::shared_ptr<IClusterDirectory>> CreateHttpClusterDirectory(
    const std::string& master_endpoint, std::uint32_t timeout_ms) {
    ParsedMaster ep;
    if (!ParseEndpoint(master_endpoint, &ep)) {
        return Status::InvalidArgument("invalid master_endpoint: " + master_endpoint);
    }
    return std::shared_ptr<IClusterDirectory>(
        std::make_shared<HttpClusterDirectory>(std::move(ep), timeout_ms));
}

}  // namespace kvcache
