#include "kvcache/distributed.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cstring>
#include <future>
#include <mutex>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace kvcache {
namespace {

constexpr std::uint32_t kP2PMagicV2 = 0x4B565033u;  // "KVP3"
constexpr std::size_t kMultiStreamThreshold = 512 * 1024;  // >= 512 KiB uses parallel streams
constexpr std::size_t kParallelStreams = 4;

#pragma pack(push, 1)
struct P2PRequestWire {
    std::uint32_t magic = kP2PMagicV2;
    std::uint8_t op = 1;  // 1 = GET_FULL, 2 = GET_RANGE
    std::uint8_t key[32]{};
    std::uint64_t range_offset = 0;
    std::uint64_t range_length = 0;
};

struct P2PResponseWire {
    std::uint32_t magic = kP2PMagicV2;
    std::uint8_t status = 0;       // 0 = OK, 1 = NOT_FOUND, 2 = BAD_RANGE
    std::uint64_t total_len = 0;   // Full block length
    std::uint64_t slice_len = 0;   // Payload bytes following this header
};
#pragma pack(pop)

void TuneSocket(int fd) {
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
    ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    int buf_sz = 2 * 1024 * 1024;
    ::setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz));
    ::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz));
    struct timeval tv{};
    tv.tv_sec = 3;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

bool SendExact(int fd, const void* buf, std::size_t len) {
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

bool RecvExact(int fd, void* buf, std::size_t len) {
    auto* p = static_cast<std::uint8_t*>(buf);
    std::size_t done = 0;
    while (done < len) {
        const ssize_t n = ::recv(fd, p + done, len - done, 0);
        if (n <= 0) return false;
        done += static_cast<std::size_t>(n);
    }
    return true;
}

bool ParseHostPort(const std::string& ep, std::string* host, std::uint16_t* port) {
    auto colon = ep.rfind(':');
    if (colon == std::string::npos) return false;
    *host = ep.substr(0, colon);
    *port = static_cast<std::uint16_t>(std::stoi(ep.substr(colon + 1)));
    return !host->empty() && *port > 0;
}

// Persistent connection pool + multi-stream striped P2P Transfer Engine.
class TcpP2PTransport final : public IP2PTransport {
public:
    TcpP2PTransport(std::string bind_host, std::uint16_t bind_port)
        : bind_host_(std::move(bind_host)), bind_port_(bind_port) {}

    ~TcpP2PTransport() override {
        StopServer();
        CloseAllPooled();
    }

    Status Init() {
        int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) return Status::IoError("failed to create P2P listen socket");

        int one = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

        struct sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(bind_port_);
        if (::inet_pton(AF_INET, bind_host_.c_str(), &addr.sin_addr) != 1) {
            ::close(fd);
            return Status::InvalidArgument("invalid P2P bind_host: " + bind_host_);
        }
        if (::bind(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
            ::close(fd);
            return Status::IoError("failed to bind P2P socket");
        }
        if (::listen(fd, 128) != 0) {
            ::close(fd);
            return Status::IoError("failed to listen on P2P socket");
        }

        socklen_t len = sizeof(addr);
        if (::getsockname(fd, reinterpret_cast<struct sockaddr*>(&addr), &len) == 0) {
            actual_port_ = ntohs(addr.sin_port);
        }
        listen_fd_.store(fd, std::memory_order_release);
        return Status::Ok();
    }

    std::string ListenEndpoint() const override {
        return bind_host_ + ":" + std::to_string(actual_port_);
    }

    bool SupportsRdma() const noexcept override {
#if defined(KVCACHE_HAS_RDMA)
        return true;
#else
        return false;
#endif
    }

    Status StartServer(LocalBlockProvider provider) override {
        if (listen_fd_.load(std::memory_order_acquire) < 0) {
            return Status::Internal("P2P socket not initialized");
        }
        provider_ = std::move(provider);
        running_.store(true, std::memory_order_release);
        accept_thread_ = std::thread([this] { AcceptLoop(); });
        return Status::Ok();
    }

    void StopServer() override {
        if (running_.exchange(false, std::memory_order_acq_rel)) {
            if (accept_thread_.joinable()) {
                accept_thread_.join();
            }
            std::vector<std::thread> workers;
            {
                std::lock_guard<std::mutex> lk(srv_mu_);
                for (int cfd : active_client_fds_) {
                    ::shutdown(cfd, SHUT_RDWR);
                }
                workers = std::move(client_threads_);
            }
            for (auto& t : workers) {
                if (t.joinable()) t.join();
            }
        }
        const int fd_close = listen_fd_.exchange(-1, std::memory_order_acq_rel);
        if (fd_close >= 0) {
            ::close(fd_close);
        }
    }

    Status FetchRemote(const RemoteBlockLocation& loc,
                       const BlockKey& key,
                       BufferHandle dst,
                       std::size_t* out_len) override {
        // Multi-stream striped parallel fetch when known block size >= 512 KiB!
        if (loc.byte_length >= kMultiStreamThreshold && dst.size() >= loc.byte_length) {
            Status s = FetchMultiStream(loc.endpoint, key, loc.byte_length, dst);
            if (s.ok()) {
                if (out_len) *out_len = loc.byte_length;
                return Status::Ok();
            }
        }
        return FetchSingleStream(loc.endpoint, key, 0, 0, dst, out_len);
    }

private:
    int AcquirePooledConn(const std::string& endpoint, bool* is_reused) {
        {
            std::lock_guard<std::mutex> lk(pool_mu_);
            auto it = conn_pool_.find(endpoint);
            if (it != conn_pool_.end() && !it->second.empty()) {
                int fd = it->second.back();
                it->second.pop_back();
                if (is_reused) *is_reused = true;
                return fd;
            }
        }

        if (is_reused) *is_reused = false;
        std::string host;
        std::uint16_t port = 0;
        if (!ParseHostPort(endpoint, &host, &port)) return -1;

        int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) return -1;
        TuneSocket(fd);

        struct sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1 ||
            ::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
            ::close(fd);
            return -1;
        }
        return fd;
    }

    void ReleasePooledConn(const std::string& endpoint, int fd) {
        if (fd < 0) return;
        std::lock_guard<std::mutex> lk(pool_mu_);
        auto& vec = conn_pool_[endpoint];
        if (vec.size() < 8) {
            vec.push_back(fd);
            return;
        }
        ::close(fd);
    }

    void CloseAllPooled() {
        std::lock_guard<std::mutex> lk(pool_mu_);
        for (auto& [ep, vec] : conn_pool_) {
            for (int fd : vec) ::close(fd);
        }
        conn_pool_.clear();
    }

    Status FetchSingleStream(const std::string& endpoint,
                             const BlockKey& key,
                             std::uint64_t range_off,
                             std::uint64_t range_len,
                             BufferHandle dst,
                             std::size_t* out_total_len) {
        // Retry once if a pooled keep-alive connection was closed by peer.
        for (int attempt = 0; attempt < 2; ++attempt) {
            bool reused = false;
            int fd = AcquirePooledConn(endpoint, &reused);
            if (fd < 0) {
                return Status::Unavailable("failed connecting to peer P2P endpoint: " + endpoint);
            }

            P2PRequestWire req{};
            req.magic = kP2PMagicV2;
            req.op = (range_len > 0) ? 2 : 1;
            std::memcpy(req.key, key.bytes.data(), 32);
            req.range_offset = range_off;
            req.range_length = range_len;

            if (!SendExact(fd, &req, sizeof(req))) {
                ::close(fd);
                if (reused && attempt == 0) continue;
                return Status::IoError("failed sending P2P request");
            }

            P2PResponseWire resp{};
            if (!RecvExact(fd, &resp, sizeof(resp)) || resp.magic != kP2PMagicV2) {
                ::close(fd);
                if (reused && attempt == 0) continue;
                return Status::IoError("malformed P2P response header");
            }

            if (resp.status != 0) {
                ReleasePooledConn(endpoint, fd);
                return Status::NotFound("peer evicted or missing block");
            }
            if (out_total_len) *out_total_len = static_cast<std::size_t>(resp.total_len);
            if (dst.size() < resp.slice_len) {
                ::close(fd);
                return Status::ResourceExhausted("destination buffer too small for P2P fetch");
            }
            if (!RecvExact(fd, dst.data(), static_cast<std::size_t>(resp.slice_len))) {
                ::close(fd);
                return Status::IoError("P2P payload truncated");
            }
            ReleasePooledConn(endpoint, fd);
            return Status::Ok();
        }
        return Status::IoError("P2P fetch failed after reconnect");
    }

    Status FetchMultiStream(const std::string& endpoint,
                            const BlockKey& key,
                            std::size_t total_len,
                            BufferHandle dst) {
        const std::size_t chunk = (total_len + kParallelStreams - 1) / kParallelStreams;
        std::vector<std::future<Status>> futs;
        futs.reserve(kParallelStreams);

        for (std::size_t s = 0; s < kParallelStreams; ++s) {
            const std::size_t off = s * chunk;
            if (off >= total_len) break;
            const std::size_t len = std::min(chunk, total_len - off);
            BufferHandle sub = dst.Slice(off, len);
            futs.push_back(std::async(std::launch::async, [this, &endpoint, &key, off, len, sub]() {
                return FetchSingleStream(endpoint, key, off, len, sub, nullptr);
            }));
        }

        Status first_err = Status::Ok();
        for (auto& f : futs) {
            Status st = f.get();
            if (!st.ok() && first_err.ok()) first_err = st;
        }
        return first_err;
    }

    void AcceptLoop() {
        const int fd = listen_fd_.load(std::memory_order_acquire);
        while (running_.load(std::memory_order_acquire)) {
            struct pollfd pfd{};
            pfd.fd = fd;
            pfd.events = POLLIN;
            if (::poll(&pfd, 1, 20) <= 0) continue;
            if (!running_.load(std::memory_order_acquire)) break;

            struct sockaddr_in peer{};
            socklen_t len = sizeof(peer);
            int client_fd = ::accept(fd, reinterpret_cast<struct sockaddr*>(&peer), &len);
            if (client_fd < 0) continue;

            TuneSocket(client_fd);
            std::lock_guard<std::mutex> lk(srv_mu_);
            active_client_fds_.push_back(client_fd);
            client_threads_.emplace_back([this, client_fd] { ServePersistentClient(client_fd); });
        }
    }

    void ServePersistentClient(int client_fd) {
        while (running_.load(std::memory_order_acquire)) {
            struct pollfd pfd{};
            pfd.fd = client_fd;
            pfd.events = POLLIN;
            const int pr = ::poll(&pfd, 1, 50);
            if (pr == 0) continue;
            if (pr < 0) break;

            P2PRequestWire req{};
            if (!RecvExact(client_fd, &req, sizeof(req)) || req.magic != kP2PMagicV2) {
                break;
            }
            BlockKey key;
            std::memcpy(key.bytes.data(), req.key, 32);

            P2PResponseWire resp{};
            resp.magic = kP2PMagicV2;
            auto buf_opt = provider_ ? provider_(key) : std::nullopt;
            if (!buf_opt.has_value() || buf_opt->empty()) {
                resp.status = 1;
                if (!SendExact(client_fd, &resp, sizeof(resp))) break;
                continue;
            }

            const std::size_t total = buf_opt->size();
            std::size_t off = 0;
            std::size_t len = total;
            if (req.op == 2) {
                if (req.range_offset > total || req.range_length > total - req.range_offset) {
                    resp.status = 2;
                    if (!SendExact(client_fd, &resp, sizeof(resp))) break;
                    continue;
                }
                off = static_cast<std::size_t>(req.range_offset);
                len = static_cast<std::size_t>(req.range_length);
            }

            resp.status = 0;
            resp.total_len = total;
            resp.slice_len = len;
            if (!SendExact(client_fd, &resp, sizeof(resp)) ||
                !SendExact(client_fd, buf_opt->data() + off, len)) {
                break;
            }
        }

        {
            std::lock_guard<std::mutex> lk(srv_mu_);
            active_client_fds_.erase(
                std::remove(active_client_fds_.begin(), active_client_fds_.end(), client_fd),
                active_client_fds_.end());
        }
        ::close(client_fd);
    }

    std::string bind_host_;
    std::uint16_t bind_port_ = 0;
    std::uint16_t actual_port_ = 0;
    std::atomic<int> listen_fd_{-1};
    std::atomic<bool> running_{false};
    LocalBlockProvider provider_;
    std::thread accept_thread_;

    std::mutex srv_mu_;
    std::vector<int> active_client_fds_;
    std::vector<std::thread> client_threads_;

    std::mutex pool_mu_;
    std::unordered_map<std::string, std::vector<int>> conn_pool_;
};

}  // namespace

StatusOr<std::shared_ptr<IP2PTransport>> CreateTcpP2PTransport(
    const std::string& bind_host, std::uint16_t bind_port) {
    auto t = std::make_shared<TcpP2PTransport>(bind_host, bind_port);
    Status s = t->Init();
    if (!s.ok()) return s;
    return std::shared_ptr<IP2PTransport>(std::move(t));
}

}  // namespace kvcache
