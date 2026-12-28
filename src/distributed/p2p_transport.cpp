#include "kvcache/distributed.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <cstring>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

namespace kvcache {
namespace {

constexpr std::uint32_t kP2PMagic = 0x4B565032u;  // "KVP2"

#pragma pack(push, 1)
struct P2PRequestWire {
    std::uint32_t magic = kP2PMagic;
    std::uint8_t op = 1;  // 1 = GET_BLOCK
    std::uint8_t key[32]{};
};

struct P2PResponseWire {
    std::uint32_t magic = kP2PMagic;
    std::uint8_t status = 0;  // 0 = OK, 1 = NOT_FOUND
    std::uint64_t payload_len = 0;
};
#pragma pack(pop)

bool SendExact(int fd, const void* buf, std::size_t len) {
    const auto* p = static_cast<const std::uint8_t*>(buf);
    std::size_t done = 0;
    while (done < len) {
        const ssize_t n = ::send(fd, p + done, len - done, 0);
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

// High-throughput TCP P2P L1-to-L1 transfer engine (with RDMA Verbs hook
// reserved under KVCACHE_HAS_RDMA for one-sided IBV_WR_RDMA_READ).
class TcpP2PTransport final : public IP2PTransport {
public:
    TcpP2PTransport(std::string bind_host, std::uint16_t bind_port)
        : bind_host_(std::move(bind_host)), bind_port_(bind_port) {}

    ~TcpP2PTransport() override { StopServer(); }

    Status Init() {
        listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd_ < 0) {
            return Status::IoError("failed to create P2P listen socket");
        }
        int one = 1;
        ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

        struct sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(bind_port_);
        if (::inet_pton(AF_INET, bind_host_.c_str(), &addr.sin_addr) != 1) {
            ::close(listen_fd_);
            listen_fd_ = -1;
            return Status::InvalidArgument("invalid P2P bind_host: " + bind_host_);
        }
        if (::bind(listen_fd_, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
            ::close(listen_fd_);
            listen_fd_ = -1;
            return Status::IoError("failed to bind P2P socket");
        }
        if (::listen(listen_fd_, 64) != 0) {
            ::close(listen_fd_);
            listen_fd_ = -1;
            return Status::IoError("failed to listen on P2P socket");
        }

        socklen_t len = sizeof(addr);
        if (::getsockname(listen_fd_, reinterpret_cast<struct sockaddr*>(&addr), &len) == 0) {
            actual_port_ = ntohs(addr.sin_port);
        }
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
        if (listen_fd_ < 0) return Status::Internal("P2P socket not initialized");
        provider_ = std::move(provider);
        running_.store(true, std::memory_order_release);
        accept_thread_ = std::thread([this] { AcceptLoop(); });
        return Status::Ok();
    }

    void StopServer() override {
        if (running_.exchange(false, std::memory_order_acq_rel)) {
            const int fd = listen_fd_.load(std::memory_order_acquire);
            if (fd >= 0) {
                ::shutdown(fd, SHUT_RDWR);
            }
            if (accept_thread_.joinable()) {
                accept_thread_.join();
            }
            const int fd_close = listen_fd_.exchange(-1, std::memory_order_acq_rel);
            if (fd_close >= 0) {
                ::close(fd_close);
            }
        } else {
            const int fd_close = listen_fd_.exchange(-1, std::memory_order_acq_rel);
            if (fd_close >= 0) {
                ::close(fd_close);
            }
        }
    }

    Status FetchRemote(const RemoteBlockLocation& loc,
                       const BlockKey& key,
                       BufferHandle dst,
                       std::size_t* out_len) override {
        std::string host;
        std::uint16_t port = 0;
        if (!ParseHostPort(loc.endpoint, &host, &port)) {
            return Status::InvalidArgument("invalid peer endpoint: " + loc.endpoint);
        }

        int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) return Status::IoError("failed to create P2P client socket");

        int one = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        struct timeval tv{};
        tv.tv_sec = 3;
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

        struct sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
            ::close(fd);
            return Status::InvalidArgument("invalid peer IP: " + host);
        }
        if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
            ::close(fd);
            return Status::Unavailable("failed connecting to peer P2P endpoint: " + loc.endpoint);
        }

        P2PRequestWire req{};
        req.magic = kP2PMagic;
        req.op = 1;
        std::memcpy(req.key, key.bytes.data(), 32);

        if (!SendExact(fd, &req, sizeof(req))) {
            ::close(fd);
            return Status::IoError("failed sending P2P request");
        }

        P2PResponseWire resp{};
        if (!RecvExact(fd, &resp, sizeof(resp)) || resp.magic != kP2PMagic) {
            ::close(fd);
            return Status::IoError("malformed P2P response header");
        }
        if (resp.status != 0) {
            ::close(fd);
            return Status::NotFound("peer evicted or missing block");
        }
        if (out_len) *out_len = static_cast<std::size_t>(resp.payload_len);
        if (dst.size() < resp.payload_len) {
            ::close(fd);
            return Status::ResourceExhausted("destination buffer too small for P2P fetch");
        }
        if (!RecvExact(fd, dst.data(), static_cast<std::size_t>(resp.payload_len))) {
            ::close(fd);
            return Status::IoError("P2P payload truncated");
        }
        ::close(fd);
        return Status::Ok();
    }

private:
    void AcceptLoop() {
        const int fd = listen_fd_.load(std::memory_order_acquire);
        while (running_.load(std::memory_order_acquire)) {
            struct pollfd pfd{};
            pfd.fd = fd;
            pfd.events = POLLIN;
            const int pr = ::poll(&pfd, 1, 20);
            if (pr <= 0) continue;
            if (!running_.load(std::memory_order_acquire)) break;

            struct sockaddr_in peer{};
            socklen_t len = sizeof(peer);
            int client_fd = ::accept(fd, reinterpret_cast<struct sockaddr*>(&peer), &len);
            if (client_fd < 0) {
                if (!running_.load(std::memory_order_acquire)) break;
                continue;
            }
            HandleClient(client_fd);
            ::close(client_fd);
        }
    }

    void HandleClient(int client_fd) {
        int one = 1;
        ::setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        P2PRequestWire req{};
        if (!RecvExact(client_fd, &req, sizeof(req)) || req.magic != kP2PMagic || req.op != 1) {
            return;
        }
        BlockKey key;
        std::memcpy(key.bytes.data(), req.key, 32);

        P2PResponseWire resp{};
        resp.magic = kP2PMagic;
        auto buf_opt = provider_ ? provider_(key) : std::nullopt;
        if (!buf_opt.has_value() || buf_opt->empty()) {
            resp.status = 1;
            resp.payload_len = 0;
            (void)SendExact(client_fd, &resp, sizeof(resp));
            return;
        }
        resp.status = 0;
        resp.payload_len = buf_opt->size();
        if (SendExact(client_fd, &resp, sizeof(resp))) {
            (void)SendExact(client_fd, buf_opt->data(), buf_opt->size());
        }
    }

    std::string bind_host_;
    std::uint16_t bind_port_ = 0;
    std::uint16_t actual_port_ = 0;
    std::atomic<int> listen_fd_{-1};
    std::atomic<bool> running_{false};
    LocalBlockProvider provider_;
    std::thread accept_thread_;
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
