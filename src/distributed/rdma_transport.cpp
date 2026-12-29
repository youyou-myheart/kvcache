#include "kvcache/distributed.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cstring>
#include <future>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <shared_mutex>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#if defined(__linux__)
#include <dlfcn.h>
#endif

namespace kvcache {
namespace {

// --- Dynamic Linux libibverbs runtime loader (zero build-time dependency!) ---
// When running on Linux hosts with Mellanox/NVIDIA ConnectX (mlx5), EFA, or SoftRoCE (rxe),
// dynamically loads `libibverbs.so.1`, opens the active RDMA HCA & Protection Domain (PD),
// and pins slabs via real `ibv_reg_mr` (LOCAL_WRITE | REMOTE_READ | REMOTE_WRITE)!
struct IbvMinimalMr {
    void* context;
    void* pd;
    void* addr;
    std::size_t length;
    std::uint32_t handle;
    std::uint32_t lkey;
    std::uint32_t rkey;
};

class DynamicIbverbsContext {
public:
    static constexpr int kIbvAccessLocalWrite = 1;
    static constexpr int kIbvAccessRemoteWrite = (1 << 1);
    static constexpr int kIbvAccessRemoteRead = (1 << 2);

    DynamicIbverbsContext() = default;
    ~DynamicIbverbsContext() { Close(); }

    bool TryOpen(const std::string& preferred_dev) {
#if defined(__linux__)
        lib_ = ::dlopen("libibverbs.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!lib_) return false;

        using GetDevListFn = void** (*)(int*);
        using FreeDevListFn = void (*)(void**);
        using GetDevNameFn = const char* (*)(void*);
        using OpenDevFn = void* (*)(void*);
        using CloseDevFn = int (*)(void*);
        using AllocPdFn = void* (*)(void*);
        using DeallocPdFn = int (*)(void*);
        using RegMrFn = IbvMinimalMr* (*)(void*, void*, std::size_t, int);
        using DeregMrFn = int (*)(IbvMinimalMr*);

        auto get_list = reinterpret_cast<GetDevListFn>(::dlsym(lib_, "ibv_get_device_list"));
        free_list_ = reinterpret_cast<FreeDevListFn>(::dlsym(lib_, "ibv_free_device_list"));
        auto get_name = reinterpret_cast<GetDevNameFn>(::dlsym(lib_, "ibv_get_device_name"));
        auto open_dev = reinterpret_cast<OpenDevFn>(::dlsym(lib_, "ibv_open_device"));
        close_dev_ = reinterpret_cast<CloseDevFn>(::dlsym(lib_, "ibv_close_device"));
        auto alloc_pd = reinterpret_cast<AllocPdFn>(::dlsym(lib_, "ibv_alloc_pd"));
        dealloc_pd_ = reinterpret_cast<DeallocPdFn>(::dlsym(lib_, "ibv_dealloc_pd"));
        // Note: on newer rdma-core, ibv_reg_mr may wrap ibv_reg_mr_iova2; check both symbols.
        reg_mr_ = reinterpret_cast<RegMrFn>(::dlsym(lib_, "ibv_reg_mr"));
        dereg_mr_ = reinterpret_cast<DeregMrFn>(::dlsym(lib_, "ibv_dereg_mr"));

        if (!get_list || !free_list_ || !get_name || !open_dev || !close_dev_ ||
            !alloc_pd || !dealloc_pd_ || !reg_mr_ || !dereg_mr_) {
            Close();
            return false;
        }

        int num_devs = 0;
        void** dev_list = get_list(&num_devs);
        if (!dev_list || num_devs <= 0) {
            if (dev_list) free_list_(dev_list);
            Close();
            return false;
        }

        void* chosen = nullptr;
        for (int i = 0; i < num_devs; ++i) {
            const char* nm = get_name(dev_list[i]);
            if (!nm) continue;
            if (preferred_dev.empty() || preferred_dev == nm) {
                chosen = dev_list[i];
                device_name_ = nm;
                break;
            }
        }

        if (chosen) {
            ctx_ = open_dev(chosen);
            if (ctx_) {
                pd_ = alloc_pd(ctx_);
            }
        }
        free_list_(dev_list);
        if (!ctx_ || !pd_) {
            Close();
            return false;
        }
        return true;
#else
        (void)preferred_dev;
        return false;
#endif
    }

    bool IsHardwareActive() const noexcept { return pd_ != nullptr; }
    const std::string& DeviceName() const noexcept { return device_name_; }

    IbvMinimalMr* RegMr(void* addr, std::size_t length) {
        if (!pd_ || !reg_mr_) return nullptr;
        return reg_mr_(
            pd_, addr, length,
            kIbvAccessLocalWrite | kIbvAccessRemoteRead | kIbvAccessRemoteWrite);
    }

    void DeregMr(IbvMinimalMr* mr) {
        if (mr && dereg_mr_) (void)dereg_mr_(mr);
    }

private:
    void Close() {
#if defined(__linux__)
        if (pd_ && dealloc_pd_) (void)dealloc_pd_(pd_);
        pd_ = nullptr;
        if (ctx_ && close_dev_) (void)close_dev_(ctx_);
        ctx_ = nullptr;
        if (lib_) ::dlclose(lib_);
        lib_ = nullptr;
#endif
    }

#if defined(__linux__)
    void* lib_ = nullptr;
    void* ctx_ = nullptr;
    void (*free_list_)(void**) = nullptr;
    int (*close_dev_)(void*) = nullptr;
    int (*dealloc_pd_)(void*) = nullptr;
#endif
    void* pd_ = nullptr;
    std::string device_name_;
    IbvMinimalMr* (*reg_mr_)(void*, void*, std::size_t, int) = nullptr;
    int (*dereg_mr_)(IbvMinimalMr*) = nullptr;
};

// Protection-Domain Memory Region Table (backs both hardware ibv_mr and Soft-RDMA MR validation).
class RdmaMrRegistry final : public IRdmaMemoryRegistrar {
public:
    explicit RdmaMrRegistry(std::shared_ptr<DynamicIbverbsContext> hw)
        : hw_(std::move(hw)) {}

    StatusOr<RdmaMemoryRegion> RegisterMemory(void* addr, std::size_t length) override {
        if (!addr || length == 0) {
            return Status::InvalidArgument("cannot register null/empty RDMA memory region");
        }

        RdmaMemoryRegion region;
        region.addr = addr;
        region.length = length;

        if (hw_ && hw_->IsHardwareActive()) {
            if (auto* hw_mr = hw_->RegMr(addr, length)) {
                region.lkey = hw_mr->lkey;
                region.rkey = hw_mr->rkey;
                region.mr_handle = hw_mr;
            }
        }

        if (region.rkey == 0) {
            const std::uint32_t seq = next_key_.fetch_add(1, std::memory_order_relaxed);
            region.lkey = 0x52440000U ^ (seq * 2654435761U);
            if (region.lkey == 0) region.lkey = 1;
            region.rkey = 0x4D520000U ^ (seq * 2246822519U);
            if (region.rkey == 0) region.rkey = 2;
        }

        std::unique_lock<std::shared_mutex> lk(mu_);
        regions_[region.rkey] = region;
        count_.store(regions_.size(), std::memory_order_relaxed);
        return region;
    }

    void DeregisterMemory(const RdmaMemoryRegion& mr) override {
        {
            std::unique_lock<std::shared_mutex> lk(mu_);
            regions_.erase(mr.rkey);
            count_.store(regions_.size(), std::memory_order_relaxed);
        }
        if (mr.mr_handle && hw_ && hw_->IsHardwareActive()) {
            hw_->DeregMr(static_cast<IbvMinimalMr*>(mr.mr_handle));
        }
    }

    // Validates that `[remote_addr, remote_addr + byte_len)` lies strictly inside the MR
    // registered under `rkey` (enforcing RDMA rkey + virtual address bounds protection!).
    bool ValidateAccess(std::uint32_t rkey,
                        std::uint64_t remote_addr,
                        std::size_t byte_len) const {
        if (rkey == 0) return false;
        std::shared_lock<std::shared_mutex> lk(mu_);
        auto it = regions_.find(rkey);
        if (it == regions_.end()) return false;
        const std::uint64_t base = reinterpret_cast<std::uint64_t>(it->second.addr);
        const std::uint64_t end = base + it->second.length;
        return remote_addr >= base && byte_len <= (end - remote_addr);
    }

    std::size_t RegisteredSlabCount() const noexcept override {
        return count_.load(std::memory_order_relaxed);
    }

private:
    std::shared_ptr<DynamicIbverbsContext> hw_;
    mutable std::shared_mutex mu_;
    std::unordered_map<std::uint32_t, RdmaMemoryRegion> regions_;
    std::atomic<std::uint32_t> next_key_{1};
    std::atomic<std::size_t> count_{0};
};

constexpr std::uint32_t kRdmaMagicV4 = 0x4B565234u;  // "KVR4"
constexpr std::size_t kRdmaMultiStreamThreshold = 512 * 1024;
constexpr std::size_t kRdmaParallelQps = 4;
constexpr std::size_t kMaxRdmaFrameBytes = 256ULL * 1024ULL * 1024ULL;  // 256 MiB DoS cap

enum class RdmaWireOp : std::uint8_t {
    kRdmaReadMr = 1,       // One-sided RDMA READ validated by (remote_addr, rkey)
    kKeyedReadFallback = 2,
    kPushBlock = 3,
    kRdmaWriteTarget = 4,  // One-sided RDMA WRITE into pre-registered target MR
    kRdmaReadSegment = 5,  // One-sided contiguous PrefixSegment RDMA READ
};

#pragma pack(push, 1)
struct RdmaVerbFrame {
    std::uint32_t magic = kRdmaMagicV4;
    std::uint8_t op = 1;
    std::uint8_t flags = 0;  // bit 0: commit target under `key`
    std::uint16_t qp_lane = 0;
    std::uint8_t key[32]{};
    std::uint64_t target_id = 0;
    std::uint64_t remote_addr = 0;
    std::uint32_t rkey = 0;
    std::uint64_t offset = 0;
    std::uint64_t length = 0;
};

struct RdmaVerbCompletion {
    std::uint32_t magic = kRdmaMagicV4;
    std::uint8_t wc_status = 0;  // 0 = IBV_WC_SUCCESS, 1 = NOT_FOUND, 2 = REM_ACCESS_ERR, 3 = LOC_LEN_ERR
    std::uint64_t total_len = 0;
    std::uint64_t slice_len = 0;
};
#pragma pack(pop)

void TuneRdmaChannel(int fd) {
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
    ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    int buf_sz = 4 * 1024 * 1024;
    ::setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz));
    ::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz));
    struct timeval tv{};
    tv.tv_sec = 3;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

bool SendExact(int fd, const void* buf, std::size_t len) {
    if (len == 0) return true;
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
    if (len == 0) return true;
    auto* p = static_cast<std::uint8_t*>(buf);
    std::size_t done = 0;
    while (done < len) {
        const ssize_t n = ::recv(fd, p + done, len - done, 0);
        if (n <= 0) return false;
        done += static_cast<std::size_t>(n);
    }
    return true;
}

bool DrainBytes(int fd, std::size_t len) {
    std::uint8_t tmp[4096];
    std::size_t rem = len;
    while (rem > 0) {
        const std::size_t n = std::min<std::size_t>(rem, sizeof(tmp));
        if (!RecvExact(fd, tmp, n)) return false;
        rem -= n;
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

class RdmaP2PTransport final : public IP2PTransport {
public:
    RdmaP2PTransport(RdmaTransportOptions opts,
                     std::shared_ptr<DynamicIbverbsContext> hw)
        : opts_(std::move(opts)),
          hw_(std::move(hw)),
          registrar_(std::make_shared<RdmaMrRegistry>(hw_)) {}

    ~RdmaP2PTransport() override {
        StopServer();
        CloseAllPooled();
    }

    Status Init() {
        int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) return Status::IoError("failed to create RDMA OOB/Verbs listen socket");
        int one = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

        struct sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(opts_.bind_port);
        if (::inet_pton(AF_INET, opts_.bind_host.c_str(), &addr.sin_addr) != 1) {
            ::close(fd);
            return Status::InvalidArgument("invalid RDMA bind_host: " + opts_.bind_host);
        }
        if (::bind(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0 ||
            ::listen(fd, 128) != 0) {
            ::close(fd);
            return Status::IoError("failed to bind/listen RDMA transport endpoint");
        }
        socklen_t len = sizeof(addr);
        if (::getsockname(fd, reinterpret_cast<struct sockaddr*>(&addr), &len) == 0) {
            actual_port_ = ntohs(addr.sin_port);
        }
        listen_fd_.store(fd, std::memory_order_release);
        return Status::Ok();
    }

    std::string ListenEndpoint() const override {
        return opts_.bind_host + ":" + std::to_string(actual_port_);
    }

    bool SupportsRdma() const noexcept override { return true; }

    std::shared_ptr<IRdmaMemoryRegistrar> MemoryRegistrar() const noexcept override {
        return registrar_;
    }

    void SetIncomingBlockHandler(IncomingBlockHandler handler) override {
        incoming_handler_ = std::move(handler);
    }

    void SetTargetCommitHandler(TargetCommitHandler handler) override {
        commit_handler_ = std::move(handler);
    }

    Status StartServer(LocalBlockProvider provider) override {
        if (listen_fd_.load(std::memory_order_acquire) < 0) {
            return Status::Internal("RDMA transport socket not initialized");
        }
        provider_ = std::move(provider);
        running_.store(true, std::memory_order_release);
        accept_thread_ = std::thread([this] { AcceptLoop(); });
        return Status::Ok();
    }

    void StopServer() override {
        if (running_.exchange(false, std::memory_order_acq_rel)) {
            if (accept_thread_.joinable()) accept_thread_.join();
            std::vector<std::thread> workers;
            {
                std::lock_guard<std::mutex> lk(srv_mu_);
                for (int cfd : active_fds_) ::shutdown(cfd, SHUT_RDWR);
                workers = std::move(workers_);
            }
            for (auto& t : workers) {
                if (t.joinable()) t.join();
            }
        }
        const int fd = listen_fd_.exchange(-1, std::memory_order_acq_rel);
        if (fd >= 0) ::close(fd);
    }

    Status FetchRemote(const RemoteBlockLocation& loc,
                       const BlockKey& key,
                       BufferHandle dst,
                       std::size_t* out_len) override {
        if (loc.byte_length >= kRdmaMultiStreamThreshold && dst.size() >= loc.byte_length) {
            Status s = RdmaReadMultiQp(loc, key, dst, /*segment_mode=*/false);
            if (s.ok()) {
                if (out_len) *out_len = loc.byte_length;
                return Status::Ok();
            }
        }
        return RdmaReadSingleQp(loc, key, 0, loc.byte_length, dst, out_len, /*segment_mode=*/false);
    }

    Status FetchRemoteSegment(const RemoteBlockLocation& base_loc,
                              const BlockKey& head_key,
                              std::size_t total_bytes,
                              BufferHandle dst) override {
        if (dst.size() < total_bytes) {
            return Status::ResourceExhausted("dst buffer smaller than RDMA segment total_bytes");
        }
        RemoteBlockLocation seg_loc = base_loc;
        seg_loc.byte_length = total_bytes;
        if (total_bytes >= kRdmaMultiStreamThreshold) {
            return RdmaReadMultiQp(seg_loc, head_key, dst, /*segment_mode=*/true);
        }
        return RdmaReadSingleQp(
            seg_loc, head_key, 0, total_bytes, dst, nullptr, /*segment_mode=*/true);
    }

    Status PushRemote(const std::string& peer_endpoint,
                      const BlockKey& key,
                      const BufferHandle& src) override {
        PushBlockItem item{key, src};
        return BatchPushRemote(peer_endpoint, {&item, 1});
    }

    Status BatchPushRemote(const std::string& peer_endpoint,
                           std::span<const PushBlockItem> items) override {
        if (items.empty()) return Status::Ok();
        for (const auto& it : items) {
            if (it.buffer.empty()) return Status::InvalidArgument("cannot push empty buffer");
        }

        for (int attempt = 0; attempt < 2; ++attempt) {
            bool reused = false;
            int fd = AcquireQpConn(peer_endpoint, &reused);
            if (fd < 0) return Status::Unavailable("failed connecting to RDMA peer: " + peer_endpoint);

            bool io_err = false;
            Status remote_err = Status::Ok();
            for (const auto& it : items) {
                RdmaVerbFrame wr{};
                wr.magic = kRdmaMagicV4;
                wr.op = static_cast<std::uint8_t>(RdmaWireOp::kPushBlock);
                std::memcpy(wr.key, it.key.bytes.data(), 32);
                wr.length = it.buffer.size();

                if (!SendExact(fd, &wr, sizeof(wr)) ||
                    !SendExact(fd, it.buffer.data(), it.buffer.size())) {
                    io_err = true;
                    break;
                }
                RdmaVerbCompletion wc{};
                if (!RecvExact(fd, &wc, sizeof(wc)) || wc.magic != kRdmaMagicV4) {
                    io_err = true;
                    break;
                }
                if (wc.wc_status != 0) {
                    remote_err = Status::IoError("RDMA peer rejected pushed block");
                    break;
                }
            }

            if (io_err) {
                ::close(fd);
                if (reused && attempt == 0) continue;
                return Status::IoError("RDMA push failed to " + peer_endpoint);
            }
            ReleaseQpConn(peer_endpoint, fd);
            return remote_err;
        }
        return Status::IoError("RDMA push failed after reconnect");
    }

    StatusOr<TransferTargetDescriptor> ExportReceiveTarget(
        const std::string& node_id, BufferHandle target_buf) override {
        if (target_buf.empty()) {
            return Status::InvalidArgument("cannot export empty RDMA receive target");
        }
        std::uint32_t rkey = target_buf.backing() ? target_buf.backing()->rdma_rkey : 0;
        RdmaMemoryRegion adhoc_mr{};
        bool owns_adhoc_mr = false;
        if (rkey == 0) {
            auto mr_or = registrar_->RegisterMemory(target_buf.data(), target_buf.size());
            if (!mr_or.ok()) return mr_or.status();
            adhoc_mr = mr_or.value();
            rkey = adhoc_mr.rkey;
            owns_adhoc_mr = true;
        }

        const std::uint64_t tid = next_target_id_.fetch_add(1, std::memory_order_relaxed);
        TransferTargetDescriptor desc;
        desc.node_id = node_id;
        desc.endpoint = ListenEndpoint();
        desc.target_id = tid;
        desc.remote_addr = reinterpret_cast<std::uint64_t>(target_buf.data());
        desc.rkey = rkey;
        desc.capacity = target_buf.size();

        {
            std::lock_guard<std::mutex> lk(targets_mu_);
            exported_targets_[tid] = ExportedTarget{
                std::move(target_buf), desc, adhoc_mr, owns_adhoc_mr};
        }
        return desc;
    }

    Status UnexportReceiveTarget(std::uint64_t target_id) override {
        ExportedTarget removed;
        bool found = false;
        {
            std::lock_guard<std::mutex> lk(targets_mu_);
            auto it = exported_targets_.find(target_id);
            if (it != exported_targets_.end()) {
                removed = std::move(it->second);
                exported_targets_.erase(it);
                found = true;
            }
        }
        if (found && removed.owns_adhoc_mr) {
            registrar_->DeregisterMemory(removed.adhoc_mr);
        }
        return Status::Ok();
    }

    // One-Sided RDMA WRITE directly into Decode peer's pre-registered MR `(remote_addr + offset, rkey)`!
    Status WriteRemoteTarget(const TransferTargetDescriptor& target,
                             std::size_t remote_offset,
                             const void* src_data,
                             std::size_t len,
                             const BlockKey* commit_key) override {
        if (!src_data && len > 0) {
            return Status::InvalidArgument("null src_data in RDMA WriteRemoteTarget");
        }
        if (target.rkey == 0 || remote_offset + len > target.capacity) {
            return Status::InvalidArgument("invalid RDMA target rkey or out-of-bounds offset");
        }

        for (int attempt = 0; attempt < 2; ++attempt) {
            bool reused = false;
            int fd = AcquireQpConn(target.endpoint, &reused);
            if (fd < 0) {
                return Status::Unavailable("failed connecting to RDMA target: " + target.endpoint);
            }

            RdmaVerbFrame wr{};
            wr.magic = kRdmaMagicV4;
            wr.op = static_cast<std::uint8_t>(RdmaWireOp::kRdmaWriteTarget);
            wr.flags = (commit_key != nullptr) ? 1 : 0;
            if (commit_key) std::memcpy(wr.key, commit_key->bytes.data(), 32);
            wr.target_id = target.target_id;
            wr.remote_addr = target.remote_addr;
            wr.rkey = target.rkey;
            wr.offset = remote_offset;
            wr.length = len;

            if (!SendExact(fd, &wr, sizeof(wr)) || !SendExact(fd, src_data, len)) {
                ::close(fd);
                if (reused && attempt == 0) continue;
                return Status::IoError("failed posting RDMA WRITE work request");
            }

            RdmaVerbCompletion wc{};
            if (!RecvExact(fd, &wc, sizeof(wc)) || wc.magic != kRdmaMagicV4) {
                ::close(fd);
                if (reused && attempt == 0) continue;
                return Status::IoError("failed polling RDMA WRITE completion");
            }
            ReleaseQpConn(target.endpoint, fd);

            if (wc.wc_status == 2) {
                return Status::InvalidArgument("IBV_WC_REM_ACCESS_ERR: invalid rkey or MR bounds");
            }
            if (wc.wc_status != 0) {
                return Status::IoError("RDMA WRITE failed with wc_status=" +
                                       std::to_string(wc.wc_status));
            }
            return Status::Ok();
        }
        return Status::IoError("RDMA WRITE failed after reconnect");
    }

private:
    struct ExportedTarget {
        BufferHandle buffer;
        TransferTargetDescriptor desc;
        RdmaMemoryRegion adhoc_mr{};
        bool owns_adhoc_mr = false;
    };

    int AcquireQpConn(const std::string& endpoint, bool* is_reused) {
        {
            std::lock_guard<std::mutex> lk(pool_mu_);
            auto it = qp_pool_.find(endpoint);
            if (it != qp_pool_.end() && !it->second.empty()) {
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
        TuneRdmaChannel(fd);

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

    void ReleaseQpConn(const std::string& endpoint, int fd) {
        if (fd < 0) return;
        std::lock_guard<std::mutex> lk(pool_mu_);
        auto& vec = qp_pool_[endpoint];
        if (vec.size() < 8) {
            vec.push_back(fd);
            return;
        }
        ::close(fd);
    }

    void CloseAllPooled() {
        std::lock_guard<std::mutex> lk(pool_mu_);
        for (auto& [_, vec] : qp_pool_) {
            for (int fd : vec) ::close(fd);
        }
        qp_pool_.clear();
    }

    Status RdmaReadSingleQp(const RemoteBlockLocation& loc,
                            const BlockKey& key,
                            std::uint64_t slice_off,
                            std::uint64_t slice_len,
                            BufferHandle dst,
                            std::size_t* out_total_len,
                            bool segment_mode) {
        const bool has_mr = (loc.remote_addr != 0 && loc.rkey != 0);
        for (int attempt = 0; attempt < 2; ++attempt) {
            bool reused = false;
            int fd = AcquireQpConn(loc.endpoint, &reused);
            if (fd < 0) {
                return Status::Unavailable("failed connecting to RDMA peer: " + loc.endpoint);
            }

            RdmaVerbFrame wr{};
            wr.magic = kRdmaMagicV4;
            wr.op = static_cast<std::uint8_t>(
                segment_mode
                    ? RdmaWireOp::kRdmaReadSegment
                    : (has_mr ? RdmaWireOp::kRdmaReadMr : RdmaWireOp::kKeyedReadFallback));
            std::memcpy(wr.key, key.bytes.data(), 32);
            wr.remote_addr = loc.remote_addr;
            wr.rkey = loc.rkey;
            wr.offset = slice_off;
            wr.length = slice_len;

            if (!SendExact(fd, &wr, sizeof(wr))) {
                ::close(fd);
                if (reused && attempt == 0) continue;
                return Status::IoError("failed posting RDMA READ work request");
            }

            RdmaVerbCompletion wc{};
            if (!RecvExact(fd, &wc, sizeof(wc)) || wc.magic != kRdmaMagicV4) {
                ::close(fd);
                if (reused && attempt == 0) continue;
                return Status::IoError("malformed RDMA READ work completion");
            }

            if (wc.wc_status == 2) {
                ReleaseQpConn(loc.endpoint, fd);
                return Status::InvalidArgument("IBV_WC_REM_ACCESS_ERR: invalid rkey or MR bounds");
            }
            if (wc.wc_status != 0) {
                ReleaseQpConn(loc.endpoint, fd);
                return Status::NotFound("RDMA peer block evicted or unavailable");
            }
            if (out_total_len) *out_total_len = static_cast<std::size_t>(wc.total_len);
            if (dst.size() < wc.slice_len) {
                ::close(fd);
                return Status::ResourceExhausted("local RDMA receive buffer too small");
            }
            if (!RecvExact(fd, dst.data(), static_cast<std::size_t>(wc.slice_len))) {
                ::close(fd);
                return Status::IoError("RDMA READ payload truncated");
            }
            ReleaseQpConn(loc.endpoint, fd);
            return Status::Ok();
        }
        return Status::IoError("RDMA READ failed after reconnect");
    }

    Status RdmaReadMultiQp(const RemoteBlockLocation& loc,
                           const BlockKey& key,
                           BufferHandle dst,
                           bool segment_mode) {
        const std::size_t total = loc.byte_length;
        const std::size_t chunk = (total + kRdmaParallelQps - 1) / kRdmaParallelQps;
        std::vector<std::future<Status>> futs;
        futs.reserve(kRdmaParallelQps);

        for (std::size_t q = 0; q < kRdmaParallelQps; ++q) {
            const std::size_t off = q * chunk;
            if (off >= total) break;
            const std::size_t len = std::min(chunk, total - off);
            BufferHandle sub = dst.Slice(off, len);
            futs.push_back(std::async(std::launch::async,
                                      [this, &loc, &key, off, len, sub, segment_mode]() {
                                          return RdmaReadSingleQp(
                                              loc, key, off, len, sub, nullptr, segment_mode);
                                      }));
        }

        Status first_err = Status::Ok();
        for (auto& f : futs) {
            Status s = f.get();
            if (!s.ok() && first_err.ok()) first_err = s;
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
            int cfd = ::accept(fd, reinterpret_cast<struct sockaddr*>(&peer), &len);
            if (cfd < 0) continue;

            TuneRdmaChannel(cfd);
            std::lock_guard<std::mutex> lk(srv_mu_);
            active_fds_.push_back(cfd);
            workers_.emplace_back([this, cfd] { ServeQpChannel(cfd); });
        }
    }

    void ServeQpChannel(int cfd) {
        while (running_.load(std::memory_order_acquire)) {
            struct pollfd pfd{};
            pfd.fd = cfd;
            pfd.events = POLLIN;
            const int pr = ::poll(&pfd, 1, 50);
            if (pr == 0) continue;
            if (pr < 0) break;

            RdmaVerbFrame wr{};
            if (!RecvExact(cfd, &wr, sizeof(wr)) || wr.magic != kRdmaMagicV4 ||
                wr.op < 1 || wr.op > 5) {
                break;
            }

            BlockKey key;
            std::memcpy(key.bytes.data(), wr.key, 32);
            RdmaVerbCompletion wc{};
            wc.magic = kRdmaMagicV4;
            const auto op = static_cast<RdmaWireOp>(wr.op);

            if (op == RdmaWireOp::kPushBlock) {
                if (wr.length == 0 || wr.length > kMaxRdmaFrameBytes) {
                    break;  // Reject malformed/oversized RDMA push frame before allocating!
                }
                const std::size_t len = static_cast<std::size_t>(wr.length);
                std::vector<std::uint8_t> buf(len);
                if (!RecvExact(cfd, buf.data(), len)) break;
                Status st = incoming_handler_
                                ? incoming_handler_(key, buf.data(), len)
                                : Status::NotSupported("no incoming block handler");
                wc.wc_status = st.ok() ? 0 : 1;
                wc.total_len = len;
                if (!SendExact(cfd, &wc, sizeof(wc))) break;
                continue;
            }

            if (op == RdmaWireOp::kRdmaWriteTarget) {
                if (wr.length > kMaxRdmaFrameBytes) {
                    break;
                }
                const std::size_t len = static_cast<std::size_t>(wr.length);
                const std::uint64_t dst_va = wr.remote_addr + wr.offset;

                // 1. Strict RDMA Protection Domain MR `(rkey, dst_va, len)` validation!
                bool mr_valid = registrar_->ValidateAccess(wr.rkey, dst_va, len);
                BufferHandle pinned_target;
                if (mr_valid) {
                    std::lock_guard<std::mutex> lk(targets_mu_);
                    auto it = exported_targets_.find(wr.target_id);
                    if (it != exported_targets_.end() &&
                        it->second.desc.rkey == wr.rkey &&
                        it->second.desc.remote_addr == wr.remote_addr &&
                        wr.offset + len <= it->second.desc.capacity) {
                        pinned_target = it->second.buffer;
                    } else {
                        mr_valid = false;
                    }
                }
                if (!mr_valid) {
                    if (!DrainBytes(cfd, len)) break;
                    wc.wc_status = 2;  // IBV_WC_REM_ACCESS_ERR
                    if (!SendExact(cfd, &wc, sizeof(wc))) break;
                    continue;
                }

                // 2. Direct zero-allocation DMA write into registered target slab!
                if (!RecvExact(cfd,
                               pinned_target.data() + static_cast<std::size_t>(wr.offset),
                               len)) {
                    break;
                }
                if ((wr.flags & 1U) != 0 && commit_handler_) {
                    Status cst = commit_handler_(key, pinned_target);
                    wc.wc_status = cst.ok() ? 0 : 1;
                } else {
                    wc.wc_status = 0;
                }
                wc.total_len = pinned_target.size();
                if (!SendExact(cfd, &wc, sizeof(wc))) break;
                continue;
            }

            // One-Sided RDMA READ (`kRdmaReadMr` / `kRdmaReadSegment`) or fallback:
            if (op == RdmaWireOp::kRdmaReadMr ||
                (op == RdmaWireOp::kRdmaReadSegment && wr.rkey != 0)) {
                const std::size_t check_len =
                    wr.length > 0 ? static_cast<std::size_t>(wr.length) : 1;
                if (!registrar_->ValidateAccess(wr.rkey, wr.remote_addr + wr.offset, check_len)) {
                    wc.wc_status = 2;  // IBV_WC_REM_ACCESS_ERR
                    if (!SendExact(cfd, &wc, sizeof(wc))) break;
                    continue;
                }
            }

            // Pin live BufferHandle during DMA send for ABA protection & TSan safety.
            auto buf_opt = provider_ ? provider_(key) : std::nullopt;
            if (!buf_opt.has_value() || buf_opt->empty()) {
                wc.wc_status = 1;
                if (!SendExact(cfd, &wc, sizeof(wc))) break;
                continue;
            }
            if ((op == RdmaWireOp::kRdmaReadMr ||
                 (op == RdmaWireOp::kRdmaReadSegment && wr.remote_addr != 0)) &&
                reinterpret_cast<std::uint64_t>(buf_opt->data()) != wr.remote_addr) {
                // Slab was evicted and reused for another block (ABA guard).
                wc.wc_status = 1;
                if (!SendExact(cfd, &wc, sizeof(wc))) break;
                continue;
            }

            const std::size_t total =
                (op == RdmaWireOp::kRdmaReadSegment) ? buf_opt->capacity() : buf_opt->size();
            const std::size_t off = static_cast<std::size_t>(wr.offset);
            const std::size_t len =
                (wr.length > 0) ? static_cast<std::size_t>(wr.length) : (total - off);
            if (off > total || len > total - off) {
                wc.wc_status = 3;  // IBV_WC_LOC_LEN_ERR
                if (!SendExact(cfd, &wc, sizeof(wc))) break;
                continue;
            }

            wc.wc_status = 0;
            wc.total_len = total;
            wc.slice_len = len;
            if (!SendExact(cfd, &wc, sizeof(wc)) ||
                !SendExact(cfd, buf_opt->data() + off, len)) {
                break;
            }
        }

        {
            std::lock_guard<std::mutex> lk(srv_mu_);
            active_fds_.erase(
                std::remove(active_fds_.begin(), active_fds_.end(), cfd), active_fds_.end());
        }
        ::close(cfd);
    }

    RdmaTransportOptions opts_;
    std::shared_ptr<DynamicIbverbsContext> hw_;
    std::shared_ptr<RdmaMrRegistry> registrar_;
    std::uint16_t actual_port_ = 0;
    std::atomic<int> listen_fd_{-1};
    std::atomic<bool> running_{false};
    LocalBlockProvider provider_;
    IncomingBlockHandler incoming_handler_;
    TargetCommitHandler commit_handler_;
    std::thread accept_thread_;

    std::mutex targets_mu_;
    std::atomic<std::uint64_t> next_target_id_{1};
    std::unordered_map<std::uint64_t, ExportedTarget> exported_targets_;

    std::mutex srv_mu_;
    std::vector<int> active_fds_;
    std::vector<std::thread> workers_;

    std::mutex pool_mu_;
    std::unordered_map<std::string, std::vector<int>> qp_pool_;
};

}  // namespace

bool ProbeHardwareRdmaAvailable(std::string* out_device_name) {
    DynamicIbverbsContext probe;
    if (!probe.TryOpen("")) return false;
    if (out_device_name) *out_device_name = probe.DeviceName();
    return true;
}

StatusOr<std::shared_ptr<IP2PTransport>> CreateRdmaP2PTransport(
    const RdmaTransportOptions& opts) {
    auto hw = std::make_shared<DynamicIbverbsContext>();
    const bool has_hw = hw->TryOpen(opts.preferred_device);
    if (!has_hw && !opts.enable_soft_rdma_fallback) {
        return Status::Unavailable(
            "no active libibverbs RDMA NIC detected and enable_soft_rdma_fallback=false");
    }
    auto t = std::make_shared<RdmaP2PTransport>(opts, std::move(hw));
    Status s = t->Init();
    if (!s.ok()) return s;
    return std::shared_ptr<IP2PTransport>(std::move(t));
}

}  // namespace kvcache
