#include "kvcache/client.hpp"
#include "common/crc32c.hpp"
#include "common/system_info.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <netinet/in.h>
#include <poll.h>
#include <sstream>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

namespace kvcache {
namespace {

constexpr std::uint32_t kWarmupPackMagic = 0x4B56504Bu;  // "KVPK"
constexpr std::uint32_t kWarmupPackVersion = 1;

struct PackFileHeader {
    std::uint32_t magic = kWarmupPackMagic;
    std::uint32_t version = kWarmupPackVersion;
    std::uint64_t num_entries = 0;
};

struct PackEntryHeader {
    std::uint8_t key[32]{};
    std::uint64_t payload_len = 0;
    std::uint32_t crc32c = 0;
    std::uint32_t reserved = 0;
};

std::string Trim(std::string_view sv) {
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
    return std::string(sv);
}

std::vector<std::string> SplitCsv(std::string_view sv) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : sv) {
        if (c == ',') {
            std::string t = Trim(cur);
            if (!t.empty()) out.push_back(std::move(t));
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    std::string t = Trim(cur);
    if (!t.empty()) out.push_back(std::move(t));
    return out;
}

StatusOr<std::shared_ptr<IStorageBackend>> BuildRemoteBackendFromUri(const ClientOptions& opts) {
    const std::string uri = Trim(opts.remote);
    if (uri.empty()) return std::shared_ptr<IStorageBackend>(nullptr);

    if (uri.rfind("memory://", 0) == 0) {
        const std::string cap_str = uri.substr(9);
        auto bytes_or = internal::ParseByteQuotaSpec(
            cap_str.empty() ? "512MiB" : cap_str, 512ULL * 1024ULL * 1024ULL, 1.0);
        if (!bytes_or.ok()) return bytes_or.status();
        return CreateMemoryBackend(bytes_or.value());
    }

    if (uri.rfind("fstore://", 0) == 0) {
        const std::string rest = uri.substr(9);
        FStoreBlobConfig fcfg;
        if (!rest.empty() && rest.front() == '/') {
            fcfg.local_sim_dir = rest;
        } else {
            auto slash = rest.find('/');
            fcfg.master_endpoint = (slash == std::string::npos) ? rest : rest.substr(0, slash);
            if (slash != std::string::npos && slash + 1 < rest.size()) {
                fcfg.data_space = rest.substr(slash + 1);
            }
        }
        return CreateFStoreBlobBackend(fcfg);
    }

    if (uri.rfind("s3-local://", 0) == 0) {
        ObjectStoreConfig scfg;
        scfg.local_sim_dir = uri.substr(11);
        return CreateObjectStoreBackend(scfg);
    }

    if (uri.rfind("s3://", 0) == 0 || uri.rfind("http://", 0) == 0) {
        std::string rest = (uri.rfind("s3://", 0) == 0) ? uri.substr(5) : uri.substr(7);
        auto slash = rest.find('/');
        if (slash == std::string::npos) {
            return Status::InvalidArgument("s3:// URI requires /bucket: " + uri);
        }
        ObjectStoreConfig scfg;
        scfg.endpoint = "http://" + rest.substr(0, slash);
        std::string path_part = rest.substr(slash + 1);
        auto slash2 = path_part.find('/');
        if (slash2 == std::string::npos) {
            scfg.bucket = path_part;
        } else {
            scfg.bucket = path_part.substr(0, slash2);
            scfg.key_prefix = path_part.substr(slash2 + 1);
        }
        scfg.access_key = opts.s3_access_key;
        scfg.secret_key = opts.s3_secret_key;
        return CreateObjectStoreBackend(scfg);
    }

    return Status::InvalidArgument("unsupported remote URI scheme: " + uri);
}

}  // namespace

// Lightweight embedded HTTP Admin & Prometheus /metrics endpoint per SDK Client.
struct Client::AdminServer {
    std::atomic<int> listen_fd{-1};
    std::uint16_t port = 0;
    std::string host;
    std::atomic<bool> running{false};
    std::thread th;
    Client* owner = nullptr;

    ~AdminServer() { Stop(); }

    Status Start(const std::string& listen_spec, Client* cli) {
        owner = cli;
        auto colon = listen_spec.rfind(':');
        if (colon == std::string::npos) {
            return Status::InvalidArgument("metrics_listen expected HOST:PORT, got " + listen_spec);
        }
        host = listen_spec.substr(0, colon);
        const std::uint16_t req_port = static_cast<std::uint16_t>(std::stoi(listen_spec.substr(colon + 1)));

        int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) return Status::IoError("failed to create metrics socket");
        int one = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

        struct sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(req_port);
        if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1 ||
            ::bind(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0 ||
            ::listen(fd, 32) != 0) {
            ::close(fd);
            return Status::IoError("failed to bind/listen metrics server on " + listen_spec);
        }

        socklen_t len = sizeof(addr);
        if (::getsockname(fd, reinterpret_cast<struct sockaddr*>(&addr), &len) == 0) {
            port = ntohs(addr.sin_port);
        }
        listen_fd.store(fd, std::memory_order_release);
        running.store(true, std::memory_order_release);
        th = std::thread([this] { Loop(); });
        return Status::Ok();
    }

    std::string Endpoint() const {
        return "http://" + host + ":" + std::to_string(port);
    }

    void Stop() {
        if (running.exchange(false, std::memory_order_acq_rel)) {
            if (th.joinable()) th.join();
        }
        const int fd = listen_fd.exchange(-1, std::memory_order_acq_rel);
        if (fd >= 0) ::close(fd);
    }

    void Loop() {
        const int fd = listen_fd.load(std::memory_order_acquire);
        while (running.load(std::memory_order_acquire)) {
            struct pollfd pfd{};
            pfd.fd = fd;
            pfd.events = POLLIN;
            if (::poll(&pfd, 1, 20) <= 0) continue;
            if (!running.load(std::memory_order_acquire)) break;

            struct sockaddr_in peer{};
            socklen_t len = sizeof(peer);
            int cfd = ::accept(fd, reinterpret_cast<struct sockaddr*>(&peer), &len);
            if (cfd < 0) continue;

            char req_buf[1024]{};
            const ssize_t n = ::recv(cfd, req_buf, sizeof(req_buf) - 1, 0);
            if (n > 0) {
                std::istringstream iss(std::string(req_buf, static_cast<std::size_t>(n)));
                std::string method, uri;
                iss >> method >> uri;

                std::string body;
                std::string ctype = "text/plain; charset=utf-8";
                int code = 200;
                if (uri == "/healthz") {
                    body = "ok\n";
                } else if (uri == "/metrics") {
                    body = owner->ExportPrometheus();
                } else if (uri == "/v1/resources") {
                    ctype = "application/json";
                    const auto& r = owner->Resources();
                    const auto st = owner->Stats();
                    std::ostringstream js;
                    js << "{"
                       << "\"node_id\":\"" << r.node_id << "\","
                       << "\"l1_memory_bytes\":" << r.l1_memory_bytes << ","
                       << "\"l1_used_bytes\":" << st.l1_used_bytes << ","
                       << "\"l1_pinned_bytes\":" << st.l1_pinned_bytes << ","
                       << "\"shm_memory_bytes\":" << r.shm_memory_bytes << ","
                       << "\"l2_disk_bytes\":" << r.l2_disk_bytes << ","
                       << "\"l3_backend\":\"" << r.l3_backend_name << "\","
                       << "\"p2p_endpoint\":\"" << r.p2p_listen_endpoint << "\","
                       << "\"p2p_transport\":\"" << r.p2p_transport_mode << "\","
                       << "\"rdma_enabled\":" << (r.rdma_enabled ? "true" : "false") << ","
                       << "\"l1_hits\":" << st.l1_hits << ","
                       << "\"l2_hits\":" << st.l2_hits << ","
                       << "\"l3_hits\":" << st.l3_hits << ","
                       << "\"peer_p2p_hits\":" << st.peer_p2p_hits
                       << "}\n";
                    body = js.str();
                } else {
                    code = 404;
                    body = "not found\n";
                }

                std::ostringstream resp;
                resp << "HTTP/1.1 " << code << (code == 200 ? " OK" : " Not Found") << "\r\n"
                     << "Content-Type: " << ctype << "\r\n"
                     << "Content-Length: " << body.size() << "\r\n"
                     << "Connection: close\r\n\r\n"
                     << body;
                const std::string wire = resp.str();
                (void)::send(cfd, wire.data(), wire.size(), 0);
            }
            ::close(cfd);
        }
    }
};

StatusOr<ClientOptions> ParseClientOptionsDsl(std::string_view dsl) {
    ClientOptions opts;
    std::string normalized(dsl);
    for (char& c : normalized) {
        if (c == ';') c = '\n';
    }
    std::istringstream iss(normalized);
    std::string line;
    while (std::getline(iss, line)) {
        std::string t = Trim(line);
        if (t.empty() || t.front() == '#') continue;
        auto eq = t.find('=');
        if (eq == std::string::npos) {
            return Status::InvalidArgument("invalid DSL entry (expected key=value): " + t);
        }
        std::string k = Trim(t.substr(0, eq));
        std::string v = Trim(t.substr(eq + 1));
        for (char& c : k) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

        if (k == "memory" || k == "ram" || k == "l1") opts.memory = v;
        else if (k == "disks" || k == "disk" || k == "nvme" || k == "l2") opts.disks = SplitCsv(v);
        else if (k == "disk_quota" || k == "nvme_quota") opts.disk_quota = v;
        else if (k == "shm") opts.shm = v;
        else if (k == "shm_quota") opts.shm_quota = v;
        else if (k == "remote" || k == "l3" || k == "backend") opts.remote = v;
        else if (k == "s3_access_key") opts.s3_access_key = v;
        else if (k == "s3_secret_key") opts.s3_secret_key = v;
        else if (k == "master") opts.master = v;
        else if (k == "p2p_bind_host" || k == "p2p_host") opts.p2p_bind_host = v;
        else if (k == "p2p_bind_port" || k == "p2p_port") {
            opts.p2p_bind_port = static_cast<std::uint16_t>(std::stoi(v));
        } else if (k == "transport" || k == "p2p_transport") opts.transport = v;
        else if (k == "rdma_device") opts.rdma_device = v;
        else if (k == "metrics_listen" || k == "metrics") opts.metrics_listen = v;
        else if (k == "compression") opts.compression = v;
        else if (k == "write_policy") opts.write_policy = v;
        else if (k == "direct_io") opts.direct_io = (v == "1" || v == "true" || v == "on" || v == "yes");
        else if (k == "node_id") opts.node_id = v;
        else return Status::InvalidArgument("unknown ClientOptions key: " + k);
    }
    return opts;
}

Client::Client(std::unique_ptr<KVCacheEngine> engine, ResolvedResources resources)
    : engine_(std::move(engine)), resources_(std::move(resources)) {}

Client::~Client() {
    if (admin_srv_) admin_srv_->Stop();
}

StatusOr<std::unique_ptr<Client>> Client::Open(const ClientOptions& opts) {
    const auto host = internal::DetectHostResources();
    EngineConfig ecfg;
    ecfg.node_id = opts.node_id.empty() ? internal::DefaultAutoNodeId() : opts.node_id;

    auto l1_bytes_or = internal::ParseByteQuotaSpec(opts.memory, host.total_ram_bytes, 0.25);
    if (!l1_bytes_or.ok()) return l1_bytes_or.status();
    ecfg.l1.max_bytes = std::max<std::size_t>(l1_bytes_or.value(), 64ULL * 1024ULL);

    std::size_t resolved_shm_bytes = 0;
    if (!opts.shm.empty()) {
        ecfg.l1.shm_name = (opts.shm == "auto") ? "kvcache_default_host_shm" : opts.shm;
        auto shm_or = internal::ParseByteQuotaSpec(opts.shm_quota, host.total_ram_bytes, 0.10);
        if (!shm_or.ok()) return shm_or.status();
        ecfg.l1.shm_max_bytes = std::max<std::size_t>(shm_or.value(), 1024ULL * 1024ULL);
        resolved_shm_bytes = ecfg.l1.shm_max_bytes;
    }

    std::size_t resolved_l2_bytes = 0;
    if (!opts.disks.empty()) {
        std::uint64_t sum_avail = 0;
        for (const auto& d : opts.disks) {
            auto sp_or = internal::DetectDiskSpace(d);
            if (!sp_or.ok()) return sp_or.status();
            sum_avail += sp_or.value().available_bytes;
        }
        auto l2_or = internal::ParseByteQuotaSpec(opts.disk_quota, sum_avail, 0.50);
        if (!l2_or.ok()) return l2_or.status();
        if (l2_or.value() > 0) {
            ecfg.l2.engine = NvmeEngineType::kLogSegment;
            ecfg.l2.dir_paths = opts.disks;
            ecfg.l2.max_bytes = std::max<std::size_t>(l2_or.value(), opts.disks.size() * 512ULL * 1024ULL);
            const std::size_t per_disk = ecfg.l2.max_bytes / opts.disks.size();
            ecfg.l2.segment_bytes = std::clamp<std::size_t>(
                per_disk / 4, 256ULL * 1024ULL, 64ULL * 1024ULL * 1024ULL);
            ecfg.l2.use_direct_io = opts.direct_io;
            resolved_l2_bytes = ecfg.l2.max_bytes;
        }
    }

    std::string comp = Trim(opts.compression);
    if (comp == "lz" || comp == "lz_fast") ecfg.l2_l3_compression = CompressionType::kLzFast;
    else if (comp == "int8" || comp == "int8_quant") ecfg.l2_l3_compression = CompressionType::kInt8Quant;
    else if (comp == "fp8" || comp == "fp8_e4m3") ecfg.l2_l3_compression = CompressionType::kFp8E4M3;
    else if (comp == "int4" || comp == "int4_asym" || comp == "kivi_int4") {
        ecfg.l2_l3_compression = CompressionType::kAsymInt4;
    } else if (comp.empty() || comp == "none") ecfg.l2_l3_compression = CompressionType::kNone;
    else return Status::InvalidArgument("unknown compression option: " + comp);

    std::string wp = Trim(opts.write_policy);
    if (wp.empty() || wp == "async") ecfg.write_policy = WritePolicy::kAsyncWriteBehind;
    else if (wp == "spill") ecfg.write_policy = WritePolicy::kEvictionSpill;
    else if (wp == "sync") ecfg.write_policy = WritePolicy::kSyncWriteThrough;
    else return Status::InvalidArgument("unknown write_policy: " + wp);

    auto l3_or = BuildRemoteBackendFromUri(opts);
    if (!l3_or.ok()) return l3_or.status();
    auto l3 = std::move(l3_or).value();

    std::shared_ptr<IClusterDirectory> dir = nullptr;
    std::shared_ptr<IP2PTransport> p2p = nullptr;
    std::string transport_mode = "disabled";
    std::string tr = Trim(opts.transport);
    for (char& c : tr) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

    if (!Trim(opts.master).empty()) {
        auto dir_or = CreateHttpClusterDirectory(opts.master);
        if (!dir_or.ok()) return dir_or.status();
        dir = std::move(dir_or).value();
    }

    const bool want_p2p = (dir != nullptr) || (opts.p2p_bind_port > 0) ||
                          (tr == "rdma") || (tr == "tcp");
    if (want_p2p) {
        const std::string bind_host = opts.p2p_bind_host.empty() ? "127.0.0.1" : opts.p2p_bind_host;
        std::string hw_dev;
        const bool has_hw_rdma = ProbeHardwareRdmaAvailable(&hw_dev);
        if (tr == "rdma" || ((tr.empty() || tr == "auto") && has_hw_rdma)) {
            RdmaTransportOptions ropts;
            ropts.bind_host = bind_host;
            ropts.bind_port = opts.p2p_bind_port;
            ropts.preferred_device = opts.rdma_device;
            ropts.enable_soft_rdma_fallback = true;
            auto rdma_or = CreateRdmaP2PTransport(ropts);
            if (!rdma_or.ok()) return rdma_or.status();
            p2p = std::move(rdma_or).value();
            transport_mode = has_hw_rdma ? ("rdma-ibverbs:" + hw_dev) : "rdma-soft-verbs";
        } else if (tr.empty() || tr == "auto" || tr == "tcp") {
            auto p2p_or = CreateTcpP2PTransport(bind_host, opts.p2p_bind_port);
            if (!p2p_or.ok()) return p2p_or.status();
            p2p = std::move(p2p_or).value();
            transport_mode = "tcp";
        } else {
            return Status::InvalidArgument("unknown P2P transport option: " + opts.transport);
        }
    }

    ResolvedResources res;
    res.node_id = ecfg.node_id;
    res.l1_memory_bytes = ecfg.l1.max_bytes;
    res.shm_memory_bytes = resolved_shm_bytes;
    res.l2_disk_bytes = resolved_l2_bytes;
    res.l2_disk_paths = ecfg.l2.dir_paths;
    res.l3_backend_name = l3 ? l3->Name() : "none";
    res.p2p_listen_endpoint = p2p ? p2p->ListenEndpoint() : "";
    res.p2p_transport_mode = transport_mode;
    res.rdma_enabled = p2p && p2p->SupportsRdma();
    res.master_endpoint = opts.master;

    auto eng_or = KVCacheEngine::Create(ecfg, std::move(l3), std::move(dir), std::move(p2p));
    if (!eng_or.ok()) return eng_or.status();

    const auto init_stats = eng_or.value()->Stats();
    res.l2_direct_io = init_stats.l2_direct_io_active;
    res.l2_io_uring = init_stats.l2_io_uring_active;

    auto client = std::unique_ptr<Client>(new Client(std::move(eng_or).value(), std::move(res)));
    if (!Trim(opts.metrics_listen).empty()) {
        auto srv = std::make_unique<AdminServer>();
        Status s = srv->Start(Trim(opts.metrics_listen), client.get());
        if (!s.ok()) return s;
        client->resources_.metrics_listen_endpoint = srv->Endpoint();
        client->admin_srv_ = std::move(srv);
    }
    return client;
}

StatusOr<std::unique_ptr<Client>> Client::Open(std::string_view dsl) {
    auto opts_or = ParseClientOptionsDsl(dsl);
    if (!opts_or.ok()) return opts_or.status();
    return Open(opts_or.value());
}

StatusOr<std::unique_ptr<Client>> Client::OpenFromEnv() {
    if (const char* full = std::getenv("KVCACHE_CONFIG"); full && full[0] != '\0') {
        return Open(std::string_view(full));
    }
    ClientOptions opts;
    if (const char* v = std::getenv("KVCACHE_MEMORY"); v && v[0]) opts.memory = v;
    if (const char* v = std::getenv("KVCACHE_DISKS"); v && v[0]) opts.disks = SplitCsv(v);
    if (const char* v = std::getenv("KVCACHE_DISK_QUOTA"); v && v[0]) opts.disk_quota = v;
    if (const char* v = std::getenv("KVCACHE_SHM"); v && v[0]) opts.shm = v;
    if (const char* v = std::getenv("KVCACHE_REMOTE"); v && v[0]) opts.remote = v;
    if (const char* v = std::getenv("KVCACHE_MASTER"); v && v[0]) opts.master = v;
    if (const char* v = std::getenv("KVCACHE_TRANSPORT"); v && v[0]) opts.transport = v;
    if (const char* v = std::getenv("KVCACHE_RDMA_DEVICE"); v && v[0]) opts.rdma_device = v;
    if (const char* v = std::getenv("KVCACHE_METRICS_LISTEN"); v && v[0]) opts.metrics_listen = v;
    if (const char* v = std::getenv("KVCACHE_COMPRESSION"); v && v[0]) opts.compression = v;
    if (const char* v = std::getenv("KVCACHE_WRITE_POLICY"); v && v[0]) opts.write_policy = v;
    if (const char* v = std::getenv("KVCACHE_NODE_ID"); v && v[0]) opts.node_id = v;
    return Open(opts);
}

StatusOr<std::unique_ptr<Client>> Client::OpenFromFile(const std::string& file_path) {
    std::ifstream ifs(file_path);
    if (!ifs.is_open()) {
        return Status::IoError("failed to open kvcache config file: " + file_path);
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return Open(std::string_view(ss.str()));
}

Status Client::Put(std::string_view key, const void* data, std::size_t len) {
    if (!data || len == 0) return Status::InvalidArgument("Put data is empty");
    auto buf_or = engine_->AllocateBuffer(len);
    if (!buf_or.ok()) return buf_or.status();
    BufferHandle buf = std::move(buf_or).value();
    std::memcpy(buf.data(), data, len);
    return engine_->Put(HashStringToBlockKey(key), std::move(buf));
}

Status Client::Put(std::string_view key, std::span<const std::byte> data) {
    return Put(key, data.data(), data.size());
}

Status Client::PutStr(std::string_view key, std::string_view value) {
    return Put(key, value.data(), value.size());
}

Status Client::BatchPutStr(std::span<const std::pair<std::string_view, std::string_view>> kvs) {
    std::vector<PutItem> items;
    items.reserve(kvs.size());
    for (const auto& [k, v] : kvs) {
        if (v.empty()) return Status::InvalidArgument("BatchPutStr value is empty");
        auto buf_or = engine_->AllocateBuffer(v.size());
        if (!buf_or.ok()) return buf_or.status();
        BufferHandle buf = std::move(buf_or).value();
        std::memcpy(buf.data(), v.data(), v.size());
        items.push_back({HashStringToBlockKey(k), std::move(buf), {}});
    }
    return engine_->BatchPut(items);
}

Status Client::PutPrefixSegmentStr(
    std::span<const std::pair<std::string_view, std::string_view>> kvs) {
    if (kvs.empty()) return Status::Ok();
    std::vector<BlockKey> keys;
    std::vector<BufferHandle> bufs;
    keys.reserve(kvs.size());
    bufs.reserve(kvs.size());
    for (const auto& [k, v] : kvs) {
        if (v.empty()) return Status::InvalidArgument("PutPrefixSegmentStr value is empty");
        auto buf_or = engine_->AllocateBuffer(v.size());
        if (!buf_or.ok()) return buf_or.status();
        BufferHandle buf = std::move(buf_or).value();
        std::memcpy(buf.data(), v.data(), v.size());
        keys.push_back(HashStringToBlockKey(k));
        bufs.push_back(std::move(buf));
    }
    return engine_->PutPrefixSegment(keys, bufs);
}

std::vector<StatusOr<std::string>> Client::GetPrefixSegmentStr(
    std::span<const std::string_view> keys) {
    std::vector<BlockKey> bks;
    bks.reserve(keys.size());
    for (auto sv : keys) bks.push_back(HashStringToBlockKey(sv));

    auto res = engine_->GetPrefixSegment(bks);
    std::vector<StatusOr<std::string>> out;
    out.reserve(res.size());
    for (auto& r : res) {
        if (!r.status.ok()) {
            out.emplace_back(r.status);
        } else {
            out.emplace_back(std::string(
                reinterpret_cast<const char*>(r.buffer.data()), r.buffer.size()));
        }
    }
    return out;
}

StatusOr<BufferHandle> Client::GetZeroCopy(std::string_view key, Tier* out_tier) {
    auto res = engine_->Get(HashStringToBlockKey(key));
    if (out_tier) *out_tier = res.source_tier;
    if (!res.status.ok()) return res.status;
    return std::move(res.buffer);
}

StatusOr<std::vector<std::byte>> Client::Get(std::string_view key, Tier* out_tier) {
    auto zc = GetZeroCopy(key, out_tier);
    if (!zc.ok()) return zc.status();
    const auto& buf = zc.value();
    return std::vector<std::byte>(buf.data(), buf.data() + buf.size());
}

StatusOr<std::string> Client::GetStr(std::string_view key, Tier* out_tier) {
    auto zc = GetZeroCopy(key, out_tier);
    if (!zc.ok()) return zc.status();
    const auto& buf = zc.value();
    return std::string(reinterpret_cast<const char*>(buf.data()), buf.size());
}

std::vector<StatusOr<std::string>> Client::BatchGetStr(std::span<const std::string_view> keys) {
    std::vector<BlockKey> bks;
    bks.reserve(keys.size());
    for (auto sv : keys) bks.push_back(HashStringToBlockKey(sv));

    auto res = engine_->BatchGet(bks);
    std::vector<StatusOr<std::string>> out;
    out.reserve(res.size());
    for (auto& r : res) {
        if (!r.status.ok()) {
            out.emplace_back(r.status);
        } else {
            out.emplace_back(std::string(
                reinterpret_cast<const char*>(r.buffer.data()), r.buffer.size()));
        }
    }
    return out;
}

std::future<std::vector<StatusOr<std::string>>> Client::BatchGetAsyncStr(
    std::vector<std::string> keys) {
    std::vector<BlockKey> bks;
    bks.reserve(keys.size());
    for (const auto& k : keys) bks.push_back(HashStringToBlockKey(k));

    auto eng_fut = engine_->BatchGetAsync(std::move(bks));
    return std::async(std::launch::deferred, [fut = std::move(eng_fut)]() mutable {
        auto res = fut.get();
        std::vector<StatusOr<std::string>> out;
        out.reserve(res.size());
        for (auto& r : res) {
            if (!r.status.ok()) {
                out.emplace_back(r.status);
            } else {
                out.emplace_back(std::string(
                    reinterpret_cast<const char*>(r.buffer.data()), r.buffer.size()));
            }
        }
        return out;
    });
}

Status Client::PutRagChunk(std::string_view namespace_id,
                           std::string_view model_id,
                           std::string_view kv_layout_sig,
                           std::span<const std::int32_t> chunk_tokens,
                           std::span<const std::byte> kv_payload,
                           std::uint16_t layer_group_id) {
    if (chunk_tokens.empty() || kv_payload.empty()) {
        return Status::InvalidArgument("PutRagChunk requires non-empty tokens and payload");
    }
    auto buf_or = engine_->AllocateBuffer(kv_payload.size());
    if (!buf_or.ok()) return buf_or.status();
    BufferHandle buf = std::move(buf_or).value();
    std::memcpy(buf.data(), kv_payload.data(), kv_payload.size());

    ChunkKeyParams cp{namespace_id, model_id, kv_layout_sig, layer_group_id, chunk_tokens};
    return engine_->Put(ComputeChunkBlockKey(cp), std::move(buf));
}

std::vector<StatusOr<std::vector<std::byte>>> Client::BatchGetRagChunks(
    std::string_view namespace_id,
    std::string_view model_id,
    std::string_view kv_layout_sig,
    std::span<const std::span<const std::int32_t>> chunks_tokens,
    std::uint16_t layer_group_id) {
    std::vector<BlockKey> keys;
    keys.reserve(chunks_tokens.size());
    for (const auto& toks : chunks_tokens) {
        ChunkKeyParams cp{namespace_id, model_id, kv_layout_sig, layer_group_id, toks};
        keys.push_back(ComputeChunkBlockKey(cp));
    }

    auto res = engine_->BatchGet(keys);
    std::vector<StatusOr<std::vector<std::byte>>> out;
    out.reserve(res.size());
    for (auto& r : res) {
        if (!r.status.ok()) {
            out.emplace_back(r.status);
        } else {
            out.emplace_back(std::vector<std::byte>(
                r.buffer.data(), r.buffer.data() + r.buffer.size()));
        }
    }
    return out;
}

Status Client::PutHybridCheckpointStr(
    std::string_view prefix_tail_key,
    std::string_view recurrent_state,
    std::span<const std::pair<std::string_view, std::string_view>> window_kvs,
    std::string_view state_tag) {
    if (recurrent_state.empty()) {
        return Status::InvalidArgument("PutHybridCheckpointStr recurrent_state cannot be empty");
    }
    auto st_buf_or = engine_->AllocateBuffer(recurrent_state.size());
    if (!st_buf_or.ok()) return st_buf_or.status();
    BufferHandle st_buf = std::move(st_buf_or).value();
    std::memcpy(st_buf.data(), recurrent_state.data(), recurrent_state.size());

    std::vector<PutItem> kv_items;
    kv_items.reserve(window_kvs.size());
    for (const auto& [k, v] : window_kvs) {
        if (v.empty()) return Status::InvalidArgument("window KV value cannot be empty");
        auto b_or = engine_->AllocateBuffer(v.size());
        if (!b_or.ok()) return b_or.status();
        BufferHandle b = std::move(b_or).value();
        std::memcpy(b.data(), v.data(), v.size());
        kv_items.push_back(PutItem{HashStringToBlockKey(k), std::move(b), {}});
    }

    return engine_->PutHybridCheckpoint(
        HashStringToBlockKey(prefix_tail_key), std::move(st_buf), kv_items, state_tag);
}

StatusOr<HybridClientRestore> Client::RestoreHybridCheckpointStr(
    std::span<const std::string_view> prefix_keys,
    std::size_t swa_window_blocks,
    std::string_view state_tag) {
    std::vector<BlockKey> bks;
    bks.reserve(prefix_keys.size());
    for (auto sv : prefix_keys) bks.push_back(HashStringToBlockKey(sv));

    auto r_or = engine_->RestoreHybridCheckpoint(bks, swa_window_blocks, state_tag);
    if (!r_or.ok()) return r_or.status();
    const auto& r = r_or.value();

    HybridClientRestore out;
    out.matched_prefix_blocks = r.matched_prefix_blocks;
    out.window_start_block = r.window_start_block;
    if (r.matched_prefix_blocks > 0 && r.recurrent_state.status.ok()) {
        out.recurrent_state.assign(
            reinterpret_cast<const char*>(r.recurrent_state.buffer.data()),
            r.recurrent_state.buffer.size());
        out.window_kv_blocks.reserve(r.window_kv_blocks.size());
        for (const auto& kb : r.window_kv_blocks) {
            out.window_kv_blocks.emplace_back(
                reinterpret_cast<const char*>(kb.buffer.data()), kb.buffer.size());
        }
    }
    return out;
}

StatusOr<std::size_t> Client::GetInto(std::string_view key, void* dst, std::size_t dst_cap,
                                      Tier* out_tier) {
    if (!dst) return Status::InvalidArgument("dst pointer is null");
    auto zc = GetZeroCopy(key, out_tier);
    if (!zc.ok()) return zc.status();
    const auto& buf = zc.value();
    if (dst_cap < buf.size()) {
        return Status::ResourceExhausted("dst buffer smaller than cached payload");
    }
    std::memcpy(dst, buf.data(), buf.size());
    return buf.size();
}

bool Client::Exists(std::string_view key) {
    const BlockKey bk = HashStringToBlockKey(key);
    auto m = engine_->MatchPrefix({&bk, 1});
    return m.ok() && m.value().matched_blocks == 1;
}

std::size_t Client::MatchPrefix(std::span<const std::string_view> prefix_keys) {
    std::vector<BlockKey> bks;
    bks.reserve(prefix_keys.size());
    for (auto sv : prefix_keys) bks.push_back(HashStringToBlockKey(sv));
    auto m = engine_->MatchPrefix(bks);
    return m.ok() ? m.value().matched_blocks : 0;
}

bool Client::Pin(std::string_view key) {
    return engine_->Pin(HashStringToBlockKey(key));
}

bool Client::Unpin(std::string_view key) {
    return engine_->Unpin(HashStringToBlockKey(key));
}

bool Client::IsPinned(std::string_view key) const {
    return engine_->IsPinned(HashStringToBlockKey(key));
}

Status Client::ResizeMemory(std::string_view new_memory_quota) {
    const auto host = internal::DetectHostResources();
    auto bytes_or = internal::ParseByteQuotaSpec(new_memory_quota, host.total_ram_bytes, 0.25);
    if (!bytes_or.ok()) return bytes_or.status();
    const std::size_t b = std::max<std::size_t>(bytes_or.value(), 64ULL * 1024ULL);
    engine_->ResizeL1(b);
    resources_.l1_memory_bytes = b;
    return Status::Ok();
}

void Client::SetLoadFactor(double load_factor) {
    engine_->SetLoadFactor(load_factor);
}

void Client::EvictL1(std::string_view key) {
    engine_->EvictL1(HashStringToBlockKey(key));
}

StatusOr<std::size_t> Client::ExportPack(std::span<const std::string_view> keys,
                                         const std::string& pack_file_path) {
    std::vector<BlockKey> bks;
    bks.reserve(keys.size());
    for (auto sv : keys) bks.push_back(HashStringToBlockKey(sv));

    auto results = engine_->BatchGet(bks);
    std::vector<std::pair<BlockKey, BufferHandle>> found;
    found.reserve(results.size());
    for (std::size_t i = 0; i < results.size(); ++i) {
        if (results[i].status.ok() && !results[i].buffer.empty()) {
            found.emplace_back(bks[i], std::move(results[i].buffer));
        }
    }

    const std::string tmp_path = pack_file_path + ".tmp";
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return Status::IoError("failed to open pack file for writing: " + tmp_path);
        }
        PackFileHeader fhdr{};
        fhdr.num_entries = found.size();
        ofs.write(reinterpret_cast<const char*>(&fhdr), sizeof(fhdr));

        for (const auto& [k, buf] : found) {
            PackEntryHeader ehdr{};
            std::memcpy(ehdr.key, k.bytes.data(), 32);
            ehdr.payload_len = buf.size();
            ehdr.crc32c = internal::Crc32c(buf.data(), buf.size());
            ofs.write(reinterpret_cast<const char*>(&ehdr), sizeof(ehdr));
            ofs.write(reinterpret_cast<const char*>(buf.data()),
                      static_cast<std::streamsize>(buf.size()));
        }
        if (!ofs) {
            std::error_code ec;
            std::filesystem::remove(tmp_path, ec);
            return Status::IoError("failed writing warmup pack file");
        }
    }

    std::error_code ec;
    std::filesystem::rename(tmp_path, pack_file_path, ec);
    if (ec) {
        std::filesystem::remove(tmp_path, ec);
        return Status::IoError("failed atomic rename of warmup pack file");
    }
    return found.size();
}

StatusOr<std::size_t> Client::WarmupFromPack(const std::string& pack_file_path,
                                             bool pin_in_l1) {
    std::ifstream ifs(pack_file_path, std::ios::binary);
    if (!ifs.is_open()) {
        return Status::IoError("failed to open warmup pack file: " + pack_file_path);
    }

    PackFileHeader fhdr{};
    ifs.read(reinterpret_cast<char*>(&fhdr), sizeof(fhdr));
    if (!ifs || fhdr.magic != kWarmupPackMagic || fhdr.version != kWarmupPackVersion) {
        return Status::Corrupted("invalid warmup pack file header");
    }

    std::vector<PutItem> batch;
    batch.reserve(static_cast<std::size_t>(fhdr.num_entries));

    for (std::uint64_t i = 0; i < fhdr.num_entries; ++i) {
        PackEntryHeader ehdr{};
        ifs.read(reinterpret_cast<char*>(&ehdr), sizeof(ehdr));
        if (!ifs || ehdr.payload_len == 0) {
            return Status::Corrupted("truncated warmup pack entry header");
        }
        auto buf_or = engine_->AllocateBuffer(static_cast<std::size_t>(ehdr.payload_len));
        if (!buf_or.ok()) return buf_or.status();
        BufferHandle buf = std::move(buf_or).value();

        ifs.read(reinterpret_cast<char*>(buf.data()),
                 static_cast<std::streamsize>(ehdr.payload_len));
        if (!ifs) {
            return Status::Corrupted("truncated warmup pack entry payload");
        }
        if (internal::Crc32c(buf.data(), buf.size()) != ehdr.crc32c) {
            return Status::Corrupted("CRC32C mismatch in warmup pack entry");
        }

        BlockKey k;
        std::memcpy(k.bytes.data(), ehdr.key, 32);
        batch.push_back({k, std::move(buf), PutOptions{0, 0}});
    }

    Status s = engine_->BatchPut(batch);
    if (!s.ok()) return s;

    if (pin_in_l1) {
        for (const auto& item : batch) {
            (void)engine_->Pin(item.key);
        }
    }
    return batch.size();
}

Status Client::PushToPeer(const std::string& peer_endpoint,
                          std::string_view key,
                          const void* data,
                          std::size_t len) {
    if (!data || len == 0) return Status::InvalidArgument("PushToPeer data is empty");
    auto buf_or = engine_->AllocateBuffer(len);
    if (!buf_or.ok()) return buf_or.status();
    BufferHandle buf = std::move(buf_or).value();
    std::memcpy(buf.data(), data, len);
    return engine_->PushToPeer(peer_endpoint, HashStringToBlockKey(key), buf);
}

Status Client::PushStrToPeer(const std::string& peer_endpoint,
                             std::string_view key,
                             std::string_view value) {
    return PushToPeer(peer_endpoint, key, value.data(), value.size());
}

Status Client::BatchPushStrToPeer(
    const std::string& peer_endpoint,
    std::span<const std::pair<std::string_view, std::string_view>> kvs) {
    std::vector<PushBlockItem> items;
    items.reserve(kvs.size());
    for (const auto& [k, v] : kvs) {
        if (v.empty()) return Status::InvalidArgument("BatchPushStrToPeer value is empty");
        auto buf_or = engine_->AllocateBuffer(v.size());
        if (!buf_or.ok()) return buf_or.status();
        BufferHandle buf = std::move(buf_or).value();
        std::memcpy(buf.data(), v.data(), v.size());
        items.push_back({HashStringToBlockKey(k), std::move(buf)});
    }
    return engine_->BatchPushToPeer(peer_endpoint, items);
}

StatusOr<TransferTargetDescriptor> Client::PrepareReceiveTarget(std::size_t capacity_bytes) {
    return engine_->PrepareReceiveTarget(capacity_bytes);
}

Status Client::ReleaseReceiveTarget(std::uint64_t target_id) {
    return engine_->ReleaseReceiveTarget(target_id);
}

Status Client::WriteToPeerTarget(const TransferTargetDescriptor& target,
                                 std::size_t remote_offset,
                                 const void* data,
                                 std::size_t len,
                                 std::string_view commit_key) {
    if (!data || len == 0) return Status::InvalidArgument("WriteToPeerTarget data is empty");
    auto buf_or = engine_->AllocateBuffer(len);
    if (!buf_or.ok()) return buf_or.status();
    BufferHandle buf = std::move(buf_or).value();
    std::memcpy(buf.data(), data, len);
    std::optional<BlockKey> ck = std::nullopt;
    if (!commit_key.empty()) ck = HashStringToBlockKey(commit_key);
    return engine_->WriteToPeerTarget(target, remote_offset, buf, ck);
}

Status Client::Flush(std::uint32_t timeout_ms) {
    return engine_->Flush(timeout_ms);
}

EngineStats Client::Stats() const {
    return engine_->Stats();
}

std::string Client::ExportPrometheus() const {
    return engine_->ExportPrometheus();
}

}  // namespace kvcache
