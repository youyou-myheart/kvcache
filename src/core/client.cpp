#include "kvcache/client.hpp"
#include "common/system_info.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

namespace kvcache {
namespace {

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
            // fstore:///local/sim/path
            fcfg.local_sim_dir = rest;
        } else {
            // fstore://master:port/space_name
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
        // s3://host:port/bucket[/prefix]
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
        } else if (k == "compression") opts.compression = v;
        else if (k == "write_policy") opts.write_policy = v;
        else if (k == "node_id") opts.node_id = v;
        else return Status::InvalidArgument("unknown ClientOptions key: " + k);
    }
    return opts;
}

Client::Client(std::unique_ptr<KVCacheEngine> engine, ResolvedResources resources)
    : engine_(std::move(engine)), resources_(std::move(resources)) {}

Client::~Client() = default;

StatusOr<std::unique_ptr<Client>> Client::Open(const ClientOptions& opts) {
    const auto host = internal::DetectHostResources();
    EngineConfig ecfg;
    ecfg.node_id = opts.node_id.empty() ? internal::DefaultAutoNodeId() : opts.node_id;

    // 1. Auto-resolve L1 host RAM quota.
    auto l1_bytes_or = internal::ParseByteQuotaSpec(opts.memory, host.total_ram_bytes, 0.25);
    if (!l1_bytes_or.ok()) return l1_bytes_or.status();
    ecfg.l1.max_bytes = std::max<std::size_t>(l1_bytes_or.value(), 64ULL * 1024ULL);

    // Optional SHM shared pool.
    std::size_t resolved_shm_bytes = 0;
    if (!opts.shm.empty()) {
        ecfg.l1.shm_name = (opts.shm == "auto") ? "kvcache_default_host_shm" : opts.shm;
        auto shm_or = internal::ParseByteQuotaSpec(opts.shm_quota, host.total_ram_bytes, 0.10);
        if (!shm_or.ok()) return shm_or.status();
        ecfg.l1.shm_max_bytes = std::max<std::size_t>(shm_or.value(), 1024ULL * 1024ULL);
        resolved_shm_bytes = ecfg.l1.shm_max_bytes;
    }

    // 2. Auto-resolve L2 NVMe drives & statvfs free capacity!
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
            // Auto-derive segment_bytes (~1/8th per-disk budget, clamped to [256KiB, 64MiB])
            const std::size_t per_disk = ecfg.l2.max_bytes / opts.disks.size();
            ecfg.l2.segment_bytes = std::clamp<std::size_t>(
                per_disk / 4, 256ULL * 1024ULL, 64ULL * 1024ULL * 1024ULL);
            resolved_l2_bytes = ecfg.l2.max_bytes;
        }
    }

    // 3. Compression & Write policy.
    std::string comp = Trim(opts.compression);
    if (comp == "lz" || comp == "lz_fast") ecfg.l2_l3_compression = CompressionType::kLzFast;
    else if (comp == "int8" || comp == "int8_quant") ecfg.l2_l3_compression = CompressionType::kInt8Quant;
    else if (comp.empty() || comp == "none") ecfg.l2_l3_compression = CompressionType::kNone;
    else return Status::InvalidArgument("unknown compression option: " + comp);

    std::string wp = Trim(opts.write_policy);
    if (wp.empty() || wp == "async") ecfg.write_policy = WritePolicy::kAsyncWriteBehind;
    else if (wp == "spill") ecfg.write_policy = WritePolicy::kEvictionSpill;
    else if (wp == "sync") ecfg.write_policy = WritePolicy::kSyncWriteThrough;
    else return Status::InvalidArgument("unknown write_policy: " + wp);

    // 4. Remote L3 Backend auto-assembly.
    auto l3_or = BuildRemoteBackendFromUri(opts);
    if (!l3_or.ok()) return l3_or.status();
    auto l3 = std::move(l3_or).value();

    // 5. Distributed Master + P2P auto-assembly.
    std::shared_ptr<IClusterDirectory> dir = nullptr;
    std::shared_ptr<IP2PTransport> p2p = nullptr;
    if (!Trim(opts.master).empty()) {
        auto dir_or = CreateHttpClusterDirectory(opts.master);
        if (!dir_or.ok()) return dir_or.status();
        dir = std::move(dir_or).value();

        auto p2p_or = CreateTcpP2PTransport(
            opts.p2p_bind_host.empty() ? "127.0.0.1" : opts.p2p_bind_host,
            opts.p2p_bind_port);
        if (!p2p_or.ok()) return p2p_or.status();
        p2p = std::move(p2p_or).value();
    }

    ResolvedResources res;
    res.node_id = ecfg.node_id;
    res.l1_memory_bytes = ecfg.l1.max_bytes;
    res.shm_memory_bytes = resolved_shm_bytes;
    res.l2_disk_bytes = resolved_l2_bytes;
    res.l2_disk_paths = ecfg.l2.dir_paths;
    res.l3_backend_name = l3 ? l3->Name() : "none";
    res.p2p_listen_endpoint = p2p ? p2p->ListenEndpoint() : "";
    res.master_endpoint = opts.master;

    auto eng_or = KVCacheEngine::Create(ecfg, std::move(l3), std::move(dir), std::move(p2p));
    if (!eng_or.ok()) return eng_or.status();

    return std::unique_ptr<Client>(new Client(std::move(eng_or).value(), std::move(res)));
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

void Client::EvictL1(std::string_view key) {
    engine_->EvictL1(HashStringToBlockKey(key));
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
