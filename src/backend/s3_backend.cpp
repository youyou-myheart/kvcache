#include "kvcache/backend.hpp"
#include "common/crc32c.hpp"
#include "common/sha256_hmac.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <netdb.h>
#include <sstream>
#include <sys/socket.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace kvcache {
namespace {

constexpr std::uint32_t kObjMagic = 0x4B564F42u;  // "KVOB"

struct ObjHeader {
    std::uint32_t magic = kObjMagic;
    std::uint32_t crc32c = 0;
    std::uint64_t payload_len = 0;
};

struct ParsedEndpoint {
    std::string host;
    std::uint16_t port = 80;
    std::string host_header;
};

bool ParseHttpEndpoint(const std::string& ep, ParsedEndpoint* out) {
    std::string rest = ep;
    if (rest.rfind("http://", 0) == 0) {
        rest = rest.substr(7);
    } else if (rest.rfind("https://", 0) == 0) {
        rest = rest.substr(8);
    }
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
        out->port = 80;
    }
    return !out->host.empty();
}

bool SendAll(int fd, const void* data, std::size_t len) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    std::size_t sent = 0;
    while (sent < len) {
        const ssize_t n = ::send(fd, p + sent, len - sent, 0);
        if (n <= 0) return false;
        sent += static_cast<std::size_t>(n);
    }
    return true;
}

struct HttpResponse {
    int status_code = 0;
    std::vector<std::byte> body;
};

// Minimal zero-dependency HTTP/1.1 + AWS SigV4 client for fos-gateway / S3 / MinIO.
StatusOr<HttpResponse> ExecuteHttpS3(
    const ParsedEndpoint& ep,
    const std::string& method,
    const std::string& uri_path,
    const std::string& region,
    const std::string& access_key,
    const std::string& secret_key,
    const std::string& range_header,
    std::span<const std::byte> body) {
    struct addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo* res = nullptr;
    const std::string port_str = std::to_string(ep.port);
    if (::getaddrinfo(ep.host.c_str(), port_str.c_str(), &hints, &res) != 0 || !res) {
        return Status::IoError("DNS resolution failed for S3 endpoint: " + ep.host);
    }

    int fd = -1;
    for (auto* p = res; p != nullptr; p = p->ai_next) {
        fd = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (fd < 0) continue;
        struct timeval tv{};
        tv.tv_sec = 5;
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        if (::connect(fd, p->ai_addr, p->ai_addrlen) == 0) break;
        ::close(fd);
        fd = -1;
    }
    ::freeaddrinfo(res);
    if (fd < 0) {
        return Status::IoError("failed to connect to S3 endpoint: " + ep.host_header);
    }

    // Build AWS SigV4 headers when credentials are provided.
    const std::string payload_hash =
        internal::Sha256Hex(std::string_view(
            reinterpret_cast<const char*>(body.data()), body.size()));

    std::time_t now = std::time(nullptr);
    std::tm utc{};
    gmtime_r(&now, &utc);
    char amz_date[32];
    char date_stamp[16];
    std::strftime(amz_date, sizeof(amz_date), "%Y%m%dT%H%M%SZ", &utc);
    std::strftime(date_stamp, sizeof(date_stamp), "%Y%m%d", &utc);

    std::ostringstream req;
    req << method << " " << uri_path << " HTTP/1.1\r\n"
        << "Host: " << ep.host_header << "\r\n"
        << "x-amz-content-sha256: " << payload_hash << "\r\n"
        << "x-amz-date: " << amz_date << "\r\n";

    if (!range_header.empty()) {
        req << "Range: " << range_header << "\r\n";
    }

    if (!access_key.empty() && !secret_key.empty()) {
        std::string canonical_headers =
            "host:" + ep.host_header + "\n" +
            "x-amz-content-sha256:" + payload_hash + "\n" +
            "x-amz-date:" + std::string(amz_date) + "\n";
        std::string signed_headers = "host;x-amz-content-sha256;x-amz-date";
        std::string canonical_req =
            method + "\n" + uri_path + "\n\n" +
            canonical_headers + "\n" + signed_headers + "\n" + payload_hash;
        std::string scope = std::string(date_stamp) + "/" + region + "/s3/aws4_request";
        std::string string_to_sign =
            "AWS4-HMAC-SHA256\n" + std::string(amz_date) + "\n" + scope + "\n" +
            internal::Sha256Hex(canonical_req);

        auto k_date = internal::HmacSha256("AWS4" + secret_key, date_stamp);
        auto k_region = internal::HmacSha256(
            std::string_view(reinterpret_cast<const char*>(k_date.data()), 32), region);
        auto k_service = internal::HmacSha256(
            std::string_view(reinterpret_cast<const char*>(k_region.data()), 32), "s3");
        auto k_signing = internal::HmacSha256(
            std::string_view(reinterpret_cast<const char*>(k_service.data()), 32), "aws4_request");
        auto sig = internal::HmacSha256(
            std::string_view(reinterpret_cast<const char*>(k_signing.data()), 32), string_to_sign);

        req << "Authorization: AWS4-HMAC-SHA256 Credential=" << access_key << "/" << scope
            << ", SignedHeaders=" << signed_headers
            << ", Signature=" << internal::BytesToHex(sig) << "\r\n";
    }

    req << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n";

    const std::string header_str = req.str();
    if (!SendAll(fd, header_str.data(), header_str.size()) ||
        (!body.empty() && !SendAll(fd, body.data(), body.size()))) {
        ::close(fd);
        return Status::IoError("failed sending HTTP request to S3 endpoint");
    }

    // Read full response until EOF (Connection: close).
    std::vector<std::byte> raw;
    std::byte chunk[8192];
    while (true) {
        const ssize_t n = ::recv(fd, chunk, sizeof(chunk), 0);
        if (n < 0) {
            ::close(fd);
            return Status::IoError("failed receiving HTTP response from S3 endpoint");
        }
        if (n == 0) break;
        raw.insert(raw.end(), chunk, chunk + n);
    }
    ::close(fd);

    const std::string_view raw_sv(reinterpret_cast<const char*>(raw.data()), raw.size());
    const std::size_t hdr_end = raw_sv.find("\r\n\r\n");
    if (hdr_end == std::string_view::npos) {
        return Status::IoError("malformed HTTP response from S3 endpoint");
    }

    // Parse "HTTP/1.1 200 OK"
    const std::size_t sp1 = raw_sv.find(' ');
    if (sp1 == std::string_view::npos || sp1 + 4 > hdr_end) {
        return Status::IoError("malformed HTTP status line");
    }
    HttpResponse resp;
    resp.status_code = std::stoi(std::string(raw_sv.substr(sp1 + 1, 3)));
    const std::size_t body_off = hdr_end + 4;
    if (body_off < raw.size() && method != "HEAD") {
        resp.body.assign(raw.begin() + static_cast<std::ptrdiff_t>(body_off), raw.end());
    }
    return resp;
}

// S3 / fos Object Storage backend supporting:
//   1. Real HTTP/1.1 + AWS SigV4 over sockets (Direct & Packed Range-Read modes)
//   2. Portable local_sim_dir mode when endpoint is empty
class ObjectStoreBackend final : public IStorageBackend {
public:
    explicit ObjectStoreBackend(ObjectStoreConfig cfg) : cfg_(std::move(cfg)) {}

    Status Init() {
        if (!cfg_.endpoint.empty()) {
            if (!ParseHttpEndpoint(cfg_.endpoint, &http_ep_)) {
                return Status::InvalidArgument("invalid ObjectStoreConfig endpoint: " + cfg_.endpoint);
            }
            use_http_ = true;
            return Status::Ok();
        }
        if (cfg_.local_sim_dir.empty()) {
            return Status::InvalidArgument(
                "ObjectStoreConfig requires either endpoint (HTTP/S3) or local_sim_dir");
        }
        std::error_code ec;
        std::filesystem::create_directories(BucketRoot(), ec);
        if (ec) {
            return Status::IoError("failed to create S3 sim bucket root: " + ec.message());
        }
        return Status::Ok();
    }

    std::string Name() const override { return use_http_ ? "object_store_http" : "object_store"; }

    BackendCapabilities Capabilities() const override {
        BackendCapabilities c;
        c.supports_batch_exists = true;
        c.supports_range_read = true;
        c.supports_zero_copy_iobuf = false;
        c.supports_ttl_gc = true;
        c.optimal_pack_bytes = cfg_.pack_target_bytes;
        return c;
    }

    StatusOr<std::vector<bool>> BatchExists(
        std::span<const BlockKey> keys, const IoContext&) override {
        std::vector<bool> res;
        res.reserve(keys.size());

        if (cfg_.packed_mode) {
            std::lock_guard<std::mutex> lock(pack_mu_);
            for (const auto& k : keys) {
                res.push_back(pack_index_.find(k) != pack_index_.end());
            }
            return res;
        }

        if (use_http_) {
            for (const auto& k : keys) {
                auto r = ExecuteHttpS3(http_ep_, "HEAD", ObjectUriFor(k), cfg_.region,
                                       cfg_.access_key, cfg_.secret_key, {}, {});
                if (!r.ok()) return r.status();
                res.push_back(r.value().status_code == 200);
            }
            return res;
        }

        std::error_code ec;
        for (const auto& k : keys) {
            res.push_back(std::filesystem::exists(ObjectPathFor(k), ec));
        }
        return res;
    }

    Status Get(const BlockKey& key, BufferHandle dst, std::size_t* out_len,
               const IoContext&) override {
        if (cfg_.packed_mode) {
            return GetPacked(key, dst, out_len);
        }
        if (use_http_) {
            return GetDirectHttp(key, dst, out_len);
        }
        return GetDirectLocal(key, dst, out_len);
    }

    // Coalesced HTTP Range BatchGet when packed_mode is enabled.
    std::vector<Status> BatchGet(
        std::span<const GetRequest> reqs, const IoContext& ctx) override {
        if (!cfg_.packed_mode) {
            return IStorageBackend::BatchGet(reqs, ctx);
        }

        std::vector<Status> statuses(reqs.size(), Status::NotFound("not found"));
        struct Item {
            std::size_t req_idx = 0;
            PackEntry loc;
        };
        std::unordered_map<std::string, std::vector<Item>> by_obj;
        {
            std::lock_guard<std::mutex> lock(pack_mu_);
            for (std::size_t i = 0; i < reqs.size(); ++i) {
                auto it = pack_index_.find(reqs[i].key);
                if (it != pack_index_.end()) {
                    by_obj[it->second.obj_uri].push_back({i, it->second});
                }
            }
        }

        for (auto& [obj_uri, items] : by_obj) {
            std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
                return a.loc.offset < b.loc.offset;
            });
            const std::uint64_t start = items.front().loc.offset;
            std::uint64_t end = start;
            for (const auto& it : items) {
                end = std::max(end, it.loc.offset + it.loc.length);
            }

            auto range_or = ReadObjectRange(obj_uri, start, static_cast<std::size_t>(end - start));
            if (!range_or.ok()) {
                for (const auto& it : items) statuses[it.req_idx] = range_or.status();
                continue;
            }
            const auto& bytes = range_or.value();
            for (const auto& it : items) {
                const auto& req = reqs[it.req_idx];
                BufferHandle dst = req.dst;
                const std::size_t rel = static_cast<std::size_t>(it.loc.offset - start);
                if (req.out_len) *req.out_len = it.loc.length;
                if (dst.size() < it.loc.length) {
                    statuses[it.req_idx] = Status::ResourceExhausted("dst too small");
                    continue;
                }
                if (rel + it.loc.length > bytes.size()) {
                    statuses[it.req_idx] = Status::Corrupted("range read truncated");
                    continue;
                }
                std::memcpy(dst.data(), bytes.data() + rel, it.loc.length);
                if (cfg_.verify_crc32c &&
                    internal::Crc32c(dst.data(), it.loc.length) != it.loc.crc32c) {
                    statuses[it.req_idx] = Status::Corrupted("packed object CRC32C mismatch");
                } else {
                    statuses[it.req_idx] = Status::Ok();
                }
            }
        }
        return statuses;
    }

    Status Put(const BlockKey& key, BufferHandle src, const PutOptions& opts,
               const IoContext& ctx) override {
        if (src.empty()) return Status::InvalidArgument("empty buffer");
        if (cfg_.packed_mode) {
            PutRequest r{key, src, opts};
            auto res = BatchPut({&r, 1}, ctx);
            return res[0];
        }
        if (use_http_) {
            return PutDirectHttp(key, src);
        }
        return PutDirectLocal(key, src);
    }

    std::vector<Status> BatchPut(
        std::span<const PutRequest> reqs, const IoContext& ctx) override {
        if (!cfg_.packed_mode) {
            return IStorageBackend::BatchPut(reqs, ctx);
        }

        // Pack all blocks in this batch into one S3 object for optimal QPS & Range Read!
        std::vector<std::byte> packed;
        struct PendingEntry {
            std::size_t idx = 0;
            BlockKey key;
            std::uint64_t offset = 0;
            std::size_t length = 0;
            std::uint32_t crc32c = 0;
        };
        std::vector<PendingEntry> entries;
        std::vector<Status> out(reqs.size(), Status::Ok());

        for (std::size_t i = 0; i < reqs.size(); ++i) {
            if (reqs[i].src.empty()) {
                out[i] = Status::InvalidArgument("empty buffer");
                continue;
            }
            const std::uint64_t off = packed.size();
            const std::uint32_t crc =
                cfg_.verify_crc32c ? internal::Crc32c(reqs[i].src.data(), reqs[i].src.size()) : 0;
            packed.insert(packed.end(), reqs[i].src.data(), reqs[i].src.data() + reqs[i].src.size());
            entries.push_back({i, reqs[i].key, off, reqs[i].src.size(), crc});
        }
        if (entries.empty()) return out;

        const std::uint64_t pack_id = pack_seq_.fetch_add(1, std::memory_order_relaxed);
        const std::string obj_uri = "/" + cfg_.bucket + "/" + cfg_.key_prefix +
                                    "/pack_" + std::to_string(pack_id) + ".kvpack";
        Status write_status = WriteRawObject(obj_uri, packed);
        if (!write_status.ok()) {
            for (const auto& e : entries) out[e.idx] = write_status;
            return out;
        }

        std::lock_guard<std::mutex> lock(pack_mu_);
        for (const auto& e : entries) {
            pack_index_[e.key] = PackEntry{obj_uri, e.offset, e.length, e.crc32c};
        }
        (void)ctx;
        return out;
    }

    Status Delete(const BlockKey& key, const IoContext&) override {
        if (cfg_.packed_mode) {
            std::lock_guard<std::mutex> lock(pack_mu_);
            pack_index_.erase(key);
            return Status::Ok();
        }
        if (use_http_) {
            auto r = ExecuteHttpS3(http_ep_, "DELETE", ObjectUriFor(key), cfg_.region,
                                   cfg_.access_key, cfg_.secret_key, {}, {});
            if (!r.ok()) return r.status();
            return Status::Ok();
        }
        std::error_code ec;
        std::filesystem::remove(ObjectPathFor(key), ec);
        return Status::Ok();
    }

private:
    struct PackEntry {
        std::string obj_uri;
        std::uint64_t offset = 0;
        std::size_t length = 0;
        std::uint32_t crc32c = 0;
    };

    std::filesystem::path BucketRoot() const {
        return std::filesystem::path(cfg_.local_sim_dir) / cfg_.bucket / cfg_.key_prefix;
    }

    std::filesystem::path ObjectPathFor(const BlockKey& key) const {
        const std::string hex = key.ToHex();
        return BucketRoot() / hex.substr(0, 2) / hex.substr(2, 2) / (hex + ".kvobj");
    }

    std::string ObjectUriFor(const BlockKey& key) const {
        const std::string hex = key.ToHex();
        return "/" + cfg_.bucket + "/" + cfg_.key_prefix + "/" +
               hex.substr(0, 2) + "/" + hex.substr(2, 2) + "/" + hex + ".kvobj";
    }

    Status WriteRawObject(const std::string& obj_uri, std::span<const std::byte> data) {
        if (use_http_) {
            auto r = ExecuteHttpS3(http_ep_, "PUT", obj_uri, cfg_.region,
                                   cfg_.access_key, cfg_.secret_key, {}, data);
            if (!r.ok()) return r.status();
            if (r.value().status_code < 200 || r.value().status_code >= 300) {
                return Status::IoError("S3 PUT returned HTTP " + std::to_string(r.value().status_code));
            }
            return Status::Ok();
        }
        auto p = std::filesystem::path(cfg_.local_sim_dir) / obj_uri.substr(1);
        std::error_code ec;
        std::filesystem::create_directories(p.parent_path(), ec);
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) return Status::IoError("failed writing local pack object");
        ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
        return ofs ? Status::Ok() : Status::IoError("failed flushing local pack object");
    }

    StatusOr<std::vector<std::byte>> ReadObjectRange(
        const std::string& obj_uri, std::uint64_t offset, std::size_t len) {
        if (use_http_) {
            const std::string range =
                "bytes=" + std::to_string(offset) + "-" + std::to_string(offset + len - 1);
            auto r = ExecuteHttpS3(http_ep_, "GET", obj_uri, cfg_.region,
                                   cfg_.access_key, cfg_.secret_key, range, {});
            if (!r.ok()) return r.status();
            if (r.value().status_code == 404) return Status::NotFound("S3 object not found");
            if (r.value().status_code != 200 && r.value().status_code != 206) {
                return Status::IoError("S3 range GET returned HTTP " + std::to_string(r.value().status_code));
            }
            return std::move(r.value().body);
        }
        auto p = std::filesystem::path(cfg_.local_sim_dir) / obj_uri.substr(1);
        std::ifstream ifs(p, std::ios::binary);
        if (!ifs.is_open()) return Status::NotFound("local pack object not found");
        ifs.seekg(static_cast<std::streamoff>(offset));
        std::vector<std::byte> buf(len);
        ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(len));
        if (!ifs) return Status::Corrupted("local pack range read truncated");
        return buf;
    }

    Status GetPacked(const BlockKey& key, BufferHandle dst, std::size_t* out_len) {
        PackEntry e;
        {
            std::lock_guard<std::mutex> lock(pack_mu_);
            auto it = pack_index_.find(key);
            if (it == pack_index_.end()) return Status::NotFound("key not in packed S3 index");
            e = it->second;
        }
        if (out_len) *out_len = e.length;
        if (dst.size() < e.length) return Status::ResourceExhausted("dst too small");
        auto bytes_or = ReadObjectRange(e.obj_uri, e.offset, e.length);
        if (!bytes_or.ok()) return bytes_or.status();
        const auto& bytes = bytes_or.value();
        if (bytes.size() < e.length) return Status::Corrupted("packed range truncated");
        std::memcpy(dst.data(), bytes.data(), e.length);
        if (cfg_.verify_crc32c && internal::Crc32c(dst.data(), e.length) != e.crc32c) {
            return Status::Corrupted("packed object CRC32C mismatch");
        }
        return Status::Ok();
    }

    Status PutDirectHttp(const BlockKey& key, const BufferHandle& src) {
        ObjHeader hdr{};
        hdr.magic = kObjMagic;
        hdr.crc32c = cfg_.verify_crc32c ? internal::Crc32c(src.data(), src.size()) : 0;
        hdr.payload_len = src.size();

        std::vector<std::byte> wire(sizeof(hdr) + src.size());
        std::memcpy(wire.data(), &hdr, sizeof(hdr));
        std::memcpy(wire.data() + sizeof(hdr), src.data(), src.size());

        auto r = ExecuteHttpS3(http_ep_, "PUT", ObjectUriFor(key), cfg_.region,
                               cfg_.access_key, cfg_.secret_key, {}, wire);
        if (!r.ok()) return r.status();
        if (r.value().status_code < 200 || r.value().status_code >= 300) {
            return Status::IoError("S3 PUT returned HTTP " + std::to_string(r.value().status_code));
        }
        return Status::Ok();
    }

    Status GetDirectHttp(const BlockKey& key, BufferHandle dst, std::size_t* out_len) {
        auto r = ExecuteHttpS3(http_ep_, "GET", ObjectUriFor(key), cfg_.region,
                               cfg_.access_key, cfg_.secret_key, {}, {});
        if (!r.ok()) return r.status();
        if (r.value().status_code == 404) return Status::NotFound("S3 object not found");
        if (r.value().status_code != 200) {
            return Status::IoError("S3 GET returned HTTP " + std::to_string(r.value().status_code));
        }
        const auto& body = r.value().body;
        if (body.size() < sizeof(ObjHeader)) return Status::Corrupted("S3 object header truncated");
        ObjHeader hdr{};
        std::memcpy(&hdr, body.data(), sizeof(hdr));
        if (hdr.magic != kObjMagic || body.size() != sizeof(hdr) + hdr.payload_len) {
            return Status::Corrupted("S3 object header/length mismatch");
        }
        if (out_len) *out_len = hdr.payload_len;
        if (dst.size() < hdr.payload_len) return Status::ResourceExhausted("dst too small");
        std::memcpy(dst.data(), body.data() + sizeof(hdr), hdr.payload_len);
        if (cfg_.verify_crc32c && internal::Crc32c(dst.data(), hdr.payload_len) != hdr.crc32c) {
            return Status::Corrupted("S3 object CRC32C mismatch");
        }
        return Status::Ok();
    }

    Status PutDirectLocal(const BlockKey& key, const BufferHandle& src) {
        const auto final_path = ObjectPathFor(key);
        std::error_code ec;
        if (std::filesystem::exists(final_path, ec)) return Status::Ok();
        std::filesystem::create_directories(final_path.parent_path(), ec);
        if (ec) return Status::IoError("failed creating object prefix dir: " + ec.message());

        static std::atomic<std::uint64_t> global_tmp_seq{1};
        const std::uint64_t seq = global_tmp_seq.fetch_add(1, std::memory_order_relaxed);
        const auto tmp_path = final_path.string() + ".part." +
                              std::to_string(::getpid()) + "." + std::to_string(seq);

        ObjHeader hdr{};
        hdr.magic = kObjMagic;
        hdr.crc32c = cfg_.verify_crc32c ? internal::Crc32c(src.data(), src.size()) : 0;
        hdr.payload_len = src.size();

        {
            std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
            if (!ofs.is_open()) return Status::IoError("failed opening temp object file");
            ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
            ofs.write(reinterpret_cast<const char*>(src.data()), static_cast<std::streamsize>(src.size()));
            if (!ofs) {
                std::filesystem::remove(tmp_path, ec);
                return Status::IoError("failed writing object file");
            }
        }
        std::filesystem::rename(tmp_path, final_path, ec);
        if (ec) {
            std::filesystem::remove(tmp_path, ec);
            return Status::IoError("failed atomic rename for object put");
        }
        return Status::Ok();
    }

    Status GetDirectLocal(const BlockKey& key, BufferHandle dst, std::size_t* out_len) {
        std::ifstream ifs(ObjectPathFor(key), std::ios::binary);
        if (!ifs.is_open()) return Status::NotFound("object not found");
        ObjHeader hdr{};
        ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!ifs || hdr.magic != kObjMagic || hdr.payload_len == 0) {
            return Status::Corrupted("object header corrupted");
        }
        if (out_len) *out_len = hdr.payload_len;
        if (dst.size() < hdr.payload_len) return Status::ResourceExhausted("dst too small");
        ifs.read(reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(hdr.payload_len));
        if (!ifs) return Status::Corrupted("object body truncated");
        if (cfg_.verify_crc32c && internal::Crc32c(dst.data(), hdr.payload_len) != hdr.crc32c) {
            return Status::Corrupted("object CRC32C mismatch");
        }
        return Status::Ok();
    }

    ObjectStoreConfig cfg_;
    bool use_http_ = false;
    ParsedEndpoint http_ep_;
    std::atomic<std::uint64_t> tmp_seq_{1};
    std::atomic<std::uint64_t> pack_seq_{1};
    mutable std::mutex pack_mu_;
    std::unordered_map<BlockKey, PackEntry, BlockKeyHash> pack_index_;
};

}  // namespace

StatusOr<std::shared_ptr<IStorageBackend>> CreateObjectStoreBackend(const ObjectStoreConfig& cfg) {
    auto b = std::make_shared<ObjectStoreBackend>(cfg);
    Status s = b->Init();
    if (!s.ok()) return s;
    return std::shared_ptr<IStorageBackend>(std::move(b));
}

}  // namespace kvcache
