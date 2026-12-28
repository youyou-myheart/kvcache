#include "kvcache/backend.hpp"
#include "kvcache/codec.hpp"
#include "kvcache/distributed.hpp"
#include "kvcache/kvcache.hpp"
#include "kvcache/kvcache_c.h"
#include "kvcache/metrics.hpp"
#include "kvcache/transfer.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <netinet/in.h>
#include <poll.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

using namespace kvcache;

namespace {

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::cerr << "V2 CHECK FAILED at " << __FILE__ << ":" << __LINE__    \
                      << " -> " << #cond << "\n";                                \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

struct TempDir {
    std::filesystem::path path;
    explicit TempDir(const std::string& name) {
        path = std::filesystem::temp_directory_path() /
               ("kvcache_v2_" + name + "_" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

// Minimal in-process HTTP S3/fos mock server validating SigV4 + PUT/GET/HEAD/DELETE/Range.
class LoopbackS3Server {
public:
    std::atomic<int> sigv4_seen{0};
    std::atomic<int> range_gets{0};

    LoopbackS3Server() {
        listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        CHECK(listen_fd_ >= 0);
        int one = 1;
        ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        struct sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = 0;
        ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        CHECK(::bind(listen_fd_, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) == 0);
        CHECK(::listen(listen_fd_, 32) == 0);
        socklen_t len = sizeof(addr);
        CHECK(::getsockname(listen_fd_, reinterpret_cast<struct sockaddr*>(&addr), &len) == 0);
        port_ = ntohs(addr.sin_port);
        running_.store(true);
        th_ = std::thread([this] { ServeLoop(); });
    }

    ~LoopbackS3Server() {
        running_.store(false);
        ::shutdown(listen_fd_, SHUT_RDWR);
        if (th_.joinable()) th_.join();
        ::close(listen_fd_);
    }

    std::string Endpoint() const { return "http://127.0.0.1:" + std::to_string(port_); }

private:
    void ServeLoop() {
        while (running_.load()) {
            struct pollfd pfd{};
            pfd.fd = listen_fd_;
            pfd.events = POLLIN;
            if (::poll(&pfd, 1, 20) <= 0) continue;
            if (!running_.load()) break;
            struct sockaddr_in peer{};
            socklen_t len = sizeof(peer);
            int fd = ::accept(listen_fd_, reinterpret_cast<struct sockaddr*>(&peer), &len);
            if (fd < 0) break;
            Handle(fd);
            ::close(fd);
        }
    }

    void Handle(int fd) {
        std::string req;
        char buf[4096];
        std::size_t hdr_end = std::string::npos;
        std::size_t content_len = 0;
        while (true) {
            const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            req.append(buf, static_cast<std::size_t>(n));
            if (hdr_end == std::string::npos) {
                hdr_end = req.find("\r\n\r\n");
                if (hdr_end != std::string::npos) {
                    const std::string hdrs = req.substr(0, hdr_end);
                    auto pos = hdrs.find("Content-Length:");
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

        const std::string hdrs = req.substr(0, hdr_end);
        const std::string body = req.substr(hdr_end + 4, content_len);
        std::istringstream iss(hdrs);
        std::string method, uri, ver;
        iss >> method >> uri >> ver;

        if (hdrs.find("Authorization: AWS4-HMAC-SHA256") != std::string::npos) {
            sigv4_seen.fetch_add(1);
        }

        std::string range_val;
        auto rpos = hdrs.find("Range: bytes=");
        if (rpos != std::string::npos) {
            auto rend = hdrs.find("\r\n", rpos);
            range_val = hdrs.substr(rpos + 13, rend - (rpos + 13));
        }

        std::ostringstream resp;
        std::lock_guard<std::mutex> lock(mu_);
        if (method == "PUT") {
            objects_[uri] = body;
            resp << "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        } else if (method == "HEAD") {
            if (objects_.count(uri)) {
                resp << "HTTP/1.1 200 OK\r\nContent-Length: " << objects_[uri].size()
                     << "\r\nConnection: close\r\n\r\n";
            } else {
                resp << "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            }
        } else if (method == "GET") {
            auto it = objects_.find(uri);
            if (it == objects_.end()) {
                resp << "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            } else if (!range_val.empty()) {
                range_gets.fetch_add(1);
                auto dash = range_val.find('-');
                const std::size_t s = std::stoull(range_val.substr(0, dash));
                const std::size_t e = std::stoull(range_val.substr(dash + 1));
                const std::string slice = it->second.substr(s, e - s + 1);
                resp << "HTTP/1.1 206 Partial Content\r\nContent-Length: " << slice.size()
                     << "\r\nConnection: close\r\n\r\n" << slice;
            } else {
                resp << "HTTP/1.1 200 OK\r\nContent-Length: " << it->second.size()
                     << "\r\nConnection: close\r\n\r\n" << it->second;
            }
        } else if (method == "DELETE") {
            objects_.erase(uri);
            resp << "HTTP/1.1 204 No Content\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        }
        const std::string out = resp.str();
        (void)::send(fd, out.data(), out.size(), 0);
    }

    int listen_fd_ = -1;
    std::uint16_t port_ = 0;
    std::atomic<bool> running_{false};
    std::thread th_;
    std::mutex mu_;
    std::unordered_map<std::string, std::string> objects_;
};

// 0. True Multi-Process fork() SHM L1 Acceptance Test (bidirectional parent <-> child).
void TestMultiProcessForkShmL1() {
    const std::string shm_name =
        "fork_shm_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());

    EngineConfig cfg;
    cfg.l1.max_bytes = 4 * 1024 * 1024;
    cfg.l1.shm_name = shm_name;
    cfg.l1.shm_max_bytes = 2 * 1024 * 1024;
    cfg.l1.shm_slot_bytes = 64 * 1024;

    std::vector<BlockKey> parent_keys;
    for (int i = 0; i < 4; ++i) {
        parent_keys.push_back(HashStringToBlockKey("fork_parent_blk_" + std::to_string(i)));
    }
    const BlockKey child_reply_key = HashStringToBlockKey("fork_child_reply_blk");

    {
        auto parent_eng = KVCacheEngine::Create(cfg).value();
        for (int i = 0; i < 4; ++i) {
            auto buf = parent_eng->AllocateBuffer(32 * 1024).value();
            std::memset(buf.data(), static_cast<int>(0x20 + i), 32 * 1024);
            CHECK(parent_eng->Put(parent_keys[i], buf).ok());
        }
    }

    const pid_t pid = ::fork();
    CHECK(pid >= 0);
    if (pid == 0) {
        // Child process: attach to the same SHM pool with completely empty private L1.
        auto child_eng = KVCacheEngine::Create(cfg).value();
        auto m = child_eng->MatchPrefix(parent_keys);
        if (!m.ok() || m.value().matched_blocks != 4) _exit(10);
        for (Tier t : m.value().block_tiers) {
            if (t != Tier::kShmL1) _exit(11);
        }
        for (int i = 0; i < 4; ++i) {
            auto r = child_eng->Get(parent_keys[i]);
            if (!r.status.ok() || r.source_tier != Tier::kShmL1 || r.buffer.size() != 32 * 1024) {
                _exit(12);
            }
            if (static_cast<std::uint8_t>(r.buffer.data()[0]) != static_cast<std::uint8_t>(0x20 + i) ||
                static_cast<std::uint8_t>(r.buffer.data()[32 * 1024 - 1]) != static_cast<std::uint8_t>(0x20 + i)) {
                _exit(13);
            }
        }
        // Write a reply block from child back into SHM for parent to verify.
        auto reply = child_eng->AllocateBuffer(16 * 1024).value();
        std::memset(reply.data(), 0xCC, 16 * 1024);
        if (!child_eng->Put(child_reply_key, reply).ok()) _exit(14);
        _exit(0);
    }

    int status = 0;
    CHECK(::waitpid(pid, &status, 0) == pid);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);

    // Parent re-opens and reads child's block from SHM L1.
    {
        auto parent_verify = KVCacheEngine::Create(cfg).value();
        auto r = parent_verify->Get(child_reply_key);
        CHECK(r.status.ok() && r.source_tier == Tier::kShmL1 && r.buffer.size() == 16 * 1024);
        CHECK(static_cast<std::uint8_t>(r.buffer.data()[0]) == 0xCC);
    }
    std::cout << "[PASS] TestMultiProcessForkShmL1\n";
}

// 1. Real HTTP + AWS SigV4 S3/fos backend (Direct + Packed Coalesced Range Read).
void TestHttpSigV4S3AndPackedRangeRead() {
    LoopbackS3Server srv;

    // Direct mode over HTTP + SigV4
    ObjectStoreConfig scfg;
    scfg.endpoint = srv.Endpoint();
    scfg.bucket = "fos-kv";
    scfg.key_prefix = "v2";
    scfg.access_key = "AKIA_TEST";
    scfg.secret_key = "SECRET_TEST";
    scfg.packed_mode = false;

    auto direct_b = CreateObjectStoreBackend(scfg).value();
    EngineConfig ecfg;
    ecfg.l1.max_bytes = 4 * 1024 * 1024;
    ecfg.write_policy = WritePolicy::kSyncWriteThrough;
    auto eng = KVCacheEngine::Create(ecfg, direct_b).value();

    BlockKey k1 = HashStringToBlockKey("http_s3_direct_1");
    auto buf = eng->AllocateBuffer(8192).value();
    std::memset(buf.data(), 0x3C, 8192);
    CHECK(eng->Put(k1, buf).ok());
    eng->ClearL1();

    auto m = eng->MatchPrefix({&k1, 1});
    CHECK(m.ok() && m.value().matched_blocks == 1 && m.value().block_tiers[0] == Tier::kL3Backend);
    auto r = eng->Get(k1);
    CHECK(r.status.ok() && r.source_tier == Tier::kL3Backend && r.buffer.size() == 8192);
    CHECK(static_cast<std::uint8_t>(r.buffer.data()[100]) == 0x3C);
    CHECK(srv.sigv4_seen.load() >= 3);

    // Packed mode over HTTP + Coalesced Range Read (HTTP 206)
    scfg.packed_mode = true;
    auto packed_b = CreateObjectStoreBackend(scfg).value();
    std::vector<BlockKey> pkeys;
    std::vector<PutRequest> preqs;
    std::vector<BufferHandle> pbufs;
    for (int i = 0; i < 4; ++i) {
        pkeys.push_back(HashStringToBlockKey("http_pack_" + std::to_string(i)));
        auto b = eng->AllocateBuffer(4096).value();
        std::memset(b.data(), static_cast<int>(0x40 + i), 4096);
        pbufs.push_back(b);
        preqs.push_back({pkeys.back(), b, {}});
    }
    auto pstats = packed_b->BatchPut(preqs);
    for (const auto& s : pstats) CHECK(s.ok());

    std::vector<GetRequest> greqs;
    std::vector<BufferHandle> gbufs;
    std::vector<std::size_t> glens(4, 0);
    for (int i = 0; i < 4; ++i) {
        gbufs.push_back(eng->AllocateBuffer(4096).value());
        greqs.push_back({pkeys[i], gbufs.back(), &glens[i]});
    }
    auto gstats = packed_b->BatchGet(greqs);
    for (int i = 0; i < 4; ++i) {
        CHECK(gstats[i].ok() && glens[i] == 4096);
        CHECK(static_cast<std::uint8_t>(gbufs[i].data()[0]) == static_cast<std::uint8_t>(0x40 + i));
    }
    CHECK(srv.range_gets.load() == 1);  // All 4 blocks coalesced into 1 HTTP Range GET!
    std::cout << "[PASS] TestHttpSigV4S3AndPackedRangeRead\n";
}

// 2. PagedAttention Gather/Scatter Transfer Engine.
void TestPagedTransferGatherScatter() {
    EngineConfig cfg;
    cfg.l1.max_bytes = 4 * 1024 * 1024;
    auto eng = KVCacheEngine::Create(cfg).value();
    PagedTransferEngine xfer(/*use_cuda_stream=*/false);

    // 4 scattered physical KV pages
    std::vector<std::vector<std::uint8_t>> src_pages(4, std::vector<std::uint8_t>(4096));
    std::vector<PageSlice> src_slices;
    for (int i = 0; i < 4; ++i) {
        std::fill(src_pages[i].begin(), src_pages[i].end(), static_cast<std::uint8_t>(10 + i));
        src_slices.push_back({src_pages[i].data(), 512, 2048});
    }

    auto contig = eng->AllocateBuffer(4 * 2048).value();
    CHECK(xfer.GatherToBuffer(src_slices, contig).ok());
    CHECK(xfer.Synchronize().ok());

    std::vector<std::vector<std::uint8_t>> dst_pages(4, std::vector<std::uint8_t>(4096, 0));
    std::vector<PageSlice> dst_slices;
    for (int i = 0; i < 4; ++i) {
        dst_slices.push_back({dst_pages[i].data(), 1024, 2048});
    }
    CHECK(xfer.ScatterFromBuffer(contig, dst_slices).ok());

    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 2048; ++j) {
            CHECK(dst_pages[i][1024 + j] == static_cast<std::uint8_t>(10 + i));
        }
    }
    auto st = xfer.Stats();
    CHECK(st.gather_ops == 1 && st.scatter_ops == 1 && st.bytes_transferred == 16384);
    std::cout << "[PASS] TestPagedTransferGatherScatter\n";
}

// 3. Multi-Disk Striped L2 NVMe + Hot-Block Re-insertion on Reclaim.
void TestMultiDiskNvmeAndHotReinsertion() {
    TempDir d1("nvme_disk0");
    TempDir d2("nvme_disk1");

    EngineConfig cfg;
    cfg.l1.max_bytes = 4 * 1024 * 1024;
    cfg.l2.engine = NvmeEngineType::kLogSegment;
    cfg.l2.dir_paths = {d1.path.string(), d2.path.string()};
    cfg.l2.segment_bytes = 256 * 1024;
    cfg.l2.max_bytes = 1024 * 1024;  // 512 KiB (2 segments) per disk
    cfg.l2.reinsertion_min_hits = 2;
    cfg.write_policy = WritePolicy::kSyncWriteThrough;

    auto eng = KVCacheEngine::Create(cfg).value();

    // Put a hot block and access it twice from L2 so hits >= 2.
    BlockKey hot = HashStringToBlockKey("nvme_super_hot_prompt");
    auto hot_buf = eng->AllocateBuffer(64 * 1024).value();
    std::memset(hot_buf.data(), 0xAA, 64 * 1024);
    CHECK(eng->Put(hot, hot_buf).ok());
    eng->ClearL1();
    CHECK(eng->Get(hot).source_tier == Tier::kL2Nvme);
    eng->ClearL1();
    CHECK(eng->Get(hot).source_tier == Tier::kL2Nvme);

    // Flood 20 cold blocks (64 KiB each = 1.28 MiB) to force segment ring reclaim across both disks.
    for (int i = 0; i < 20; ++i) {
        BlockKey ck = HashStringToBlockKey("cold_nvme_" + std::to_string(i));
        auto b = eng->AllocateBuffer(64 * 1024).value();
        std::memset(b.data(), static_cast<int>(i), 64 * 1024);
        CHECK(eng->Put(ck, b).ok());
    }

    auto st = eng->Stats();
    CHECK(st.l2_reclaims >= 1);
    CHECK(st.l2_reinsertions >= 1);

    // Hot block survived segment reclaim via automatic re-insertion!
    eng->ClearL1();
    auto r = eng->Get(hot);
    CHECK(r.status.ok() && r.source_tier == Tier::kL2Nvme);
    CHECK(static_cast<std::uint8_t>(r.buffer.data()[0]) == 0xAA);
    std::cout << "[PASS] TestMultiDiskNvmeAndHotReinsertion\n";
}

// 4. Same-Host Multi-Process POSIX Shared Memory (SHM) L1 Sharing.
void TestSameHostShmL1Sharing() {
    const std::string shm_name =
        "test_shm_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());

    EngineConfig cfg;
    cfg.l1.max_bytes = 4 * 1024 * 1024;
    cfg.l1.shm_name = shm_name;
    cfg.l1.shm_max_bytes = 2 * 1024 * 1024;
    cfg.l1.shm_slot_bytes = 64 * 1024;

    auto worker1 = KVCacheEngine::Create(cfg).value();
    auto worker2 = KVCacheEngine::Create(cfg).value();

    BlockKey k = HashStringToBlockKey("shared_system_prompt_8gpu");
    auto buf = worker1->AllocateBuffer(16 * 1024).value();
    std::memset(buf.data(), 0x7E, 16 * 1024);
    CHECK(worker1->Put(k, buf).ok());

    // Worker 2 has empty private L1, no L2, no L3 -> hits Tier::kShmL1 directly!
    auto m = worker2->MatchPrefix({&k, 1});
    CHECK(m.ok() && m.value().matched_blocks == 1 && m.value().block_tiers[0] == Tier::kShmL1);

    auto r = worker2->Get(k);
    CHECK(r.status.ok() && r.source_tier == Tier::kShmL1);
    CHECK(r.buffer.size() == 16 * 1024 && static_cast<std::uint8_t>(r.buffer.data()[0]) == 0x7E);
    CHECK(worker2->Stats().shm_hits == 1);
    std::cout << "[PASS] TestSameHostShmL1Sharing\n";
}

// 5. Cross-Node Distributed DRAM Pool + Real TCP P2P L1-to-L1 Fetch.
void TestCrossNodeP2PTransfer() {
    auto dir = CreateInMemoryClusterDirectory();
    auto p2p_a = CreateTcpP2PTransport("127.0.0.1", 0).value();
    auto p2p_b = CreateTcpP2PTransport("127.0.0.1", 0).value();

    EngineConfig cfg_a;
    cfg_a.node_id = "prefill-node-a";
    cfg_a.l1.max_bytes = 4 * 1024 * 1024;
    auto node_a = KVCacheEngine::Create(cfg_a, nullptr, dir, p2p_a).value();

    EngineConfig cfg_b;
    cfg_b.node_id = "decode-node-b";
    cfg_b.l1.max_bytes = 4 * 1024 * 1024;
    auto node_b = KVCacheEngine::Create(cfg_b, nullptr, dir, p2p_b).value();

    BlockKey k = HashStringToBlockKey("prefill_to_decode_p2p_block");
    auto buf = node_a->AllocateBuffer(32 * 1024).value();
    for (std::size_t i = 0; i < 32 * 1024; ++i) {
        buf.data()[i] = static_cast<std::byte>((i * 13 + 5) & 0xFF);
    }
    CHECK(node_a->Put(k, buf).ok());

    // Decode Node B has NO L2/L3, only ClusterDirectory + P2P transport!
    auto m = node_b->MatchPrefix({&k, 1});
    CHECK(m.ok() && m.value().matched_blocks == 1 && m.value().block_tiers[0] == Tier::kPeerL1);

    auto r = node_b->Get(k);
    CHECK(r.status.ok() && r.source_tier == Tier::kPeerL1 && r.buffer.size() == 32 * 1024);
    for (std::size_t i = 0; i < 32 * 1024; ++i) {
        CHECK(r.buffer.data()[i] == static_cast<std::byte>((i * 13 + 5) & 0xFF));
    }
    CHECK(node_b->Stats().peer_p2p_hits == 1);
    std::cout << "[PASS] TestCrossNodeP2PTransfer\n";
}

// 6. KV Compression (LZ-Fast + INT8 Quantization) & TP-Agnostic Resharding (TP8 -> TP4).
void TestKvCompressionAndTpReshard() {
    // A. LZ-Fast lossless compression integrated transparently into L3.
    auto l3 = CreateMemoryBackend(8 * 1024 * 1024);
    EngineConfig cfg;
    cfg.l1.max_bytes = 4 * 1024 * 1024;
    cfg.write_policy = WritePolicy::kSyncWriteThrough;
    cfg.l2_l3_compression = CompressionType::kLzFast;
    auto eng = KVCacheEngine::Create(cfg, l3).value();

    BlockKey k = HashStringToBlockKey("compressible_kv");
    auto buf = eng->AllocateBuffer(32 * 1024).value();
    // Sparse / repetitive pattern typical of padded attention blocks
    std::memset(buf.data(), 0x00, 32 * 1024);
    std::memset(buf.data() + 1024, 0x55, 2048);
    CHECK(eng->Put(k, buf).ok());
    CHECK(eng->Stats().compressed_bytes_saved > 20 * 1024);

    eng->ClearL1();
    auto r = eng->Get(k);
    CHECK(r.status.ok() && r.source_tier == Tier::kL3Backend && r.buffer.size() == 32 * 1024);
    CHECK(static_cast<std::uint8_t>(r.buffer.data()[0]) == 0x00);
    CHECK(static_cast<std::uint8_t>(r.buffer.data()[1500]) == 0x55);

    // B. INT8 Per-Group Symmetric Quantization (~3.5x compression, low error).
    std::vector<float> orig_f(1024);
    for (std::size_t i = 0; i < orig_f.size(); ++i) {
        orig_f[i] = std::sin(static_cast<float>(i) * 0.05f) * 2.5f;
    }
    std::span<const std::byte> fspan(reinterpret_cast<const std::byte*>(orig_f.data()),
                                     orig_f.size() * sizeof(float));
    auto enc = KvCodec::Compress(fspan, CompressionType::kInt8Quant, 64).value();
    CHECK(enc.size() < fspan.size() / 3);  // > 3x compression ratio!
    auto dec = KvCodec::Decompress(enc).value();
    CHECK(dec.size() == fspan.size());
    const auto* rec_f = reinterpret_cast<const float*>(dec.data());
    for (std::size_t i = 0; i < orig_f.size(); ++i) {
        CHECK(std::fabs(rec_f[i] - orig_f[i]) < 0.05f);
    }

    // C. TP-Agnostic Head Resharding: TP=8 Prefill -> TP=4 Decode!
    KvTensorLayout layout;
    layout.num_tokens = 4;
    layout.total_kv_heads = 8;
    layout.head_dim = 4;
    layout.elem_bytes = 2;  // 8 bytes per head

    // Build 8 source shards (each has 1 head per token = 4 tokens * 8 bytes = 32 bytes).
    std::vector<std::vector<std::byte>> src_storage(8, std::vector<std::byte>(32));
    std::vector<std::span<const std::byte>> src_spans;
    for (int r_id = 0; r_id < 8; ++r_id) {
        for (int tok = 0; tok < 4; ++tok) {
            std::uint8_t val = static_cast<std::uint8_t>(tok * 10 + r_id);
            std::memset(src_storage[r_id].data() + tok * 8, val, 8);
        }
        src_spans.push_back(src_storage[r_id]);
    }

    // Reshard into TP=4, rank=1 -> should contain heads {2, 3} for every token!
    auto dst_rank1 = TpLayoutConverter::Reshard(src_spans, 8, layout, 4, 1).value();
    CHECK(dst_rank1.size() == 4 * 2 * 8);
    for (int tok = 0; tok < 4; ++tok) {
        // Head 2
        CHECK(static_cast<std::uint8_t>(dst_rank1[tok * 16 + 0]) == static_cast<std::uint8_t>(tok * 10 + 2));
        // Head 3
        CHECK(static_cast<std::uint8_t>(dst_rank1[tok * 16 + 8]) == static_cast<std::uint8_t>(tok * 10 + 3));
    }
    std::cout << "[PASS] TestKvCompressionAndTpReshard\n";
}

// 7. Prometheus Metrics Export + Cache-Aware PrefixAffinityRouter + Zero-Copy C ABI.
void TestPrometheusRouterAndZeroCopyCApi() {
    PrefixAffinityRouter router(/*load_penalty_weight=*/4.0);
    router.UpdateNodeProfile({"node-0", "10.0.0.1:8000", 0.2});
    router.UpdateNodeProfile({"node-1", "10.0.0.2:8000", 0.3});

    std::vector<BlockKey> prompt;
    for (int i = 0; i < 6; ++i) prompt.push_back(HashStringToBlockKey("route_blk_" + std::to_string(i)));

    // node-1 has 5 prefix blocks in L1; node-0 has only 1.
    router.ReportNodePrefixCached("node-0", prompt[0], Tier::kL1Memory);
    for (int i = 0; i < 5; ++i) {
        router.ReportNodePrefixCached("node-1", prompt[i], Tier::kL1Memory);
    }

    auto dec = router.Route(prompt);
    CHECK(dec.ok());
    CHECK(dec.value().node_id == "node-1");
    CHECK(dec.value().estimated_prefix_hits == 5);

    // Zero-copy C ABI + Prometheus text export
    kvcache_c_config_t cfg;
    kvcache_c_default_config(&cfg);
    cfg.l1_max_bytes = 4 * 1024 * 1024;
    kvcache_engine_t* eng = nullptr;
    CHECK(kvcache_c_create(&cfg, &eng) == 0);

    kvcache_buffer_t* wbuf = nullptr;
    CHECK(kvcache_c_alloc_buffer(eng, 4096, &wbuf) == 0);
    CHECK(kvcache_c_buffer_size(wbuf) == 4096);
    std::memset(kvcache_c_buffer_data(wbuf), 0xAB, 4096);

    uint8_t k[32]{};
    k[0] = 7;
    CHECK(kvcache_c_put_buffer(eng, k, wbuf) == 0);
    kvcache_c_release_buffer(wbuf);

    kvcache_buffer_t* rbuf = nullptr;
    int tier = 0;
    CHECK(kvcache_c_get_buffer(eng, k, &rbuf, &tier) == 0);
    CHECK(tier == 1 && kvcache_c_buffer_size(rbuf) == 4096);
    CHECK(static_cast<const uint8_t*>(kvcache_c_buffer_data(rbuf))[123] == 0xAB);
    kvcache_c_release_buffer(rbuf);

    char prom[8192]{};
    const size_t n = kvcache_c_export_prometheus(eng, prom, sizeof(prom));
    CHECK(n > 100);
    const std::string prom_str(prom, n);
    CHECK(prom_str.find("kvcache_hits_total") != std::string::npos);
    CHECK(prom_str.find("kvcache_read_p99_microseconds") != std::string::npos);

    kvcache_c_destroy(eng);
    std::cout << "[PASS] TestPrometheusRouterAndZeroCopyCApi\n";
}

// 8. FStoreBlob Time-Bucketed Chunk TTL GC (verifies frozen chunk physical cleanup).
void TestFStoreBlobTtlChunkGc() {
    TempDir dir("fstore_ttl_gc");
    FStoreBlobConfig fcfg;
    fcfg.local_sim_dir = dir.path.string();
    fcfg.pack_chunk_bytes = 256 * 1024;  // 256 KiB chunk
    fcfg.chunk_ttl_seconds = 1;          // 1s TTL for fast deterministic GC verification

    auto backend = CreateFStoreBlobBackend(fcfg).value();
    EngineConfig ecfg;
    ecfg.l1.max_bytes = 4 * 1024 * 1024;
    ecfg.write_policy = WritePolicy::kSyncWriteThrough;
    auto eng = KVCacheEngine::Create(ecfg, backend).value();

    // Write 6 blocks of 64 KiB = 384 KiB -> first 4 blocks (256 KiB) fill & freeze chunk #1.
    std::vector<BlockKey> chunk1_keys;
    for (int i = 0; i < 6; ++i) {
        BlockKey k = HashStringToBlockKey("ttl_blk_" + std::to_string(i));
        if (i < 4) chunk1_keys.push_back(k);
        auto b = eng->AllocateBuffer(64 * 1024).value();
        std::memset(b.data(), static_cast<int>(0x10 + i), 64 * 1024);
        CHECK(eng->Put(k, b).ok());
    }

    auto count_frozen_files = [&]() -> int {
        int c = 0;
        for (const auto& entry : std::filesystem::directory_iterator(dir.path)) {
            if (entry.path().extension() == ".frozen") ++c;
        }
        return c;
    };
    CHECK(count_frozen_files() >= 1);

    // Wait past 1s TTL so frozen chunk expires.
    std::this_thread::sleep_for(std::chrono::milliseconds(1200));

    // Probing backend triggers SweepExpiredLocked -> removes expired metadata & .frozen file!
    auto exists_or = backend->BatchExists(chunk1_keys);
    CHECK(exists_or.ok());
    for (bool ex : exists_or.value()) CHECK(ex == false);
    CHECK(count_frozen_files() == 0);
    std::cout << "[PASS] TestFStoreBlobTtlChunkGc\n";
}

}  // namespace

int main() {
    TestMultiProcessForkShmL1();
    TestHttpSigV4S3AndPackedRangeRead();
    TestPagedTransferGatherScatter();
    TestMultiDiskNvmeAndHotReinsertion();
    TestSameHostShmL1Sharing();
    TestCrossNodeP2PTransfer();
    TestKvCompressionAndTpReshard();
    TestPrometheusRouterAndZeroCopyCApi();
    TestFStoreBlobTtlChunkGc();
    std::cout << "\nAll 9 kvcache v2 feature acceptance test suites PASSED!\n";
    return 0;
}
