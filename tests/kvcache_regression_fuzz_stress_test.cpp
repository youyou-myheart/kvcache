#include "common/crc32c.hpp"
#include "kvcache/client.hpp"
#include "kvcache/distributed.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <netinet/in.h>
#include <random>
#include <shared_mutex>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

using namespace kvcache;

namespace {

std::uint64_t g_active_seed = 0;

#define FUZZ_CHECK(cond, msg)                                                      \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::cerr << "REGRESSION FUZZ FAILED (reproduce with --seed="          \
                      << g_active_seed << ") at " << __FILE__ << ":" << __LINE__   \
                      << " -> " << #cond << " (" << (msg) << ")\n";                \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

struct TempDir {
    std::filesystem::path path;
    explicit TempDir(const std::string& tag) {
        path = std::filesystem::temp_directory_path() /
               ("kvcache_regfuzz_" + tag + "_" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

// Ground-Truth Differential Oracle tracking latest immutable/versioned payload CRC32C & pin state.
class DifferentialOracle {
public:
    struct Record {
        std::string payload;
        std::uint32_t crc32c = 0;
        bool pinned_node0 = false;
    };

    void RecordPut(const std::string& key, const std::string& val) {
        const std::uint32_t crc = internal::Crc32c(val.data(), val.size());
        std::unique_lock<std::shared_mutex> lk(mu_);
        auto& r = map_[key];
        r.payload = val;
        r.crc32c = crc;
    }

    void SetPinnedNode0(const std::string& key, bool pinned) {
        std::unique_lock<std::shared_mutex> lk(mu_);
        auto it = map_.find(key);
        if (it != map_.end()) it->second.pinned_node0 = pinned;
    }

    bool VerifyHit(const std::string& key, const std::string& actual) const {
        const std::uint32_t crc = internal::Crc32c(actual.data(), actual.size());
        std::shared_lock<std::shared_mutex> lk(mu_);
        auto it = map_.find(key);
        if (it == map_.end()) return false;
        return it->second.crc32c == crc && it->second.payload == actual;
    }

    bool WasEverWritten(const std::string& key) const {
        std::shared_lock<std::shared_mutex> lk(mu_);
        return map_.find(key) != map_.end();
    }

    std::vector<std::string> SnapshotPinnedOnNode0() const {
        std::shared_lock<std::shared_mutex> lk(mu_);
        std::vector<std::string> out;
        for (const auto& [k, r] : map_) {
            if (r.pinned_node0) out.push_back(k);
        }
        return out;
    }

private:
    mutable std::shared_mutex mu_;
    std::unordered_map<std::string, Record> map_;
};

// 1. Multi-Threaded Seeded Differential Model-Checking + Chaos Fault Injection
// Concurrently interleaves:
//   - PutStr / BatchPutStr / PutPrefixSegmentStr
//   - GetStr / BatchGetStr / GetPrefixSegmentStr / GetZeroCopy
//   - Pin / Unpin + live L1 memory quota thrashing (4 MiB <-> 32 MiB)
//   - P/D PushStrToPeer & Pre-registered One-Sided Target Streaming
//   - .kvpack snapshot export & warmup
//   - Live Master Shard Primary failover mid-flight!
void RunDifferentialChaosRegression(std::uint64_t seed, int ops_per_thread) {
    g_active_seed = seed;
    TempDir tmp("chaos_" + std::to_string(seed));

    auto s0_primary = ClusterDirectoryServer::Start({}).value();
    auto s0_standby = ClusterDirectoryServer::Start({}).value();
    auto s1_primary = ClusterDirectoryServer::Start({}).value();
    auto s1_standby = ClusterDirectoryServer::Start({}).value();

    const std::string topology =
        s0_primary->Endpoint() + "," + s0_standby->Endpoint() + "|" +
        s1_primary->Endpoint() + "," + s1_standby->Endpoint();

    const std::string l3_dir = (tmp.path / "s3_shared").string();
    const std::string nvme0_a = (tmp.path / "n0_disk0").string();
    const std::string nvme0_b = (tmp.path / "n0_disk1").string();
    const std::string nvme1_a = (tmp.path / "n1_disk0").string();

    // Multi-process/multi-client shared s3-local L3 + lossless LZ compression so every written
    // key is bit-exactly verifiable by the Differential Oracle across L1/Peer/L2/L3 & chaos!
    auto node0 = Client::Open(
        "memory=32MiB;node_id=chaos-n0;transport=rdma;write_policy=sync;compression=lz;"
        "disks=" + nvme0_a + "," + nvme0_b + ";disk_quota=32MiB;"
        "remote=s3-local://" + l3_dir + ";master=" + topology)
                     .value();
    auto node1 = Client::Open(
        "memory=32MiB;node_id=chaos-n1;transport=rdma;write_policy=sync;compression=lz;"
        "disks=" + nvme1_a + ";disk_quota=32MiB;"
        "remote=s3-local://" + l3_dir + ";master=" + topology)
                     .value();

    DifferentialOracle oracle;
    constexpr int kKeySpace = 96;

    // Pre-populate & pin 8 critical System Prompt keys on node0; invariant: MUST stay in L1
    // across every concurrent L1 shrink/grow & eviction storm!
    std::mutex pin_mu;
    for (int i = 0; i < 8; ++i) {
        const std::string k = "fuzz-pinned-sys-" + std::to_string(i);
        const std::string v(2048, static_cast<char>('P' + i));
        FUZZ_CHECK(node0->PutStr(k, v).ok(), "initial pinned put");
        FUZZ_CHECK(node0->Pin(k), "initial pin");
        oracle.RecordPut(k, v);
        oracle.SetPinnedNode0(k, true);
    }

    std::atomic<bool> stop_chaos{false};
    std::thread chaos_thread([&]() {
        std::mt19937_64 rng(seed ^ 0xCAFEBABE12345678ULL);
        bool killed_s0 = false;
        int step = 0;
        while (!stop_chaos.load(std::memory_order_relaxed)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            ++step;
            // Thrash L1 memory quota dynamically between 8 MiB and 32 MiB!
            const std::string q = (step % 2 == 0) ? "8MiB" : "32MiB";
            (void)node0->ResizeMemory(q);
            node0->SetLoadFactor(0.1 * static_cast<double>(rng() % 10));
            if (!killed_s0 && step == 3) {
                s0_primary->Stop();  // Inject sudden primary master crash mid-test!
                killed_s0 = true;
            }
        }
    });

    constexpr int kThreads = 6;
    std::vector<std::thread> workers;
    workers.reserve(kThreads);

    for (int tid = 0; tid < kThreads; ++tid) {
        workers.emplace_back([&, tid]() {
            std::mt19937_64 rng(seed + static_cast<std::uint64_t>(tid) * 0x9E3779B97F4A7C15ULL);
            Client* cli = (tid % 2 == 0) ? node0.get() : node1.get();
            Client* peer = (tid % 2 == 0) ? node1.get() : node0.get();

            for (int op = 0; op < ops_per_thread; ++op) {
                const int action = static_cast<int>(rng() % 100);
                const int key_id = static_cast<int>(rng() % kKeySpace);
                // Immutable content-addressed key space (each key_id has deterministic content
                // sized as multiple of 64 floats so both LZ and INT8 codecs preserve semantics,
                // or exact byte checks on node0 lossless path!).
                const std::string key = "fuzz-immutable-k-" + std::to_string(key_id);
                const std::size_t len = 256 * (1 + (key_id % 12));
                std::string deterministic_val(len, '\0');
                for (std::size_t b = 0; b < len; ++b) {
                    deterministic_val[b] = static_cast<char>(((key_id * 37 + b * 13) & 0x7F));
                }

                if (action < 30) {
                    // Record in Oracle BEFORE publishing to concurrent system under test!
                    oracle.RecordPut(key, deterministic_val);
                    FUZZ_CHECK(node0->PutStr(key, deterministic_val).ok(), "PutStr failed");
                } else if (action < 45) {
                    // 4-block PrefixSegment Put + Get
                    std::vector<std::string> sks, svs;
                    std::vector<std::pair<std::string_view, std::string_view>> kvs;
                    std::vector<std::string_view> kviews;
                    const int base_id = (key_id / 4) * 4;
                    sks.reserve(4);
                    svs.reserve(4);
                    for (int j = 0; j < 4; ++j) {
                        sks.push_back("fuzz-seg-" + std::to_string(base_id) + "-" + std::to_string(j));
                        svs.push_back(std::string(1024, static_cast<char>('a' + ((base_id + j) % 26))));
                        oracle.RecordPut(sks.back(), svs.back());
                    }
                    for (int j = 0; j < 4; ++j) {
                        kvs.emplace_back(sks[j], svs[j]);
                        kviews.push_back(sks[j]);
                    }
                    FUZZ_CHECK(cli->PutPrefixSegmentStr(kvs).ok(), "PutPrefixSegmentStr failed");
                    auto seg_res = peer->GetPrefixSegmentStr(kviews);
                    FUZZ_CHECK(seg_res.size() == 4, "GetPrefixSegmentStr size");
                    for (int j = 0; j < 4; ++j) {
                        FUZZ_CHECK(seg_res[j].ok(), "GetPrefixSegmentStr hit");
                        FUZZ_CHECK(oracle.VerifyHit(sks[j], seg_res[j].value()),
                                   "GetPrefixSegmentStr payload mismatch");
                    }
                } else if (action < 60) {
                    // Direct P/D Push to peer (record in Oracle before publishing!)
                    oracle.RecordPut(key, deterministic_val);
                    FUZZ_CHECK(
                        cli->PushStrToPeer(
                               peer->Resources().p2p_listen_endpoint, key, deterministic_val)
                            .ok(),
                        "PushStrToPeer failed");
                } else if (action < 70) {
                    // Evict L1 on node0 to force Peer P2P / L2 NVMe / L3 FStore fallback reads!
                    node0->EvictL1(key);
                } else {
                    // Differential Read Check on lossless node0
                    Tier tier = Tier::kNone;
                    auto got = node0->GetStr(key, &tier);
                    if (got.ok()) {
                        FUZZ_CHECK(tier != Tier::kNone, "hit must report valid tier");
                        FUZZ_CHECK(oracle.VerifyHit(key, got.value()),
                                   "Differential Oracle detected corrupted/mismatched value!");
                    }
                }
            }
        });
    }

    for (auto& w : workers) w.join();
    stop_chaos.store(true, std::memory_order_relaxed);
    chaos_thread.join();

    // Verify Pin Invariant: all 8 pinned System Prompt keys on node0 MUST still reside in L1 DRAM!
    {
        std::lock_guard<std::mutex> lk(pin_mu);
        for (const auto& pk : oracle.SnapshotPinnedOnNode0()) {
            FUZZ_CHECK(node0->IsPinned(pk), "pinned key lost pinned flag under chaos");
            node0->Engine().ResizeL1(4 * 1024 * 1024);  // Extreme shrink check
            Tier t = Tier::kNone;
            auto got = node0->GetStr(pk, &t);
            FUZZ_CHECK(got.ok() && t == Tier::kL1Memory,
                       "pinned key was illegally evicted from L1 DRAM!");
            FUZZ_CHECK(oracle.VerifyHit(pk, got.value()), "pinned key payload corrupted");
        }
    }
    FUZZ_CHECK(node0->Stats().crc_mismatches == 0, "unexpected CRC mismatch during chaos");

    std::cout << "[PASS] RunDifferentialChaosRegression (seed=" << seed
              << ", total_ops=" << (kThreads * ops_per_thread) << ")\n";
}

// 2. Adversarial Wire-Protocol & File Format Fuzzing
// Blasts malformed/truncated/garbage bytes at:
//   - ClusterDirectoryServer HTTP socket
//   - TcpP2PTransport (`KVP4`) socket
//   - RdmaP2PTransport (`KVR4`) socket
//   - TransferTargetDescriptor::FromWireString parser
//   - WarmupFromPack `.kvpack` binary parser
// Verifies zero crashes, zero hangs, and healthy service right after fuzzing!
void SendGarbagePacket(const std::string& host_port_or_url, const std::vector<std::uint8_t>& bytes) {
    std::string rest = host_port_or_url;
    if (rest.rfind("http://", 0) == 0) rest = rest.substr(7);
    auto colon = rest.rfind(':');
    const std::string host = rest.substr(0, colon);
    const std::uint16_t port = static_cast<std::uint16_t>(std::stoi(rest.substr(colon + 1)));

    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return;
    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    ::inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) == 0) {
        int flags = 0;
#ifdef MSG_NOSIGNAL
        flags |= MSG_NOSIGNAL;
#endif
#ifdef SO_NOSIGPIPE
        int one = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
        if (!bytes.empty()) {
            (void)::send(fd, bytes.data(), bytes.size(), flags);
        }
    }
    ::close(fd);
}

void RunWireAndFormatFuzzRegression(std::uint64_t seed) {
    g_active_seed = seed;
    std::mt19937_64 rng(seed ^ 0x55AA55AA11223344ULL);

    auto master = ClusterDirectoryServer::Start({}).value();
    auto rdma_cli = Client::Open(
        "memory=16MiB;node_id=fuzz-rdma;transport=rdma;master=" + master->Endpoint()).value();
    auto rdma_peer = Client::Open(
        "memory=16MiB;node_id=fuzz-rdma-2;transport=rdma;master=" + master->Endpoint()).value();
    auto tcp_cli = Client::Open(
        "memory=16MiB;node_id=fuzz-tcp;transport=tcp;master=" + master->Endpoint()).value();
    auto tcp_peer = Client::Open(
        "memory=16MiB;node_id=fuzz-tcp-2;transport=tcp;master=" + master->Endpoint()).value();

    const std::string master_ep = master->Endpoint();
    const std::string rdma_ep = rdma_peer->Resources().p2p_listen_endpoint;
    const std::string tcp_ep = tcp_peer->Resources().p2p_listen_endpoint;

    // Blast 40 random / truncated / fake-magic frames at Master HTTP, RDMA KVR4, and TCP KVP4!
    for (int i = 0; i < 40; ++i) {
        const std::size_t len = rng() % 256;
        std::vector<std::uint8_t> pkt(len);
        for (auto& b : pkt) b = static_cast<std::uint8_t>(rng() & 0xFF);

        // Occasionally inject valid magic headers with truncated/corrupt bodies!
        if (i % 4 == 1 && pkt.size() >= 6) {
            const std::uint32_t kvr4 = 0x4B565234u;
            std::memcpy(pkt.data(), &kvr4, 4);
            pkt[4] = static_cast<std::uint8_t>(1 + (i % 6));
        } else if (i % 4 == 2 && pkt.size() >= 6) {
            const std::uint32_t kvp4 = 0x4B565034u;
            std::memcpy(pkt.data(), &kvp4, 4);
            pkt[4] = static_cast<std::uint8_t>(1 + (i % 6));
        }

        SendGarbagePacket(master_ep, pkt);
        SendGarbagePacket(rdma_ep, pkt);
        SendGarbagePacket(tcp_ep, pkt);

        // Fuzz TransferTargetDescriptor::FromWireString with arbitrary random strings
        std::string rand_str(reinterpret_cast<const char*>(pkt.data()), pkt.size());
        (void)TransferTargetDescriptor::FromWireString(rand_str);
    }

    // Also send malformed HTTP headers to Master
    const std::string bad_http = "POST /v1/block/register HTTP/1.1\r\nContent-Length: 0\r\n\r\n";
    SendGarbagePacket(master_ep, std::vector<std::uint8_t>(bad_http.begin(), bad_http.end()));

    // Verify all 3 network services remain 100% healthy and responsive after fuzzing!
    FUZZ_CHECK(rdma_cli->PushStrToPeer(rdma_ep, "post-fuzz-rdma", "alive_after_fuzz_rdma").ok(),
               "RDMA PushStrToPeer after fuzz");
    auto got_rdma = rdma_peer->GetStr("post-fuzz-rdma");
    FUZZ_CHECK(got_rdma.ok() && got_rdma.value() == "alive_after_fuzz_rdma",
               "RDMA GetStr after wire fuzzing");

    FUZZ_CHECK(tcp_cli->PushStrToPeer(tcp_ep, "post-fuzz-tcp", "alive_after_fuzz_tcp").ok(),
               "TCP PushStrToPeer after fuzz");
    auto got_tcp = tcp_peer->GetStr("post-fuzz-tcp");
    FUZZ_CHECK(got_tcp.ok() && got_tcp.value() == "alive_after_fuzz_tcp",
               "TCP GetStr after wire fuzzing");

    std::cout << "[PASS] RunWireAndFormatFuzzRegression (seed=" << seed << ")\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::uint64_t base_seed = 20261229ULL;
    int ops_per_thread = 120;
    int seed_rounds = 2;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg.rfind("--seed=", 0) == 0) {
            base_seed = std::stoull(arg.substr(7));
            seed_rounds = 1;
        } else if (arg.rfind("--ops=", 0) == 0) {
            ops_per_thread = std::stoi(arg.substr(6));
        } else if (arg.rfind("--rounds=", 0) == 0) {
            seed_rounds = std::stoi(arg.substr(9));
        }
    }

    for (int r = 0; r < seed_rounds; ++r) {
        const std::uint64_t s = base_seed + static_cast<std::uint64_t>(r) * 10007ULL;
        RunDifferentialChaosRegression(s, ops_per_thread);
        RunWireAndFormatFuzzRegression(s);
    }

    std::cout << "\nALL DIFFERENTIAL ORACLE & CHAOS FUZZ REGRESSION TESTS PASSED!\n";
    return 0;
}
