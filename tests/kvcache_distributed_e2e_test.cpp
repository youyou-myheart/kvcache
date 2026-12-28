#include "kvcache/backend.hpp"
#include "kvcache/distributed.hpp"
#include "kvcache/kvcache.hpp"
#include "kvcache/kvcache_c.h"

#include <arpa/inet.h>
#include <chrono>
#include <csignal>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace kvcache;

namespace {

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::cerr << "DIST E2E CHECK FAILED at " << __FILE__ << ":" << __LINE__ \
                      << " -> " << #cond << "\n";                                  \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

constexpr int kNumBlocks = 12;
constexpr std::size_t kBlockSize = 32 * 1024;

std::vector<BlockKey> MakeKeys() {
    std::vector<BlockKey> keys;
    keys.reserve(kNumBlocks);
    for (int i = 0; i < kNumBlocks; ++i) {
        keys.push_back(HashStringToBlockKey("dist_prompt_blk_" + std::to_string(i)));
    }
    return keys;
}

struct TempDir {
    std::filesystem::path path;
    explicit TempDir(const std::string& name) {
        path = std::filesystem::temp_directory_path() /
               ("kvcache_dist_" + name + "_" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

std::string HttpGetSimple(std::uint16_t port, const std::string& uri) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return "";
    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return "";
    }
    std::string req = "GET " + uri + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    (void)::send(fd, req.data(), req.size(), 0);
    std::string out;
    char buf[4096];
    while (true) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        out.append(buf, static_cast<std::size_t>(n));
    }
    ::close(fd);
    return out;
}

pid_t SpawnSelfRole(const char* self_exe, const std::vector<std::string>& args) {
    const pid_t pid = ::fork();
    CHECK(pid >= 0);
    if (pid == 0) {
        std::vector<char*> argv;
        argv.push_back(const_cast<char*>(self_exe));
        for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
        argv.push_back(nullptr);
        ::execv(self_exe, argv.data());
        _exit(127);
    }
    return pid;
}

// --- Child role entrypoints (each runs in a fresh exec'd OS process, 100% TSan-safe) ---

int RunMasterRole(const std::string& port_file) {
    DirectoryServerConfig dcfg;
    dcfg.bind_host = "127.0.0.1";
    dcfg.bind_port = 0;
    dcfg.default_lease_ttl_ms = 400;
    auto srv_or = ClusterDirectoryServer::Start(dcfg);
    if (!srv_or.ok()) return 2;

    const std::string tmp = port_file + ".tmp";
    {
        std::ofstream ofs(tmp, std::ios::trunc);
        ofs << srv_or.value()->Port() << "\n";
    }
    std::filesystem::rename(tmp, port_file);

    while (true) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    return 0;
}

int RunPrefillRole(const std::string& master_ep,
                   const std::string& l3_dir,
                   const std::string& ready_file) {
    auto keys = MakeKeys();
    ObjectStoreConfig scfg;
    scfg.local_sim_dir = l3_dir;
    scfg.bucket = "dist-kv";
    auto l3 = CreateObjectStoreBackend(scfg).value();
    auto dir = CreateHttpClusterDirectory(master_ep).value();
    auto p2p = CreateTcpP2PTransport("127.0.0.1", 0).value();

    EngineConfig ecfg;
    ecfg.node_id = "prefill-node-a";
    ecfg.cluster_lease_ttl_ms = 400;
    ecfg.heartbeat_interval_ms = 120;
    ecfg.l1.max_bytes = 16 * 1024 * 1024;
    ecfg.write_policy = WritePolicy::kSyncWriteThrough;

    auto eng = KVCacheEngine::Create(ecfg, l3, dir, p2p).value();
    for (int i = 0; i < kNumBlocks; ++i) {
        auto buf = eng->AllocateBuffer(kBlockSize).value();
        std::memset(buf.data(), static_cast<int>(0x30 + i), kBlockSize);
        if (!eng->Put(keys[i], std::move(buf)).ok()) return 21;
    }

    const std::string tmp = ready_file + ".tmp";
    {
        std::ofstream ofs(tmp, std::ios::trunc);
        ofs << "ready\n";
    }
    std::filesystem::rename(tmp, ready_file);

    while (true) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    return 0;
}

int RunDecodeBRole(const std::string& master_ep) {
    auto keys = MakeKeys();
    auto dir = CreateHttpClusterDirectory(master_ep).value();
    auto p2p = CreateTcpP2PTransport("127.0.0.1", 0).value();

    auto route_or = dir->RoutePrefix(keys);
    if (!route_or.ok() || route_or.value().node_id != "prefill-node-a" ||
        route_or.value().estimated_prefix_hits != kNumBlocks) {
        return 31;
    }

    EngineConfig ecfg;
    ecfg.node_id = "decode-node-b";
    ecfg.cluster_lease_ttl_ms = 1000;
    ecfg.heartbeat_interval_ms = 0;
    ecfg.l1.max_bytes = 16 * 1024 * 1024;

    auto eng = KVCacheEngine::Create(ecfg, nullptr, dir, p2p).value();
    auto m = eng->MatchPrefix(keys);
    if (!m.ok() || m.value().matched_blocks != kNumBlocks) return 32;
    for (Tier t : m.value().block_tiers) {
        if (t != Tier::kPeerL1) return 33;
    }

    auto results = eng->BatchGet(keys);
    for (int i = 0; i < kNumBlocks; ++i) {
        if (!results[i].status.ok() || results[i].source_tier != Tier::kPeerL1 ||
            results[i].buffer.size() != kBlockSize) {
            return 34;
        }
        if (static_cast<std::uint8_t>(results[i].buffer.data()[0]) !=
            static_cast<std::uint8_t>(0x30 + i)) {
            return 35;
        }
    }
    if (eng->Stats().peer_p2p_hits != kNumBlocks) return 36;
    return 0;
}

int RunDecodeCRole(const std::string& master_ep, const std::string& l3_dir) {
    auto keys = MakeKeys();
    auto dir = CreateHttpClusterDirectory(master_ep).value();
    auto locs = dir->Lookup(keys[0]);
    if (!locs.ok() || !locs.value().empty()) return 41;  // Dead node must be reaped!

    ObjectStoreConfig scfg;
    scfg.local_sim_dir = l3_dir;
    scfg.bucket = "dist-kv";
    auto l3 = CreateObjectStoreBackend(scfg).value();
    auto p2p = CreateTcpP2PTransport("127.0.0.1", 0).value();

    EngineConfig ecfg;
    ecfg.node_id = "decode-node-c";
    ecfg.heartbeat_interval_ms = 0;
    ecfg.l1.max_bytes = 16 * 1024 * 1024;

    auto eng = KVCacheEngine::Create(ecfg, l3, dir, p2p).value();
    auto results = eng->BatchGet(keys);
    for (int i = 0; i < kNumBlocks; ++i) {
        if (!results[i].status.ok() || results[i].source_tier != Tier::kL3Backend ||
            results[i].buffer.size() != kBlockSize) {
            return 42;
        }
        if (static_cast<std::uint8_t>(results[i].buffer.data()[0]) !=
            static_cast<std::uint8_t>(0x30 + i)) {
            return 43;
        }
    }
    return 0;
}

// 1. Real 4-Process Distributed Cluster E2E + SIGKILL Crash Failover to L3.
void TestMultiProcessDistributedP2PAndCrashFailover(const char* self_exe) {
    TempDir work("multiproc");
    const std::string l3_dir = (work.path / "l3").string();
    const std::string port_file = (work.path / "master.port").string();
    const std::string ready_file = (work.path / "prefill.ready").string();

    // Process 1: kvcache-master
    const pid_t master_pid = SpawnSelfRole(self_exe, {"--role=master", port_file});
    for (int i = 0; i < 100 && !std::filesystem::exists(port_file); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
    }
    CHECK(std::filesystem::exists(port_file));
    std::uint16_t master_port = 0;
    {
        std::ifstream ifs(port_file);
        ifs >> master_port;
    }
    CHECK(master_port > 0);
    const std::string master_ep = "http://127.0.0.1:" + std::to_string(master_port);
    CHECK(HttpGetSimple(master_port, "/healthz").find("200 OK") != std::string::npos);

    // Process 2: Prefill Node A
    const pid_t prefill_pid = SpawnSelfRole(self_exe, {"--role=prefill", master_ep, l3_dir, ready_file});
    for (int i = 0; i < 150 && !std::filesystem::exists(ready_file); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
    }
    CHECK(std::filesystem::exists(ready_file));

    // Process 3: Decode Node B (pure cross-process TCP P2P L1-to-L1!)
    const pid_t decode_b_pid = SpawnSelfRole(self_exe, {"--role=decode_b", master_ep});
    int st_b = 0;
    CHECK(::waitpid(decode_b_pid, &st_b, 0) == decode_b_pid);
    CHECK(WIFEXITED(st_b) && WEXITSTATUS(st_b) == 0);

    // Sudden Prefill Node Crash (SIGKILL) + wait for lease expiration
    CHECK(::kill(prefill_pid, SIGKILL) == 0);
    int st_p = 0;
    CHECK(::waitpid(prefill_pid, &st_p, 0) == prefill_pid);
    std::this_thread::sleep_for(std::chrono::milliseconds(550));

    // Process 4: Decode Node C (verifies dead node reaped + transparent L3 fallback!)
    const pid_t decode_c_pid = SpawnSelfRole(self_exe, {"--role=decode_c", master_ep, l3_dir});
    int st_c = 0;
    CHECK(::waitpid(decode_c_pid, &st_c, 0) == decode_c_pid);
    CHECK(WIFEXITED(st_c) && WEXITSTATUS(st_c) == 0);

    const std::string metrics = HttpGetSimple(master_port, "/metrics");
    CHECK(metrics.find("kvcache_master_reaped_nodes_total 1") != std::string::npos);

    CHECK(::kill(master_pid, SIGKILL) == 0);
    int st_m = 0;
    CHECK(::waitpid(master_pid, &st_m, 0) == master_pid);
    std::cout << "[PASS] TestMultiProcessDistributedP2PAndCrashFailover\n";
}

// 2. Graceful NodeLeave + Real-Time Cache-Aware Routing Failover.
void TestGracefulNodeLeaveAndClusterRouting() {
    auto master = ClusterDirectoryServer::Start().value();
    auto dir1 = CreateHttpClusterDirectory(master->Endpoint()).value();
    auto dir2 = CreateHttpClusterDirectory(master->Endpoint()).value();
    auto p2p1 = CreateTcpP2PTransport("127.0.0.1", 0).value();
    auto p2p2 = CreateTcpP2PTransport("127.0.0.1", 0).value();

    EngineConfig c1;
    c1.node_id = "node-hot";
    c1.initial_load_factor = 0.2;
    c1.l1.max_bytes = 8 * 1024 * 1024;
    auto eng1 = KVCacheEngine::Create(c1, nullptr, dir1, p2p1).value();

    EngineConfig c2;
    c2.node_id = "node-cold";
    c2.initial_load_factor = 0.1;
    c2.l1.max_bytes = 8 * 1024 * 1024;
    auto eng2 = KVCacheEngine::Create(c2, nullptr, dir2, p2p2).value();

    std::vector<BlockKey> prompt;
    for (int i = 0; i < 6; ++i) {
        prompt.push_back(HashStringToBlockKey("route_dist_" + std::to_string(i)));
        auto b = eng1->AllocateBuffer(8192).value();
        std::memset(b.data(), i, 8192);
        CHECK(eng1->Put(prompt.back(), std::move(b)).ok());
    }
    auto b2 = eng2->AllocateBuffer(8192).value();
    std::memset(b2.data(), 0, 8192);
    CHECK(eng2->Put(prompt[0], std::move(b2)).ok());

    auto r1 = dir1->RoutePrefix(prompt);
    CHECK(r1.ok() && r1.value().node_id == "node-hot" && r1.value().estimated_prefix_hits == 6);

    // Graceful shutdown triggers immediate NodeLeave (zero wait for lease TTL!).
    CHECK(eng1->Shutdown().ok());

    auto r2 = dir2->RoutePrefix(prompt);
    CHECK(r2.ok() && r2.value().node_id == "node-cold" && r2.value().estimated_prefix_hits == 1);
    std::cout << "[PASS] TestGracefulNodeLeaveAndClusterRouting\n";
}

// 3. Distributed C ABI connecting to kvcache-master + cross-engine P2P fetch.
void TestDistributedCApi() {
    auto master = ClusterDirectoryServer::Start().value();
    const std::string ep = master->Endpoint();

    kvcache_c_config_t cfg1, cfg2;
    kvcache_c_default_config(&cfg1);
    kvcache_c_default_config(&cfg2);
    cfg1.l1_max_bytes = 4 * 1024 * 1024;
    cfg1.node_id = "capi-prefill";
    cfg1.master_endpoint = ep.c_str();
    cfg1.p2p_bind_host = "127.0.0.1";

    cfg2.l1_max_bytes = 4 * 1024 * 1024;
    cfg2.node_id = "capi-decode";
    cfg2.master_endpoint = ep.c_str();
    cfg2.p2p_bind_host = "127.0.0.1";

    kvcache_engine_t* e1 = nullptr;
    kvcache_engine_t* e2 = nullptr;
    CHECK(kvcache_c_create(&cfg1, &e1) == 0);
    CHECK(kvcache_c_create(&cfg2, &e2) == 0);

    uint8_t key[32]{};
    key[0] = 0x55;
    key[31] = 0xAA;
    const std::string msg = "distributed_capi_p2p_payload_data";
    CHECK(kvcache_c_put(e1, key, msg.data(), msg.size()) == 0);

    char out[128]{};
    size_t out_len = sizeof(out);
    int tier = 0;
    CHECK(kvcache_c_get(e2, key, out, &out_len, &tier) == 0);
    CHECK(tier == 4);  // Tier::kPeerL1 over HTTP master + TCP P2P!
    CHECK(out_len == msg.size() && std::string(out, out_len) == msg);

    kvcache_c_stats_t st{};
    kvcache_c_get_stats(e2, &st);
    CHECK(st.peer_p2p_hits == 1);

    const std::string nodes_body = HttpGetSimple(master->Port(), "/v1/nodes");
    CHECK(nodes_body.find("capi-prefill") != std::string::npos);
    CHECK(nodes_body.find("capi-decode") != std::string::npos);

    kvcache_c_destroy(e1);
    kvcache_c_destroy(e2);
    std::cout << "[PASS] TestDistributedCApi\n";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 2) {
        const std::string role = argv[1];
        if (role == "--role=master" && argc >= 3) return RunMasterRole(argv[2]);
        if (role == "--role=prefill" && argc >= 5) return RunPrefillRole(argv[2], argv[3], argv[4]);
        if (role == "--role=decode_b" && argc >= 3) return RunDecodeBRole(argv[2]);
        if (role == "--role=decode_c" && argc >= 4) return RunDecodeCRole(argv[2], argv[3]);
    }

    TestMultiProcessDistributedP2PAndCrashFailover(argv[0]);
    TestGracefulNodeLeaveAndClusterRouting();
    TestDistributedCApi();
    std::cout << "\nAll 3 distributed cluster E2E & failover test suites PASSED!\n";
    return 0;
}
