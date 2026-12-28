#include "kvcache/client.hpp"
#include "kvcache/codec.hpp"
#include "kvcache/distributed.hpp"
#include "kvcache/kvcache_c.h"
#include "kvcache/transfer.hpp"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace kvcache;

namespace {

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::cerr << "GAP CHECK FAILED at " << __FILE__ << ":" << __LINE__    \
                      << " -> " << #cond << "\n";                                 \
            std::exit(1);                                                         \
        }                                                                         \
    } while (0)

struct TempDir {
    std::filesystem::path path;
    explicit TempDir(const std::string& name) {
        path = std::filesystem::temp_directory_path() /
               ("kvcache_gap_" + name + "_" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

// 1. Turnkey Client::Open (Auto RAM/Disk detection, DSL, File, Env, and C ABI kvcache_c_open).
void TestTurnkeyClientFacadeAndEnv() {
    TempDir dir("turnkey");
    const std::string d0 = (dir.path / "nvme0").string();
    const std::string d1 = (dir.path / "nvme1").string();
    const std::string fstore_dir = (dir.path / "fstore").string();

    ClientOptions opts;
    opts.memory = "auto:5%";
    opts.disks = {d0, d1};
    opts.disk_quota = "4MiB";
    opts.remote = "fstore://" + fstore_dir;
    opts.write_policy = "sync";

    auto client_or = Client::Open(opts);
    CHECK(client_or.ok());
    auto& client = *client_or.value();

    // Auto-detected host RAM (> 16 MiB) and 2-disk NVMe stripe.
    CHECK(client.Resources().l1_memory_bytes >= 16ULL * 1024ULL * 1024ULL);
    CHECK(client.Resources().l2_disk_bytes == 4ULL * 1024ULL * 1024ULL);
    CHECK(client.Resources().l2_disk_paths.size() == 2);
    CHECK(client.Resources().l3_backend_name == "fstore_blob");

    CHECK(client.PutStr("session-42:blk-0", "turnkey_kv_payload_0").ok());
    CHECK(client.PutStr("session-42:blk-1", "turnkey_kv_payload_1").ok());
    CHECK(client.Exists("session-42:blk-0"));

    std::string_view pfx[] = {"session-42:blk-0", "session-42:blk-1", "session-42:blk-missing"};
    CHECK(client.MatchPrefix(pfx) == 2);

    Tier tier = Tier::kNone;
    auto val = client.GetStr("session-42:blk-0", &tier);
    CHECK(val.ok() && val.value() == "turnkey_kv_payload_0" && tier == Tier::kL1Memory);

    // Evict L1 -> transparent L2 NVMe hit via simple string key!
    client.EvictL1("session-42:blk-0");
    char buf[64]{};
    auto n_or = client.GetInto("session-42:blk-0", buf, sizeof(buf), &tier);
    CHECK(n_or.ok() && tier == Tier::kL2Nvme &&
          std::string(buf, n_or.value()) == "turnkey_kv_payload_0");

    // Open from config file & environment variable + C ABI one-liner!
    const std::string conf_file = (dir.path / "kvcache.conf").string();
    {
        std::ofstream ofs(conf_file);
        ofs << "# Turnkey kvcache config\n"
            << "memory = 16MiB\n"
            << "remote = memory://32MiB\n"
            << "compression = lz\n";
    }
    auto file_client = Client::OpenFromFile(conf_file);
    CHECK(file_client.ok());
    CHECK(file_client.value()->PutStr("k_conf", std::string(4096, 'A')).ok());
    CHECK(file_client.value()->GetStr("k_conf").value() == std::string(4096, 'A'));

    ::setenv("KVCACHE_CONFIG", "memory=16MiB;remote=memory://16MiB", 1);
    kvcache_engine_t* c_eng = nullptr;
    CHECK(kvcache_c_open(nullptr, &c_eng) == 0);
    CHECK(kvcache_c_put_str(c_eng, "c_simple_key", "hello_simple_c", 14) == 0);
    char c_out[64]{};
    size_t c_len = sizeof(c_out);
    int c_tier = 0;
    CHECK(kvcache_c_get_str(c_eng, "c_simple_key", c_out, &c_len, &c_tier) == 0);
    CHECK(std::string(c_out, c_len) == "hello_simple_c" && c_tier == 1);
    kvcache_c_destroy(c_eng);
    ::unsetenv("KVCACHE_CONFIG");

    std::cout << "[PASS] TestTurnkeyClientFacadeAndEnv\n";
}

// 2. Exclusive flock protection against two instances trampling the same NVMe directory.
void TestDirectoryFlockExclusiveProtection() {
    TempDir dir("flock_guard");
    const std::string dsl = "memory=8MiB;disks=" + dir.path.string() + ";disk_quota=2MiB;write_policy=sync";

    auto c1 = Client::Open(dsl);
    CHECK(c1.ok());
    CHECK(c1.value()->PutStr("persisted_key", "safe_nvme_value").ok());

    // Second concurrent open on the SAME disk path must be rejected cleanly by flock!
    auto c2_conflict = Client::Open(dsl);
    CHECK(!c2_conflict.ok());
    CHECK(c2_conflict.status().code() == StatusCode::kResourceExhausted);

    // Release first client -> lock released -> new client opens & recovers data cleanly!
    c1.value().reset();
    auto c3 = Client::Open(dsl);
    CHECK(c3.ok());
    Tier tier = Tier::kNone;
    auto recovered = c3.value()->GetStr("persisted_key", &tier);
    CHECK(recovered.ok() && recovered.value() == "safe_nvme_value" && tier == Tier::kL2Nvme);
    std::cout << "[PASS] TestDirectoryFlockExclusiveProtection\n";
}

// 3. Variable-length multi-page extent SHM pool (4 KiB small + 1.2 MiB large tensor in same arena).
void TestVariableLengthMultiExtentShm() {
    const std::string shm_name =
        "var_shm_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());

    auto w1 = Client::Open("memory=16MiB;shm=" + shm_name + ";shm_quota=4MiB").value();
    auto w2 = Client::Open("memory=16MiB;shm=" + shm_name + ";shm_quota=4MiB").value();

    // Small 3 KiB block + Large 1.2 MiB block (exceeds old 256 KiB fixed slot by ~5x!)
    const std::string small_payload(3 * 1024, 'S');
    std::string large_payload(1200 * 1024, '\0');
    for (std::size_t i = 0; i < large_payload.size(); ++i) {
        large_payload[i] = static_cast<char>('A' + (i % 26));
    }

    CHECK(w1->PutStr("var_small", small_payload).ok());
    CHECK(w1->PutStr("var_large_1_2m", large_payload).ok());

    Tier t1 = Tier::kNone, t2 = Tier::kNone;
    auto g1 = w2->GetStr("var_small", &t1);
    auto g2 = w2->GetStr("var_large_1_2m", &t2);
    CHECK(g1.ok() && t1 == Tier::kShmL1 && g1.value() == small_payload);
    CHECK(g2.ok() && t2 == Tier::kShmL1 && g2.value() == large_payload);
    std::cout << "[PASS] TestVariableLengthMultiExtentShm\n";
}

// 4. Multi-Stream Parallel Striped P2P Transfer (>= 512 KiB large block -> 4 parallel TCP streams).
void TestMultiStreamStripedP2PTransfer() {
    auto master = ClusterDirectoryServer::Start().value();
    auto node_a = Client::Open("node_id=ms-a;memory=32MiB;master=" + master->Endpoint()).value();
    auto node_b = Client::Open("node_id=ms-b;memory=32MiB;master=" + master->Endpoint()).value();

    // 2 MiB block triggers 4-stream parallel range fetch in TcpP2PTransport!
    std::vector<std::byte> big(2 * 1024 * 1024);
    for (std::size_t i = 0; i < big.size(); ++i) {
        big[i] = static_cast<std::byte>((i * 29 + 7) & 0xFF);
    }
    CHECK(node_a->Put("p2p_2mib_striped", big).ok());

    Tier tier = Tier::kNone;
    auto got = node_b->Get("p2p_2mib_striped", &tier);
    CHECK(got.ok() && tier == Tier::kPeerL1 && got.value().size() == big.size());
    CHECK(std::memcmp(got.value().data(), big.data(), big.size()) == 0);
    std::cout << "[PASS] TestMultiStreamStripedP2PTransfer\n";
}

// 5. Master HA Multi-Endpoint Failover + State Snapshot Persistence + Hotspot Replica Diffusion.
void TestMasterHaSnapshotAndHotspotDiffusion() {
    TempDir dir("master_ha");
    const std::string state_path = (dir.path / "master.state").string();

    DirectoryServerConfig m1_cfg;
    m1_cfg.state_file = state_path;
    auto m1 = ClusterDirectoryServer::Start(m1_cfg).value();
    auto m2 = ClusterDirectoryServer::Start().value();
    const std::string ha_endpoints = m1->Endpoint() + "," + m2->Endpoint();

    auto node_a = Client::Open("node_id=ha-node-a;memory=16MiB;master=" + ha_endpoints).value();
    auto node_b = Client::Open("node_id=ha-node-b;memory=16MiB;master=" + ha_endpoints).value();
    auto node_c = Client::Open("node_id=ha-node-c;memory=16MiB;master=" + ha_endpoints).value();

    // Node A writes hot system prompt.
    CHECK(node_a->PutStr("hot_system_prompt", std::string(16384, 'H')).ok());

    // Node B reads via P2P -> auto-diffuses replica to Node B in both M1 & M2!
    Tier tb = Tier::kNone;
    CHECK(node_b->GetStr("hot_system_prompt", &tb).value() == std::string(16384, 'H'));
    CHECK(tb == Tier::kPeerL1);

    auto dir_client = CreateHttpClusterDirectory(ha_endpoints).value();
    const BlockKey hk = HashStringToBlockKey("hot_system_prompt");
    auto locs = dir_client->Lookup(hk);
    CHECK(locs.ok() && locs.value().size() == 2);  // Replicated across BOTH Node A & Node B!

    // Kill Primary Master M1 -> Node C seamlessly fails over to Standby Master M2!
    m1->Stop();
    Tier tc = Tier::kNone;
    auto gc = node_c->GetStr("hot_system_prompt", &tc);
    CHECK(gc.ok() && tc == Tier::kPeerL1 && gc.value() == std::string(16384, 'H'));

    // Restart a new Master M3 from M1's persisted snapshot file -> state immediately restored!
    DirectoryServerConfig m3_cfg;
    m3_cfg.state_file = state_path;
    auto m3 = ClusterDirectoryServer::Start(m3_cfg).value();
    auto m3_dir = CreateHttpClusterDirectory(m3->Endpoint()).value();
    auto restored_locs = m3_dir->Lookup(hk);
    CHECK(restored_locs.ok() && restored_locs.value().size() >= 2);

    std::cout << "[PASS] TestMasterHaSnapshotAndHotspotDiffusion\n";
}

// 6. DeepSeek MLA Asymmetric Layout Deduplication + Async Transfer Event Callbacks.
void TestMlaLayoutAndAsyncTransferCallbacks() {
    MlaTensorLayout mla;
    mla.num_tokens = 4;
    mla.latent_dim = 16;      // Shared TP-invariant latent vector
    mla.aux_total_heads = 8;  // Optional head-split auxiliary component
    mla.aux_head_dim = 4;
    mla.elem_bytes = 2;

    std::vector<std::byte> latent(4 * 16 * 2, std::byte{0x5A});
    std::vector<std::vector<std::byte>> aux_tp8(8, std::vector<std::byte>(4 * 1 * 4 * 2));
    std::vector<std::span<const std::byte>> aux_spans;
    for (int r = 0; r < 8; ++r) {
        std::fill(aux_tp8[r].begin(), aux_tp8[r].end(), static_cast<std::byte>(0x10 + r));
        aux_spans.push_back(aux_tp8[r]);
    }

    auto canonical = MlaLayoutConverter::PackCanonical(latent, aux_spans, mla).value();
    // Unpack for Decode TP=4, rank=2 -> gets full shared latent + aux heads {4, 5}!
    auto unpacked = MlaLayoutConverter::UnpackForTpRank(canonical, mla, 4, 2).value();
    CHECK(unpacked.first.size() == latent.size());
    CHECK(std::memcmp(unpacked.first.data(), latent.data(), latent.size()) == 0);
    CHECK(unpacked.second.size() == 4 * 2 * 4 * 2);
    CHECK(static_cast<std::uint8_t>(unpacked.second[0]) == 0x14);
    CHECK(static_cast<std::uint8_t>(unpacked.second[8]) == 0x15);

    // Async Gather/Scatter completion callback verification
    auto client = Client::Open("memory=8MiB").value();
    PagedTransferEngine xfer(false);
    std::vector<std::uint8_t> page(4096, 0x33);
    auto buf = client->Engine().AllocateBuffer(4096).value();
    std::atomic<int> cb_fired{0};

    auto gfut = xfer.GatherAsync({{page.data(), 0, 4096}}, buf, [&](Status s) {
        if (s.ok()) cb_fired.fetch_add(1);
    });
    CHECK(gfut.get().ok() && cb_fired.load() == 1);

    std::vector<std::uint8_t> out_page(4096, 0);
    auto sfut = xfer.ScatterAsync(buf, {{out_page.data(), 0, 4096}}, [&](Status s) {
        if (s.ok()) cb_fired.fetch_add(1);
    });
    CHECK(sfut.get().ok() && cb_fired.load() == 2 && out_page[2048] == 0x33);
    std::cout << "[PASS] TestMlaLayoutAndAsyncTransferCallbacks\n";
}

}  // namespace

int main() {
    TestTurnkeyClientFacadeAndEnv();
    TestDirectoryFlockExclusiveProtection();
    TestVariableLengthMultiExtentShm();
    TestMultiStreamStripedP2PTransfer();
    TestMasterHaSnapshotAndHotspotDiffusion();
    TestMlaLayoutAndAsyncTransferCallbacks();
    std::cout << "\nAll 6 gap-closure & turnkey Client acceptance suites PASSED!\n";
    return 0;
}
