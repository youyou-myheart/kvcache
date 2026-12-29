#include "kvcache/client.hpp"
#include "kvcache/distributed.hpp"

#include <arpa/inet.h>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

using namespace kvcache;

namespace {

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::cerr << "V3 CHECK FAILED at " << __FILE__ << ":" << __LINE__    \
                      << " -> " << #cond << "\n";                                \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

struct TempDir {
    std::filesystem::path path;
    explicit TempDir(const std::string& name) {
        path = std::filesystem::temp_directory_path() /
               ("kvcache_v3_" + name + "_" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

std::string HttpGetEndpoint(const std::string& endpoint, const std::string& uri) {
    std::string rest = endpoint;
    if (rest.rfind("http://", 0) == 0) rest = rest.substr(7);
    auto colon = rest.rfind(':');
    const std::string host = rest.substr(0, colon);
    const std::uint16_t port = static_cast<std::uint16_t>(std::stoi(rest.substr(colon + 1)));

    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    CHECK(fd >= 0);
    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    ::inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
    CHECK(::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) == 0);

    std::string req = "GET " + uri + " HTTP/1.1\r\nHost: " + rest + "\r\nConnection: close\r\n\r\n";
    (void)::send(fd, req.data(), req.size(), 0);
    std::string raw;
    char buf[4096];
    while (true) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<std::size_t>(n));
    }
    ::close(fd);
    return raw;
}

// 1. Coalesced KVCacheEngine::BatchGet & Micro-Batched Async L3 BatchPut.
void TestCoalescedBatchGetAndMicroBatchFlush() {
    TempDir dir("batch_coal");
    ObjectStoreConfig scfg;
    scfg.local_sim_dir = dir.path.string();
    scfg.packed_mode = true;
    auto l3 = CreateObjectStoreBackend(scfg).value();

    EngineConfig ecfg;
    ecfg.l1.max_bytes = 16 * 1024 * 1024;
    ecfg.write_policy = WritePolicy::kAsyncWriteBehind;
    ecfg.pipeline.l3_worker_threads = 1;
    auto eng = KVCacheEngine::Create(ecfg, l3).value();

    std::vector<BlockKey> keys;
    std::vector<PutItem> items;
    for (int i = 0; i < 12; ++i) {
        keys.push_back(HashStringToBlockKey("coal_k_" + std::to_string(i)));
        auto buf = eng->AllocateBuffer(8192).value();
        std::memset(buf.data(), static_cast<int>(0x20 + i), 8192);
        items.push_back({keys.back(), std::move(buf), {}});
    }

    CHECK(eng->BatchPut(items).ok());
    CHECK(eng->Flush(5000).ok());
    CHECK(eng->Stats().l3_writes == 12);
    CHECK(eng->Stats().l3_batch_flushes >= 1);

    eng->ClearL1();
    auto got = eng->BatchGet(keys);
    CHECK(got.size() == 12);
    for (int i = 0; i < 12; ++i) {
        CHECK(got[i].status.ok() && got[i].source_tier == Tier::kL3Backend);
        CHECK(static_cast<std::uint8_t>(got[i].buffer.data()[0]) == static_cast<std::uint8_t>(0x20 + i));
    }
    CHECK(eng->Stats().l3_coalesced_gets == 1);  // Single coalesced L3 BatchGet!
    std::cout << "[PASS] TestCoalescedBatchGetAndMicroBatchFlush\n";
}

// 2. Explicit L1 DRAM Pin/Unpin Immunity + Live Runtime ResizeMemory.
void TestExplicitPinAndLiveResizeMemory() {
    auto cli = Client::Open("memory=256KiB").value();

    const std::string sys0(32 * 1024, 'P');
    const std::string sys1(32 * 1024, 'Q');
    CHECK(cli->PutStr("sys_prompt_0", sys0).ok());
    CHECK(cli->PutStr("sys_prompt_1", sys1).ok());
    CHECK(cli->Pin("sys_prompt_0"));
    CHECK(cli->Pin("sys_prompt_1"));
    CHECK(cli->IsPinned("sys_prompt_0") && cli->IsPinned("sys_prompt_1"));
    CHECK(cli->Stats().l1_pinned_bytes == 64 * 1024);

    // Flood 20 unpinned 32 KiB blocks (640 KiB >> 256 KiB) -> pinned blocks must never be evicted!
    for (int i = 0; i < 20; ++i) {
        CHECK(cli->PutStr("chat_blk_" + std::to_string(i), std::string(32 * 1024, 'x')).ok());
    }

    // Shrink L1 live down to 96 KiB -> forces eviction of unpinned blocks while keeping 64 KiB pinned!
    CHECK(cli->ResizeMemory("96KiB").ok());
    CHECK(cli->Stats().l1_used_bytes <= 96 * 1024);

    Tier t0 = Tier::kNone, t1 = Tier::kNone;
    CHECK(cli->GetStr("sys_prompt_0", &t0).value() == sys0 && t0 == Tier::kL1Memory);
    CHECK(cli->GetStr("sys_prompt_1", &t1).value() == sys1 && t1 == Tier::kL1Memory);

    // Unpin -> now regular traffic can evict them cleanly.
    CHECK(cli->Unpin("sys_prompt_0"));
    CHECK(!cli->IsPinned("sys_prompt_0"));
    CHECK(cli->Stats().l1_pinned_bytes == 32 * 1024);
    std::cout << "[PASS] TestExplicitPinAndLiveResizeMemory\n";
}

// 3. Dynamic SetLoadFactor shifting live cluster Cache-Aware Routing.
void TestDynamicLoadFactorClusterRouting() {
    auto master = ClusterDirectoryServer::Start().value();
    auto dir = CreateHttpClusterDirectory(master->Endpoint()).value();

    auto node_a = Client::Open("node_id=dyn-a;memory=16MiB;master=" + master->Endpoint()).value();
    auto node_b = Client::Open("node_id=dyn-b;memory=16MiB;master=" + master->Endpoint()).value();

    std::vector<BlockKey> prompt;
    for (int i = 0; i < 4; ++i) {
        std::string k = "shared_p_" + std::to_string(i);
        prompt.push_back(HashStringToBlockKey(k));
        CHECK(node_a->PutStr(k, std::string(4096, 'A')).ok());
        CHECK(node_b->PutStr(k, std::string(4096, 'A')).ok());
    }

    node_a->SetLoadFactor(0.10);
    node_b->SetLoadFactor(0.60);
    auto r1 = dir->RoutePrefix(prompt);
    CHECK(r1.ok() && r1.value().node_id == "dyn-a");

    // Simulate burst load spike on dyn-a -> router immediately shifts to dyn-b!
    node_a->SetLoadFactor(0.95);
    node_b->SetLoadFactor(0.15);
    auto r2 = dir->RoutePrefix(prompt);
    CHECK(r2.ok() && r2.value().node_id == "dyn-b");
    std::cout << "[PASS] TestDynamicLoadFactorClusterRouting\n";
}

// 4. Portable .kvpack ExportPack & Cold-Pod WarmupFromPack + CRC32C Tamper Detection.
void TestExportPackAndColdPodWarmup() {
    TempDir dir("pack_warmup");
    const std::string pack_file = (dir.path / "enterprise_prompts.kvpack").string();

    auto builder = Client::Open("memory=16MiB").value();
    std::vector<std::pair<std::string_view, std::string_view>> seed = {
        {"rag:doc:0", "knowledge_chunk_0_payload_data"},
        {"rag:doc:1", "knowledge_chunk_1_payload_data"},
        {"rag:doc:2", "knowledge_chunk_2_payload_data"},
    };
    CHECK(builder->BatchPutStr(seed).ok());

    std::string_view export_keys[] = {"rag:doc:0", "rag:doc:1", "rag:doc:2"};
    auto exported = builder->ExportPack(export_keys, pack_file);
    CHECK(exported.ok() && exported.value() == 3);

    // Cold pod warms up from pack with pin_in_l1 = true.
    auto cold_pod = Client::Open("memory=16MiB").value();
    auto warmed = cold_pod->WarmupFromPack(pack_file, /*pin_in_l1=*/true);
    CHECK(warmed.ok() && warmed.value() == 3);

    auto batch_got = cold_pod->BatchGetStr(export_keys);
    CHECK(batch_got.size() == 3);
    CHECK(batch_got[0].value() == "knowledge_chunk_0_payload_data");
    CHECK(batch_got[2].value() == "knowledge_chunk_2_payload_data");
    CHECK(cold_pod->IsPinned("rag:doc:0"));

    // Corrupt a byte at the end of pack_file -> WarmupFromPack must reject with kCorrupted!
    {
        std::fstream fs(pack_file, std::ios::in | std::ios::out | std::ios::binary);
        fs.seekp(-2, std::ios::end);
        char bad = '\xFF';
        fs.write(&bad, 1);
    }
    auto tamper_pod = Client::Open("memory=16MiB").value();
    auto bad_res = tamper_pod->WarmupFromPack(pack_file);
    CHECK(!bad_res.ok() && bad_res.status().code() == StatusCode::kCorrupted);
    std::cout << "[PASS] TestExportPackAndColdPodWarmup\n";
}

// 5. Embedded SDK HTTP /metrics & /v1/resources Admin Server.
void TestEmbeddedHttpMetricsAndResourcesServer() {
    auto cli = Client::Open("node_id=obs-pod-1;memory=16MiB;metrics_listen=127.0.0.1:0").value();
    const std::string ep = cli->Resources().metrics_listen_endpoint;
    CHECK(!ep.empty());

    CHECK(cli->PutStr("obs_k1", "metrics_value").ok());
    CHECK(cli->Pin("obs_k1"));
    CHECK(cli->GetStr("obs_k1").ok());

    const std::string health = HttpGetEndpoint(ep, "/healthz");
    CHECK(health.find("200 OK") != std::string::npos);

    const std::string prom = HttpGetEndpoint(ep, "/metrics");
    CHECK(prom.find("kvcache_hits_total{instance=\"obs-pod-1\",tier=\"l1\"} 1") != std::string::npos);
    CHECK(prom.find("tier=\"l1_pinned\"") != std::string::npos);

    const std::string res_json = HttpGetEndpoint(ep, "/v1/resources");
    CHECK(res_json.find("\"node_id\":\"obs-pod-1\"") != std::string::npos);
    CHECK(res_json.find("\"l1_hits\":1") != std::string::npos);
    std::cout << "[PASS] TestEmbeddedHttpMetricsAndResourcesServer\n";
}

}  // namespace

int main() {
    TestCoalescedBatchGetAndMicroBatchFlush();
    TestExplicitPinAndLiveResizeMemory();
    TestDynamicLoadFactorClusterRouting();
    TestExportPackAndColdPodWarmup();
    TestEmbeddedHttpMetricsAndResourcesServer();
    std::cout << "\nAll 5 kvcache v0.3 iteration acceptance suites PASSED!\n";
    return 0;
}
