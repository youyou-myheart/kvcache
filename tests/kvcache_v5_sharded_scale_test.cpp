#include "kvcache/client.hpp"
#include "kvcache/distributed.hpp"
#include "kvcache/kvcache_c.h"

#include <arpa/inet.h>
#include <chrono>
#include <cstring>
#include <iostream>
#include <netinet/in.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

using namespace kvcache;

namespace {

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::cerr << "V5 CHECK FAILED at " << __FILE__ << ":" << __LINE__     \
                      << " -> " << #cond << "\n";                                 \
            std::exit(1);                                                         \
        }                                                                         \
    } while (0)

std::string HttpGet(const std::string& endpoint, const std::string& uri) {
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

    const std::string req =
        "GET " + uri + " HTTP/1.1\r\nHost: " + rest + "\r\nConnection: close\r\n\r\n";
    CHECK(::send(fd, req.data(), req.size(), 0) == static_cast<ssize_t>(req.size()));

    std::string raw;
    char buf[4096];
    while (true) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<std::size_t>(n));
    }
    ::close(fd);
    auto pos = raw.find("\r\n\r\n");
    return pos == std::string::npos ? "" : raw.substr(pos + 4);
}

std::uint64_t ParsePromGauge(const std::string& text, const std::string& metric_name) {
    std::istringstream iss(text);
    std::string line;
    const std::string prefix = metric_name + " ";
    while (std::getline(iss, line)) {
        if (line.rfind(prefix, 0) == 0) {
            return std::stoull(line.substr(prefix.size()));
        }
    }
    return 0;
}

// 1. 3-Shard x 2-Replica (6-Daemon) Consistent-Hash Partitioning + Multi-Shard HA Failover + Cross-Shard Routing
void TestConsistentHashShardedClusterPartitioningAndHaFailover() {
    auto s0a = ClusterDirectoryServer::Start({}).value();
    auto s0b = ClusterDirectoryServer::Start({}).value();
    auto s1a = ClusterDirectoryServer::Start({}).value();
    auto s1b = ClusterDirectoryServer::Start({}).value();
    auto s2a = ClusterDirectoryServer::Start({}).value();
    auto s2b = ClusterDirectoryServer::Start({}).value();

    const std::string topology =
        s0a->Endpoint() + "," + s0b->Endpoint() + "|" +
        s1a->Endpoint() + "," + s1b->Endpoint() + "|" +
        s2a->Endpoint() + "," + s2b->Endpoint();

    auto dir = CreateHttpClusterDirectory(topology).value();
    CHECK(dir->NumShards() == 3);

    auto node_a = Client::Open(
        "memory=64MiB;node_id=shard-node-A;transport=rdma;master=" + topology).value();
    auto node_b = Client::Open(
        "memory=64MiB;node_id=shard-node-B;transport=rdma;master=" + topology).value();

    constexpr int kNumBlocks = 300;
    std::vector<std::string> keys_owned;
    std::vector<std::string> vals_owned;
    std::vector<std::pair<std::string_view, std::string_view>> kvs;
    std::vector<std::string_view> key_views;
    std::vector<BlockKey> raw_keys;
    keys_owned.reserve(kNumBlocks);
    vals_owned.reserve(kNumBlocks);

    for (int i = 0; i < kNumBlocks; ++i) {
        keys_owned.push_back("sharded-prompt-blk-" + std::to_string(i));
        vals_owned.push_back("payload_" + std::to_string(i) + "_" + std::string(1024, 'S'));
    }
    for (int i = 0; i < kNumBlocks; ++i) {
        kvs.emplace_back(keys_owned[i], vals_owned[i]);
        key_views.push_back(keys_owned[i]);
        raw_keys.push_back(HashStringToBlockKey(keys_owned[i]));
    }

    CHECK(node_a->BatchPutStr(kvs).ok());

    // Verify true horizontal partitioning: each shard holds ~1/3 of the 300 blocks (no shard holds all 300!).
    const std::uint64_t b0 = ParsePromGauge(HttpGet(s0a->Endpoint(), "/metrics"), "kvcache_master_registered_blocks");
    const std::uint64_t b1 = ParsePromGauge(HttpGet(s1a->Endpoint(), "/metrics"), "kvcache_master_registered_blocks");
    const std::uint64_t b2 = ParsePromGauge(HttpGet(s2a->Endpoint(), "/metrics"), "kvcache_master_registered_blocks");
    CHECK(b0 + b1 + b2 == kNumBlocks);
    CHECK(b0 >= 50 && b0 <= 160);
    CHECK(b1 >= 50 && b1 <= 160);
    CHECK(b2 >= 50 && b2 <= 160);

    // Verify cross-shard contiguous prefix routing across blocks hashed onto 3 different masters!
    auto route1 = dir->RoutePrefix({raw_keys.data(), 16});
    CHECK(route1.ok());
    CHECK(route1.value().node_id == "shard-node-A");
    CHECK(route1.value().estimated_prefix_hits == 16);

    // Kill Shard 0 Primary (s0a) AND Shard 2 Primary (s2a) simultaneously!
    s0a->Stop();
    s2a->Stop();

    // Node B fetches all 300 blocks seamlessly via per-shard HA failover (s0b + s1a + s2b) + RDMA!
    auto fetched = node_b->BatchGetStr(key_views);
    CHECK(fetched.size() == kNumBlocks);
    for (int i = 0; i < kNumBlocks; ++i) {
        CHECK(fetched[i].ok());
        CHECK(fetched[i].value() == vals_owned[i]);
    }

    // Now both Node A and Node B hold all 300 blocks; increase Node A load so cross-shard router picks Node B!
    node_a->SetLoadFactor(0.95);
    node_b->SetLoadFactor(0.05);
    auto route2 = dir->RoutePrefix({raw_keys.data(), 16});
    CHECK(route2.ok());
    CHECK(route2.value().node_id == "shard-node-B");
    CHECK(route2.value().estimated_prefix_hits == 16);

    std::cout << "[PASS] TestConsistentHashShardedClusterPartitioningAndHaFailover (shard split="
              << b0 << "/" << b1 << "/" << b2 << ")\n";
}

// 2. Merkle-Chained Contiguous Prefix Segment Compression (32x Master Metadata Reduction + 1-DMA Read)
void TestPrefixSegmentCompression32xAndSingleDmaFetch() {
    auto s0 = ClusterDirectoryServer::Start({}).value();
    auto s1 = ClusterDirectoryServer::Start({}).value();
    const std::string topo = s0->Endpoint() + "|" + s1->Endpoint();

    auto prefill = Client::Open(
        "memory=64MiB;node_id=seg-prefill;transport=rdma;master=" + topo).value();
    auto decode = Client::Open(
        "memory=64MiB;node_id=seg-decode;transport=rdma;master=" + topo).value();

    constexpr std::size_t kSegBlocks = 32;
    constexpr std::size_t kBlkBytes = 32 * 1024;  // 32 blocks x 32 KiB = 1 MiB contiguous segment!
    std::vector<std::string> ks, vs;
    std::vector<std::pair<std::string_view, std::string_view>> seg_kvs;
    std::vector<std::string_view> key_views;
    std::vector<BlockKey> raw_keys;
    ks.reserve(kSegBlocks);
    vs.reserve(kSegBlocks);

    for (std::size_t i = 0; i < kSegBlocks; ++i) {
        ks.push_back("sys-prompt-v5:blk-" + std::to_string(i));
        vs.push_back(std::string(kBlkBytes, static_cast<char>('a' + (i % 26))));
    }
    for (std::size_t i = 0; i < kSegBlocks; ++i) {
        seg_kvs.emplace_back(ks[i], vs[i]);
        key_views.push_back(ks[i]);
        raw_keys.push_back(HashStringToBlockKey(ks[i]));
    }

    // Put 32 blocks as ONE contiguous PrefixSegment!
    CHECK(prefill->PutPrefixSegmentStr(seg_kvs).ok());
    CHECK(prefill->Stats().dir_segment_registrations == 1);
    CHECK(prefill->Stats().dir_batch_registrations == 0);

    // Master must hold 0 per-block entries, ONLY 1 segment entry representing 32 logical blocks!
    const std::string m0 = HttpGet(s0->Endpoint(), "/metrics");
    const std::string m1 = HttpGet(s1->Endpoint(), "/metrics");
    const std::uint64_t reg_blks =
        ParsePromGauge(m0, "kvcache_master_registered_blocks") +
        ParsePromGauge(m1, "kvcache_master_registered_blocks");
    const std::uint64_t reg_segs =
        ParsePromGauge(m0, "kvcache_master_registered_segments") +
        ParsePromGauge(m1, "kvcache_master_registered_segments");
    const std::uint64_t logical_blks =
        ParsePromGauge(m0, "kvcache_master_segment_logical_blocks") +
        ParsePromGauge(m1, "kvcache_master_segment_logical_blocks");

    CHECK(reg_blks == 0);
    CHECK(reg_segs == 1);
    CHECK(logical_blks == kSegBlocks);

    // MatchPrefix & RoutePrefix must recognize all 32 blocks from that single segment record!
    CHECK(decode->MatchPrefix(key_views) == kSegBlocks);
    auto dir = CreateHttpClusterDirectory(topo).value();
    auto route_dec = dir->RoutePrefix(raw_keys);
    CHECK(route_dec.ok());
    CHECK(route_dec.value().node_id == "seg-prefill");
    CHECK(route_dec.value().estimated_prefix_hits == kSegBlocks);

    // Decode fetches the entire 1 MiB 32-block segment in ONE contiguous multi-QP RDMA segment read!
    auto got = decode->GetPrefixSegmentStr(key_views);
    CHECK(got.size() == kSegBlocks);
    for (std::size_t i = 0; i < kSegBlocks; ++i) {
        CHECK(got[i].ok());
        CHECK(got[i].value() == vs[i]);
    }
    CHECK(decode->Stats().peer_segment_hits == 1);
    CHECK(decode->Stats().peer_p2p_hits == kSegBlocks);

    // Also verify TCP transport contiguous segment fetch!
    auto tcp_srv = ClusterDirectoryServer::Start({}).value();
    auto tcp_p = Client::Open("memory=32MiB;transport=tcp;master=" + tcp_srv->Endpoint()).value();
    auto tcp_d = Client::Open("memory=32MiB;transport=tcp;master=" + tcp_srv->Endpoint()).value();
    CHECK(tcp_p->PutPrefixSegmentStr(seg_kvs).ok());
    auto tcp_got = tcp_d->GetPrefixSegmentStr(key_views);
    CHECK(tcp_got.size() == kSegBlocks);
    for (std::size_t i = 0; i < kSegBlocks; ++i) {
        CHECK(tcp_got[i].ok() && tcp_got[i].value() == vs[i]);
    }
    CHECK(tcp_d->Stats().peer_segment_hits == 1);

    std::cout << "[PASS] TestPrefixSegmentCompression32xAndSingleDmaFetch\n";
}

// 3. 1,200-Node Cluster Scale Simulation (Compact Node-Slot Interning + 165,600 Logical Blocks)
void Test1200NodeScaleControlPlaneSimulation() {
    auto s0 = ClusterDirectoryServer::Start({}).value();
    auto s1 = ClusterDirectoryServer::Start({}).value();
    auto s2 = ClusterDirectoryServer::Start({}).value();
    auto s3 = ClusterDirectoryServer::Start({}).value();
    const std::string topo =
        s0->Endpoint() + "|" + s1->Endpoint() + "|" + s2->Endpoint() + "|" + s3->Endpoint();

    auto dir = CreateHttpClusterDirectory(topo).value();
    CHECK(dir->NumShards() == 4);

    constexpr int kSimulatedNodes = 1200;
    constexpr std::uint32_t kBlocksPerSeg = 64;

    std::vector<BlockKey> target_node_777_prefix;

    for (int n = 0; n < kSimulatedNodes; ++n) {
        const std::string nid = "gpu-node-" + std::to_string(n);
        const std::string ep = "10.20." + std::to_string(n / 250) + "." +
                               std::to_string((n % 250) + 1) + ":19500";
        const double load = 0.2 + 0.5 * (static_cast<double>(n % 10) / 10.0);
        CHECK(dir->SendHeartbeat(NodeRoutingProfile{nid, ep, load}, 60000).ok());

        // Each node registers 2 x 64-block PrefixSegments (= 128 logical blocks) + 10 individual blocks.
        for (int sg = 0; sg < 2; ++sg) {
            BlockKey head = HashStringToBlockKey(nid + ":seg" + std::to_string(sg) + ":head");
            BlockKey tail = HashStringToBlockKey(nid + ":seg" + std::to_string(sg) + ":tail");
            if (n == 777 && sg == 0) {
                target_node_777_prefix.push_back(head);
                for (std::uint32_t b = 1; b + 1 < kBlocksPerSeg; ++b) {
                    target_node_777_prefix.push_back(
                        HashStringToBlockKey(nid + ":seg0:mid:" + std::to_string(b)));
                }
                target_node_777_prefix.push_back(tail);
            }
            PrefixSegmentRegistration sreg;
            sreg.head_key = head;
            sreg.tail_key = tail;
            sreg.block_count = kBlocksPerSeg;
            sreg.stride_bytes = 65536;
            sreg.base_loc.node_id = nid;
            sreg.base_loc.endpoint = ep;
            sreg.base_loc.tier = Tier::kL1Memory;
            sreg.base_loc.remote_addr = 0x7F0000000000ULL + static_cast<std::uint64_t>(sg) * 0x400000ULL;
            sreg.base_loc.rkey = 0x9000U + static_cast<std::uint32_t>(n);
            sreg.base_loc.byte_length = 65536;
            CHECK(dir->RegisterPrefixSegment(sreg, 60000).ok());
        }

        std::vector<BlockRegistration> bregs;
        bregs.reserve(10);
        for (int b = 0; b < 10; ++b) {
            BlockRegistration br;
            br.key = HashStringToBlockKey(nid + ":indiv:" + std::to_string(b));
            br.loc.node_id = nid;
            br.loc.endpoint = ep;
            br.loc.tier = Tier::kL1Memory;
            br.loc.remote_addr = 0x7F8000000000ULL + static_cast<std::uint64_t>(b) * 65536ULL;
            br.loc.rkey = 0x9000U + static_cast<std::uint32_t>(n);
            br.loc.byte_length = 65536;
            bregs.push_back(std::move(br));
        }
        CHECK(dir->BatchRegisterBlocks(bregs, 60000).ok());
    }

    // Aggregate metrics across all 4 master shards!
    const ClusterDirectoryServer* servers[4] = {s0.get(), s1.get(), s2.get(), s3.get()};
    std::uint64_t sum_indiv_blocks = 0;
    std::uint64_t sum_segments = 0;
    std::uint64_t sum_seg_logical_blocks = 0;
    std::uint64_t max_shard_bytes = 0;

    for (int i = 0; i < 4; ++i) {
        const std::string m = HttpGet(servers[i]->Endpoint(), "/metrics");
        CHECK(ParsePromGauge(m, "kvcache_master_live_nodes") == kSimulatedNodes);
        sum_indiv_blocks += ParsePromGauge(m, "kvcache_master_registered_blocks");
        sum_segments += ParsePromGauge(m, "kvcache_master_registered_segments");
        sum_seg_logical_blocks += ParsePromGauge(m, "kvcache_master_segment_logical_blocks");
        const std::uint64_t est = ParsePromGauge(m, "kvcache_master_estimated_index_bytes");
        if (est > max_shard_bytes) max_shard_bytes = est;
    }

    // 1,200 nodes * 10 indiv = 12,000 individual blocks; 1,200 * 2 = 2,400 segments = 153,600 logical blocks!
    CHECK(sum_indiv_blocks == 12000);
    CHECK(sum_segments == 2400);
    CHECK(sum_seg_logical_blocks == 153600);
    const std::uint64_t total_logical_blocks = sum_indiv_blocks + sum_seg_logical_blocks;
    CHECK(total_logical_blocks == 165600);
    // Each master shard uses < 512 KiB for 1,200 nodes & 165,600 logical cluster blocks (< 3.2 B / logical block)!
    CHECK(max_shard_bytes < 512 * 1024);

    // Route a 64-block prefix across all 1,200 live nodes & 4 shards!
    const auto t0 = std::chrono::steady_clock::now();
    auto dec = dir->RoutePrefix(target_node_777_prefix);
    const double route_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECK(dec.ok());
    CHECK(dec.value().node_id == "gpu-node-777");
    CHECK(dec.value().estimated_prefix_hits == kBlocksPerSeg);

    // Verify clean node leave across all 4 shards purges slot entries cleanly!
    CHECK(dir->NodeLeave("gpu-node-777").ok());
    auto seg_after_leave = dir->LookupPrefixSegment(
        target_node_777_prefix.front(), target_node_777_prefix.back(), kBlocksPerSeg);
    CHECK(seg_after_leave.ok() && seg_after_leave.value().empty());

    std::cout << "[PASS] Test1200NodeScaleControlPlaneSimulation (1200 nodes, 165600 logical blocks, "
              << "max_shard_mem=" << (max_shard_bytes / 1024) << " KiB, route_ms=" << route_ms << " ms)\n";
}

}  // namespace

int main() {
    TestConsistentHashShardedClusterPartitioningAndHaFailover();
    TestPrefixSegmentCompression32xAndSingleDmaFetch();
    Test1200NodeScaleControlPlaneSimulation();
    std::cout << "\nALL V0.5 1000+-NODE SHARDED CONTROL PLANE TESTS PASSED!\n";
    return 0;
}
