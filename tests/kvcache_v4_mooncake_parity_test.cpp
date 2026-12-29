#include "kvcache/client.hpp"
#include "kvcache/distributed.hpp"
#include "kvcache/kvcache_c.h"
#include "kvcache/transfer.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <cstring>
#include <future>
#include <iostream>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace kvcache;

namespace {

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::cerr << "V4 CHECK FAILED at " << __FILE__ << ":" << __LINE__     \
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

// 1. 64-Shard ClusterDirectoryServer Concurrency + Single-RPC Batched Registration
void TestShardedDirectoryBatchRegistrationAndConcurrency() {
    auto srv_or = ClusterDirectoryServer::Start({});
    CHECK(srv_or.ok());
    auto srv = std::move(srv_or).value();

    auto c1_or = Client::Open(
        "memory=32MiB;node_id=batch-n1;master=" + srv->Endpoint());
    CHECK(c1_or.ok());
    auto c1 = std::move(c1_or).value();

    std::vector<std::string> keys_owned;
    std::vector<std::string> vals_owned;
    std::vector<std::pair<std::string_view, std::string_view>> kvs;
    keys_owned.reserve(48);
    vals_owned.reserve(48);
    for (int i = 0; i < 48; ++i) {
        keys_owned.push_back("sharded-batch-k-" + std::to_string(i));
        vals_owned.push_back(std::string(2048, static_cast<char>('A' + (i % 26))));
    }
    for (int i = 0; i < 48; ++i) {
        kvs.emplace_back(keys_owned[i], vals_owned[i]);
    }

    // BatchPutStr of 48 blocks must send a SINGLE `/v1/block/batch_register` RPC!
    CHECK(c1->BatchPutStr(kvs).ok());
    CHECK(c1->Stats().dir_batch_registrations == 1);

    const std::string metrics = HttpGet(srv->Endpoint(), "/metrics");
    CHECK(metrics.find("kvcache_master_batch_registrations_total 1") != std::string::npos);
    CHECK(metrics.find("kvcache_master_registered_blocks 48") != std::string::npos);

    // Hammer all 64 directory shards concurrently with 10 threads doing batch register,
    // shared-lock batch lookup, batch unregister, and cache-aware routing!
    std::atomic<bool> ok{true};
    std::vector<std::thread> threads;
    for (int t = 0; t < 10; ++t) {
        threads.emplace_back([&, t]() {
            auto dir_or = CreateHttpClusterDirectory(srv->Endpoint());
            if (!dir_or.ok()) {
                ok.store(false);
                return;
            }
            auto dir = std::move(dir_or).value();
            const std::string nid = "worker-" + std::to_string(t);
            NodeRoutingProfile prof{nid, "127.0.0.1:" + std::to_string(19000 + t), 0.1 * (t % 5)};
            if (!dir->SendHeartbeat(prof, 15000).ok()) ok.store(false);

            std::vector<BlockRegistration> regs;
            std::vector<BlockKey> bks;
            for (int j = 0; j < 24; ++j) {
                BlockKey k = HashStringToBlockKey(nid + "-blk-" + std::to_string(j));
                RemoteBlockLocation loc;
                loc.node_id = nid;
                loc.endpoint = prof.endpoint;
                loc.tier = Tier::kL1Memory;
                loc.remote_addr = 0x100000ULL + static_cast<std::uint64_t>(j) * 4096ULL;
                loc.rkey = 0x12340000U + static_cast<std::uint32_t>(t);
                loc.byte_length = 4096;
                regs.push_back({k, loc});
                bks.push_back(k);
            }
            if (!dir->BatchRegisterBlocks(regs, 15000).ok()) ok.store(false);

            auto lk = dir->BatchLookup(bks);
            if (!lk.ok() || lk.value().size() != bks.size()) {
                ok.store(false);
                return;
            }
            for (const auto& list : lk.value()) {
                if (list.empty()) ok.store(false);
            }

            auto rt = dir->RoutePrefix({bks.data(), 4});
            if (!rt.ok() || rt.value().estimated_prefix_hits < 4) ok.store(false);

            if (!dir->BatchUnregisterBlocks({bks.data(), 12}, nid).ok()) ok.store(false);
        });
    }
    for (auto& th : threads) th.join();
    CHECK(ok.load());
    std::cout << "[PASS] TestShardedDirectoryBatchRegistrationAndConcurrency\n";
}

// 2. RDMA Verbs Transport + Slab Pool MR Pre-Registration Cache + Access Bounds Protection
void TestRdmaTransportSlabMrCachingAndAccessProtection() {
    auto srv_or = ClusterDirectoryServer::Start({});
    CHECK(srv_or.ok());
    auto srv = std::move(srv_or).value();

    auto n1_or = Client::Open(
        "memory=32MiB;node_id=rdma-prefill;transport=rdma;master=" + srv->Endpoint());
    auto n2_or = Client::Open(
        "memory=32MiB;node_id=rdma-decode;transport=rdma;master=" + srv->Endpoint());
    CHECK(n1_or.ok() && n2_or.ok());
    auto n1 = std::move(n1_or).value();
    auto n2 = std::move(n2_or).value();

    CHECK(n1->Resources().rdma_enabled);
    CHECK(n2->Resources().rdma_enabled);
    CHECK(n1->Engine().SupportsRdma());

    // Allocate & release a 64 KiB buffer 8 times to verify slab freelist caches its RDMA MR
    // instead of re-registering new MRs on every allocation!
    std::uint32_t first_rkey = 0;
    for (int i = 0; i < 8; ++i) {
        auto b_or = n1->Engine().AllocateBuffer(64 * 1024);
        CHECK(b_or.ok());
        auto b = std::move(b_or).value();
        CHECK(b.rdma_registered());
        CHECK(b.backing()->rdma_rkey != 0);
        if (i == 0) first_rkey = b.backing()->rdma_rkey;
        else CHECK(b.backing()->rdma_rkey == first_rkey);
    }
    CHECK(n1->Stats().rdma_registered_slabs == 1);

    // Put a 1.5 MiB KV tensor block on n1 (triggers 4-QP striped One-Sided RDMA READ on n2!).
    std::string large_kv(1536 * 1024, '\0');
    for (std::size_t i = 0; i < large_kv.size(); ++i) {
        large_kv[i] = static_cast<char>((i * 131 + 17) & 0xFF);
    }
    CHECK(n1->PutStr("deepseek-r1:layer0:longctx", large_kv).ok());

    // Verify kvcache_master stored non-zero RDMA (remote_addr, rkey).
    auto dir = CreateHttpClusterDirectory(srv->Endpoint()).value();
    const BlockKey bk = HashStringToBlockKey("deepseek-r1:layer0:longctx");
    auto locs = dir->Lookup(bk).value();
    CHECK(locs.size() == 1);
    CHECK(locs[0].remote_addr != 0);
    CHECK(locs[0].rkey != 0);

    // Decode node fetches via One-Sided RDMA READ.
    Tier hit_tier = Tier::kNone;
    auto got = n2->GetStr("deepseek-r1:layer0:longctx", &hit_tier);
    CHECK(got.ok());
    CHECK(hit_tier == Tier::kPeerL1);
    CHECK(got.value() == large_kv);

    // Adversarial RDMA Protection Domain check: invalid rkey & out-of-bounds offset MUST fail!
    auto rogue_rdma = CreateRdmaP2PTransport({}).value();
    auto dst_buf = n2->Engine().AllocateBuffer(4096).value();

    RemoteBlockLocation bad_rkey_loc = locs[0];
    bad_rkey_loc.rkey ^= 0xDEADBEEFU;
    bad_rkey_loc.byte_length = 4096;
    std::size_t out_len = 0;
    Status bad_st = rogue_rdma->FetchRemote(bad_rkey_loc, bk, dst_buf, &out_len);
    CHECK(!bad_st.ok());

    RemoteBlockLocation oob_addr_loc = locs[0];
    oob_addr_loc.remote_addr += 16 * 1024 * 1024;  // Past end of registered slab MR!
    oob_addr_loc.byte_length = 4096;
    Status oob_st = rogue_rdma->FetchRemote(oob_addr_loc, bk, dst_buf, &out_len);
    CHECK(!oob_st.ok());

    std::cout << "[PASS] TestRdmaTransportSlabMrCachingAndAccessProtection\n";
}

// 3. Prefill-Decode (P/D) Disaggregation: Direct Keyed Push & Zero-Alloc One-Sided Target Streaming
void TestPdDisaggregationDirectPushAndZeroAllocLayerStreaming() {
    // Notice: P/D Disaggregation works directly peer-to-peer over RDMA even WITHOUT a master!
    auto prefill = Client::Open("memory=32MiB;node_id=pd-prefill;transport=rdma").value();
    auto decode = Client::Open("memory=32MiB;node_id=pd-decode;transport=rdma").value();
    const std::string decode_ep = decode->Resources().p2p_listen_endpoint;
    CHECK(!decode_ep.empty());

    // Mode A: Prefill pushes 12 prefix blocks directly into Decode's L1 DRAM.
    std::vector<std::string> ks, vs;
    std::vector<std::pair<std::string_view, std::string_view>> batch;
    ks.reserve(12);
    vs.reserve(12);
    for (int i = 0; i < 12; ++i) {
        ks.push_back("pd-req-99:blk-" + std::to_string(i));
        vs.push_back("prefill_computed_kv_block_" + std::to_string(i) + std::string(1024, 'K'));
    }
    for (int i = 0; i < 12; ++i) batch.emplace_back(ks[i], vs[i]);

    CHECK(prefill->BatchPushStrToPeer(decode_ep, batch).ok());
    CHECK(prefill->Stats().p2p_pushes == 12);

    // Decode immediately gets L1 DRAM hits (zero network wait at Decode step!).
    for (int i = 0; i < 12; ++i) {
        Tier t = Tier::kNone;
        auto r = decode->GetStr(ks[i], &t);
        CHECK(r.ok());
        CHECK(t == Tier::kL1Memory);
        CHECK(r.value() == vs[i]);
    }
    CHECK(decode->Stats().misses == 0);

    // Mode B: Decode pre-allocates a 256 KiB RDMA target window; Prefill streams 4 layers
    // concurrently into offsets [0, 64K, 128K, 192K] and commits into Decode's L1!
    constexpr std::size_t kLayerBytes = 64 * 1024;
    constexpr std::size_t kNumLayers = 4;
    auto target_or = decode->PrepareReceiveTarget(kLayerBytes * kNumLayers);
    CHECK(target_or.ok());
    const std::string wire_token = target_or.value().ToWireString();

    // Prefill parses Decode's wire token from RPC metadata.
    auto parsed_target = TransferTargetDescriptor::FromWireString(wire_token);
    CHECK(parsed_target.ok());
    CHECK(parsed_target.value().rkey != 0);

    // Tampered rkey write MUST be rejected with access error.
    TransferTargetDescriptor forged = parsed_target.value();
    forged.rkey ^= 0x11111111U;
    std::string dummy(128, 'X');
    CHECK(!prefill->WriteToPeerTarget(forged, 0, dummy.data(), dummy.size()).ok());

    // Stream layers 0..2 asynchronously in parallel, then commit on layer 3!
    std::vector<std::future<Status>> layer_futs;
    for (std::size_t l = 0; l < kNumLayers - 1; ++l) {
        auto lbuf = prefill->Engine().AllocateBuffer(kLayerBytes).value();
        std::memset(lbuf.data(), static_cast<int>('0' + l), kLayerBytes);
        layer_futs.push_back(prefill->Engine().WriteToPeerTargetAsync(
            parsed_target.value(), l * kLayerBytes, std::move(lbuf)));
    }
    for (auto& f : layer_futs) CHECK(f.get().ok());

    std::string last_layer(kLayerBytes, '3');
    CHECK(prefill->WriteToPeerTarget(
              parsed_target.value(),
              (kNumLayers - 1) * kLayerBytes,
              last_layer.data(),
              last_layer.size(),
              "pd-req-99:multilayer-kv")
              .ok());
    CHECK(prefill->Stats().p2p_direct_target_writes == kNumLayers);

    // Decode reads committed multi-layer block directly from L1 with zero copy!
    Tier zc_tier = Tier::kNone;
    auto committed = decode->GetZeroCopy("pd-req-99:multilayer-kv", &zc_tier);
    CHECK(committed.ok());
    CHECK(zc_tier == Tier::kL1Memory);
    CHECK(committed.value().size() == kLayerBytes * kNumLayers);
    for (std::size_t l = 0; l < kNumLayers; ++l) {
        const char expected_ch = static_cast<char>('0' + l);
        const auto* ptr = reinterpret_cast<const char*>(committed.value().data()) + l * kLayerBytes;
        CHECK(ptr[0] == expected_ch && ptr[kLayerBytes - 1] == expected_ch);
    }

    CHECK(decode->ReleaseReceiveTarget(parsed_target.value().target_id).ok());
    std::cout << "[PASS] TestPdDisaggregationDirectPushAndZeroAllocLayerStreaming\n";
}

// 4. Direct Tensor data_ptr() PagedAttention Gather / Scatter / P/D Push (C++ & C ABI)
void TestDirectPagedTensorDataPtrGatherScatterAndPdPush() {
    auto prefill = Client::Open("memory=32MiB;node_id=tensor-prefill;transport=rdma").value();
    auto decode = Client::Open("memory=32MiB;node_id=tensor-decode;transport=rdma").value();

    // Simulate non-contiguous GPU/Host PagedAttention K & V pools:
    // 32 physical pages, stride = 4096B, active copy slice = 2048B per page.
    constexpr std::size_t kNumPhysPages = 32;
    constexpr std::size_t kPageStride = 4096;
    constexpr std::size_t kPageCopy = 2048;
    std::vector<std::uint8_t> src_k_pool(kNumPhysPages * kPageStride, 0);
    std::vector<std::uint8_t> src_v_pool(kNumPhysPages * kPageStride, 0);

    const std::vector<std::int32_t> src_block_ids = {19, 3, 27, 8, 14, 0, 31, 5};
    std::vector<BlockKey> keys;
    for (std::size_t i = 0; i < src_block_ids.size(); ++i) {
        keys.push_back(HashStringToBlockKey("paged-layer0-blk-" + std::to_string(i)));
        const std::size_t off = static_cast<std::size_t>(src_block_ids[i]) * kPageStride;
        std::memset(src_k_pool.data() + off, static_cast<int>(0x20 + i), kPageCopy);
        std::memset(src_v_pool.data() + off, static_cast<int>(0x80 + i), kPageCopy);
    }

    PagedTransferEngine xfer(/*use_cuda_stream=*/false);
    CHECK(xfer.SavePagedBlocks(
              prefill->Engine(),
              keys,
              src_k_pool.data(),
              src_v_pool.data(),
              src_block_ids,
              kPageStride,
              kPageCopy)
              .ok());

    // Scatter cached blocks into completely different physical page IDs!
    std::vector<std::uint8_t> dst_k_pool(kNumPhysPages * kPageStride, 0);
    std::vector<std::uint8_t> dst_v_pool(kNumPhysPages * kPageStride, 0);
    const std::vector<std::int32_t> dst_block_ids = {2, 11, 6, 25, 1, 17, 9, 30};

    // Append an uncached 9th key to verify contiguous prefix short-circuiting returns 8!
    std::vector<BlockKey> query_keys = keys;
    query_keys.push_back(HashStringToBlockKey("paged-layer0-blk-missing"));
    std::vector<std::int32_t> query_bids = dst_block_ids;
    query_bids.push_back(4);

    auto loaded_or = xfer.LoadPagedBlocks(
        prefill->Engine(),
        query_keys,
        dst_k_pool.data(),
        dst_v_pool.data(),
        query_bids,
        kPageStride,
        kPageCopy);
    CHECK(loaded_or.ok());
    CHECK(loaded_or.value() == 8);

    for (std::size_t i = 0; i < dst_block_ids.size(); ++i) {
        const std::size_t src_off = static_cast<std::size_t>(src_block_ids[i]) * kPageStride;
        const std::size_t dst_off = static_cast<std::size_t>(dst_block_ids[i]) * kPageStride;
        CHECK(std::memcmp(src_k_pool.data() + src_off, dst_k_pool.data() + dst_off, kPageCopy) == 0);
        CHECK(std::memcmp(src_v_pool.data() + src_off, dst_v_pool.data() + dst_off, kPageCopy) == 0);
    }

    // Now test P/D direct paged tensor push from Prefill's pool -> Decode's L1 -> Decode's pool!
    CHECK(xfer.PushPagedBlocksToPeer(
              prefill->Engine(),
              decode->Resources().p2p_listen_endpoint,
              keys,
              src_k_pool.data(),
              src_v_pool.data(),
              src_block_ids,
              kPageStride,
              kPageCopy)
              .ok());

    std::vector<std::uint8_t> decode_k_pool(kNumPhysPages * kPageStride, 0);
    std::vector<std::uint8_t> decode_v_pool(kNumPhysPages * kPageStride, 0);
    const std::vector<std::int32_t> decode_bids = {7, 6, 5, 4, 3, 2, 1, 0};
    auto dec_loaded = xfer.LoadPagedBlocks(
        decode->Engine(),
        keys,
        decode_k_pool.data(),
        decode_v_pool.data(),
        decode_bids,
        kPageStride,
        kPageCopy);
    CHECK(dec_loaded.ok() && dec_loaded.value() == 8);
    for (std::size_t i = 0; i < decode_bids.size(); ++i) {
        const std::size_t src_off = static_cast<std::size_t>(src_block_ids[i]) * kPageStride;
        const std::size_t dec_off = static_cast<std::size_t>(decode_bids[i]) * kPageStride;
        CHECK(std::memcmp(src_k_pool.data() + src_off, decode_k_pool.data() + dec_off, kPageCopy) == 0);
        CHECK(std::memcmp(src_v_pool.data() + src_off, decode_v_pool.data() + dec_off, kPageCopy) == 0);
    }

    // Also verify C ABI `kvcache_c_save_paged_tensors` / `kvcache_c_load_paged_tensors` (Unified MLA single-pool)!
    kvcache_engine_t* c_eng = nullptr;
    CHECK(kvcache_c_open("memory=16MiB", &c_eng) == 0);
    std::vector<std::uint8_t> packed_keys(4 * 32);
    for (int i = 0; i < 4; ++i) {
        BlockKey mk = HashStringToBlockKey("mla-capi-blk-" + std::to_string(i));
        std::memcpy(packed_keys.data() + i * 32, mk.bytes.data(), 32);
    }
    const std::int32_t mla_src_ids[4] = {10, 20, 15, 5};
    const std::int32_t mla_dst_ids[4] = {0, 1, 2, 3};
    std::vector<std::uint8_t> mla_out_pool(kNumPhysPages * kPageStride, 0);
    CHECK(kvcache_c_save_paged_tensors(
              c_eng, packed_keys.data(), 4, src_k_pool.data(), nullptr,
              mla_src_ids, kPageStride, kPageCopy) == 0);
    std::size_t c_loaded = 0;
    CHECK(kvcache_c_load_paged_tensors(
              c_eng, packed_keys.data(), 4, mla_out_pool.data(), nullptr,
              mla_dst_ids, kPageStride, kPageCopy, &c_loaded) == 0);
    CHECK(c_loaded == 4);
    for (int i = 0; i < 4; ++i) {
        CHECK(std::memcmp(
                  src_k_pool.data() + static_cast<std::size_t>(mla_src_ids[i]) * kPageStride,
                  mla_out_pool.data() + static_cast<std::size_t>(mla_dst_ids[i]) * kPageStride,
                  kPageCopy) == 0);
    }
    kvcache_c_destroy(c_eng);

    std::cout << "[PASS] TestDirectPagedTensorDataPtrGatherScatterAndPdPush\n";
}

}  // namespace

int main() {
    TestShardedDirectoryBatchRegistrationAndConcurrency();
    TestRdmaTransportSlabMrCachingAndAccessProtection();
    TestPdDisaggregationDirectPushAndZeroAllocLayerStreaming();
    TestDirectPagedTensorDataPtrGatherScatterAndPdPush();
    std::cout << "\nALL V0.4 MOONCAKE-PARITY TESTS PASSED!\n";
    return 0;
}
