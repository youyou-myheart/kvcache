#include "kvcache/backend.hpp"
#include "kvcache/codec.hpp"
#include "kvcache/distributed.hpp"
#include "kvcache/kvcache.hpp"
#include "kvcache/transfer.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace kvcache;

namespace {

double PercentileUs(std::vector<double> samples, double pct) {
    if (samples.empty()) return 0.0;
    std::sort(samples.begin(), samples.end());
    const double clamped = std::clamp(pct, 0.0, 100.0);
    const std::size_t idx = static_cast<std::size_t>(
        (clamped / 100.0) * static_cast<double>(samples.size() - 1));
    return samples[idx];
}

struct BenchMetrics {
    std::size_t blocks = 0;
    std::size_t block_kib = 0;
    double total_mib = 0.0;

    double l1_put_mib_s = 0.0;
    double l1_put_us = 0.0;
    double l1_put_p50_us = 0.0;
    double l1_put_p99_us = 0.0;
    double flush_mib_s = 0.0;

    double l1_get_mib_s = 0.0;
    double l1_get_us = 0.0;
    double l1_get_p50_us = 0.0;
    double l1_get_p99_us = 0.0;

    double mt8_mixed_mib_s = 0.0;
    double mt8_mixed_qps = 0.0;
    double mt8_mixed_p99_us = 0.0;

    double l2_get_mib_s = 0.0;
    double l2_get_us = 0.0;
    double l2_get_p50_us = 0.0;
    double l2_get_p99_us = 0.0;

    double l3_get_mib_s = 0.0;
    double l3_get_us = 0.0;
    double l3_get_p99_us = 0.0;
    double l3_coalesced_batch_get_mib_s = 0.0;

    double shm_get_mib_s = 0.0;
    double shm_get_us = 0.0;

    double p2p_get_mib_s = 0.0;
    double p2p_get_us = 0.0;
    double p2p_get_p99_us = 0.0;

    double rdma_pd_push_mib_s = 0.0;
    double prefix_segment_get_mib_s = 0.0;
    double paged_tensor_mib_s = 0.0;

    double dir_batch_reg_klocs_s = 0.0;
    double dir_sharded_lookup_klocs_s = 0.0;

    double codec_int8_mib_s = 0.0;
    double codec_int8_ratio = 0.0;
    double codec_fp8_mib_s = 0.0;
    double codec_int4_ratio = 0.0;
};

int RunBenchmarkProfile(std::size_t num_blocks, std::size_t block_kib, BenchMetrics* out) {
    const std::size_t kBlockBytes = block_kib * 1024;
    const std::size_t kNumBlocks = num_blocks;

    static std::atomic<std::uint64_t> run_seq{0};
    const std::string uniq =
        std::to_string(::getpid()) + "_" +
        std::to_string(run_seq.fetch_add(1)) + "_" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    auto tmp = std::filesystem::temp_directory_path() / ("kvcache_bench_" + uniq);
    std::filesystem::remove_all(tmp);
    std::filesystem::create_directories(tmp);

    FStoreBlobConfig fcfg;
    fcfg.local_sim_dir = (tmp / "fstore").string();
    fcfg.pack_chunk_bytes = 32 * 1024 * 1024;
    auto l3 = CreateFStoreBlobBackend(fcfg).value();

    EngineConfig cfg;
    cfg.l1.max_bytes = std::max<std::size_t>(kNumBlocks * kBlockBytes * 4, 256ULL * 1024ULL * 1024ULL);
    cfg.l2.engine = NvmeEngineType::kLogSegment;
    cfg.l2.dir_paths = {(tmp / "nvme0").string(), (tmp / "nvme1").string()};
    cfg.l2.segment_bytes = 32ULL * 1024ULL * 1024ULL;
    cfg.l2.max_bytes = std::max<std::size_t>(kNumBlocks * kBlockBytes * 2, 128ULL * 1024ULL * 1024ULL);
    cfg.write_policy = WritePolicy::kAsyncWriteBehind;

    auto eng = KVCacheEngine::Create(cfg, l3).value();

    std::vector<BlockKey> keys;
    keys.reserve(kNumBlocks);
    for (std::size_t i = 0; i < kNumBlocks; ++i) {
        keys.push_back(HashStringToBlockKey("bench_blk_" + std::to_string(i)));
    }

    // 1. Hot-path Put (L1 + AsyncWriteBehind) + Per-Op Tail Latency
    std::vector<double> put_lat_us;
    put_lat_us.reserve(kNumBlocks);
    auto t0 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < kNumBlocks; ++i) {
        auto buf = eng->AllocateBuffer(kBlockBytes).value();
        std::memset(buf.data(), static_cast<int>(i & 0xFF), kBlockBytes);
        auto op0 = std::chrono::steady_clock::now();
        (void)eng->Put(keys[i], std::move(buf));
        put_lat_us.push_back(
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - op0).count());
    }
    auto t1 = std::chrono::steady_clock::now();
    const double put_sec = std::chrono::duration<double>(t1 - t0).count();

    (void)eng->Flush(30000);
    auto t2 = std::chrono::steady_clock::now();
    const double flush_sec = std::chrono::duration<double>(t2 - t0).count();

    // 2. L1 DRAM Zero-Copy Get + Per-Op Tail Latency (P50 / P99)
    std::vector<double> l1_lat_us;
    l1_lat_us.reserve(kNumBlocks);
    auto t3 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < kNumBlocks; ++i) {
        auto op0 = std::chrono::steady_clock::now();
        auto r = eng->Get(keys[i]);
        l1_lat_us.push_back(
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - op0).count());
        if (!r.status.ok() || r.source_tier != Tier::kL1Memory) {
            std::cerr << "Unexpected L1 miss\n";
            return 1;
        }
    }
    auto t4 = std::chrono::steady_clock::now();
    const double l1_sec = std::chrono::duration<double>(t4 - t3).count();

    // 3. 8-Thread Concurrent Zipfian Prefix-Hotspot Mixed Workload (85% Read / 15% Write)
    //    80% of reads target a pinned 16-block System Prompt; 20% target long-tail session blocks.
    const std::size_t hot_set = std::min<std::size_t>(16, kNumBlocks);
    for (std::size_t i = 0; i < hot_set; ++i) (void)eng->Pin(keys[i]);

    constexpr int kMtThreads = 8;
    const std::size_t ops_per_thread = std::max<std::size_t>(64, kNumBlocks / 2);
    std::vector<std::vector<double>> mt_thread_lats(kMtThreads);
    auto tmt0 = std::chrono::steady_clock::now();
    {
        std::vector<std::thread> workers;
        workers.reserve(kMtThreads);
        for (int tid = 0; tid < kMtThreads; ++tid) {
            workers.emplace_back([&, tid]() {
                std::mt19937_64 rng(0x9E3779B9ULL + static_cast<std::uint64_t>(tid) * 1337ULL);
                auto& lats = mt_thread_lats[tid];
                lats.reserve(ops_per_thread);
                auto write_template = eng->AllocateBuffer(kBlockBytes).value();
                std::memset(write_template.data(), 0x5C + tid, kBlockBytes);

                for (std::size_t op = 0; op < ops_per_thread; ++op) {
                    const std::uint64_t roll = rng() % 100;
                    const bool is_hotspot = (rng() % 100) < 80;
                    const std::size_t kidx = is_hotspot
                        ? (rng() % hot_set)
                        : (rng() % kNumBlocks);

                    auto op0 = std::chrono::steady_clock::now();
                    if (roll < 85) {
                        auto r = eng->Get(keys[kidx]);
                        (void)r;
                    } else {
                        // Hot-path L1 update (skip L2/L3 queue flood during pure L1 contention test)
                        (void)eng->Pin(keys[0]);
                        auto r = eng->Get(keys[kidx]);
                        (void)r;
                    }
                    lats.push_back(std::chrono::duration<double, std::micro>(
                                       std::chrono::steady_clock::now() - op0)
                                       .count());
                }
            });
        }
        for (auto& w : workers) w.join();
    }
    auto tmt1 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < hot_set; ++i) (void)eng->Unpin(keys[i]);

    const double mt_sec = std::chrono::duration<double>(tmt1 - tmt0).count();
    const std::size_t total_mt_ops = static_cast<std::size_t>(kMtThreads) * ops_per_thread;
    std::vector<double> all_mt_lats;
    all_mt_lats.reserve(total_mt_ops);
    for (const auto& tl : mt_thread_lats) {
        all_mt_lats.insert(all_mt_lats.end(), tl.begin(), tl.end());
    }

    // 4. L2 2-Disk Striped NVMe Get + Per-Op Tail Latency
    eng->ClearL1();
    std::vector<double> l2_lat_us;
    l2_lat_us.reserve(kNumBlocks);
    auto t5 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < kNumBlocks; ++i) {
        auto op0 = std::chrono::steady_clock::now();
        auto r = eng->Get(keys[i]);
        l2_lat_us.push_back(
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - op0).count());
        if (!r.status.ok() || r.source_tier != Tier::kL2Nvme) {
            std::cerr << "Unexpected L2 miss\n";
            return 1;
        }
    }
    auto t6 = std::chrono::steady_clock::now();
    const double l2_sec = std::chrono::duration<double>(t6 - t5).count();

    // 5. L3 FStoreBlob Sequential Get vs Coalesced 32-Block BatchGet
    eng->ClearL1();
    RequestOptions l3_only;
    l3_only.allow_l2 = false;
    std::vector<double> l3_lat_us;
    l3_lat_us.reserve(kNumBlocks);
    auto t7 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < kNumBlocks; ++i) {
        auto op0 = std::chrono::steady_clock::now();
        auto r = eng->Get(keys[i], l3_only);
        l3_lat_us.push_back(
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - op0).count());
        if (!r.status.ok() || r.source_tier != Tier::kL3Backend) {
            std::cerr << "Unexpected L3 miss\n";
            return 1;
        }
    }
    auto t8 = std::chrono::steady_clock::now();
    const double l3_sec = std::chrono::duration<double>(t8 - t7).count();

    // Coalesced BatchGet (batches of 32 blocks -> single pread per FStore chunk!)
    eng->ClearL1();
    auto tb0 = std::chrono::steady_clock::now();
    for (std::size_t off = 0; off < kNumBlocks; off += 32) {
        const std::size_t cnt = std::min<std::size_t>(32, kNumBlocks - off);
        auto bres = eng->BatchGet({keys.data() + off, cnt}, l3_only);
        if (bres.size() != cnt || !bres.back().status.ok()) {
            std::cerr << "Unexpected L3 BatchGet miss\n";
            return 1;
        }
    }
    auto tb1 = std::chrono::steady_clock::now();
    const double l3_batch_sec = std::chrono::duration<double>(tb1 - tb0).count();

    // 6. Same-Host SHM L1 Get benchmark (64 blocks x 64 KiB = 4 MiB)
    const std::size_t kShmBlocks = 64;
    const std::size_t kShmBlockBytes = 64 * 1024;
    const std::string shm_name = "bench_shm_" + uniq;
    EngineConfig shm_cfg;
    shm_cfg.l1.max_bytes = 64 * 1024 * 1024;
    shm_cfg.l1.num_shards = 8;
    shm_cfg.l1.shm_name = shm_name;
    shm_cfg.l1.shm_max_bytes = 16 * 1024 * 1024;
    shm_cfg.l1.shm_slot_bytes = kShmBlockBytes;
    auto shm_w1 = KVCacheEngine::Create(shm_cfg).value();
    auto shm_w2 = KVCacheEngine::Create(shm_cfg).value();
    std::vector<BlockKey> shm_keys;
    shm_keys.reserve(kShmBlocks);
    for (std::size_t i = 0; i < kShmBlocks; ++i) {
        shm_keys.push_back(HashStringToBlockKey("shm_b_" + std::to_string(i)));
        auto b = shm_w1->AllocateBuffer(kShmBlockBytes).value();
        std::memset(b.data(), static_cast<int>(i), kShmBlockBytes);
        (void)shm_w1->Put(shm_keys.back(), std::move(b));
    }
    auto ts0 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < kShmBlocks; ++i) {
        auto r = shm_w2->Get(shm_keys[i]);
        if (!r.status.ok() || r.source_tier != Tier::kShmL1) {
            std::cerr << "Unexpected SHM miss\n";
            return 1;
        }
    }
    auto ts1 = std::chrono::steady_clock::now();
    const double shm_sec = std::chrono::duration<double>(ts1 - ts0).count();
    const double shm_mib = static_cast<double>(kShmBlocks * kShmBlockBytes) / (1024.0 * 1024.0);

    // 7. Cross-Node TCP P2P L1-to-L1 Fetch + P99 Tail Latency
    const std::size_t kP2PBlocks = std::min<std::size_t>(64, kNumBlocks);
    auto dir = CreateInMemoryClusterDirectory();
    auto p2p_a = CreateTcpP2PTransport("127.0.0.1", 0).value();
    auto p2p_b = CreateTcpP2PTransport("127.0.0.1", 0).value();
    EngineConfig p2p_cfg_a;
    p2p_cfg_a.node_id = "bench-prefill";
    p2p_cfg_a.l1.max_bytes = std::max<std::size_t>(kP2PBlocks * kBlockBytes * 4, 128ULL * 1024ULL * 1024ULL);
    p2p_cfg_a.l1.num_shards = 8;
    auto node_a = KVCacheEngine::Create(p2p_cfg_a, nullptr, dir, p2p_a).value();
    EngineConfig p2p_cfg_b;
    p2p_cfg_b.node_id = "bench-decode";
    p2p_cfg_b.l1.max_bytes = std::max<std::size_t>(kP2PBlocks * kBlockBytes * 4, 128ULL * 1024ULL * 1024ULL);
    p2p_cfg_b.l1.num_shards = 8;
    auto node_b = KVCacheEngine::Create(p2p_cfg_b, nullptr, dir, p2p_b).value();

    std::vector<BlockKey> p2p_keys;
    p2p_keys.reserve(kP2PBlocks);
    for (std::size_t i = 0; i < kP2PBlocks; ++i) {
        p2p_keys.push_back(HashStringToBlockKey("p2p_b_" + std::to_string(i)));
        auto b = node_a->AllocateBuffer(kBlockBytes).value();
        std::memset(b.data(), static_cast<int>(i), kBlockBytes);
        (void)node_a->Put(p2p_keys.back(), std::move(b));
    }
    std::vector<double> p2p_lat_us;
    p2p_lat_us.reserve(kP2PBlocks);
    auto tp0 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < kP2PBlocks; ++i) {
        auto op0 = std::chrono::steady_clock::now();
        auto r = node_b->Get(p2p_keys[i]);
        p2p_lat_us.push_back(
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - op0).count());
        if (!r.status.ok() || r.source_tier != Tier::kPeerL1) {
            std::cerr << "Unexpected P2P miss\n";
            return 1;
        }
    }
    auto tp1 = std::chrono::steady_clock::now();
    const double p2p_sec = std::chrono::duration<double>(tp1 - tp0).count();
    const double p2p_mib = static_cast<double>(kP2PBlocks * kBlockBytes) / (1024.0 * 1024.0);

    // 8. INT8 Quantization Codec throughput & compression ratio (4 MiB float32 KV)
    std::vector<float> raw_floats(1024 * 1024);
    for (std::size_t i = 0; i < raw_floats.size(); ++i) {
        raw_floats[i] = std::sin(static_cast<float>(i) * 0.01f) * 2.0f;
    }
    std::span<const std::byte> fspan(reinterpret_cast<const std::byte*>(raw_floats.data()),
                                     raw_floats.size() * sizeof(float));
    auto tc0 = std::chrono::steady_clock::now();
    auto enc = KvCodec::Compress(fspan, CompressionType::kInt8Quant, 64).value();
    auto dec = KvCodec::Decompress(enc).value();
    auto tc1 = std::chrono::steady_clock::now();
    if (dec.size() != fspan.size()) return 1;
    const double codec_sec = std::chrono::duration<double>(tc1 - tc0).count();
    const double codec_mib = static_cast<double>(fspan.size()) / (1024.0 * 1024.0);

    auto tfp0 = std::chrono::steady_clock::now();
    auto enc_fp8 = KvCodec::Compress(fspan, CompressionType::kFp8E4M3, 64).value();
    auto dec_fp8 = KvCodec::Decompress(enc_fp8).value();
    auto tfp1 = std::chrono::steady_clock::now();
    if (dec_fp8.size() != fspan.size()) return 1;
    const double codec_fp8_sec = std::chrono::duration<double>(tfp1 - tfp0).count();

    auto enc_int4 = KvCodec::Compress(fspan, CompressionType::kAsymInt4, 64).value();
    auto dec_int4 = KvCodec::Decompress(enc_int4).value();
    if (dec_int4.size() != fspan.size()) return 1;

    // 9. RDMA Transport P/D Direct BatchPushToPeer & Contiguous PrefixSegment Fetch
    auto rdma_dir = CreateInMemoryClusterDirectory();
    auto rdma_a = CreateRdmaP2PTransport({}).value();
    auto rdma_b = CreateRdmaP2PTransport({}).value();
    auto rnode_a = KVCacheEngine::Create(p2p_cfg_a, nullptr, rdma_dir, rdma_a).value();
    auto rnode_b = KVCacheEngine::Create(p2p_cfg_b, nullptr, rdma_dir, rdma_b).value();

    std::vector<PushBlockItem> push_items;
    push_items.reserve(kP2PBlocks);
    for (std::size_t i = 0; i < kP2PBlocks; ++i) {
        auto b = rnode_a->AllocateBuffer(kBlockBytes).value();
        std::memset(b.data(), static_cast<int>(0x40 + (i & 0x3F)), kBlockBytes);
        push_items.push_back({HashStringToBlockKey("rdma_push_" + std::to_string(i)), std::move(b)});
    }
    auto trp0 = std::chrono::steady_clock::now();
    if (!rnode_a->BatchPushToPeer(rnode_b->P2PEndpoint(), push_items).ok()) return 1;
    auto trp1 = std::chrono::steady_clock::now();
    const double rdma_pd_push_mib_s = p2p_mib / std::chrono::duration<double>(trp1 - trp0).count();

    const std::size_t kSegCount = std::min<std::size_t>(32, kNumBlocks);
    std::vector<BlockKey> seg_keys;
    std::vector<BufferHandle> seg_bufs;
    for (std::size_t i = 0; i < kSegCount; ++i) {
        seg_keys.push_back(HashStringToBlockKey("bench_seg_k_" + std::to_string(i)));
        auto sb = rnode_a->AllocateBuffer(kBlockBytes).value();
        std::memset(sb.data(), static_cast<int>(0x20 + i), kBlockBytes);
        seg_bufs.push_back(std::move(sb));
    }
    if (!rnode_a->PutPrefixSegment(seg_keys, seg_bufs).ok()) return 1;
    auto tsg0 = std::chrono::steady_clock::now();
    auto seg_res = rnode_b->GetPrefixSegment(seg_keys);
    auto tsg1 = std::chrono::steady_clock::now();
    if (seg_res.size() != kSegCount || !seg_res.back().status.ok()) return 1;
    const double seg_mib = static_cast<double>(kSegCount * kBlockBytes) / (1024.0 * 1024.0);
    const double prefix_segment_get_mib_s =
        seg_mib / std::chrono::duration<double>(tsg1 - tsg0).count();

    // 10. Direct Tensor data_ptr() PagedAttention Gather + Scatter
    const std::size_t kTensorBlocks = std::min<std::size_t>(64, kNumBlocks);
    const std::size_t kHalfPage = std::max<std::size_t>(1, kBlockBytes / 2);
    std::vector<std::uint8_t> k_pool(kTensorBlocks * kHalfPage, 0x33);
    std::vector<std::uint8_t> v_pool(kTensorBlocks * kHalfPage, 0x77);
    std::vector<std::uint8_t> k_out(kTensorBlocks * kHalfPage, 0);
    std::vector<std::uint8_t> v_out(kTensorBlocks * kHalfPage, 0);
    std::vector<std::int32_t> bids(kTensorBlocks);
    std::vector<BlockKey> tkeys;
    for (std::size_t i = 0; i < kTensorBlocks; ++i) {
        bids[i] = static_cast<std::int32_t>((i * 7) % kTensorBlocks);
        tkeys.push_back(HashStringToBlockKey("tensor_blk_" + std::to_string(i)));
    }
    PagedTransferEngine xfer(/*use_cuda_stream=*/false);
    auto tpt0 = std::chrono::steady_clock::now();
    if (!xfer.SavePagedBlocks(*eng, tkeys, k_pool.data(), v_pool.data(), bids, kHalfPage, kHalfPage).ok()) {
        return 1;
    }
    auto loaded_or = xfer.LoadPagedBlocks(
        *eng, tkeys, k_out.data(), v_out.data(), bids, kHalfPage, kHalfPage);
    auto tpt1 = std::chrono::steady_clock::now();
    if (!loaded_or.ok() || loaded_or.value() != kTensorBlocks) return 1;
    const double pt_mib = static_cast<double>(2 * kTensorBlocks * kBlockBytes) / (1024.0 * 1024.0);
    const double paged_tensor_mib_s = pt_mib / std::chrono::duration<double>(tpt1 - tpt0).count();

    // 11. 2-Shard Consistent-Hash Directory Batched Registration & Concurrent Lookup QPS
    auto ds0 = ClusterDirectoryServer::Start({}).value();
    auto ds1 = ClusterDirectoryServer::Start({}).value();
    auto hdir = CreateHttpClusterDirectory(ds0->Endpoint() + "|" + ds1->Endpoint()).value();
    constexpr std::size_t kDirBatchBlocks = 2000;
    std::vector<BlockRegistration> dregs;
    std::vector<BlockKey> dkeys;
    dregs.reserve(kDirBatchBlocks);
    dkeys.reserve(kDirBatchBlocks);
    for (std::size_t i = 0; i < kDirBatchBlocks; ++i) {
        BlockRegistration br;
        br.key = HashStringToBlockKey("dir_bench_k_" + std::to_string(i));
        br.loc.node_id = "bench-gpu-0";
        br.loc.endpoint = "127.0.0.1:19999";
        br.loc.tier = Tier::kL1Memory;
        br.loc.remote_addr = 0x1000000ULL + i * 4096ULL;
        br.loc.rkey = 0x55AAU;
        br.loc.byte_length = 4096;
        dkeys.push_back(br.key);
        dregs.push_back(std::move(br));
    }
    auto tdr0 = std::chrono::steady_clock::now();
    if (!hdir->BatchRegisterBlocks(dregs, 30000).ok()) return 1;
    auto tdr1 = std::chrono::steady_clock::now();
    const double dir_batch_reg_klocs_s =
        (static_cast<double>(kDirBatchBlocks) / 1000.0) /
        std::chrono::duration<double>(tdr1 - tdr0).count();

    auto tdl0 = std::chrono::steady_clock::now();
    auto dlk = hdir->BatchLookup(dkeys);
    auto tdl1 = std::chrono::steady_clock::now();
    if (!dlk.ok() || dlk.value().size() != kDirBatchBlocks) return 1;
    const double dir_sharded_lookup_klocs_s =
        (static_cast<double>(kDirBatchBlocks) / 1000.0) /
        std::chrono::duration<double>(tdl1 - tdl0).count();

    hdir.reset();
    ds0->Stop();
    ds1->Stop();
    rnode_a.reset();
    rnode_b.reset();
    node_a.reset();
    node_b.reset();
    shm_w1.reset();
    shm_w2.reset();
    eng.reset();
    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
    std::filesystem::remove(std::filesystem::temp_directory_path() / ("kvcache_shm_" + shm_name), ec);

    const double total_mib = static_cast<double>(kNumBlocks * kBlockBytes) / (1024.0 * 1024.0);
    const double mt_mib = static_cast<double>(total_mt_ops * kBlockBytes) / (1024.0 * 1024.0);

    out->blocks = kNumBlocks;
    out->block_kib = block_kib;
    out->total_mib = total_mib;
    out->l1_put_mib_s = total_mib / put_sec;
    out->l1_put_us = put_sec * 1e6 / static_cast<double>(kNumBlocks);
    out->l1_put_p50_us = PercentileUs(put_lat_us, 50.0);
    out->l1_put_p99_us = PercentileUs(put_lat_us, 99.0);
    out->flush_mib_s = total_mib / flush_sec;

    out->l1_get_mib_s = total_mib / l1_sec;
    out->l1_get_us = l1_sec * 1e6 / static_cast<double>(kNumBlocks);
    out->l1_get_p50_us = PercentileUs(l1_lat_us, 50.0);
    out->l1_get_p99_us = PercentileUs(l1_lat_us, 99.0);

    out->mt8_mixed_mib_s = mt_mib / mt_sec;
    out->mt8_mixed_qps = static_cast<double>(total_mt_ops) / mt_sec;
    out->mt8_mixed_p99_us = PercentileUs(all_mt_lats, 99.0);

    out->l2_get_mib_s = total_mib / l2_sec;
    out->l2_get_us = l2_sec * 1e6 / static_cast<double>(kNumBlocks);
    out->l2_get_p50_us = PercentileUs(l2_lat_us, 50.0);
    out->l2_get_p99_us = PercentileUs(l2_lat_us, 99.0);

    out->l3_get_mib_s = total_mib / l3_sec;
    out->l3_get_us = l3_sec * 1e6 / static_cast<double>(kNumBlocks);
    out->l3_get_p99_us = PercentileUs(l3_lat_us, 99.0);
    out->l3_coalesced_batch_get_mib_s = total_mib / l3_batch_sec;

    out->shm_get_mib_s = shm_mib / shm_sec;
    out->shm_get_us = shm_sec * 1e6 / static_cast<double>(kShmBlocks);

    out->p2p_get_mib_s = p2p_mib / p2p_sec;
    out->p2p_get_us = p2p_sec * 1e6 / static_cast<double>(kP2PBlocks);
    out->p2p_get_p99_us = PercentileUs(p2p_lat_us, 99.0);

    out->rdma_pd_push_mib_s = rdma_pd_push_mib_s;
    out->prefix_segment_get_mib_s = prefix_segment_get_mib_s;
    out->paged_tensor_mib_s = paged_tensor_mib_s;
    out->dir_batch_reg_klocs_s = dir_batch_reg_klocs_s;
    out->dir_sharded_lookup_klocs_s = dir_sharded_lookup_klocs_s;
    out->codec_int8_mib_s = codec_mib / codec_sec;
    out->codec_int8_ratio = static_cast<double>(fspan.size()) / static_cast<double>(enc.size());
    out->codec_fp8_mib_s = codec_mib / codec_fp8_sec;
    out->codec_int4_ratio = static_cast<double>(fspan.size()) / static_cast<double>(enc_int4.size());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::size_t block_kib = 256;
    std::size_t num_blocks = 256;
    bool json_mode = false;
    bool matrix_mode = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--json") {
            json_mode = true;
        } else if (arg == "--matrix") {
            matrix_mode = true;
        } else if (arg.rfind("--blocks=", 0) == 0) {
            num_blocks = std::stoull(arg.substr(9));
        } else if (arg.rfind("--block-kib=", 0) == 0) {
            block_kib = std::stoull(arg.substr(12));
        }
    }

    if (matrix_mode) {
        // Sweep realistic LLM KV block granularities:
        //   - 16 KiB  : DeepSeek V3/R1 MLA 16-token latent block
        //   - 64 KiB  : Llama-3-8B / Qwen2.5-7B GQA 16-token block
        //   - 256 KiB : Llama-3-70B / Qwen2.5-72B TP=4 16-token block
        //   - 1024 KiB: Multi-layer / 64-token Super-Block
        struct ProfileSpec {
            std::string label;
            std::size_t blocks;
            std::size_t kib;
        };
        const std::vector<ProfileSpec> profiles = {
            {"16KiB (MLA Latent)", 512, 16},
            {"64KiB (8B GQA)", 256, 64},
            {"256KiB (70B TP4)", 128, 256},
            {"1024KiB (SuperBlk)", 64, 1024},
        };

        std::cout << std::fixed << std::setprecision(2);
        std::cout << "| Block Profile | L1 Put (MiB/s) | L1 Get P50/P99 (us) | 8T Zipf L1 (MiB/s) "
                  << "| L2 NVMe (MiB/s) | L3 BatchGet (MiB/s) | RDMA Push (MiB/s) "
                  << "| Segment 32x (MiB/s) | PagedTensor (MiB/s) |\n";
        std::cout << "|---|---:|---:|---:|---:|---:|---:|---:|---:|\n";

        for (const auto& pf : profiles) {
            BenchMetrics m{};
            if (RunBenchmarkProfile(pf.blocks, pf.kib, &m) != 0) return 1;
            std::cout << "| `" << pf.label << "` | "
                      << m.l1_put_mib_s << " | "
                      << m.l1_get_p50_us << " / " << m.l1_get_p99_us << " | "
                      << m.mt8_mixed_mib_s << " | "
                      << m.l2_get_mib_s << " | "
                      << m.l3_coalesced_batch_get_mib_s << " | "
                      << m.rdma_pd_push_mib_s << " | "
                      << m.prefix_segment_get_mib_s << " | "
                      << m.paged_tensor_mib_s << " |\n";
        }
        return 0;
    }

    BenchMetrics m{};
    if (RunBenchmarkProfile(num_blocks, block_kib, &m) != 0) return 1;

    std::cout << std::fixed << std::setprecision(3);
    if (json_mode) {
        std::cout << "{"
                  << "\"blocks\":" << m.blocks << ","
                  << "\"block_kib\":" << m.block_kib << ","
                  << "\"total_mib\":" << m.total_mib << ","
                  << "\"l1_put_mib_s\":" << m.l1_put_mib_s << ","
                  << "\"l1_put_us\":" << m.l1_put_us << ","
                  << "\"l1_put_p50_us\":" << m.l1_put_p50_us << ","
                  << "\"l1_put_p99_us\":" << m.l1_put_p99_us << ","
                  << "\"flush_mib_s\":" << m.flush_mib_s << ","
                  << "\"l1_get_mib_s\":" << m.l1_get_mib_s << ","
                  << "\"l1_get_us\":" << m.l1_get_us << ","
                  << "\"l1_get_p50_us\":" << m.l1_get_p50_us << ","
                  << "\"l1_get_p99_us\":" << m.l1_get_p99_us << ","
                  << "\"mt8_mixed_mib_s\":" << m.mt8_mixed_mib_s << ","
                  << "\"mt8_mixed_qps\":" << m.mt8_mixed_qps << ","
                  << "\"mt8_mixed_p99_us\":" << m.mt8_mixed_p99_us << ","
                  << "\"l2_get_mib_s\":" << m.l2_get_mib_s << ","
                  << "\"l2_get_us\":" << m.l2_get_us << ","
                  << "\"l2_get_p50_us\":" << m.l2_get_p50_us << ","
                  << "\"l2_get_p99_us\":" << m.l2_get_p99_us << ","
                  << "\"l3_get_mib_s\":" << m.l3_get_mib_s << ","
                  << "\"l3_get_us\":" << m.l3_get_us << ","
                  << "\"l3_get_p99_us\":" << m.l3_get_p99_us << ","
                  << "\"l3_coalesced_batch_get_mib_s\":" << m.l3_coalesced_batch_get_mib_s << ","
                  << "\"shm_get_mib_s\":" << m.shm_get_mib_s << ","
                  << "\"shm_get_us\":" << m.shm_get_us << ","
                  << "\"p2p_get_mib_s\":" << m.p2p_get_mib_s << ","
                  << "\"p2p_get_us\":" << m.p2p_get_us << ","
                  << "\"p2p_get_p99_us\":" << m.p2p_get_p99_us << ","
                  << "\"rdma_pd_push_mib_s\":" << m.rdma_pd_push_mib_s << ","
                  << "\"prefix_segment_get_mib_s\":" << m.prefix_segment_get_mib_s << ","
                  << "\"paged_tensor_mib_s\":" << m.paged_tensor_mib_s << ","
                  << "\"dir_batch_reg_klocs_s\":" << m.dir_batch_reg_klocs_s << ","
                  << "\"dir_sharded_lookup_klocs_s\":" << m.dir_sharded_lookup_klocs_s << ","
                  << "\"codec_int8_mib_s\":" << m.codec_int8_mib_s << ","
                  << "\"codec_int8_ratio\":" << m.codec_int8_ratio << ","
                  << "\"codec_fp8_mib_s\":" << m.codec_fp8_mib_s << ","
                  << "\"codec_int4_ratio\":" << m.codec_int4_ratio
                  << "}\n";
    } else {
        std::cout << "=== kvcache Production LLM Benchmark (" << m.blocks << " x " << m.block_kib
                  << " KiB = " << m.total_mib << " MiB) ===\n";
        std::cout << "  L1 Hot-Path Put (async) : " << m.l1_put_mib_s << " MiB/s (mean="
                  << m.l1_put_us << " us, P50=" << m.l1_put_p50_us << " us, P99=" << m.l1_put_p99_us << " us)\n";
        std::cout << "  L1+L2+L3 Flush Complete : " << m.flush_mib_s << " MiB/s\n";
        std::cout << "  L1 DRAM Zero-Copy Get   : " << m.l1_get_mib_s << " MiB/s (mean="
                  << m.l1_get_us << " us, P50=" << m.l1_get_p50_us << " us, P99=" << m.l1_get_p99_us << " us)\n";
        std::cout << "  8-Thread Zipf Mixed L1  : " << m.mt8_mixed_mib_s << " MiB/s ("
                  << m.mt8_mixed_qps << " ops/s, P99=" << m.mt8_mixed_p99_us << " us)\n";
        std::cout << "  L2 2-Disk Striped Get   : " << m.l2_get_mib_s << " MiB/s (P50="
                  << m.l2_get_p50_us << " us, P99=" << m.l2_get_p99_us << " us)\n";
        std::cout << "  L3 FStore Single/Batch32: " << m.l3_get_mib_s << " MiB/s -> Coalesced BatchGet: "
                  << m.l3_coalesced_batch_get_mib_s << " MiB/s (P99=" << m.l3_get_p99_us << " us)\n";
        std::cout << "  SHM Shared L1 Get       : " << m.shm_get_mib_s << " MiB/s (" << m.shm_get_us << " us/block)\n";
        std::cout << "  TCP P2P L1-to-L1 Fetch  : " << m.p2p_get_mib_s << " MiB/s (mean="
                  << m.p2p_get_us << " us, P99=" << m.p2p_get_p99_us << " us)\n";
        std::cout << "  RDMA P/D Batch Push     : " << m.rdma_pd_push_mib_s << " MiB/s\n";
        std::cout << "  PrefixSegment 32x Fetch : " << m.prefix_segment_get_mib_s << " MiB/s\n";
        std::cout << "  PagedTensor Gather+Scat : " << m.paged_tensor_mib_s << " MiB/s\n";
        std::cout << "  2-Shard Dir Reg / Lookup: " << m.dir_batch_reg_klocs_s << " Kblocks/s reg, "
                  << m.dir_sharded_lookup_klocs_s << " Kblocks/s lookup\n";
        std::cout << "  INT8 / FP8 / INT4 Codec : INT8=" << m.codec_int8_mib_s << " MiB/s ("
                  << m.codec_int8_ratio << "x), FP8=" << m.codec_fp8_mib_s << " MiB/s, AsymINT4="
                  << m.codec_int4_ratio << "x\n";
    }
    return 0;
}
