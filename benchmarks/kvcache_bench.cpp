#include "kvcache/backend.hpp"
#include "kvcache/codec.hpp"
#include "kvcache/distributed.hpp"
#include "kvcache/kvcache.hpp"
#include "kvcache/transfer.hpp"

#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace kvcache;

int main(int argc, char** argv) {
    std::size_t block_kib = 256;
    std::size_t num_blocks = 512;
    bool json_mode = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--json") {
            json_mode = true;
        } else if (arg.rfind("--blocks=", 0) == 0) {
            num_blocks = std::stoull(arg.substr(9));
        } else if (arg.rfind("--block-kib=", 0) == 0) {
            block_kib = std::stoull(arg.substr(12));
        }
    }

    const std::size_t kBlockBytes = block_kib * 1024;
    const std::size_t kNumBlocks = num_blocks;

    const std::string uniq =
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
    cfg.l2.dir_paths = {(tmp / "nvme0").string(), (tmp / "nvme1").string()};  // 2-disk striped L2
    cfg.l2.segment_bytes = 32ULL * 1024ULL * 1024ULL;
    cfg.l2.max_bytes = std::max<std::size_t>(kNumBlocks * kBlockBytes * 2, 128ULL * 1024ULL * 1024ULL);
    cfg.write_policy = WritePolicy::kAsyncWriteBehind;

    auto eng = KVCacheEngine::Create(cfg, l3).value();

    std::vector<BlockKey> keys;
    keys.reserve(kNumBlocks);
    for (std::size_t i = 0; i < kNumBlocks; ++i) {
        keys.push_back(HashStringToBlockKey("bench_blk_" + std::to_string(i)));
    }

    // 1. Hot-path Put (L1 + AsyncWriteBehind)
    auto t0 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < kNumBlocks; ++i) {
        auto buf = eng->AllocateBuffer(kBlockBytes).value();
        std::memset(buf.data(), static_cast<int>(i & 0xFF), kBlockBytes);
        (void)eng->Put(keys[i], std::move(buf));
    }
    auto t1 = std::chrono::steady_clock::now();
    const double put_sec = std::chrono::duration<double>(t1 - t0).count();

    (void)eng->Flush(30000);
    auto t2 = std::chrono::steady_clock::now();
    const double flush_sec = std::chrono::duration<double>(t2 - t0).count();

    // 2. L1 DRAM Get throughput
    auto t3 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < kNumBlocks; ++i) {
        auto r = eng->Get(keys[i]);
        if (!r.status.ok() || r.source_tier != Tier::kL1Memory) {
            std::cerr << "Unexpected L1 miss\n";
            return 1;
        }
    }
    auto t4 = std::chrono::steady_clock::now();
    const double l1_sec = std::chrono::duration<double>(t4 - t3).count();

    // 3. L2 2-Disk Striped NVMe Get throughput
    eng->ClearL1();
    auto t5 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < kNumBlocks; ++i) {
        auto r = eng->Get(keys[i]);
        if (!r.status.ok() || r.source_tier != Tier::kL2Nvme) {
            std::cerr << "Unexpected L2 miss\n";
            return 1;
        }
    }
    auto t6 = std::chrono::steady_clock::now();
    const double l2_sec = std::chrono::duration<double>(t6 - t5).count();

    // 4. L3 FStoreBlob Get throughput
    eng->ClearL1();
    RequestOptions l3_only;
    l3_only.allow_l2 = false;
    auto t7 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < kNumBlocks; ++i) {
        auto r = eng->Get(keys[i], l3_only);
        if (!r.status.ok() || r.source_tier != Tier::kL3Backend) {
            std::cerr << "Unexpected L3 miss\n";
            return 1;
        }
    }
    auto t8 = std::chrono::steady_clock::now();
    const double l3_sec = std::chrono::duration<double>(t8 - t7).count();

    // 5. Same-Host SHM L1 Get benchmark (64 blocks x 64 KiB = 4 MiB)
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

    // 6. Cross-Node TCP P2P L1-to-L1 Fetch benchmark (64 blocks x 256 KiB = 16 MiB)
    const std::size_t kP2PBlocks = 64;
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
    auto tp0 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < kP2PBlocks; ++i) {
        auto r = node_b->Get(p2p_keys[i]);
        if (!r.status.ok() || r.source_tier != Tier::kPeerL1) {
            std::cerr << "Unexpected P2P miss\n";
            return 1;
        }
    }
    auto tp1 = std::chrono::steady_clock::now();
    const double p2p_sec = std::chrono::duration<double>(tp1 - tp0).count();
    const double p2p_mib = static_cast<double>(kP2PBlocks * kBlockBytes) / (1024.0 * 1024.0);

    // 7. INT8 Quantization Codec throughput & compression ratio (4 MiB float32 KV)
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
    if (dec.size() != fspan.size()) {
        std::cerr << "Codec round-trip size mismatch\n";
        return 1;
    }
    const double codec_sec = std::chrono::duration<double>(tc1 - tc0).count();
    const double codec_mib = static_cast<double>(fspan.size()) / (1024.0 * 1024.0);
    const double codec_int8_ratio = static_cast<double>(fspan.size()) / static_cast<double>(enc.size());
    const double codec_int8_mib_s = codec_mib / codec_sec;

    // 8. RDMA Transport P/D Direct BatchPushToPeer & Contiguous PrefixSegment Fetch (16 MiB)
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
    if (!rnode_a->BatchPushToPeer(rnode_b->P2PEndpoint(), push_items).ok()) {
        std::cerr << "Unexpected RDMA BatchPushToPeer failure\n";
        return 1;
    }
    auto trp1 = std::chrono::steady_clock::now();
    const double rdma_pd_push_mib_s = p2p_mib / std::chrono::duration<double>(trp1 - trp0).count();

    // 9. Contiguous 32-Block PrefixSegment Put + 1-DMA GetPrefixSegment (32 x 256 KiB = 8 MiB)
    const std::size_t kSegCount = 32;
    std::vector<BlockKey> seg_keys;
    std::vector<BufferHandle> seg_bufs;
    seg_keys.reserve(kSegCount);
    seg_bufs.reserve(kSegCount);
    for (std::size_t i = 0; i < kSegCount; ++i) {
        seg_keys.push_back(HashStringToBlockKey("bench_seg_k_" + std::to_string(i)));
        auto sb = rnode_a->AllocateBuffer(kBlockBytes).value();
        std::memset(sb.data(), static_cast<int>(0x20 + i), kBlockBytes);
        seg_bufs.push_back(std::move(sb));
    }
    if (!rnode_a->PutPrefixSegment(seg_keys, seg_bufs).ok()) {
        std::cerr << "PutPrefixSegment failed\n";
        return 1;
    }
    auto tsg0 = std::chrono::steady_clock::now();
    auto seg_res = rnode_b->GetPrefixSegment(seg_keys);
    auto tsg1 = std::chrono::steady_clock::now();
    if (seg_res.size() != kSegCount || !seg_res.back().status.ok()) {
        std::cerr << "GetPrefixSegment failed\n";
        return 1;
    }
    const double seg_mib = static_cast<double>(kSegCount * kBlockBytes) / (1024.0 * 1024.0);
    const double prefix_segment_get_mib_s =
        seg_mib / std::chrono::duration<double>(tsg1 - tsg0).count();

    // 10. Direct Tensor data_ptr() PagedAttention Gather + Scatter (64 blocks x 256 KiB = 16 MiB)
    const std::size_t kTensorBlocks = 64;
    const std::size_t kHalfPage = kBlockBytes / 2;
    std::vector<std::uint8_t> k_pool(kTensorBlocks * kHalfPage, 0x33);
    std::vector<std::uint8_t> v_pool(kTensorBlocks * kHalfPage, 0x77);
    std::vector<std::uint8_t> k_out(kTensorBlocks * kHalfPage, 0);
    std::vector<std::uint8_t> v_out(kTensorBlocks * kHalfPage, 0);
    std::vector<std::int32_t> bids(kTensorBlocks);
    std::vector<BlockKey> tkeys;
    tkeys.reserve(kTensorBlocks);
    for (std::size_t i = 0; i < kTensorBlocks; ++i) {
        bids[i] = static_cast<std::int32_t>((i * 7) % kTensorBlocks);
        tkeys.push_back(HashStringToBlockKey("tensor_blk_" + std::to_string(i)));
    }
    PagedTransferEngine xfer(/*use_cuda_stream=*/false);
    auto tpt0 = std::chrono::steady_clock::now();
    if (!xfer.SavePagedBlocks(*eng, tkeys, k_pool.data(), v_pool.data(), bids, kHalfPage, kHalfPage).ok()) {
        std::cerr << "SavePagedBlocks failed\n";
        return 1;
    }
    auto loaded_or = xfer.LoadPagedBlocks(
        *eng, tkeys, k_out.data(), v_out.data(), bids, kHalfPage, kHalfPage);
    auto tpt1 = std::chrono::steady_clock::now();
    if (!loaded_or.ok() || loaded_or.value() != kTensorBlocks) {
        std::cerr << "LoadPagedBlocks failed\n";
        return 1;
    }
    const double pt_mib = static_cast<double>(2 * kTensorBlocks * kBlockBytes) / (1024.0 * 1024.0);
    const double paged_tensor_mib_s = pt_mib / std::chrono::duration<double>(tpt1 - tpt0).count();

    // 11. 2-Shard Consistent-Hash Directory Batched Registration QPS (2,000 blocks)
    auto ds0 = ClusterDirectoryServer::Start({}).value();
    auto ds1 = ClusterDirectoryServer::Start({}).value();
    auto hdir = CreateHttpClusterDirectory(ds0->Endpoint() + "|" + ds1->Endpoint()).value();
    constexpr std::size_t kDirBatchBlocks = 2000;
    std::vector<BlockRegistration> dregs;
    dregs.reserve(kDirBatchBlocks);
    for (std::size_t i = 0; i < kDirBatchBlocks; ++i) {
        BlockRegistration br;
        br.key = HashStringToBlockKey("dir_bench_k_" + std::to_string(i));
        br.loc.node_id = "bench-gpu-0";
        br.loc.endpoint = "127.0.0.1:19999";
        br.loc.tier = Tier::kL1Memory;
        br.loc.remote_addr = 0x1000000ULL + i * 4096ULL;
        br.loc.rkey = 0x55AAU;
        br.loc.byte_length = 4096;
        dregs.push_back(std::move(br));
    }
    auto tdr0 = std::chrono::steady_clock::now();
    if (!hdir->BatchRegisterBlocks(dregs, 30000).ok()) {
        std::cerr << "BatchRegisterBlocks benchmark failed\n";
        return 1;
    }
    auto tdr1 = std::chrono::steady_clock::now();
    const double dir_batch_reg_klocs_s =
        (static_cast<double>(kDirBatchBlocks) / 1000.0) /
        std::chrono::duration<double>(tdr1 - tdr0).count();
    hdir.reset();
    ds0->Stop();
    ds1->Stop();
    rnode_a.reset();
    rnode_b.reset();

    const double total_mib = static_cast<double>(kNumBlocks * kBlockBytes) / (1024.0 * 1024.0);
    const double l1_put_mib_s = total_mib / put_sec;
    const double l1_put_us = put_sec * 1e6 / static_cast<double>(kNumBlocks);
    const double flush_mib_s = total_mib / flush_sec;
    const double l1_get_mib_s = total_mib / l1_sec;
    const double l1_get_us = l1_sec * 1e6 / static_cast<double>(kNumBlocks);
    const double l2_get_mib_s = total_mib / l2_sec;
    const double l2_get_us = l2_sec * 1e6 / static_cast<double>(kNumBlocks);
    const double l3_get_mib_s = total_mib / l3_sec;
    const double l3_get_us = l3_sec * 1e6 / static_cast<double>(kNumBlocks);
    const double shm_get_mib_s = shm_mib / shm_sec;
    const double shm_get_us = shm_sec * 1e6 / static_cast<double>(kShmBlocks);
    const double p2p_get_mib_s = p2p_mib / p2p_sec;
    const double p2p_get_us = p2p_sec * 1e6 / static_cast<double>(kP2PBlocks);

    std::cout << std::fixed << std::setprecision(3);
    if (json_mode) {
        std::cout << "{"
                  << "\"blocks\":" << kNumBlocks << ","
                  << "\"block_kib\":" << block_kib << ","
                  << "\"total_mib\":" << total_mib << ","
                  << "\"l1_put_mib_s\":" << l1_put_mib_s << ","
                  << "\"l1_put_us\":" << l1_put_us << ","
                  << "\"flush_mib_s\":" << flush_mib_s << ","
                  << "\"l1_get_mib_s\":" << l1_get_mib_s << ","
                  << "\"l1_get_us\":" << l1_get_us << ","
                  << "\"l2_get_mib_s\":" << l2_get_mib_s << ","
                  << "\"l2_get_us\":" << l2_get_us << ","
                  << "\"l3_get_mib_s\":" << l3_get_mib_s << ","
                  << "\"l3_get_us\":" << l3_get_us << ","
                  << "\"shm_get_mib_s\":" << shm_get_mib_s << ","
                  << "\"shm_get_us\":" << shm_get_us << ","
                  << "\"p2p_get_mib_s\":" << p2p_get_mib_s << ","
                  << "\"p2p_get_us\":" << p2p_get_us << ","
                  << "\"codec_int8_mib_s\":" << codec_int8_mib_s << ","
                  << "\"codec_int8_ratio\":" << codec_int8_ratio << ","
                  << "\"rdma_pd_push_mib_s\":" << rdma_pd_push_mib_s << ","
                  << "\"prefix_segment_get_mib_s\":" << prefix_segment_get_mib_s << ","
                  << "\"paged_tensor_mib_s\":" << paged_tensor_mib_s << ","
                  << "\"dir_batch_reg_klocs_s\":" << dir_batch_reg_klocs_s
                  << "}\n";
    } else {
        std::cout << "=== kvcache v0.5 Benchmark (" << kNumBlocks << " x " << block_kib
                  << " KiB = " << total_mib << " MiB) ===\n";
        std::cout << "  L1 Hot-Path Put (async): " << l1_put_mib_s << " MiB/s (" << l1_put_us << " us/block)\n";
        std::cout << "  L1+L2+L3 Flush Complete: " << flush_mib_s << " MiB/s\n";
        std::cout << "  L1 DRAM Zero-Copy Get  : " << l1_get_mib_s << " MiB/s (" << l1_get_us << " us/block)\n";
        std::cout << "  L2 2-Disk Striped Get  : " << l2_get_mib_s << " MiB/s (" << l2_get_us << " us/block)\n";
        std::cout << "  L3 FStoreBlob Get      : " << l3_get_mib_s << " MiB/s (" << l3_get_us << " us/block)\n";
        std::cout << "  SHM Shared L1 Get      : " << shm_get_mib_s << " MiB/s (" << shm_get_us << " us/block)\n";
        std::cout << "  TCP P2P L1-to-L1 Fetch : " << p2p_get_mib_s << " MiB/s (" << p2p_get_us << " us/block)\n";
        std::cout << "  RDMA P/D Batch Push    : " << rdma_pd_push_mib_s << " MiB/s\n";
        std::cout << "  PrefixSegment 32x Fetch: " << prefix_segment_get_mib_s << " MiB/s\n";
        std::cout << "  PagedTensor Gather+Scat: " << paged_tensor_mib_s << " MiB/s\n";
        std::cout << "  2-Shard Dir Batch Reg  : " << dir_batch_reg_klocs_s << " Kblocks/s\n";
        std::cout << "  INT8 Quant Codec       : " << codec_int8_mib_s << " MiB/s (ratio=" << codec_int8_ratio << "x)\n";
    }

    node_a.reset();
    node_b.reset();
    shm_w1.reset();
    shm_w2.reset();
    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
    std::filesystem::remove(std::filesystem::temp_directory_path() / ("kvcache_shm_" + shm_name), ec);
    return 0;
}
