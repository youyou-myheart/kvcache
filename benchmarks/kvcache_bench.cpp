#include "kvcache/backend.hpp"
#include "kvcache/kvcache.hpp"

#include <chrono>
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

    auto tmp = std::filesystem::temp_directory_path() /
               ("kvcache_bench_" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::remove_all(tmp);
    std::filesystem::create_directories(tmp);

    FStoreBlobConfig fcfg;
    fcfg.local_sim_dir = (tmp / "fstore").string();
    fcfg.pack_chunk_bytes = 32 * 1024 * 1024;
    auto l3 = CreateFStoreBlobBackend(fcfg).value();

    EngineConfig cfg;
    cfg.l1.max_bytes = std::max<std::size_t>(kNumBlocks * kBlockBytes * 4, 256ULL * 1024ULL * 1024ULL);
    cfg.l2.engine = NvmeEngineType::kLogSegment;
    cfg.l2.dir_path = (tmp / "nvme").string();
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

    // 3. L2 NVMe Get throughput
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
                  << "\"l3_get_us\":" << l3_get_us
                  << "}\n";
    } else {
        std::cout << "=== kvcache Benchmark (" << kNumBlocks << " x " << block_kib
                  << " KiB = " << total_mib << " MiB) ===\n";
        std::cout << "  L1 Hot-Path Put (async): " << l1_put_mib_s << " MiB/s (" << l1_put_us << " us/block)\n";
        std::cout << "  L1+L2+L3 Flush Complete: " << flush_mib_s << " MiB/s\n";
        std::cout << "  L1 DRAM Zero-Copy Get  : " << l1_get_mib_s << " MiB/s (" << l1_get_us << " us/block)\n";
        std::cout << "  L2 NVMe Segment Get    : " << l2_get_mib_s << " MiB/s (" << l2_get_us << " us/block)\n";
        std::cout << "  L3 FStoreBlob Get      : " << l3_get_mib_s << " MiB/s (" << l3_get_us << " us/block)\n";
    }

    std::filesystem::remove_all(tmp);
    return 0;
}
