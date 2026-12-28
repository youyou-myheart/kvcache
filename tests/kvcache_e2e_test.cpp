#include "kvcache/backend.hpp"
#include "kvcache/kvcache.hpp"

#include <chrono>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

using namespace kvcache;

namespace {

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::cerr << "E2E CHECK FAILED at " << __FILE__ << ":" << __LINE__   \
                      << " -> " << #cond << "\n";                                \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

struct TempDir {
    std::filesystem::path path;
    explicit TempDir(const std::string& name) {
        path = std::filesystem::temp_directory_path() /
               ("kvcache_e2e_" + name + "_" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

std::vector<BlockKey> BuildPromptChain(const std::string& model,
                                       std::uint16_t layer_group,
                                       int num_blocks,
                                       int token_offset = 0) {
    std::vector<BlockKey> chain;
    chain.reserve(num_blocks);
    std::optional<BlockKey> parent;
    for (int b = 0; b < num_blocks; ++b) {
        std::vector<std::int32_t> tokens(16);
        for (int i = 0; i < 16; ++i) {
            tokens[i] = token_offset + b * 16 + i;
        }
        BlockKey k = ComputePrefixBlockKey(
            {"prod-tenant", model, "bf16-tp8-r0-b16", layer_group, parent, tokens});
        chain.push_back(k);
        parent = k;
    }
    return chain;
}

BufferHandle MakeKvBlock(KVCacheEngine& eng, std::size_t bytes, std::uint32_t block_id) {
    auto b = eng.AllocateBuffer(bytes).value();
    auto* p = reinterpret_cast<std::uint8_t*>(b.data());
    for (std::size_t i = 0; i < bytes; ++i) {
        p[i] = static_cast<std::uint8_t>((block_id * 131 + i * 7) & 0xFF);
    }
    return b;
}

bool VerifyKvBlock(const BufferHandle& b, std::size_t bytes, std::uint32_t block_id) {
    if (b.size() != bytes) return false;
    const auto* p = reinterpret_cast<const std::uint8_t*>(b.data());
    for (std::size_t i = 0; i < bytes; ++i) {
        if (p[i] != static_cast<std::uint8_t>((block_id * 131 + i * 7) & 0xFF)) return false;
    }
    return true;
}

// End-to-End Scenario 1:
// Prefill/Decode Disaggregation + Restart Recovery + Composite (FStoreBlob + S3/fos) Tiering.
void TestE2EPrefillDecodeDisaggregation() {
    TempDir root("pd_disagg");

    // Shared L3: Composite(FStoreBlob hot pool + ObjectStore S3/fos cold archive)
    FStoreBlobConfig fcfg;
    fcfg.local_sim_dir = (root.path / "fstore_hot").string();
    fcfg.pack_chunk_bytes = 512 * 1024;
    auto l3_hot = CreateFStoreBlobBackend(fcfg).value();

    ObjectStoreConfig scfg;
    scfg.local_sim_dir = (root.path / "s3_cold").string();
    scfg.bucket = "kvcache-archive";
    auto l3_cold = CreateObjectStoreBackend(scfg).value();

    auto shared_l3 = CreateCompositeBackend({l3_hot, l3_cold},
                                            CompositeWriteMode::kPrimaryOnly,
                                            /*promote_on_fallback_hit=*/true);

    const std::size_t kBlockSize = 64 * 1024;
    const auto prompt_chain = BuildPromptChain("deepseek-v3", 0xFFFF, 24);

    // Step 1: Prefill Node (Node A) computes 24 blocks and writes to L1 -> L2 NVMe -> L3.
    const std::string node_a_nvme = (root.path / "node_a_nvme").string();
    {
        EngineConfig cfg;
        cfg.l1.max_bytes = 8 * 1024 * 1024;
        cfg.l2.engine = NvmeEngineType::kLogSegment;
        cfg.l2.dir_path = node_a_nvme;
        cfg.l2.segment_bytes = 512 * 1024;
        cfg.l2.max_bytes = 4 * 1024 * 1024;
        cfg.write_policy = WritePolicy::kAsyncWriteBehind;

        auto prefill_node = KVCacheEngine::Create(cfg, shared_l3).value();
        std::vector<PutItem> items;
        items.reserve(prompt_chain.size());
        for (std::size_t i = 0; i < prompt_chain.size(); ++i) {
            items.push_back({prompt_chain[i], MakeKvBlock(*prefill_node, kBlockSize, static_cast<std::uint32_t>(i)), {0, 3600}});
        }
        CHECK(prefill_node->BatchPut(items).ok());
        CHECK(prefill_node->Flush(10000).ok());

        auto st = prefill_node->Stats();
        CHECK(st.l2_writes == 24);
        CHECK(st.l3_writes == 24);
    }

    // Step 2: Node A restarts (cold L1, warm L2 NVMe) and recovers all 24 blocks from L2.
    {
        EngineConfig cfg;
        cfg.l1.max_bytes = 8 * 1024 * 1024;
        cfg.l2.engine = NvmeEngineType::kLogSegment;
        cfg.l2.dir_path = node_a_nvme;
        cfg.l2.segment_bytes = 512 * 1024;
        cfg.l2.max_bytes = 4 * 1024 * 1024;
        cfg.l2.recover_on_open = true;

        auto node_a_restarted = KVCacheEngine::Create(cfg, shared_l3).value();
        auto m = node_a_restarted->MatchPrefix(prompt_chain);
        CHECK(m.ok() && m.value().matched_blocks == 24);
        for (Tier t : m.value().block_tiers) CHECK(t == Tier::kL2Nvme);

        auto results = node_a_restarted->BatchGet(prompt_chain);
        for (std::size_t i = 0; i < results.size(); ++i) {
            CHECK(results[i].status.ok() && results[i].source_tier == Tier::kL2Nvme);
            CHECK(VerifyKvBlock(results[i].buffer, kBlockSize, static_cast<std::uint32_t>(i)));
        }
    }

    // Step 3: Decode Node (Node B, completely fresh local L1/L2) matches & prefetches from L3.
    {
        EngineConfig cfg;
        cfg.l1.max_bytes = 8 * 1024 * 1024;
        cfg.l2.engine = NvmeEngineType::kLogSegment;
        cfg.l2.dir_path = (root.path / "node_b_nvme").string();
        cfg.l2.segment_bytes = 512 * 1024;
        cfg.l2.max_bytes = 4 * 1024 * 1024;

        auto decode_node = KVCacheEngine::Create(cfg, shared_l3).value();

        // Extended prompt: first 24 blocks cached, last 4 blocks are brand new tokens.
        auto extended = BuildPromptChain("deepseek-v3", 0xFFFF, 28);
        auto m = decode_node->MatchPrefix(extended);
        CHECK(m.ok() && m.value().matched_blocks == 24);
        for (Tier t : m.value().block_tiers) CHECK(t == Tier::kL3Backend);

        // Prefetch the 24 matched blocks into Node B's L1 & L2.
        std::vector<BlockKey> to_prefetch(extended.begin(), extended.begin() + 24);
        CHECK(decode_node->PrefetchAsync(to_prefetch).get().ok());
        CHECK(decode_node->Flush(5000).ok());

        // Now Decode Node reads all 24 blocks straight from L1 DRAM!
        auto results = decode_node->BatchGet(to_prefetch);
        for (std::size_t i = 0; i < results.size(); ++i) {
            CHECK(results[i].status.ok() && results[i].source_tier == Tier::kL1Memory);
            CHECK(VerifyKvBlock(results[i].buffer, kBlockSize, static_cast<std::uint32_t>(i)));
        }
    }

    // Step 4: Cold S3/fos archive hit -> auto-promotion to FStoreBlob hot pool.
    {
        EngineConfig cfg;
        cfg.l1.max_bytes = 4 * 1024 * 1024;
        auto node_c = KVCacheEngine::Create(cfg, shared_l3).value();

        const auto cold_chain = BuildPromptChain("deepseek-v3", 0xFFFF, 4, 90000);
        for (std::size_t i = 0; i < cold_chain.size(); ++i) {
            CHECK(l3_cold->Put(cold_chain[i], MakeKvBlock(*node_c, 32 * 1024, static_cast<std::uint32_t>(500 + i))).ok());
        }

        auto m = node_c->MatchPrefix(cold_chain);
        CHECK(m.ok() && m.value().matched_blocks == 4);

        auto res = node_c->BatchGet(cold_chain);
        for (std::size_t i = 0; i < res.size(); ++i) {
            CHECK(res[i].status.ok() && res[i].source_tier == Tier::kL3Backend);
            CHECK(VerifyKvBlock(res[i].buffer, 32 * 1024, static_cast<std::uint32_t>(500 + i)));
        }

        // Verify hot FStoreBlob tier now has all 4 promoted blocks.
        auto hot_exists = l3_hot->BatchExists(cold_chain);
        CHECK(hot_exists.ok());
        for (bool ex : hot_exists.value()) CHECK(ex == true);
    }

    std::cout << "[PASS] TestE2EPrefillDecodeDisaggregation\n";
}

// End-to-End Scenario 2: Layer-wise KVCache granularity (layer 0..7 independent pipelining).
void TestE2ELayerWiseGranularity() {
    auto l3 = CreateMemoryBackend(16 * 1024 * 1024);
    EngineConfig cfg;
    cfg.l1.max_bytes = 8 * 1024 * 1024;
    cfg.write_policy = WritePolicy::kSyncWriteThrough;

    auto eng = KVCacheEngine::Create(cfg, l3).value();
    constexpr int kLayers = 8;
    constexpr int kBlocks = 6;

    std::vector<std::vector<BlockKey>> layer_chains(kLayers);
    for (int l = 0; l < kLayers; ++l) {
        layer_chains[l] = BuildPromptChain("qwen2.5-72b", static_cast<std::uint16_t>(l), kBlocks);
        for (int b = 0; b < kBlocks; ++b) {
            const std::uint32_t id = static_cast<std::uint32_t>(l * 100 + b);
            CHECK(eng->Put(layer_chains[l][b], MakeKvBlock(*eng, 16 * 1024, id)).ok());
        }
    }

    eng->ClearL1();

    // Pipeline simulation: while processing layer L, prefetch layer L+1.
    std::future<Status> next_prefetch;
    for (int l = 0; l < kLayers; ++l) {
        if (l > 0) CHECK(next_prefetch.get().ok());
        if (l + 1 < kLayers) {
            next_prefetch = eng->PrefetchAsync(layer_chains[l + 1]);
        }
        auto res = eng->BatchGet(layer_chains[l]);
        for (int b = 0; b < kBlocks; ++b) {
            const std::uint32_t id = static_cast<std::uint32_t>(l * 100 + b);
            CHECK(res[b].status.ok());
            CHECK(VerifyKvBlock(res[b].buffer, 16 * 1024, id));
        }
    }
    std::cout << "[PASS] TestE2ELayerWiseGranularity\n";
}

}  // namespace

int main() {
    TestE2EPrefillDecodeDisaggregation();
    TestE2ELayerWiseGranularity();
    std::cout << "\nAll 2 kvcache E2E test suites PASSED!\n";
    return 0;
}
