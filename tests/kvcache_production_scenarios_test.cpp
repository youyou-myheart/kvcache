#include "kvcache/backend.hpp"
#include "kvcache/client.hpp"
#include "kvcache/codec.hpp"
#include "kvcache/distributed.hpp"
#include "kvcache/kvcache.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <latch>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

using namespace kvcache;

namespace {

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::cerr << "PROD SCENARIO CHECK FAILED at " << __FILE__ << ":"      \
                      << __LINE__ << " -> " << #cond << "\n";                     \
            std::exit(1);                                                         \
        }                                                                         \
    } while (0)

struct TempDir {
    std::filesystem::path path;
    explicit TempDir(const std::string& tag) {
        path = std::filesystem::temp_directory_path() /
               ("kvcache_prod_" + tag + "_" + std::to_string(::getpid()) + "_" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

std::vector<BlockKey> BuildChain(std::string_view ns,
                                 std::string_view model,
                                 std::string_view layout,
                                 const std::vector<std::int32_t>& all_tokens,
                                 std::size_t block_tokens = 16,
                                 std::optional<BlockKey> parent = std::nullopt) {
    std::vector<BlockKey> keys;
    const std::size_t nblocks = all_tokens.size() / block_tokens;
    keys.reserve(nblocks);
    for (std::size_t b = 0; b < nblocks; ++b) {
        std::span<const std::int32_t> chunk(all_tokens.data() + b * block_tokens, block_tokens);
        BlockKey k = ComputePrefixBlockKey({ns, model, layout, 0xFFFF, parent, chunk});
        keys.push_back(k);
        parent = k;
    }
    return keys;
}

BufferHandle MakeDeterministicBlock(KVCacheEngine& eng, std::size_t bytes, std::uint32_t tag) {
    auto b = eng.AllocateBuffer(bytes).value();
    auto* p = reinterpret_cast<std::uint8_t*>(b.data());
    for (std::size_t i = 0; i < bytes; ++i) {
        p[i] = static_cast<std::uint8_t>((tag * 137U + i * 19U) & 0xFFU);
    }
    return b;
}

bool VerifyDeterministicBlock(const BufferHandle& b, std::size_t bytes, std::uint32_t tag) {
    if (b.size() != bytes) return false;
    const auto* p = reinterpret_cast<const std::uint8_t*>(b.data());
    for (std::size_t i = 0; i < bytes; ++i) {
        if (p[i] != static_cast<std::uint8_t>((tag * 137U + i * 19U) & 0xFFU)) return false;
    }
    return true;
}

// Scenario 1: Multi-Tenant Cryptographic Isolation & Agentic Multi-Turn Radix Tree Branching
// Simulates:
//   - Strict isolation across (tenant_id, model_id, kv_layout_sig) on identical token sequences
//   - 8-block Pinned Shared System Prompt + 4 User Sessions x 3 Multi-Turn Tool Branches
//   - Constrained L1 spilling cold branches into 2-disk striped L2 NVMe & L3 S3 while keeping
//     the shared System Prompt 100% resident in L1 DRAM!
void TestScenarioMultiTenantIsolationAndAgenticBranchTree() {
    TempDir tmp("agentic_tree");

    ObjectStoreConfig s3cfg;
    s3cfg.local_sim_dir = (tmp.path / "s3_pool").string();
    auto l3 = CreateObjectStoreBackend(s3cfg).value();

    EngineConfig cfg;
    cfg.l1.max_bytes = 2 * 1024 * 1024;  // Tight 2 MiB L1 (single adaptive shard)
    cfg.l1.num_shards = 4;
    cfg.l2.engine = NvmeEngineType::kLogSegment;
    cfg.l2.dir_paths = {(tmp.path / "nvme0").string(), (tmp.path / "nvme1").string()};
    cfg.l2.segment_bytes = 1 * 1024 * 1024;
    cfg.l2.max_bytes = 16 * 1024 * 1024;
    cfg.write_policy = WritePolicy::kAsyncWriteBehind;

    auto eng = KVCacheEngine::Create(cfg, l3).value();
    constexpr std::size_t kBlkBytes = 32 * 1024;

    // 1. Cryptographic tenant / model / TP-layout isolation on identical tokens [0..127]
    std::vector<std::int32_t> sys_tokens(128);
    for (int i = 0; i < 128; ++i) sys_tokens[i] = 1000 + i;

    auto tenant_a_sys = BuildChain("tenant-alpha", "deepseek-v3", "bf16-tp8", sys_tokens);
    auto tenant_b_sys = BuildChain("tenant-beta", "deepseek-v3", "bf16-tp8", sys_tokens);
    auto diff_model_sys = BuildChain("tenant-alpha", "qwen2.5-72b", "bf16-tp8", sys_tokens);
    auto diff_tp_sys = BuildChain("tenant-alpha", "deepseek-v3", "bf16-tp4", sys_tokens);
    CHECK(tenant_a_sys.size() == 8);

    for (std::size_t i = 0; i < 8; ++i) {
        CHECK(tenant_a_sys[i] != tenant_b_sys[i]);
        CHECK(tenant_a_sys[i] != diff_model_sys[i]);
        CHECK(tenant_a_sys[i] != diff_tp_sys[i]);
        CHECK(eng->Put(tenant_a_sys[i], MakeDeterministicBlock(*eng, kBlkBytes, 10 + i)).ok());
        CHECK(eng->Pin(tenant_a_sys[i]));
    }

    // Tenant B querying identical token IDs MUST see 0 prefix hits (zero cross-tenant leakage!).
    CHECK(eng->MatchPrefix(tenant_b_sys).value().matched_blocks == 0);
    CHECK(eng->MatchPrefix(diff_model_sys).value().matched_blocks == 0);
    CHECK(eng->MatchPrefix(diff_tp_sys).value().matched_blocks == 0);

    // 2. Build 4 User Sessions x 3 Agent Tool-Call branches (= 12 trajectories, 96 new blocks = 3 MiB > 2 MiB L1)
    std::vector<std::vector<BlockKey>> full_trajectories;
    for (int sess = 0; sess < 4; ++sess) {
        std::vector<std::int32_t> user_turn(64);  // 4 blocks per user turn
        for (int i = 0; i < 64; ++i) user_turn[i] = 5000 + sess * 100 + i;
        auto sess_chain = BuildChain(
            "tenant-alpha", "deepseek-v3", "bf16-tp8", user_turn, 16, tenant_a_sys.back());
        for (std::size_t b = 0; b < sess_chain.size(); ++b) {
            CHECK(eng->Put(sess_chain[b],
                           MakeDeterministicBlock(*eng, kBlkBytes, 100 + sess * 10 + b))
                      .ok());
        }

        for (int tool = 0; tool < 3; ++tool) {
            std::vector<std::int32_t> tool_turn(64);  // 4 blocks per tool observation
            for (int i = 0; i < 64; ++i) tool_turn[i] = 9000 + sess * 1000 + tool * 100 + i;
            auto tool_chain = BuildChain(
                "tenant-alpha", "deepseek-v3", "bf16-tp8", tool_turn, 16, sess_chain.back());
            for (std::size_t b = 0; b < tool_chain.size(); ++b) {
                CHECK(eng->Put(tool_chain[b],
                               MakeDeterministicBlock(*eng, kBlkBytes, 500 + sess * 30 + tool * 5 + b))
                          .ok());
            }

            std::vector<BlockKey> full = tenant_a_sys;
            full.insert(full.end(), sess_chain.begin(), sess_chain.end());
            full.insert(full.end(), tool_chain.begin(), tool_chain.end());
            full_trajectories.push_back(std::move(full));
        }
    }
    CHECK(eng->Flush(10000).ok());
    CHECK(eng->Stats().l1_evictions > 0);  // Cold tool branches spilled out of 2 MiB L1!

    // 3. Shared System Prompt (first 8 blocks) MUST still be 100% L1 DRAM hits!
    for (std::size_t i = 0; i < 8; ++i) {
        auto r = eng->Get(tenant_a_sys[i]);
        CHECK(r.status.ok() && r.source_tier == Tier::kL1Memory);
        CHECK(VerifyDeterministicBlock(r.buffer, kBlkBytes, 10 + i));
    }

    // 4. Every single one of the 12 branching 16-block trajectories + 2 uncached new blocks
    //    must match exactly 16 contiguous blocks across L1 + L2/L3!
    for (const auto& traj : full_trajectories) {
        std::vector<BlockKey> next_turn_query = traj;
        next_turn_query.push_back(HashStringToBlockKey("brand-new-generation-blk-0"));
        next_turn_query.push_back(HashStringToBlockKey("brand-new-generation-blk-1"));

        auto m = eng->MatchPrefix(next_turn_query);
        CHECK(m.ok() && m.value().matched_blocks == 16);
        for (std::size_t i = 0; i < 8; ++i) {
            CHECK(m.value().block_tiers[i] == Tier::kL1Memory);
        }
    }

    std::cout << "[PASS] TestScenarioMultiTenantIsolationAndAgenticBranchTree\n";
}

// Scenario 2: Thundering-Herd Singleflight Deduplication & Negative-Cache Penetration Shield
class MeteredSlowBackend final : public IStorageBackend {
public:
    std::atomic<std::uint64_t> get_calls{0};
    std::unordered_map<BlockKey, std::vector<std::byte>, BlockKeyHash> data;
    std::mutex mu;

    std::string Name() const override { return "metered_slow_l3"; }
    BackendCapabilities Capabilities() const override { return {}; }

    StatusOr<std::vector<bool>> BatchExists(
        std::span<const BlockKey> keys, const IoContext&) override {
        std::lock_guard<std::mutex> lk(mu);
        std::vector<bool> out;
        for (const auto& k : keys) out.push_back(data.count(k) > 0);
        return out;
    }

    Status Get(const BlockKey& key, BufferHandle dst, std::size_t* out_len,
               const IoContext&) override {
        get_calls.fetch_add(1, std::memory_order_relaxed);
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
        std::lock_guard<std::mutex> lk(mu);
        auto it = data.find(key);
        if (it == data.end()) return Status::NotFound("miss");
        if (out_len) *out_len = it->second.size();
        if (dst.size() < it->second.size()) return Status::ResourceExhausted("too small");
        std::memcpy(dst.data(), it->second.data(), it->second.size());
        return Status::Ok();
    }

    Status Put(const BlockKey& key, BufferHandle src, const PutOptions&,
               const IoContext&) override {
        std::lock_guard<std::mutex> lk(mu);
        data[key].assign(src.data(), src.data() + src.size());
        return Status::Ok();
    }

    Status Delete(const BlockKey& key, const IoContext&) override {
        std::lock_guard<std::mutex> lk(mu);
        data.erase(key);
        return Status::Ok();
    }
};

void TestScenarioThunderingHerdSingleflightAndNegativeCacheShield() {
    auto l3 = std::make_shared<MeteredSlowBackend>();
    EngineConfig cfg;
    cfg.l1.max_bytes = 32 * 1024 * 1024;
    cfg.write_policy = WritePolicy::kSyncWriteThrough;
    auto eng = KVCacheEngine::Create(cfg, l3).value();

    const BlockKey hot_cold_key = HashStringToBlockKey("viral-shared-doc-blk-0");
    CHECK(eng->Put(hot_cold_key, MakeDeterministicBlock(*eng, 256 * 1024, 77)).ok());
    eng->ClearL1();
    l3->get_calls.store(0);

    // 1. 24 concurrent threads simultaneously hit the cold key -> MUST trigger ONLY 1 L3 Get!
    constexpr int kConcurrency = 24;
    std::latch start_gun(kConcurrency);
    std::vector<std::thread> readers;
    std::atomic<int> ok_count{0};

    for (int t = 0; t < kConcurrency; ++t) {
        readers.emplace_back([&]() {
            start_gun.arrive_and_wait();
            auto res = eng->Get(hot_cold_key);
            if (res.status.ok() && VerifyDeterministicBlock(res.buffer, 256 * 1024, 77)) {
                ok_count.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (auto& th : readers) th.join();

    CHECK(ok_count.load() == kConcurrency);
    CHECK(l3->get_calls.load() == 1);
    CHECK(eng->Stats().singleflight_dedup >= 1);

    // 2. Cache-penetration storm: 1 initial miss populates NegativeCache, followed by 50 rapid
    //    queries for the non-existent key -> MUST perform ONLY 1 L3 Get total!
    l3->get_calls.store(0);
    const BlockKey nonexistent = HashStringToBlockKey("nonexistent-attack-key");
    CHECK(eng->Get(nonexistent).status.IsNotFound());
    CHECK(l3->get_calls.load() == 1);

    for (int i = 0; i < 50; ++i) {
        CHECK(eng->Get(nonexistent).status.IsNotFound());
    }
    CHECK(l3->get_calls.load() == 1);
    CHECK(eng->Stats().negative_cache_hits >= 50);

    std::cout << "[PASS] TestScenarioThunderingHerdSingleflightAndNegativeCacheShield\n";
}

// Scenario 3: Physical NVMe `.kvseg` Silent Bit-Rot Self-Healing Fallback & Auto-Repair via L3
void TestScenarioPhysicalNvmeBitRotSelfHealingViaL3() {
    TempDir tmp("nvme_bitrot");
    const std::string l2_dir = (tmp.path / "nvme_drive").string();
    const std::string s3_dir = (tmp.path / "s3_backup").string();

    ObjectStoreConfig scfg;
    scfg.local_sim_dir = s3_dir;
    auto l3 = CreateObjectStoreBackend(scfg).value();

    EngineConfig cfg;
    cfg.l1.max_bytes = 16 * 1024 * 1024;
    cfg.l2.engine = NvmeEngineType::kLogSegment;
    cfg.l2.dir_path = l2_dir;
    cfg.l2.segment_bytes = 512 * 1024;
    cfg.l2.max_bytes = 4 * 1024 * 1024;
    cfg.write_policy = WritePolicy::kSyncWriteThrough;
    cfg.pipeline.promote_on_l3_hit_to_l2 = true;

    auto eng = KVCacheEngine::Create(cfg, l3).value();
    const BlockKey k0 = HashStringToBlockKey("bitrot-victim-0");
    const BlockKey k1 = HashStringToBlockKey("bitrot-healthy-1");
    CHECK(eng->Put(k0, MakeDeterministicBlock(*eng, 16384, 42)).ok());
    CHECK(eng->Put(k1, MakeDeterministicBlock(*eng, 16384, 99)).ok());
    eng->ClearL1();

    // Corrupt payload bytes at offset 80 (inside first record payload, past 64B RecordHeader)
    // in physical `seg_000000.kvseg` on disk to simulate real NVMe silent media bit-rot!
    const auto seg_file = std::filesystem::path(l2_dir) / "seg_000000.kvseg";
    CHECK(std::filesystem::exists(seg_file));
    {
        int fd = ::open(seg_file.c_str(), O_RDWR);
        CHECK(fd >= 0);
        std::uint8_t orig = 0;
        CHECK(::pread(fd, &orig, 1, 80) == 1);
        orig ^= 0xFFU;
        CHECK(::pwrite(fd, &orig, 1, 80) == 1);
        ::close(fd);
    }

    // BatchGet([k0, k1]):
    //   - k0 must detect L2 CRC32C mismatch, purge L2 index, transparently recover from L3,
    //     and enqueue background L2 self-heal re-write!
    //   - k1 must still hit L2 NVMe directly!
    const std::array<BlockKey, 2> batch_keys = {k0, k1};
    auto res = eng->BatchGet(batch_keys);
    CHECK(res.size() == 2);
    CHECK(res[0].status.ok() && res[0].source_tier == Tier::kL3Backend);
    CHECK(VerifyDeterministicBlock(res[0].buffer, 16384, 42));
    CHECK(res[1].status.ok() && res[1].source_tier == Tier::kL2Nvme);
    CHECK(VerifyDeterministicBlock(res[1].buffer, 16384, 99));
    CHECK(eng->Stats().crc_mismatches >= 1);

    // Wait for background L2 self-healing promotion (`promote_on_l3_hit_to_l2`) to complete,
    // clear L1, and verify k0 now hits healthy L2 NVMe again!
    CHECK(eng->Flush(5000).ok());
    eng->ClearL1();
    auto healed = eng->Get(k0);
    CHECK(healed.status.ok() && healed.source_tier == Tier::kL2Nvme);
    CHECK(VerifyDeterministicBlock(healed.buffer, 16384, 42));

    std::cout << "[PASS] TestScenarioPhysicalNvmeBitRotSelfHealingViaL3\n";
}

// Scenario 4: Cross-TP (TP=8 -> TP=4) Re-Sharding + DeepSeek MLA INT8 Numerical Fidelity
void TestScenarioCrossTpReshardingAndMlaInt8NumericalFidelity() {
    // Part A: Prefill TP=8 -> Decode TP=4 KV Head Resharding
    KvTensorLayout full_layout;
    full_layout.num_tokens = 16;
    full_layout.total_kv_heads = 8;
    full_layout.head_dim = 64;
    full_layout.elem_bytes = 2;  // BF16

    const std::size_t per_tp8_shard_bytes = 16 * (8 / 8) * 64 * 2;  // 2048 B
    std::vector<std::vector<std::byte>> tp8_owned(8, std::vector<std::byte>(per_tp8_shard_bytes));
    std::vector<std::span<const std::byte>> tp8_spans;
    for (std::uint32_t r = 0; r < 8; ++r) {
        for (std::size_t b = 0; b < per_tp8_shard_bytes; ++b) {
            tp8_owned[r][b] = static_cast<std::byte>((r * 31 + b) & 0xFF);
        }
        tp8_spans.emplace_back(tp8_owned[r]);
    }

    auto merged_or = TpLayoutConverter::MergeTpShards(tp8_spans, full_layout);
    CHECK(merged_or.ok());

    auto prefill = Client::Open("memory=16MiB;node_id=tp8-prefill;transport=rdma").value();
    auto decode = Client::Open("memory=16MiB;node_id=tp4-decode;transport=rdma").value();
    CHECK(prefill->PushToPeer(
              decode->Resources().p2p_listen_endpoint,
              "qwen72b:canonical:blk0",
              merged_or.value().data(),
              merged_or.value().size())
              .ok());

    auto canon_zc = decode->GetZeroCopy("qwen72b:canonical:blk0").value();
    for (std::uint32_t dst_rank = 0; dst_rank < 4; ++dst_rank) {
        auto tp4_slice = TpLayoutConverter::SliceForTpRank(canon_zc.span(), full_layout, 4, dst_rank);
        CHECK(tp4_slice.ok());
        auto direct = TpLayoutConverter::Reshard(tp8_spans, 8, full_layout, 4, dst_rank);
        CHECK(direct.ok());
        CHECK(tp4_slice.value() == direct.value());
    }

    // Also verify DeepSeek MLA canonical Pack + TP-rank Unpack with auxiliary heads!
    MlaTensorLayout mla_layout;
    mla_layout.num_tokens = 16;
    mla_layout.latent_dim = 576;
    mla_layout.aux_total_heads = 8;
    mla_layout.aux_head_dim = 64;
    mla_layout.elem_bytes = 2;
    std::vector<std::byte> shared_lat(16 * 576 * 2, std::byte{0x5A});
    auto packed_mla = MlaLayoutConverter::PackCanonical(shared_lat, tp8_spans, mla_layout);
    CHECK(packed_mla.ok());
    auto unpacked_mla = MlaLayoutConverter::UnpackForTpRank(packed_mla.value(), mla_layout, 4, 2);
    CHECK(unpacked_mla.ok());
    CHECK(unpacked_mla.value().first == shared_lat);
    CHECK(unpacked_mla.value().second.size() == 16 * (8 / 4) * 64 * 2);

    // Part B: DeepSeek V3/R1 MLA 576-dim Latent Vector + INT8 Quantization Cosine Similarity > 0.9995
    TempDir tmp("mla_int8");
    auto quant_cli = Client::Open(
        "memory=16MiB;compression=int8;write_policy=sync;disks=" +
        (tmp.path / "nvme").string() + ";disk_quota=8MiB")
                         .value();

    constexpr std::size_t kTokens = 16;
    constexpr std::size_t kMlaDim = 576;  // 512 kv_lora_rank + 64 qk_rope_head_dim
    std::vector<float> orig_latent(kTokens * kMlaDim);
    for (std::size_t i = 0; i < orig_latent.size(); ++i) {
        orig_latent[i] = std::cos(static_cast<float>(i) * 0.037f) * 1.8f +
                         std::sin(static_cast<float>(i) * 0.011f) * 0.4f;
    }

    CHECK(quant_cli->Put("deepseek-r1:mla:blk0",
                         orig_latent.data(),
                         orig_latent.size() * sizeof(float))
              .ok());
    CHECK(quant_cli->Stats().compressed_bytes_saved > (orig_latent.size() * sizeof(float)) * 65 / 100);

    // Evict L1 so read comes back through L2 NVMe INT8 Dequantization!
    quant_cli->EvictL1("deepseek-r1:mla:blk0");
    Tier hit_tier = Tier::kNone;
    auto deq_bytes = quant_cli->Get("deepseek-r1:mla:blk0", &hit_tier).value();
    CHECK(hit_tier == Tier::kL2Nvme);
    CHECK(deq_bytes.size() == orig_latent.size() * sizeof(float));

    const auto* deq_floats = reinterpret_cast<const float*>(deq_bytes.data());
    double dot = 0.0, norm_a = 0.0, norm_b = 0.0;
    for (std::size_t i = 0; i < orig_latent.size(); ++i) {
        dot += static_cast<double>(orig_latent[i]) * static_cast<double>(deq_floats[i]);
        norm_a += static_cast<double>(orig_latent[i]) * static_cast<double>(orig_latent[i]);
        norm_b += static_cast<double>(deq_floats[i]) * static_cast<double>(deq_floats[i]);
    }
    const double cosine_sim = dot / (std::sqrt(norm_a) * std::sqrt(norm_b));
    CHECK(cosine_sim > 0.9995);

    std::cout << "[PASS] TestScenarioCrossTpReshardingAndMlaInt8NumericalFidelity (MLA INT8 cos_sim="
              << cosine_sim << ")\n";
}

// Scenario 5: Zero-Downtime Rolling Pod Drain & Cold-Pod `.kvpack` Takeover on Sharded HA Cluster
void TestScenarioRollingPodDrainAndColdPodWarmupTakeover() {
    TempDir tmp("rolling_upgrade");
    auto s0 = ClusterDirectoryServer::Start({}).value();
    auto s1 = ClusterDirectoryServer::Start({}).value();
    const std::string topo = s0->Endpoint() + "|" + s1->Endpoint();
    auto router_dir = CreateHttpClusterDirectory(topo).value();

    const std::string pack_file = (tmp.path / "hot_system_prompts.kvpack").string();
    std::vector<std::string> prompt_keys_owned;
    std::vector<std::string_view> prompt_keys;
    std::vector<BlockKey> raw_keys;
    for (int i = 0; i < 16; ++i) {
        prompt_keys_owned.push_back("rolling-sys-v1:blk-" + std::to_string(i));
    }
    for (const auto& s : prompt_keys_owned) {
        prompt_keys.push_back(s);
        raw_keys.push_back(HashStringToBlockKey(s));
    }

    // 1. Old Pod v1 serves traffic on the 2-shard cluster.
    auto pod_v1 = Client::Open(
        "memory=32MiB;node_id=pod-v1;transport=rdma;master=" + topo).value();
    for (int i = 0; i < 16; ++i) {
        CHECK(pod_v1->PutStr(prompt_keys[i], std::string(4096, static_cast<char>('A' + i))).ok());
    }
    auto r_before = router_dir->RoutePrefix(raw_keys).value();
    CHECK(r_before.node_id == "pod-v1" && r_before.estimated_prefix_hits == 16);

    // 2. Rolling upgrade starts: export hot cache to `.kvpack`, boot new Pod v2 with warmup + Pin,
    //    then gracefully drain & shut down Pod v1!
    auto exported = pod_v1->ExportPack(prompt_keys, pack_file);
    CHECK(exported.ok() && exported.value() == 16);

    auto pod_v2 = Client::Open(
        "memory=32MiB;node_id=pod-v2;transport=rdma;master=" + topo).value();
    auto warmed = pod_v2->WarmupFromPack(pack_file, /*pin_in_l1=*/true);
    CHECK(warmed.ok() && warmed.value() == 16);

    // Gracefully drain Pod v1 (`NodeLeave` cleans all 2 shards immediately).
    CHECK(pod_v1->Engine().Shutdown().ok());
    pod_v1.reset();

    // 3. Gateway routes immediately to Pod v2 with 16/16 L1 hits and ZERO cache misses!
    auto r_after = router_dir->RoutePrefix(raw_keys).value();
    CHECK(r_after.node_id == "pod-v2" && r_after.estimated_prefix_hits == 16);

    for (int i = 0; i < 16; ++i) {
        CHECK(pod_v2->IsPinned(prompt_keys[i]));
        Tier t = Tier::kNone;
        auto v = pod_v2->GetStr(prompt_keys[i], &t);
        CHECK(v.ok() && t == Tier::kL1Memory);
        CHECK(v.value() == std::string(4096, static_cast<char>('A' + i)));
    }
    CHECK(pod_v2->Stats().misses == 0);

    std::cout << "[PASS] TestScenarioRollingPodDrainAndColdPodWarmupTakeover\n";
}

}  // namespace

int main() {
    TestScenarioMultiTenantIsolationAndAgenticBranchTree();
    TestScenarioThunderingHerdSingleflightAndNegativeCacheShield();
    TestScenarioPhysicalNvmeBitRotSelfHealingViaL3();
    TestScenarioCrossTpReshardingAndMlaInt8NumericalFidelity();
    TestScenarioRollingPodDrainAndColdPodWarmupTakeover();
    std::cout << "\nALL 5 PRODUCTION LLM SERVING ACCEPTANCE SCENARIOS PASSED!\n";
    return 0;
}
