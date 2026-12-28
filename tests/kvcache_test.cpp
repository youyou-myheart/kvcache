#include "kvcache/backend.hpp"
#include "kvcache/kvcache.hpp"
#include "kvcache/kvcache_c.h"

#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace kvcache;

namespace {

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__       \
                      << " -> " << #cond << "\n";                                \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

struct TempDir {
    std::filesystem::path path;
    explicit TempDir(const std::string& name) {
        path = std::filesystem::temp_directory_path() /
               ("kvcache_test_" + name + "_" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

BufferHandle MakeFilledBuffer(KVCacheEngine& eng, std::size_t size, std::uint8_t seed) {
    auto buf_or = eng.AllocateBuffer(size);
    CHECK(buf_or.ok());
    auto buf = std::move(buf_or).value();
    CHECK(reinterpret_cast<std::uintptr_t>(buf.data()) % 4096 == 0);
    auto* p = reinterpret_cast<std::uint8_t*>(buf.data());
    for (std::size_t i = 0; i < size; ++i) {
        p[i] = static_cast<std::uint8_t>((seed + i * 31) & 0xFF);
    }
    return buf;
}

bool VerifyFilledBuffer(const BufferHandle& buf, std::size_t expected_size, std::uint8_t seed) {
    if (buf.size() != expected_size) return false;
    const auto* p = reinterpret_cast<const std::uint8_t*>(buf.data());
    for (std::size_t i = 0; i < expected_size; ++i) {
        if (p[i] != static_cast<std::uint8_t>((seed + i * 31) & 0xFF)) return false;
    }
    return true;
}

void TestPrefixKeyAndHex() {
    std::vector<std::int32_t> t1 = {1, 2, 3, 4};
    std::vector<std::int32_t> t2 = {5, 6, 7, 8};

    BlockKey k1 = ComputePrefixBlockKey({"ns1", "llama3-70b", "bf16-tp8-r0", 0xFFFF, std::nullopt, t1});
    BlockKey k1_dup = ComputePrefixBlockKey({"ns1", "llama3-70b", "bf16-tp8-r0", 0xFFFF, std::nullopt, t1});
    BlockKey k1_diff_layer = ComputePrefixBlockKey({"ns1", "llama3-70b", "bf16-tp8-r0", 0, std::nullopt, t1});
    BlockKey k2 = ComputePrefixBlockKey({"ns1", "llama3-70b", "bf16-tp8-r0", 0xFFFF, k1, t2});

    CHECK(k1 == k1_dup);
    CHECK(k1 != k1_diff_layer);
    CHECK(k1 != k2);

    const std::string hex = k2.ToHex();
    CHECK(hex.size() == 64);
    auto parsed = BlockKey::FromHex(hex);
    CHECK(parsed.has_value() && *parsed == k2);
    std::cout << "[PASS] TestPrefixKeyAndHex\n";
}

void TestL1MemoryAndS3FifoEviction() {
    EngineConfig cfg;
    cfg.l1.max_bytes = 256 * 1024;  // 256 KiB
    cfg.l1.num_shards = 1;          // Single shard for deterministic eviction test
    cfg.l1.probation_ratio = 0.25;

    auto eng_or = KVCacheEngine::Create(cfg);
    CHECK(eng_or.ok());
    auto& eng = *eng_or.value();

    // Insert hot system prompt block and access it twice so S3-FIFO promotes it to Main.
    BlockKey hot = HashStringToBlockKey("system_prompt");
    CHECK(eng.Put(hot, MakeFilledBuffer(eng, 32 * 1024, 7), {0, 0}).ok());
    auto hot_pinned = eng.Get(hot);
    CHECK(hot_pinned.status.ok() && hot_pinned.source_tier == Tier::kL1Memory);
    CHECK(eng.Get(hot).status.ok());

    // Flood with one-hit scan blocks; hot block should survive in Main queue.
    for (int i = 0; i < 16; ++i) {
        BlockKey scan = HashStringToBlockKey("scan_" + std::to_string(i));
        CHECK(eng.Put(scan, MakeFilledBuffer(eng, 32 * 1024, static_cast<std::uint8_t>(i))).ok());
    }

    auto st = eng.Stats();
    CHECK(st.l1_evictions > 0);
    // Even if evicted, previously pinned BufferHandle remains completely intact.
    CHECK(VerifyFilledBuffer(hot_pinned.buffer, 32 * 1024, 7));

    // Hot block should still be in L1 due to S3-FIFO promotion.
    auto hot_after = eng.Get(hot);
    CHECK(hot_after.status.ok() && hot_after.source_tier == Tier::kL1Memory);
    std::cout << "[PASS] TestL1MemoryAndS3FifoEviction\n";
}

void TestL2LogSegmentPersistenceAndReclaim() {
    TempDir dir("l2_seg");
    EngineConfig cfg;
    cfg.l1.max_bytes = 4 * 1024 * 1024;
    cfg.l2.engine = NvmeEngineType::kLogSegment;
    cfg.l2.dir_path = dir.path.string();
    cfg.l2.segment_bytes = 256 * 1024;  // 256 KiB segments
    cfg.l2.max_bytes = 512 * 1024;      // 2 segments -> forces ring rotation
    cfg.l2.recover_on_open = true;
    cfg.write_policy = WritePolicy::kAsyncWriteBehind;

    std::vector<BlockKey> keys;
    {
        auto eng_or = KVCacheEngine::Create(cfg);
        CHECK(eng_or.ok());
        auto& eng = *eng_or.value();

        // Write 10 blocks of 64 KiB (640 KiB > 512 KiB L2 capacity -> triggers reclaim).
        for (int i = 0; i < 10; ++i) {
            BlockKey k = HashStringToBlockKey("l2_blk_" + std::to_string(i));
            keys.push_back(k);
            CHECK(eng.Put(k, MakeFilledBuffer(eng, 64 * 1024, static_cast<std::uint8_t>(i + 1))).ok());
        }
        CHECK(eng.Flush(5000).ok());

        auto st = eng.Stats();
        CHECK(st.l2_writes == 10);
        CHECK(st.l2_reclaims >= 1);

        // Clear L1 and verify newest blocks hit L2 NVMe and promote back to L1.
        eng.ClearL1();
        auto r = eng.Get(keys.back());
        CHECK(r.status.ok() && r.source_tier == Tier::kL2Nvme);
        CHECK(VerifyFilledBuffer(r.buffer, 64 * 1024, 10));

        // Second read hits L1 after promotion.
        auto r2 = eng.Get(keys.back());
        CHECK(r2.status.ok() && r2.source_tier == Tier::kL1Memory);
    }

    // Re-open engine on the same directory to verify crash-safe segment recovery.
    {
        auto eng_or = KVCacheEngine::Create(cfg);
        CHECK(eng_or.ok());
        auto& eng = *eng_or.value();
        auto r = eng.Get(keys.back());
        CHECK(r.status.ok() && r.source_tier == Tier::kL2Nvme);
        CHECK(VerifyFilledBuffer(r.buffer, 64 * 1024, 10));
    }
    std::cout << "[PASS] TestL2LogSegmentPersistenceAndReclaim\n";
}

void TestL2CrcCorruptionFallbackToL3() {
    TempDir dir("l2_crc");
    auto l3 = CreateMemoryBackend(16 * 1024 * 1024);

    EngineConfig cfg;
    cfg.l1.max_bytes = 2 * 1024 * 1024;
    cfg.l2.engine = NvmeEngineType::kDirFile;
    cfg.l2.dir_path = dir.path.string();
    cfg.l2.verify_crc32c = true;
    cfg.write_policy = WritePolicy::kSyncWriteThrough;

    auto eng_or = KVCacheEngine::Create(cfg, l3);
    CHECK(eng_or.ok());
    auto& eng = *eng_or.value();

    BlockKey k = HashStringToBlockKey("corrupt_me");
    CHECK(eng.Put(k, MakeFilledBuffer(eng, 16 * 1024, 42)).ok());
    eng.ClearL1();

    // Corrupt the L2 file on disk.
    const std::string hex = k.ToHex();
    auto l2_file = dir.path / hex.substr(0, 2) / (hex + ".kv");
    CHECK(std::filesystem::exists(l2_file));
    {
        std::fstream fs(l2_file, std::ios::in | std::ios::out | std::ios::binary);
        fs.seekp(32);
        char bad = '\xFF';
        fs.write(&bad, 1);
    }

    // Get should detect L2 CRC mismatch, record it, and transparently recover from L3!
    auto r = eng.Get(k);
    CHECK(r.status.ok());
    CHECK(r.source_tier == Tier::kL3Backend);
    CHECK(VerifyFilledBuffer(r.buffer, 16 * 1024, 42));
    CHECK(eng.Stats().crc_mismatches >= 1);
    std::cout << "[PASS] TestL2CrcCorruptionFallbackToL3\n";
}

void TestFStoreBlobAndCoalescedBatchGet() {
    TempDir dir("fstore_blob");
    FStoreBlobConfig fcfg;
    fcfg.local_sim_dir = dir.path.string();
    fcfg.pack_chunk_bytes = 256 * 1024;  // Small chunk size to trigger Open -> Freeze
    auto b_or = CreateFStoreBlobBackend(fcfg);
    CHECK(b_or.ok());
    auto backend = std::move(b_or).value();

    EngineConfig cfg;
    cfg.l1.max_bytes = 4 * 1024 * 1024;
    cfg.write_policy = WritePolicy::kSyncWriteThrough;

    auto eng1 = KVCacheEngine::Create(cfg, backend).value();
    auto eng2 = KVCacheEngine::Create(cfg, backend).value();  // Second worker sharing L3

    std::vector<BlockKey> keys;
    for (int i = 0; i < 8; ++i) {
        BlockKey k = HashStringToBlockKey("fstore_k_" + std::to_string(i));
        keys.push_back(k);
        CHECK(eng1->Put(k, MakeFilledBuffer(*eng1, 48 * 1024, static_cast<std::uint8_t>(i + 10))).ok());
    }

    // Verify .frozen chunk file was created by packing threshold.
    bool saw_frozen = false;
    for (const auto& entry : std::filesystem::directory_iterator(dir.path)) {
        if (entry.path().extension() == ".frozen") saw_frozen = true;
    }
    CHECK(saw_frozen);

    // Worker 2 reads directly from shared FStoreBlobBackend.
    auto match = eng2->MatchPrefix(keys);
    CHECK(match.ok() && match.value().matched_blocks == 8);
    for (Tier t : match.value().block_tiers) CHECK(t == Tier::kL3Backend);

    // Also test direct Coalesced BatchGet on backend.
    std::vector<GetRequest> reqs;
    std::vector<BufferHandle> bufs;
    std::vector<std::size_t> lens(keys.size(), 0);
    for (std::size_t i = 0; i < keys.size(); ++i) {
        bufs.push_back(eng2->AllocateBuffer(64 * 1024).value());
        reqs.push_back({keys[i], bufs.back(), &lens[i]});
    }
    auto statuses = backend->BatchGet(reqs);
    for (std::size_t i = 0; i < keys.size(); ++i) {
        CHECK(statuses[i].ok());
        CHECK(lens[i] == 48 * 1024);
        CHECK(VerifyFilledBuffer(bufs[i].Slice(0, lens[i]), 48 * 1024, static_cast<std::uint8_t>(i + 10)));
    }
    std::cout << "[PASS] TestFStoreBlobAndCoalescedBatchGet\n";
}

void TestObjectStoreAndCompositeBackend() {
    TempDir dir_hot("comp_hot");
    TempDir dir_cold("comp_cold");

    FStoreBlobConfig fcfg;
    fcfg.local_sim_dir = dir_hot.path.string();
    auto hot = CreateFStoreBlobBackend(fcfg).value();

    ObjectStoreConfig scfg;
    scfg.local_sim_dir = dir_cold.path.string();
    scfg.bucket = "llm-kvcache";
    auto cold = CreateObjectStoreBackend(scfg).value();

    auto composite = CreateCompositeBackend({hot, cold}, CompositeWriteMode::kPrimaryOnly, true);

    EngineConfig cfg;
    cfg.l1.max_bytes = 2 * 1024 * 1024;
    auto eng = KVCacheEngine::Create(cfg, composite).value();

    // Seed a block only in cold S3/fos backend.
    BlockKey cold_key = HashStringToBlockKey("cold_archive_prompt");
    auto seed_buf = MakeFilledBuffer(*eng, 20 * 1024, 99);
    CHECK(cold->Put(cold_key, seed_buf).ok());

    // Engine reads via composite -> hits cold S3 -> auto-promotes into hot FStoreBlob!
    auto r = eng->Get(cold_key);
    CHECK(r.status.ok() && r.source_tier == Tier::kL3Backend);
    CHECK(VerifyFilledBuffer(r.buffer, 20 * 1024, 99));

    auto exists_in_hot = hot->BatchExists({&cold_key, 1});
    CHECK(exists_in_hot.ok() && exists_in_hot.value()[0] == true);
    std::cout << "[PASS] TestObjectStoreAndCompositeBackend\n";
}

void TestPrefixMatchShortCircuitAndNegativeCache() {
    auto l3 = CreateMemoryBackend(8 * 1024 * 1024);
    EngineConfig cfg;
    cfg.l1.max_bytes = 2 * 1024 * 1024;
    cfg.write_policy = WritePolicy::kSyncWriteThrough;

    auto eng = KVCacheEngine::Create(cfg, l3).value();

    // Put k0, k1, skip k2, put k3. MatchPrefix must return 2 (short-circuit at k2).
    std::vector<BlockKey> seq;
    for (int i = 0; i < 4; ++i) seq.push_back(HashStringToBlockKey("pfx_" + std::to_string(i)));
    CHECK(eng->Put(seq[0], MakeFilledBuffer(*eng, 8192, 1)).ok());
    CHECK(eng->Put(seq[1], MakeFilledBuffer(*eng, 8192, 2)).ok());
    CHECK(eng->Put(seq[3], MakeFilledBuffer(*eng, 8192, 4)).ok());

    auto m1 = eng->MatchPrefix(seq);
    CHECK(m1.ok() && m1.value().matched_blocks == 2);

    // Second MatchPrefix should hit negative cache on seq[2].
    auto m2 = eng->MatchPrefix(seq);
    CHECK(m2.ok() && m2.value().matched_blocks == 2);
    CHECK(eng->Stats().negative_cache_hits >= 1);
    std::cout << "[PASS] TestPrefixMatchShortCircuitAndNegativeCache\n";
}

class FlakySlowBackend final : public IStorageBackend {
public:
    std::atomic<int> get_calls{0};
    std::atomic<bool> fail_mode{false};
    std::vector<std::byte> payload;

    explicit FlakySlowBackend(std::size_t sz) : payload(sz, std::byte{0x5A}) {}

    std::string Name() const override { return "flaky_slow"; }
    BackendCapabilities Capabilities() const override { return {}; }

    StatusOr<std::vector<bool>> BatchExists(std::span<const BlockKey> keys, const IoContext&) override {
        if (fail_mode.load()) return Status::IoError("injected backend failure");
        return std::vector<bool>(keys.size(), true);
    }

    Status Get(const BlockKey&, BufferHandle dst, std::size_t* out_len, const IoContext&) override {
        get_calls.fetch_add(1);
        if (fail_mode.load()) return Status::IoError("injected backend failure");
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        if (out_len) *out_len = payload.size();
        if (dst.size() < payload.size()) return Status::ResourceExhausted("too small");
        std::memcpy(dst.data(), payload.data(), payload.size());
        return Status::Ok();
    }

    Status Put(const BlockKey&, BufferHandle, const PutOptions&, const IoContext&) override {
        return fail_mode.load() ? Status::IoError("fail") : Status::Ok();
    }

    Status Delete(const BlockKey&, const IoContext&) override { return Status::Ok(); }
};

void TestSingleflightAndCircuitBreaker() {
    auto backend = std::make_shared<FlakySlowBackend>(16 * 1024);
    EngineConfig cfg;
    cfg.l1.max_bytes = 2 * 1024 * 1024;
    cfg.pipeline.circuit_breaker_failure_threshold = 3;
    cfg.pipeline.circuit_breaker_reset_ms = 5000;

    auto eng = KVCacheEngine::Create(cfg, backend).value();
    BlockKey k = HashStringToBlockKey("sf_shared_key");

    // Launch 8 concurrent threads requesting the exact same L3 key.
    std::vector<std::thread> threads;
    std::atomic<int> ok_count{0};
    for (int i = 0; i < 8; ++i) {
        threads.emplace_back([&] {
            auto r = eng->Get(k);
            if (r.status.ok() && r.buffer.size() == 16 * 1024) ok_count.fetch_add(1);
        });
    }
    for (auto& t : threads) t.join();

    CHECK(ok_count.load() == 8);
    CHECK(backend->get_calls.load() == 1);  // Singleflight collapsed 8 requests into 1!
    CHECK(eng->Stats().singleflight_dedup >= 1);

    // Now inject failures to trip the circuit breaker.
    backend->fail_mode.store(true);
    for (int i = 0; i < 4; ++i) {
        BlockKey fk = HashStringToBlockKey("fail_k_" + std::to_string(i));
        auto r = eng->Get(fk);
        CHECK(!r.status.ok());
    }
    CHECK(eng->Stats().l3_circuit_open == true);
    std::cout << "[PASS] TestSingleflightAndCircuitBreaker\n";
}

void TestEvictionSpillPolicy() {
    TempDir dir("evict_spill");
    EngineConfig cfg;
    cfg.l1.max_bytes = 64 * 1024;
    cfg.l1.num_shards = 1;
    cfg.l2.engine = NvmeEngineType::kLogSegment;
    cfg.l2.dir_path = dir.path.string();
    cfg.l2.segment_bytes = 512 * 1024;
    cfg.l2.max_bytes = 1024 * 1024;
    cfg.write_policy = WritePolicy::kEvictionSpill;

    auto eng = KVCacheEngine::Create(cfg).value();
    std::vector<BlockKey> keys;
    for (int i = 0; i < 6; ++i) {
        BlockKey k = HashStringToBlockKey("spill_" + std::to_string(i));
        keys.push_back(k);
        CHECK(eng->Put(k, MakeFilledBuffer(*eng, 32 * 1024, static_cast<std::uint8_t>(i + 1))).ok());
    }
    CHECK(eng->Flush(5000).ok());

    auto st = eng->Stats();
    CHECK(st.l1_evictions > 0);
    CHECK(st.l2_writes >= st.l1_evictions);

    // Earliest evicted key should still be recoverable from L2!
    auto r = eng->Get(keys[0]);
    CHECK(r.status.ok() && r.source_tier == Tier::kL2Nvme);
    CHECK(VerifyFilledBuffer(r.buffer, 32 * 1024, 1));
    std::cout << "[PASS] TestEvictionSpillPolicy\n";
}

void TestCApi() {
    TempDir dir("capi");
    kvcache_c_config_t cfg;
    kvcache_c_default_config(&cfg);
    cfg.l1_max_bytes = 4 * 1024 * 1024;
    const std::string l2_str = (dir.path / "l2").string();
    const std::string fstore_str = (dir.path / "fstore").string();
    cfg.l2_dir_path = l2_str.c_str();
    cfg.l2_engine_type = 1;
    cfg.l3_fstore_sim_dir = fstore_str.c_str();

    kvcache_engine_t* eng = nullptr;
    CHECK(kvcache_c_create(&cfg, &eng) == 0);

    int32_t tokens[4] = {101, 202, 303, 404};
    uint8_t key[32];
    kvcache_c_compute_prefix_key("ns", "qwen2.5", "bf16-tp4", 0xFFFF, nullptr, tokens, 4, key);

    std::string payload = "hello_kvcache_c_abi_payload";
    CHECK(kvcache_c_put(eng, key, payload.data(), payload.size()) == 0);
    CHECK(kvcache_c_flush(eng, 5000) == 0);

    size_t matched = 0;
    CHECK(kvcache_c_match_prefix(eng, key, 1, &matched) == 0);
    CHECK(matched == 1);

    char out[128]{};
    size_t out_len = sizeof(out);
    int tier = 0;
    CHECK(kvcache_c_get(eng, key, out, &out_len, &tier) == 0);
    CHECK(out_len == payload.size());
    CHECK(std::string(out, out_len) == payload);
    CHECK(tier == 1);  // L1 Memory hit

    kvcache_c_stats_t st{};
    kvcache_c_get_stats(eng, &st);
    CHECK(st.l1_hits == 1);

    kvcache_c_destroy(eng);
    std::cout << "[PASS] TestCApi\n";
}

}  // namespace

int main() {
    TestPrefixKeyAndHex();
    TestL1MemoryAndS3FifoEviction();
    TestL2LogSegmentPersistenceAndReclaim();
    TestL2CrcCorruptionFallbackToL3();
    TestFStoreBlobAndCoalescedBatchGet();
    TestObjectStoreAndCompositeBackend();
    TestPrefixMatchShortCircuitAndNegativeCache();
    TestSingleflightAndCircuitBreaker();
    TestEvictionSpillPolicy();
    TestCApi();
    std::cout << "\nAll 10 kvcache test suites PASSED!\n";
    return 0;
}
