#include "kvcache/backend.hpp"
#include "kvcache/kvcache.hpp"

#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <thread>
#include <unordered_map>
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
               ("kvcache_fault_" + name + "_" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

BufferHandle MakePayload(KVCacheEngine& eng, std::size_t sz, std::uint8_t tag) {
    auto b = eng.AllocateBuffer(sz);
    CHECK(b.ok());
    auto buf = std::move(b).value();
    auto* p = reinterpret_cast<std::uint8_t*>(buf.data());
    for (std::size_t i = 0; i < sz; ++i) {
        p[i] = static_cast<std::uint8_t>((tag + i * 17) & 0xFF);
    }
    return buf;
}

bool CheckPayload(const BufferHandle& buf, std::size_t sz, std::uint8_t tag) {
    if (buf.size() != sz) return false;
    const auto* p = reinterpret_cast<const std::uint8_t*>(buf.data());
    for (std::size_t i = 0; i < sz; ++i) {
        if (p[i] != static_cast<std::uint8_t>((tag + i * 17) & 0xFF)) return false;
    }
    return true;
}

// Controllable mock backend for fault injection (slow writes, corruption, recovery).
class FaultInjectableBackend final : public IStorageBackend {
public:
    std::atomic<int> put_delay_ms{0};
    std::atomic<bool> fail_all{false};
    std::atomic<bool> corrupt_next_get{false};
    std::atomic<int> delete_calls{0};

    std::string Name() const override { return "fault_injectable"; }
    BackendCapabilities Capabilities() const override { return {}; }

    StatusOr<std::vector<bool>> BatchExists(
        std::span<const BlockKey> keys, const IoContext&) override {
        if (fail_all.load()) return Status::IoError("injected failure");
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<bool> out;
        out.reserve(keys.size());
        for (const auto& k : keys) out.push_back(store_.count(k) > 0);
        return out;
    }

    Status Get(const BlockKey& key, BufferHandle dst, std::size_t* out_len,
               const IoContext&) override {
        if (fail_all.load()) return Status::IoError("injected get failure");
        if (corrupt_next_get.exchange(false)) {
            return Status::Corrupted("injected L3 CRC corruption");
        }
        std::lock_guard<std::mutex> lk(mu_);
        auto it = store_.find(key);
        if (it == store_.end()) return Status::NotFound("miss");
        if (out_len) *out_len = it->second.size();
        if (dst.size() < it->second.size()) return Status::ResourceExhausted("dst too small");
        std::memcpy(dst.data(), it->second.data(), it->second.size());
        return Status::Ok();
    }

    Status Put(const BlockKey& key, BufferHandle src, const PutOptions&,
               const IoContext&) override {
        const int delay = put_delay_ms.load();
        if (delay > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(delay));
        }
        if (fail_all.load()) return Status::IoError("injected put failure");
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<std::byte> v(src.size());
        std::memcpy(v.data(), src.data(), src.size());
        store_[key] = std::move(v);
        return Status::Ok();
    }

    Status Delete(const BlockKey& key, const IoContext&) override {
        delete_calls.fetch_add(1);
        std::lock_guard<std::mutex> lk(mu_);
        store_.erase(key);
        return Status::Ok();
    }

private:
    std::mutex mu_;
    std::unordered_map<BlockKey, std::vector<std::byte>, BlockKeyHash> store_;
};

// 1. Backpressure drop-on-full: hot-path Put never blocks when L3 is slow & queue fills.
void TestBackpressureDropOnFull() {
    auto l3 = std::make_shared<FaultInjectableBackend>();
    l3->put_delay_ms.store(30);

    EngineConfig cfg;
    cfg.l1.max_bytes = 8 * 1024 * 1024;
    cfg.write_policy = WritePolicy::kAsyncWriteBehind;
    cfg.pipeline.l3_worker_threads = 1;
    cfg.pipeline.max_pending_l3_items = 4;  // Tight queue to guarantee drop-on-full

    auto eng = KVCacheEngine::Create(cfg, l3).value();

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 40; ++i) {
        BlockKey k = HashStringToBlockKey("drop_k_" + std::to_string(i));
        CHECK(eng->Put(k, MakePayload(*eng, 8192, static_cast<std::uint8_t>(i))).ok());
    }
    auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                          std::chrono::steady_clock::now() - t0)
                          .count();

    // Hot path must remain non-blocking (way below 40 * 30ms = 1200ms).
    CHECK(elapsed_ms < 200);
    CHECK(eng->Stats().write_dropped > 0);
    l3->put_delay_ms.store(0);
    CHECK(eng->Flush(5000).ok());
    std::cout << "[PASS] TestBackpressureDropOnFull\n";
}

// 2. Circuit breaker opens on L3 failures and auto-recovers after reset_ms.
void TestCircuitBreakerHalfOpenRecovery() {
    auto l3 = std::make_shared<FaultInjectableBackend>();
    EngineConfig cfg;
    cfg.l1.max_bytes = 2 * 1024 * 1024;
    cfg.pipeline.circuit_breaker_failure_threshold = 2;
    cfg.pipeline.circuit_breaker_reset_ms = 80;
    cfg.write_policy = WritePolicy::kSyncWriteThrough;

    auto eng = KVCacheEngine::Create(cfg, l3).value();
    BlockKey good = HashStringToBlockKey("cb_good");
    CHECK(eng->Put(good, MakePayload(*eng, 4096, 77)).ok());
    eng->ClearL1();

    // Inject failures -> trip circuit breaker.
    l3->fail_all.store(true);
    CHECK(!eng->Get(HashStringToBlockKey("cb_fail_1")).status.ok());
    CHECK(!eng->Get(HashStringToBlockKey("cb_fail_2")).status.ok());
    CHECK(eng->Stats().l3_circuit_open == true);

    // Wait for half-open reset window and restore backend.
    l3->fail_all.store(false);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    auto r = eng->Get(good);
    CHECK(r.status.ok() && r.source_tier == Tier::kL3Backend);
    CHECK(CheckPayload(r.buffer, 4096, 77));
    CHECK(eng->Stats().l3_circuit_open == false);
    std::cout << "[PASS] TestCircuitBreakerHalfOpenRecovery\n";
}

// 3. L3 CRC corruption triggers self-healing delete and clean cache miss.
void TestL3CorruptionSelfHeal() {
    auto l3 = std::make_shared<FaultInjectableBackend>();
    EngineConfig cfg;
    cfg.l1.max_bytes = 2 * 1024 * 1024;
    cfg.write_policy = WritePolicy::kSyncWriteThrough;

    auto eng = KVCacheEngine::Create(cfg, l3).value();
    BlockKey k = HashStringToBlockKey("l3_corrupt");
    CHECK(eng->Put(k, MakePayload(*eng, 4096, 55)).ok());
    eng->ClearL1();

    l3->corrupt_next_get.store(true);
    auto r = eng->Get(k);
    CHECK(r.status.IsNotFound());
    CHECK(eng->Stats().crc_mismatches == 1);
    CHECK(l3->delete_calls.load() == 1);
    std::cout << "[PASS] TestL3CorruptionSelfHeal\n";
}

// 4. PrefetchAsync warms L1 from L3/L2 asynchronously.
void TestPrefetchAsyncPipeline() {
    auto l3 = CreateMemoryBackend(8 * 1024 * 1024);
    EngineConfig cfg;
    cfg.l1.max_bytes = 4 * 1024 * 1024;
    cfg.write_policy = WritePolicy::kSyncWriteThrough;

    auto eng = KVCacheEngine::Create(cfg, l3).value();
    std::vector<BlockKey> keys;
    for (int i = 0; i < 12; ++i) {
        BlockKey k = HashStringToBlockKey("pf_" + std::to_string(i));
        keys.push_back(k);
        CHECK(eng->Put(k, MakePayload(*eng, 16 * 1024, static_cast<std::uint8_t>(i + 3))).ok());
    }

    eng->ClearL1();
    auto fut = eng->PrefetchAsync(keys);
    CHECK(fut.get().ok());

    // All prefetched keys should now hit L1 DRAM directly!
    for (int i = 0; i < 12; ++i) {
        auto r = eng->Get(keys[i]);
        CHECK(r.status.ok() && r.source_tier == Tier::kL1Memory);
        CHECK(CheckPayload(r.buffer, 16 * 1024, static_cast<std::uint8_t>(i + 3)));
    }
    std::cout << "[PASS] TestPrefetchAsyncPipeline\n";
}

// 5. Boundary & edge cases (0-byte alloc, oversized L3 read dynamic resize, idempotent Shutdown).
void TestBoundaryAndDynamicResize() {
    auto l3 = CreateMemoryBackend(16 * 1024 * 1024);
    EngineConfig cfg;
    cfg.l1.max_bytes = 8 * 1024 * 1024;
    cfg.write_policy = WritePolicy::kSyncWriteThrough;

    auto eng = KVCacheEngine::Create(cfg, l3).value();

    CHECK(!eng->AllocateBuffer(0).ok());
    CHECK(!eng->Put(HashStringToBlockKey("empty"), BufferHandle{}).ok());

    // Put a 2.5 MiB block (> 1 MiB initial L3 read buffer) -> verify dynamic resize on Get.
    const std::size_t big_sz = 2560 * 1024;
    BlockKey big_key = HashStringToBlockKey("big_block_2_5m");
    CHECK(eng->Put(big_key, MakePayload(*eng, big_sz, 19)).ok());
    eng->ClearL1();

    auto r = eng->Get(big_key);
    CHECK(r.status.ok() && r.source_tier == Tier::kL3Backend);
    CHECK(CheckPayload(r.buffer, big_sz, 19));

    // Repeated Shutdown must be idempotent.
    CHECK(eng->Shutdown().ok());
    CHECK(eng->Shutdown().ok());
    std::cout << "[PASS] TestBoundaryAndDynamicResize\n";
}

// 6. High-concurrency multi-thread stress test (TSan target).
void TestHighConcurrencyStress() {
    TempDir dir("stress");
    FStoreBlobConfig fcfg;
    fcfg.local_sim_dir = (dir.path / "fstore").string();
    fcfg.pack_chunk_bytes = 512 * 1024;
    auto l3 = CreateFStoreBlobBackend(fcfg).value();

    EngineConfig cfg;
    cfg.l1.max_bytes = 2 * 1024 * 1024;
    cfg.l1.num_shards = 16;
    cfg.l2.engine = NvmeEngineType::kLogSegment;
    cfg.l2.dir_path = (dir.path / "nvme").string();
    cfg.l2.segment_bytes = 512 * 1024;
    cfg.l2.max_bytes = 2 * 1024 * 1024;
    cfg.write_policy = WritePolicy::kAsyncWriteBehind;

    auto eng = KVCacheEngine::Create(cfg, l3).value();

    constexpr int kNumKeys = 64;
    std::vector<BlockKey> keys;
    keys.reserve(kNumKeys);
    for (int i = 0; i < kNumKeys; ++i) {
        keys.push_back(HashStringToBlockKey("stress_k_" + std::to_string(i)));
    }

    std::atomic<bool> failed{false};
    std::vector<std::thread> workers;
    for (int t = 0; t < 8; ++t) {
        workers.emplace_back([&, t] {
            for (int iter = 0; iter < 120; ++iter) {
                const int idx = (t * 13 + iter) % kNumKeys;
                const std::uint8_t tag = static_cast<std::uint8_t>(idx + 1);
                if (iter % 3 == 0) {
                    auto buf = MakePayload(*eng, 16 * 1024, tag);
                    if (!eng->Put(keys[idx], std::move(buf)).ok()) failed.store(true);
                } else if (iter % 3 == 1) {
                    auto r = eng->Get(keys[idx]);
                    if (r.status.ok() && !CheckPayload(r.buffer, 16 * 1024, tag)) {
                        failed.store(true);
                    }
                } else {
                    auto m = eng->MatchPrefix({keys.data(), 8});
                    if (!m.ok()) failed.store(true);
                }
            }
        });
    }
    for (auto& w : workers) w.join();

    CHECK(!failed.load());
    CHECK(eng->Flush(10000).ok());
    CHECK(eng->Shutdown().ok());
    std::cout << "[PASS] TestHighConcurrencyStress\n";
}

}  // namespace

int main() {
    TestBackpressureDropOnFull();
    TestCircuitBreakerHalfOpenRecovery();
    TestL3CorruptionSelfHeal();
    TestPrefetchAsyncPipeline();
    TestBoundaryAndDynamicResize();
    TestHighConcurrencyStress();
    std::cout << "\nAll 6 fault-injection & concurrency test suites PASSED!\n";
    return 0;
}
