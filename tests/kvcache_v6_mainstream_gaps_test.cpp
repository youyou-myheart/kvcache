#include "kvcache/client.hpp"
#include "kvcache/codec.hpp"
#include "kvcache/distributed.hpp"
#include "kvcache/kvcache.hpp"
#include "kvcache/kvcache_c.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace kvcache;

namespace {

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__ << ": "       \
                      << #cond << std::endl;                                             \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

std::filesystem::path MakeTempDir(const std::string& tag) {
    auto p = std::filesystem::temp_directory_path() /
             ("kvcache_v6_" + tag + "_" + std::to_string(::getpid()));
    std::error_code ec;
    std::filesystem::remove_all(p, ec);
    std::filesystem::create_directories(p, ec);
    return p;
}

double CosineSimilarity(std::span<const float> a, std::span<const float> b) {
    CHECK(a.size() == b.size());
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

// Reference absolute RoPE rotation at `start_pos` for testing ShiftKeyChunkFp32 exactness.
void ApplyAbsoluteRopeFp32(std::span<float> tensor,
                           std::uint32_t num_tokens,
                           std::uint32_t num_heads,
                           std::uint32_t head_dim,
                           std::int64_t start_pos,
                           float rope_theta,
                           bool neox_style) {
    const std::uint32_t half = head_dim / 2;
    for (std::uint32_t t = 0; t < num_tokens; ++t) {
        const double pos = static_cast<double>(start_pos + static_cast<std::int64_t>(t));
        for (std::uint32_t h = 0; h < num_heads; ++h) {
            float* ptr = tensor.data() + (static_cast<std::size_t>(t) * num_heads + h) * head_dim;
            for (std::uint32_t i = 0; i < half; ++i) {
                const double inv_freq = std::pow(
                    static_cast<double>(rope_theta),
                    -2.0 * static_cast<double>(i) / static_cast<double>(head_dim));
                const float c = static_cast<float>(std::cos(pos * inv_freq));
                const float s = static_cast<float>(std::sin(pos * inv_freq));
                if (neox_style) {
                    const float x0 = ptr[i];
                    const float x1 = ptr[i + half];
                    ptr[i] = x0 * c - x1 * s;
                    ptr[i + half] = x0 * s + x1 * c;
                } else {
                    const float x0 = ptr[2 * i];
                    const float x1 = ptr[2 * i + 1];
                    ptr[2 * i] = x0 * c - x1 * s;
                    ptr[2 * i + 1] = x0 * s + x1 * c;
                }
            }
        }
    }
}

// 1. 4KiB Direct I/O (O_DIRECT / F_NOCACHE) + Batched Multi-Stripe L2 + Crash Recovery
void TestL2DirectIoAlignedBatchAndCrashRecovery() {
    auto root = MakeTempDir("direct_io");
    const std::string d0 = (root / "nvme0").string();
    const std::string d1 = (root / "nvme1").string();

    // Odd / unaligned payload sizes must be transparently padded to 4KiB sector boundaries
    // on disk and restored down to the exact byte length!
    const std::vector<std::size_t> sizes = {173, 1024, 4032, 4097, 19321, 65536};
    std::vector<std::string> keys;
    std::vector<std::string> expected;
    for (std::size_t i = 0; i < 24; ++i) {
        const std::size_t sz = sizes[i % sizes.size()];
        keys.push_back("dio_blk_" + std::to_string(i));
        std::string payload(sz, static_cast<char>('A' + (i % 26)));
        payload.front() = static_cast<char>('0' + (i % 10));
        payload.back() = static_cast<char>('z' - (i % 10));
        expected.push_back(std::move(payload));
    }

    {
        const std::string dsl =
            "memory=4MiB;disks=" + d0 + "," + d1 +
            ";disk_quota=16MiB;direct_io=true;write_policy=sync";
        auto cli = Client::Open(dsl).value();
        CHECK(cli->Resources().l2_direct_io);
        CHECK(cli->Stats().l2_direct_io_active);

        std::vector<std::pair<std::string_view, std::string_view>> kvs;
        for (std::size_t i = 0; i < keys.size(); ++i) {
            kvs.emplace_back(keys[i], expected[i]);
        }
        CHECK(cli->BatchPutStr(kvs).ok());

        // Verify on-disk segment files are exact multiples of 4096 bytes!
        bool saw_nonempty_seg = false;
        for (const auto& dir : {d0, d1}) {
            for (const auto& ent : std::filesystem::directory_iterator(dir)) {
                if (ent.path().extension() == ".kvseg") {
                    const auto fsz = std::filesystem::file_size(ent.path());
                    CHECK((fsz % 4096) == 0);
                    if (fsz > 0) saw_nonempty_seg = true;
                }
            }
        }
        CHECK(saw_nonempty_seg);

        // Evict all from L1 and test batched L2 read (io_uring on Linux / F_NOCACHE on macOS).
        for (const auto& k : keys) cli->EvictL1(k);
        std::vector<std::string_view> sv_keys;
        for (const auto& k : keys) sv_keys.push_back(k);
        auto got = cli->BatchGetStr(sv_keys);
        CHECK(got.size() == keys.size());
        for (std::size_t i = 0; i < keys.size(); ++i) {
            CHECK(got[i].ok());
            CHECK(got[i].value() == expected[i]);
        }
        CHECK(cli->Stats().l2_hits == keys.size());
    }

    // Reopen fresh instance on same directories -> verify 4KiB-aligned Recover()!
    {
        const std::string dsl =
            "memory=4MiB;disks=" + d0 + "," + d1 +
            ";disk_quota=16MiB;direct_io=true";
        auto reopened = Client::Open(dsl).value();
        for (std::size_t i = 0; i < keys.size(); ++i) {
            Tier tier = Tier::kNone;
            auto v = reopened->GetStr(keys[i], &tier);
            CHECK(v.ok());
            CHECK(tier == Tier::kL2Nvme);
            CHECK(v.value() == expected[i]);
        }
    }

    std::error_code ec;
    std::filesystem::remove_all(root, ec);
    std::cout << "[PASS] TestL2DirectIoAlignedBatchAndCrashRecovery\n";
}

// 2. OCP FP8 (E4M3) & KIVI 2D Per-Channel Key / Per-Token Value Asymmetric INT4
void TestFp8E4M3AndKivi2dAsymInt4OutlierFidelity() {
    auto root = MakeTempDir("codecs");
    std::mt19937 rng(20261230);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    // Build realistic 64-token x 128-dim Key matrix with extreme channel outliers
    // on channels {3, 19, 64, 111} (simulating LLM massive attention sink channels).
    constexpr std::uint32_t kTokens = 64;
    constexpr std::uint32_t kDim = 128;
    std::vector<float> key_mat(kTokens * kDim);
    std::vector<float> val_mat(kTokens * kDim);
    for (std::uint32_t t = 0; t < kTokens; ++t) {
        for (std::uint32_t c = 0; c < kDim; ++c) {
            float kv = norm(rng) * 0.4f;
            if (c == 3 || c == 19 || c == 64 || c == 111) {
                kv = 85.0f + norm(rng) * 8.0f;  // 200x outlier channel!
            }
            key_mat[t * kDim + c] = kv;
            val_mat[t * kDim + c] = norm(rng) * (0.5f + 0.02f * static_cast<float>(t));
        }
    }

    // 2a. KIVI 2D Per-Channel Key INT4 vs Per-Token Value INT4
    auto k_enc = KvCodec::QuantizeKivi2dInt4Fp32(key_mat, kTokens, kDim, /*is_key_per_channel=*/true, 32).value();
    auto k_dec = KvCodec::DequantizeKivi2dInt4Fp32(k_enc).value();
    const double k_ratio = static_cast<double>(key_mat.size() * sizeof(float)) / static_cast<double>(k_enc.size());
    const double k_cos = CosineSimilarity(key_mat, k_dec);
    CHECK(k_ratio > 5.0);
    CHECK(k_cos > 0.999);

    auto v_enc = KvCodec::QuantizeKivi2dInt4Fp32(val_mat, kTokens, kDim, /*is_key_per_channel=*/false, 32).value();
    auto v_dec = KvCodec::DequantizeKivi2dInt4Fp32(v_enc).value();
    const double v_cos = CosineSimilarity(val_mat, v_dec);
    CHECK(v_cos > 0.995);

    // 2b. End-to-end Client L2/L3 compression with `fp8` and `int4`
    std::span<const std::byte> raw_bytes(
        reinterpret_cast<const std::byte*>(val_mat.data()), val_mat.size() * sizeof(float));

    for (const std::string mode : {"fp8", "int4"}) {
        const std::string nvme = (root / ("nvme_" + mode)).string();
        auto cli = Client::Open(
            "memory=2MiB;disks=" + nvme + ";disk_quota=8MiB;compression=" + mode + ";write_policy=sync").value();
        CHECK(cli->Put("tensor_0", raw_bytes).ok());
        CHECK(cli->Stats().compressed_bytes_saved > raw_bytes.size() / 2);

        cli->EvictL1("tensor_0");
        Tier tier = Tier::kNone;
        auto got = cli->Get("tensor_0", &tier).value();
        CHECK(tier == Tier::kL2Nvme);
        CHECK(got.size() == raw_bytes.size());

        std::span<const float> restored_f(
            reinterpret_cast<const float*>(got.data()), val_mat.size());
        const double cos_sim = CosineSimilarity(val_mat, restored_f);
        if (mode == "fp8") {
            CHECK(cos_sim > 0.9985);
        } else {
            CHECK(cos_sim > 0.994);
        }
    }

    std::error_code ec;
    std::filesystem::remove_all(root, ec);
    std::cout << "[PASS] TestFp8E4M3AndKivi2dAsymInt4OutlierFidelity (KIVI Key cos=" << k_cos
              << ", ratio=" << k_ratio << "x)\n";
}

// 3. Position-Independent RAG Chunk Reuse ([A, B, C] -> [C, A, B]) & Exact RoPE Delta Rotation
void TestPositionIndependentRagChunkAndExactRopeDeltaShift() {
    auto cli = Client::Open("memory=8MiB;remote=memory://16MiB;write_policy=sync").value();

    const std::vector<std::int32_t> doc_a = {101, 102, 103, 104, 105, 106, 107, 108};
    const std::vector<std::int32_t> doc_b = {201, 202, 203, 204, 205, 206, 207, 208};
    const std::vector<std::int32_t> doc_c = {301, 302, 303, 304, 305, 306, 307, 308};

    // Pre-encode Doc A, Doc B, Doc C at local chunk position 0..7 and store as position-decoupled chunks.
    constexpr std::uint32_t kToks = 8;
    constexpr std::uint32_t kHeads = 4;
    constexpr std::uint32_t kHeadDim = 64;
    const std::size_t elems = kToks * kHeads * kHeadDim;

    auto make_raw_k = [&](float seed) {
        std::vector<float> k(elems);
        for (std::size_t i = 0; i < elems; ++i) {
            k[i] = std::cos(seed + static_cast<float>(i) * 0.03f);
        }
        return k;
    };

    const auto raw_a = make_raw_k(1.0f);
    const auto raw_b = make_raw_k(2.0f);
    const auto raw_c = make_raw_k(3.0f);

    auto store_at_pos0 = [&](const std::vector<std::int32_t>& toks, const std::vector<float>& raw) {
        auto pos0 = raw;
        ApplyAbsoluteRopeFp32(pos0, kToks, kHeads, kHeadDim, /*start_pos=*/0, 10000.0f, true);
        std::span<const std::byte> sp(reinterpret_cast<const std::byte*>(pos0.data()),
                                      pos0.size() * sizeof(float));
        CHECK(cli->PutRagChunk("rag-prod", "qwen2.5-72b", "fp32-h4-d64", toks, sp).ok());
    };
    store_at_pos0(doc_a, raw_a);
    store_at_pos0(doc_b, raw_b);
    store_at_pos0(doc_c, raw_c);

    // Query arrives with REORDERED RAG context: [System(16 toks), Doc C (pos 16), Doc A (pos 24), Doc B (pos 32)]!
    const std::vector<std::span<const std::int32_t>> reordered_query = {doc_c, doc_a, doc_b};
    auto hits = cli->BatchGetRagChunks("rag-prod", "qwen2.5-72b", "fp32-h4-d64", reordered_query);
    CHECK(hits.size() == 3);
    for (const auto& h : hits) CHECK(h.ok());

    const std::vector<const std::vector<float>*> expected_raws = {&raw_c, &raw_a, &raw_b};
    const std::vector<std::int64_t> target_positions = {16, 24, 32};

    for (std::size_t idx = 0; idx < 3; ++idx) {
        std::vector<float> shifted(elems);
        std::memcpy(shifted.data(), hits[idx].value().data(), elems * sizeof(float));
        CHECK(RopePositionConverter::ShiftKeyChunkFp32(
                  shifted, kToks, kHeads, kHeadDim,
                  /*cached_start_pos=*/0,
                  /*target_start_pos=*/target_positions[idx],
                  10000.0f, /*neox_half_split_style=*/true)
                  .ok());

        // Compare against ground-truth Key encoded directly at `target_positions[idx]`!
        auto ground_truth = *expected_raws[idx];
        ApplyAbsoluteRopeFp32(ground_truth, kToks, kHeads, kHeadDim,
                              target_positions[idx], 10000.0f, true);

        float max_err = 0.0f;
        for (std::size_t i = 0; i < elems; ++i) {
            max_err = std::max(max_err, std::fabs(shifted[i] - ground_truth[i]));
        }
        CHECK(max_err < 1e-4f);
    }

    std::cout << "[PASS] TestPositionIndependentRagChunkAndExactRopeDeltaShift\n";
}

// 4. Hybrid Mamba/Linear-Attention + Sliding-Window Attention (SWA) Checkpoint Restore & Fallback
void TestHybridMambaSwaWindowedCheckpointAndFallback() {
    auto cli = Client::Open("memory=8MiB").value();

    // 16-block prompt, SWA window = 4 blocks.
    std::vector<std::string> pkeys;
    for (int i = 0; i < 16; ++i) pkeys.push_back("hybrid_seq_blk_" + std::to_string(i));

    // Commit checkpoint at step 8 (window blocks 4..7 + Mamba state@8)
    {
        std::vector<std::pair<std::string_view, std::string_view>> win8;
        std::vector<std::string> vals8;
        for (int b = 4; b < 8; ++b) vals8.push_back("kv_payload_step_" + std::to_string(b));
        for (int b = 4; b < 8; ++b) win8.emplace_back(pkeys[b], vals8[b - 4]);
        CHECK(cli->PutHybridCheckpointStr(pkeys[7], "MAMBA_SSM_STATE_AT_BLK_8", win8).ok());
    }

    // Commit checkpoint at step 16 (window blocks 12..15 + Mamba state@16); early blocks 0..3 & 8..11
    // were NEVER stored (or already evicted by SWA memory manager!).
    {
        std::vector<std::pair<std::string_view, std::string_view>> win16;
        std::vector<std::string> vals16;
        for (int b = 12; b < 16; ++b) vals16.push_back("kv_payload_step_" + std::to_string(b));
        for (int b = 12; b < 16; ++b) win16.emplace_back(pkeys[b], vals16[b - 12]);
        CHECK(cli->PutHybridCheckpointStr(pkeys[15], "MAMBA_SSM_STATE_AT_BLK_16", win16).ok());
    }

    std::vector<std::string_view> query_keys;
    for (const auto& k : pkeys) query_keys.push_back(k);
    query_keys.push_back("hybrid_seq_blk_16_new");
    query_keys.push_back("hybrid_seq_blk_17_new");

    // Standard contiguous MatchPrefix sees 0 hits because block 0 was evicted by SWA!
    CHECK(cli->MatchPrefix(query_keys) == 0);

    // Hybrid SWA restore (swa_window_blocks = 4) jumps straight to block 16!
    auto r16 = cli->RestoreHybridCheckpointStr(query_keys, /*swa_window_blocks=*/4).value();
    CHECK(r16.matched_prefix_blocks == 16);
    CHECK(r16.window_start_block == 12);
    CHECK(r16.recurrent_state == "MAMBA_SSM_STATE_AT_BLK_16");
    CHECK(r16.window_kv_blocks.size() == 4);
    CHECK(r16.window_kv_blocks[0] == "kv_payload_step_12");
    CHECK(r16.window_kv_blocks[3] == "kv_payload_step_15");

    // Evict block 14 (breaking step 16's SWA window) -> must automatically fall back to step 8!
    cli->EvictL1(pkeys[14]);
    auto r8 = cli->RestoreHybridCheckpointStr(query_keys, /*swa_window_blocks=*/4).value();
    CHECK(r8.matched_prefix_blocks == 8);
    CHECK(r8.window_start_block == 4);
    CHECK(r8.recurrent_state == "MAMBA_SSM_STATE_AT_BLK_8");
    CHECK(r8.window_kv_blocks.size() == 4);
    CHECK(r8.window_kv_blocks[0] == "kv_payload_step_4");

    std::cout << "[PASS] TestHybridMambaSwaWindowedCheckpointAndFallback\n";
}

// 5. Non-Blocking Async BatchGet Pool (C++ Future & C ABI Async Paged Tensor Scatter)
void TestNonBlockingAsyncBatchGetAndCapiAsyncFuture() {
    auto root = MakeTempDir("async_pool");
    const std::string nvme = (root / "nvme").string();

    // 5a. C++ Client::BatchGetAsyncStr across L2 NVMe
    {
        auto cli = Client::Open(
            "memory=4MiB;disks=" + nvme + ";disk_quota=8MiB;write_policy=sync").value();
        std::vector<std::string> keys;
        for (int i = 0; i < 16; ++i) {
            keys.push_back("async_k_" + std::to_string(i));
            CHECK(cli->PutStr(keys.back(), "async_val_" + std::to_string(i)).ok());
            cli->EvictL1(keys.back());
        }
        auto fut = cli->BatchGetAsyncStr(keys);
        auto res = fut.get();
        CHECK(res.size() == 16);
        for (int i = 0; i < 16; ++i) {
            CHECK(res[i].ok());
            CHECK(res[i].value() == "async_val_" + std::to_string(i));
        }
        CHECK(cli->Stats().async_batch_gets >= 1);
    }

    // 5b. C ABI kvcache_c_load_paged_tensors_async
    {
        kvcache_engine_t* eng = nullptr;
        CHECK(kvcache_c_open("memory=8MiB", &eng) == 0);

        constexpr size_t kBlocks = 8;
        constexpr size_t kPageBytes = 512;
        std::vector<uint8_t> packed_keys(kBlocks * 32);
        std::vector<uint8_t> src_k(kBlocks * kPageBytes);
        std::vector<uint8_t> src_v(kBlocks * kPageBytes);
        std::vector<int32_t> src_bids = {7, 5, 3, 1, 6, 4, 2, 0};

        for (size_t i = 0; i < kBlocks; ++i) {
            int32_t tok = static_cast<int32_t>(1000 + i);
            kvcache_c_compute_prefix_key(
                "ns-async", "llama3", "bf16", 0, nullptr, &tok, 1, packed_keys.data() + i * 32);
            std::memset(src_k.data() + static_cast<size_t>(src_bids[i]) * kPageBytes,
                        static_cast<int>(0x20 + i), kPageBytes);
            std::memset(src_v.data() + static_cast<size_t>(src_bids[i]) * kPageBytes,
                        static_cast<int>(0x80 + i), kPageBytes);
        }

        CHECK(kvcache_c_save_paged_tensors(
                  eng, packed_keys.data(), kBlocks,
                  src_k.data(), src_v.data(), src_bids.data(), kPageBytes, kPageBytes) == 0);

        std::vector<uint8_t> dst_k(kBlocks * kPageBytes, 0);
        std::vector<uint8_t> dst_v(kBlocks * kPageBytes, 0);
        std::vector<int32_t> dst_bids = {0, 1, 2, 3, 4, 5, 6, 7};

        kvcache_async_req_t* req = nullptr;
        CHECK(kvcache_c_load_paged_tensors_async(
                  eng, packed_keys.data(), kBlocks,
                  dst_k.data(), dst_v.data(), dst_bids.data(), kPageBytes, kPageBytes, &req) == 0);
        CHECK(req != nullptr);

        size_t hits = 0;
        CHECK(kvcache_c_async_wait(req, 5000, &hits) == 0);
        CHECK(hits == kBlocks);
        CHECK(kvcache_c_async_is_ready(req) == 1);
        kvcache_c_async_destroy(req);

        for (size_t i = 0; i < kBlocks; ++i) {
            CHECK(std::memcmp(dst_k.data() + i * kPageBytes,
                              src_k.data() + static_cast<size_t>(src_bids[i]) * kPageBytes,
                              kPageBytes) == 0);
            CHECK(std::memcmp(dst_v.data() + i * kPageBytes,
                              src_v.data() + static_cast<size_t>(src_bids[i]) * kPageBytes,
                              kPageBytes) == 0);
        }
        kvcache_c_destroy(eng);
    }

    std::error_code ec;
    std::filesystem::remove_all(root, ec);
    std::cout << "[PASS] TestNonBlockingAsyncBatchGetAndCapiAsyncFuture\n";
}

// 6. kvcache_master Peer-to-Peer Anti-Entropy (FULL Bootstrap + DELTA Journal + Zero-Echo Convergence)
void TestMasterPeerAntiEntropyFullAndDeltaSyncConvergence() {
    DirectoryServerConfig cfg_a;
    cfg_a.bind_host = "127.0.0.1";
    cfg_a.bind_port = 0;
    cfg_a.default_lease_ttl_ms = 30000;
    cfg_a.peer_sync_interval_ms = 0;  // Deterministic step-by-step verification
    auto master_a = ClusterDirectoryServer::Start(cfg_a).value();

    // Clients write ONLY to Master A while Master B is completely offline!
    auto dir_a = CreateHttpClusterDirectory(master_a->Endpoint()).value();
    CHECK(dir_a->SendHeartbeat({"gpu-node-1", "127.0.0.1:21001", 0.15}, 30000).ok());

    const BlockKey k0 = HashStringToBlockKey("ae_blk_0");
    const BlockKey k1 = HashStringToBlockKey("ae_blk_1");
    const BlockKey seg_head = HashStringToBlockKey("ae_seg_head");
    const BlockKey seg_tail = HashStringToBlockKey("ae_seg_tail");

    std::vector<BlockRegistration> init_regs = {
        {k0, {"gpu-node-1", "127.0.0.1:21001", Tier::kL1Memory, 0x1000, 0x11, 4096, 0}},
        {k1, {"gpu-node-1", "127.0.0.1:21001", Tier::kL1Memory, 0x2000, 0x11, 4096, 0}},
    };
    CHECK(dir_a->BatchRegisterBlocks(init_regs, 30000).ok());

    PrefixSegmentRegistration sreg;
    sreg.head_key = seg_head;
    sreg.tail_key = seg_tail;
    sreg.block_count = 16;
    sreg.stride_bytes = 4096;
    sreg.base_loc = {"gpu-node-1", "127.0.0.1:21001", Tier::kL1Memory, 0x80000, 0x22, 4096, 0};
    CHECK(dir_a->RegisterPrefixSegment(sreg, 30000).ok());
    CHECK(master_a->MutationSeq() >= 4);

    // Boot cold Master B pointing at Master A -> first SyncFromPeersOnce pulls FULL snapshot!
    DirectoryServerConfig cfg_b;
    cfg_b.bind_host = "127.0.0.1";
    cfg_b.bind_port = 0;
    cfg_b.default_lease_ttl_ms = 30000;
    cfg_b.peer_endpoints = {master_a->Endpoint()};
    cfg_b.peer_sync_interval_ms = 0;
    auto master_b = ClusterDirectoryServer::Start(cfg_b).value();
    auto dir_b = CreateHttpClusterDirectory(master_b->Endpoint()).value();

    // Before sync, Master B is empty.
    CHECK(dir_b->Lookup(k0).value().empty());

    // Pull 1 (FULL snapshot): Master B must converge to Master A with zero echo mutations!
    CHECK(master_b->SyncFromPeersOnce().ok());
    CHECK(master_b->MutationSeq() == 0);  // Anti-echo: peer syncs do not re-journal locally!
    CHECK(dir_b->Lookup(k0).value().size() == 1);
    CHECK(dir_b->Lookup(k1).value().size() == 1);
    CHECK(dir_b->LookupPrefixSegment(seg_head, seg_tail, 16).value().size() == 1);

    const std::vector<BlockKey> route_prefix = {k0, k1};
    auto route_b = dir_b->RoutePrefix(route_prefix).value();
    CHECK(route_b.node_id == "gpu-node-1");
    CHECK(route_b.estimated_prefix_hits == 2);

    // Mutate Master A ONLY: add k2 and unregister k0 -> Pull 2 uses incremental DELTA journal!
    const BlockKey k2 = HashStringToBlockKey("ae_blk_2");
    CHECK(dir_a->RegisterBlock(
              k2, {"gpu-node-1", "127.0.0.1:21001", Tier::kL1Memory, 0x3000, 0x11, 4096, 0}, 30000)
              .ok());
    CHECK(dir_a->UnregisterBlock(k0, "gpu-node-1").ok());

    CHECK(master_b->SyncFromPeersOnce().ok());
    CHECK(dir_b->Lookup(k0).value().empty());
    CHECK(dir_b->Lookup(k2).value().size() == 1);

    // Pull 3 with no new writes -> NOOP fast-path!
    CHECK(master_b->SyncFromPeersOnce().ok());
    CHECK(master_b->MutationSeq() == 0);

    master_b->Stop();
    master_a->Stop();
    std::cout << "[PASS] TestMasterPeerAntiEntropyFullAndDeltaSyncConvergence\n";
}

// 7. FStore FMeta KV Leader Election, Split-Brain Lease Fencing, 307 Redirect & Zero-IP Failover
void TestFStoreKvLeaderElectionSplitBrainFencingAndZeroIpClientFailover() {
    auto root = MakeTempDir("fstore_kv_election");
    const std::string coord_uri = "fstore-kv://" + root.string();

    DirectoryServerConfig cfg1;
    cfg1.bind_host = "127.0.0.1";
    cfg1.bind_port = 0;
    cfg1.master_id = "master-node-1";
    cfg1.coordinator_uri = coord_uri;
    cfg1.leader_lease_ttl_ms = 320;
    auto m1 = ClusterDirectoryServer::Start(cfg1).value();
    CHECK(m1->IsLeader());
    CHECK(m1->CurrentTerm() == 1);

    DirectoryServerConfig cfg2;
    cfg2.bind_host = "127.0.0.1";
    cfg2.bind_port = 0;
    cfg2.master_id = "master-node-2";
    cfg2.coordinator_uri = coord_uri;
    cfg2.leader_lease_ttl_ms = 320;
    auto m2 = ClusterDirectoryServer::Start(cfg2).value();
    CHECK(!m2->IsLeader());
    CHECK(m2->CurrentLeaderEndpoint() == m1->Endpoint());

    // Inference clients connect ONLY via `fstore-kv://...` (zero hardcoded master IPs!).
    auto prefill = Client::Open(
        "memory=8MiB;node_id=fkv-prefill;transport=rdma;master=" + coord_uri).value();
    auto decode = Client::Open(
        "memory=8MiB;node_id=fkv-decode;transport=rdma;master=" + coord_uri).value();

    for (int i = 0; i < 8; ++i) {
        CHECK(prefill->PutStr("fkv_blk_" + std::to_string(i),
                              "fstore_kv_payload_" + std::to_string(i)).ok());
    }
    // Let standby m2 pull delta journal automatically from elected leader m1!
    CHECK(m2->TickCoordinatorOnce().ok());

    // Simulate ungraceful network partition / freeze on Leader m1 (no polite StepDown!):
    m1->SetCoordinatorPaused(true);
    std::this_thread::sleep_for(std::chrono::milliseconds(400));

    // m1's local monotonic lease deadline MUST have expired -> split-brain auto-fenced!
    CHECK(!m1->IsLeader());

    // Standby m2 campaigns and wins Term 2!
    CHECK(m2->TickCoordinatorOnce().ok());
    CHECK(m2->IsLeader());
    CHECK(m2->CurrentTerm() == 2);

    // Stale client configured statically against old m1 endpoint gets fenced; once m1 reconnects
    // to coordinator, m1 demotes cleanly and redirects (`HTTP 307`) transparently to m2!
    m1->SetCoordinatorPaused(false);
    CHECK(m1->TickCoordinatorOnce().ok());
    CHECK(!m1->IsLeader());
    CHECK(m1->CurrentLeaderEndpoint() == m2->Endpoint());

    auto static_m1_dir = CreateHttpClusterDirectory(m1->Endpoint()).value();
    const BlockKey probe_k = HashStringToBlockKey("fkv_blk_0");
    // Follows HTTP 307 Location header from demoted m1 -> new leader m2 in 1 hop!
    CHECK(static_m1_dir->Lookup(probe_k).value().size() == 1);

    // Decode client (using fstore-kv:// auto-discovery) fetches all 8 blocks seamlessly via m2!
    for (int i = 0; i < 8; ++i) {
        Tier tier = Tier::kNone;
        auto got = decode->GetStr("fkv_blk_" + std::to_string(i), &tier);
        CHECK(got.ok());
        CHECK(tier == Tier::kPeerL1);
        CHECK(got.value() == "fstore_kv_payload_" + std::to_string(i));
    }

    prefill.reset();
    decode.reset();
    m2->Stop();
    m1->Stop();
    std::error_code ec;
    std::filesystem::remove_all(root, ec);
    std::cout << "[PASS] TestFStoreKvLeaderElectionSplitBrainFencingAndZeroIpClientFailover\n";
}

// 8. FStore 5-Voter FHA Term Encoding & Live Online Master Shard Scaling (1 Shard -> 2 Shards)
void TestFStoreFhaQuorumTermAndOnlineMasterShardElasticScaling() {
    auto root = MakeTempDir("fstore_fha_scale");
    const std::string fha_uri = "fstore-fha://" + root.string();

    // Start cluster with 1 FHA-managed Master Shard (shard 0, epoch 1).
    DirectoryServerConfig s0_cfg;
    s0_cfg.bind_host = "127.0.0.1";
    s0_cfg.bind_port = 0;
    s0_cfg.master_id = "fha-s0-leader";
    s0_cfg.shard_id = 0;
    s0_cfg.total_shards = 1;
    s0_cfg.coordinator_uri = fha_uri;
    s0_cfg.leader_lease_ttl_ms = 2000;
    auto s0 = ClusterDirectoryServer::Start(s0_cfg).value();
    CHECK(s0->IsLeader());
    CHECK(s0->ConfigEpoch() == 1);
    // FHA encodes `(config_epoch << 32) | slot` into 64-bit fencing term!
    CHECK((s0->CurrentTerm() >> 32) == 1);

    auto client_dir = CreateHttpClusterDirectory(fha_uri).value();
    CHECK(client_dir->NumShards() == 1);

    // Online Scale-Out: boot Shard 1 Master with `shard_id = 1, total_shards = 2`!
    DirectoryServerConfig s1_cfg;
    s1_cfg.bind_host = "127.0.0.1";
    s1_cfg.bind_port = 0;
    s1_cfg.master_id = "fha-s1-leader";
    s1_cfg.shard_id = 1;
    s1_cfg.total_shards = 2;
    s1_cfg.coordinator_uri = fha_uri;
    s1_cfg.leader_lease_ttl_ms = 2000;
    auto s1 = ClusterDirectoryServer::Start(s1_cfg).value();
    CHECK(s1->IsLeader());
    CHECK(s1->ConfigEpoch() == 2);
    CHECK(s0->TickCoordinatorOnce().ok());
    CHECK(s0->ConfigEpoch() == 2);

    // Trigger client epoch discovery (via X-KVCache-Epoch: 2 header / topology refresh) without restart!
    CHECK(client_dir->SendHeartbeat({"scale-gpu-0", "127.0.0.1:29000", 0.1}, 30000).ok());
    CHECK(client_dir->NumShards() == 2);
    // Re-broadcast heartbeat now that both shards are in the client's consistent-hash ring.
    CHECK(client_dir->SendHeartbeat({"scale-gpu-0", "127.0.0.1:29000", 0.1}, 30000).ok());

    std::vector<BlockRegistration> regs;
    std::vector<BlockKey> keys;
    for (int i = 0; i < 64; ++i) {
        BlockRegistration br;
        br.key = HashStringToBlockKey("fha_scaled_blk_" + std::to_string(i));
        br.loc = {"scale-gpu-0", "127.0.0.1:29000", Tier::kL1Memory,
                  0x10000ULL + static_cast<std::uint64_t>(i) * 4096ULL, 0x77, 4096, 0};
        keys.push_back(br.key);
        regs.push_back(std::move(br));
    }
    CHECK(client_dir->BatchRegisterBlocks(regs, 30000).ok());

    // Both Shard 0 and Shard 1 MUST have received partitioned slices of the 64 blocks!
    CHECK(s0->MutationSeq() > 1);
    CHECK(s1->MutationSeq() > 1);

    auto looked = client_dir->BatchLookup(keys).value();
    CHECK(looked.size() == 64);
    for (const auto& vec : looked) {
        CHECK(vec.size() == 1);
        CHECK(vec[0].node_id == "scale-gpu-0");
    }

    s1->Stop();
    s0->Stop();
    std::error_code ec;
    std::filesystem::remove_all(root, ec);
    std::cout << "[PASS] TestFStoreFhaQuorumTermAndOnlineMasterShardElasticScaling\n";
}

}  // namespace

int main() {
    TestL2DirectIoAlignedBatchAndCrashRecovery();
    TestFp8E4M3AndKivi2dAsymInt4OutlierFidelity();
    TestPositionIndependentRagChunkAndExactRopeDeltaShift();
    TestHybridMambaSwaWindowedCheckpointAndFallback();
    TestNonBlockingAsyncBatchGetAndCapiAsyncFuture();
    TestMasterPeerAntiEntropyFullAndDeltaSyncConvergence();
    TestFStoreKvLeaderElectionSplitBrainFencingAndZeroIpClientFailover();
    TestFStoreFhaQuorumTermAndOnlineMasterShardElasticScaling();
    std::cout << "\nALL 8 v0.6 MAINSTREAM & FSTORE-FHA CONSENSUS ACCEPTANCE TESTS PASSED!\n";
    return 0;
}
