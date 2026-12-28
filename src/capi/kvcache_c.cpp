#include "kvcache/kvcache_c.h"
#include "kvcache/kvcache.hpp"

#include <cstring>
#include <memory>
#include <vector>

struct kvcache_engine_t {
    std::unique_ptr<kvcache::KVCacheEngine> engine;
};

namespace {

kvcache::BlockKey KeyFromRaw(const uint8_t raw[32]) {
    kvcache::BlockKey k;
    std::memcpy(k.bytes.data(), raw, 32);
    return k;
}

}  // namespace

extern "C" {

void kvcache_c_default_config(kvcache_c_config_t* out_cfg) {
    if (!out_cfg) return;
    std::memset(out_cfg, 0, sizeof(*out_cfg));
    out_cfg->l1_max_bytes = 256ULL * 1024ULL * 1024ULL;
    out_cfg->l1_num_shards = 64;
    out_cfg->l2_engine_type = 0;
    out_cfg->l2_max_bytes = 1ULL * 1024ULL * 1024ULL * 1024ULL;
    out_cfg->l2_segment_bytes = 64ULL * 1024ULL * 1024ULL;
    out_cfg->write_policy = 0;
}

int kvcache_c_create(const kvcache_c_config_t* cfg, kvcache_engine_t** out_engine) {
    if (!cfg || !out_engine) return static_cast<int>(kvcache::StatusCode::kInvalidArgument);

    kvcache::EngineConfig ec;
    if (cfg->l1_max_bytes > 0) ec.l1.max_bytes = cfg->l1_max_bytes;
    if (cfg->l1_num_shards > 0) ec.l1.num_shards = cfg->l1_num_shards;

    if (cfg->l2_dir_path && cfg->l2_dir_path[0] != '\0' && cfg->l2_engine_type > 0) {
        ec.l2.dir_path = cfg->l2_dir_path;
        ec.l2.engine = (cfg->l2_engine_type == 1)
            ? kvcache::NvmeEngineType::kLogSegment
            : kvcache::NvmeEngineType::kDirFile;
        if (cfg->l2_max_bytes > 0) ec.l2.max_bytes = cfg->l2_max_bytes;
        if (cfg->l2_segment_bytes > 0) ec.l2.segment_bytes = cfg->l2_segment_bytes;
    }

    if (cfg->write_policy == 1) ec.write_policy = kvcache::WritePolicy::kEvictionSpill;
    else if (cfg->write_policy == 2) ec.write_policy = kvcache::WritePolicy::kSyncWriteThrough;
    else ec.write_policy = kvcache::WritePolicy::kAsyncWriteBehind;

    std::vector<std::shared_ptr<kvcache::IStorageBackend>> l3_tiers;
    if (cfg->l3_fstore_sim_dir && cfg->l3_fstore_sim_dir[0] != '\0') {
        kvcache::FStoreBlobConfig fc;
        fc.local_sim_dir = cfg->l3_fstore_sim_dir;
        auto b = kvcache::CreateFStoreBlobBackend(fc);
        if (!b.ok()) return static_cast<int>(b.status().code());
        l3_tiers.push_back(std::move(b).value());
    }
    if (cfg->l3_s3_sim_dir && cfg->l3_s3_sim_dir[0] != '\0') {
        kvcache::ObjectStoreConfig sc;
        sc.local_sim_dir = cfg->l3_s3_sim_dir;
        auto b = kvcache::CreateObjectStoreBackend(sc);
        if (!b.ok()) return static_cast<int>(b.status().code());
        l3_tiers.push_back(std::move(b).value());
    }

    std::shared_ptr<kvcache::IStorageBackend> l3 = nullptr;
    if (l3_tiers.size() == 1) {
        l3 = l3_tiers[0];
    } else if (l3_tiers.size() > 1) {
        l3 = kvcache::CreateCompositeBackend(std::move(l3_tiers));
    }

    auto eng_or = kvcache::KVCacheEngine::Create(ec, std::move(l3));
    if (!eng_or.ok()) {
        return static_cast<int>(eng_or.status().code());
    }

    auto* handle = new kvcache_engine_t();
    handle->engine = std::move(eng_or).value();
    *out_engine = handle;
    return 0;
}

void kvcache_c_destroy(kvcache_engine_t* engine) {
    delete engine;
}

void kvcache_c_compute_prefix_key(
    const char* namespace_id,
    const char* model_id,
    const char* kv_layout_sig,
    uint16_t layer_group_id,
    const uint8_t* parent_key_32,
    const int32_t* token_ids,
    size_t num_tokens,
    uint8_t out_key_32[32]) {
    kvcache::PrefixKeyParams p;
    p.namespace_id = namespace_id ? namespace_id : "";
    p.model_id = model_id ? model_id : "";
    p.kv_layout_sig = kv_layout_sig ? kv_layout_sig : "";
    p.layer_group_id = layer_group_id;
    if (parent_key_32) {
        p.parent_key = KeyFromRaw(parent_key_32);
    }
    if (token_ids && num_tokens > 0) {
        p.token_ids = {token_ids, num_tokens};
    }
    const auto key = kvcache::ComputePrefixBlockKey(p);
    std::memcpy(out_key_32, key.bytes.data(), 32);
}

int kvcache_c_put(
    kvcache_engine_t* engine,
    const uint8_t key_32[32],
    const void* data,
    size_t len) {
    if (!engine || !key_32 || !data || len == 0) {
        return static_cast<int>(kvcache::StatusCode::kInvalidArgument);
    }
    auto buf_or = engine->engine->AllocateBuffer(len);
    if (!buf_or.ok()) return static_cast<int>(buf_or.status().code());
    auto buf = std::move(buf_or).value();
    std::memcpy(buf.data(), data, len);
    const auto s = engine->engine->Put(KeyFromRaw(key_32), std::move(buf));
    return static_cast<int>(s.code());
}

int kvcache_c_get(
    kvcache_engine_t* engine,
    const uint8_t key_32[32],
    void* dst_buf,
    size_t* in_out_len,
    int* out_tier) {
    if (!engine || !key_32 || !dst_buf || !in_out_len) {
        return static_cast<int>(kvcache::StatusCode::kInvalidArgument);
    }
    auto res = engine->engine->Get(KeyFromRaw(key_32));
    if (!res.status.ok()) {
        if (out_tier) *out_tier = 0;
        return static_cast<int>(res.status.code());
    }
    if (out_tier) *out_tier = static_cast<int>(res.source_tier);
    if (*in_out_len < res.buffer.size()) {
        *in_out_len = res.buffer.size();
        return static_cast<int>(kvcache::StatusCode::kResourceExhausted);
    }
    std::memcpy(dst_buf, res.buffer.data(), res.buffer.size());
    *in_out_len = res.buffer.size();
    return 0;
}

int kvcache_c_match_prefix(
    kvcache_engine_t* engine,
    const uint8_t* keys_32,
    size_t num_keys,
    size_t* out_matched_blocks) {
    if (!engine || !out_matched_blocks) {
        return static_cast<int>(kvcache::StatusCode::kInvalidArgument);
    }
    std::vector<kvcache::BlockKey> keys;
    keys.reserve(num_keys);
    for (size_t i = 0; i < num_keys; ++i) {
        keys.push_back(KeyFromRaw(keys_32 + i * 32));
    }
    auto r = engine->engine->MatchPrefix(keys);
    if (!r.ok()) return static_cast<int>(r.status().code());
    *out_matched_blocks = r.value().matched_blocks;
    return 0;
}

int kvcache_c_flush(kvcache_engine_t* engine, uint32_t timeout_ms) {
    if (!engine) return static_cast<int>(kvcache::StatusCode::kInvalidArgument);
    return static_cast<int>(engine->engine->Flush(timeout_ms).code());
}

void kvcache_c_get_stats(kvcache_engine_t* engine, kvcache_c_stats_t* out_stats) {
    if (!engine || !out_stats) return;
    const auto s = engine->engine->Stats();
    out_stats->l1_hits = s.l1_hits;
    out_stats->l2_hits = s.l2_hits;
    out_stats->l3_hits = s.l3_hits;
    out_stats->misses = s.misses;
    out_stats->l1_used_bytes = s.l1_used_bytes;
    out_stats->l2_used_bytes = s.l2_used_bytes;
    out_stats->write_dropped = s.write_dropped;
    out_stats->crc_mismatches = s.crc_mismatches;
}

}  // extern "C"
