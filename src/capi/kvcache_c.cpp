#include "kvcache/kvcache_c.h"
#include "kvcache/client.hpp"
#include "kvcache/codec.hpp"
#include "kvcache/kvcache.hpp"
#include "kvcache/transfer.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <future>
#include <memory>
#include <optional>
#include <vector>

struct kvcache_engine_t {
    std::unique_ptr<kvcache::KVCacheEngine> engine;
    std::unique_ptr<kvcache::Client> client_owner;
    kvcache::PagedTransferEngine transfer_engine{/*use_cuda_stream=*/true};

    kvcache::KVCacheEngine* RawEngine() {
        return client_owner ? &client_owner->Engine() : engine.get();
    }
};

struct kvcache_buffer_t {
    kvcache::BufferHandle handle;
};

struct kvcache_async_req_t {
    kvcache_engine_t* owner = nullptr;
    std::future<std::vector<kvcache::GetResult>> future;
    std::vector<kvcache::GetResult> results;
    bool completed = false;
    bool is_paged_scatter = false;
    void* k_base_ptr = nullptr;
    void* v_base_ptr = nullptr;
    std::vector<int32_t> block_ids;
    size_t page_stride_bytes = 0;
    size_t page_copy_bytes = 0;
    size_t hit_blocks = 0;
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
    out_cfg->compression_type = 0;
}

int kvcache_c_create(const kvcache_c_config_t* cfg, kvcache_engine_t** out_engine) {
    if (!cfg || !out_engine) return static_cast<int>(kvcache::StatusCode::kInvalidArgument);

    kvcache::EngineConfig ec;
    if (cfg->node_id && cfg->node_id[0] != '\0') ec.node_id = cfg->node_id;
    if (cfg->cluster_lease_ttl_ms > 0) ec.cluster_lease_ttl_ms = cfg->cluster_lease_ttl_ms;
    if (cfg->l1_max_bytes > 0) ec.l1.max_bytes = cfg->l1_max_bytes;
    if (cfg->l1_num_shards > 0) ec.l1.num_shards = cfg->l1_num_shards;
    if (cfg->l1_shm_name && cfg->l1_shm_name[0] != '\0') {
        ec.l1.shm_name = cfg->l1_shm_name;
    }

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

    if (cfg->compression_type == 1) ec.l2_l3_compression = kvcache::CompressionType::kLzFast;
    else if (cfg->compression_type == 2) ec.l2_l3_compression = kvcache::CompressionType::kInt8Quant;
    else if (cfg->compression_type == 3) ec.l2_l3_compression = kvcache::CompressionType::kFp8E4M3;
    else if (cfg->compression_type == 4) ec.l2_l3_compression = kvcache::CompressionType::kAsymInt4;
    else ec.l2_l3_compression = kvcache::CompressionType::kNone;

    std::vector<std::shared_ptr<kvcache::IStorageBackend>> l3_tiers;
    if (cfg->l3_fstore_sim_dir && cfg->l3_fstore_sim_dir[0] != '\0') {
        kvcache::FStoreBlobConfig fc;
        fc.local_sim_dir = cfg->l3_fstore_sim_dir;
        auto b = kvcache::CreateFStoreBlobBackend(fc);
        if (!b.ok()) return static_cast<int>(b.status().code());
        l3_tiers.push_back(std::move(b).value());
    }
    if ((cfg->l3_s3_endpoint && cfg->l3_s3_endpoint[0] != '\0') ||
        (cfg->l3_s3_sim_dir && cfg->l3_s3_sim_dir[0] != '\0')) {
        kvcache::ObjectStoreConfig sc;
        if (cfg->l3_s3_endpoint && cfg->l3_s3_endpoint[0] != '\0') {
            sc.endpoint = cfg->l3_s3_endpoint;
        }
        if (cfg->l3_s3_sim_dir && cfg->l3_s3_sim_dir[0] != '\0') {
            sc.local_sim_dir = cfg->l3_s3_sim_dir;
        }
        if (cfg->l3_s3_bucket && cfg->l3_s3_bucket[0] != '\0') {
            sc.bucket = cfg->l3_s3_bucket;
        }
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

    std::shared_ptr<kvcache::IClusterDirectory> cluster_dir = nullptr;
    std::shared_ptr<kvcache::IP2PTransport> p2p = nullptr;
    if (cfg->master_endpoint && cfg->master_endpoint[0] != '\0') {
        auto dir_or = kvcache::CreateHttpClusterDirectory(cfg->master_endpoint);
        if (!dir_or.ok()) return static_cast<int>(dir_or.status().code());
        cluster_dir = std::move(dir_or).value();

        const std::string bind_host =
            (cfg->p2p_bind_host && cfg->p2p_bind_host[0] != '\0') ? cfg->p2p_bind_host : "127.0.0.1";
        auto p2p_or = kvcache::CreateTcpP2PTransport(bind_host, cfg->p2p_bind_port);
        if (!p2p_or.ok()) return static_cast<int>(p2p_or.status().code());
        p2p = std::move(p2p_or).value();
    }

    auto eng_or = kvcache::KVCacheEngine::Create(
        ec, std::move(l3), std::move(cluster_dir), std::move(p2p));
    if (!eng_or.ok()) {
        return static_cast<int>(eng_or.status().code());
    }

    auto* handle = new kvcache_engine_t();
    handle->engine = std::move(eng_or).value();
    *out_engine = handle;
    return 0;
}

int kvcache_c_open(const char* dsl_or_null_for_env, kvcache_engine_t** out_engine) {
    if (!out_engine) return static_cast<int>(kvcache::StatusCode::kInvalidArgument);
    kvcache::StatusOr<std::unique_ptr<kvcache::Client>> c_or =
        (!dsl_or_null_for_env || dsl_or_null_for_env[0] == '\0')
            ? kvcache::Client::OpenFromEnv()
            : kvcache::Client::Open(std::string_view(dsl_or_null_for_env));
    if (!c_or.ok()) {
        return static_cast<int>(c_or.status().code());
    }
    auto* handle = new kvcache_engine_t();
    handle->client_owner = std::move(c_or).value();
    *out_engine = handle;
    return 0;
}

void kvcache_c_destroy(kvcache_engine_t* engine) {
    delete engine;
}

int kvcache_c_put_str(
    kvcache_engine_t* engine,
    const char* key_str,
    const void* data,
    size_t len) {
    if (!engine || !key_str) return static_cast<int>(kvcache::StatusCode::kInvalidArgument);
    const auto k = kvcache::HashStringToBlockKey(key_str);
    return kvcache_c_put(engine, k.bytes.data(), data, len);
}

int kvcache_c_get_str(
    kvcache_engine_t* engine,
    const char* key_str,
    void* dst_buf,
    size_t* in_out_len,
    int* out_tier) {
    if (!engine || !key_str) return static_cast<int>(kvcache::StatusCode::kInvalidArgument);
    const auto k = kvcache::HashStringToBlockKey(key_str);
    return kvcache_c_get(engine, k.bytes.data(), dst_buf, in_out_len, out_tier);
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
    if (parent_key_32) p.parent_key = KeyFromRaw(parent_key_32);
    if (token_ids && num_tokens > 0) p.token_ids = {token_ids, num_tokens};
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
    auto* raw = engine->RawEngine();
    auto buf_or = raw->AllocateBuffer(len);
    if (!buf_or.ok()) return static_cast<int>(buf_or.status().code());
    auto buf = std::move(buf_or).value();
    std::memcpy(buf.data(), data, len);
    const auto s = raw->Put(KeyFromRaw(key_32), std::move(buf));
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
    auto res = engine->RawEngine()->Get(KeyFromRaw(key_32));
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
    auto r = engine->RawEngine()->MatchPrefix(keys);
    if (!r.ok()) return static_cast<int>(r.status().code());
    *out_matched_blocks = r.value().matched_blocks;
    return 0;
}

int kvcache_c_alloc_buffer(kvcache_engine_t* engine, size_t bytes, kvcache_buffer_t** out_buf) {
    if (!engine || !out_buf || bytes == 0) {
        return static_cast<int>(kvcache::StatusCode::kInvalidArgument);
    }
    auto b = engine->RawEngine()->AllocateBuffer(bytes);
    if (!b.ok()) return static_cast<int>(b.status().code());
    auto* wrap = new kvcache_buffer_t();
    wrap->handle = std::move(b).value();
    *out_buf = wrap;
    return 0;
}

void* kvcache_c_buffer_data(kvcache_buffer_t* buf) {
    return buf ? static_cast<void*>(buf->handle.data()) : nullptr;
}

size_t kvcache_c_buffer_size(const kvcache_buffer_t* buf) {
    return buf ? buf->handle.size() : 0;
}

void kvcache_c_release_buffer(kvcache_buffer_t* buf) {
    delete buf;
}

int kvcache_c_put_buffer(
    kvcache_engine_t* engine,
    const uint8_t key_32[32],
    kvcache_buffer_t* buf) {
    if (!engine || !key_32 || !buf) {
        return static_cast<int>(kvcache::StatusCode::kInvalidArgument);
    }
    return static_cast<int>(engine->RawEngine()->Put(KeyFromRaw(key_32), buf->handle).code());
}

int kvcache_c_get_buffer(
    kvcache_engine_t* engine,
    const uint8_t key_32[32],
    kvcache_buffer_t** out_buf,
    int* out_tier) {
    if (!engine || !key_32 || !out_buf) {
        return static_cast<int>(kvcache::StatusCode::kInvalidArgument);
    }
    auto res = engine->RawEngine()->Get(KeyFromRaw(key_32));
    if (!res.status.ok()) {
        if (out_tier) *out_tier = 0;
        *out_buf = nullptr;
        return static_cast<int>(res.status.code());
    }
    if (out_tier) *out_tier = static_cast<int>(res.source_tier);
    auto* wrap = new kvcache_buffer_t();
    wrap->handle = std::move(res.buffer);
    *out_buf = wrap;
    return 0;
}

size_t kvcache_c_export_prometheus(kvcache_engine_t* engine, char* dst_buf, size_t dst_cap) {
    if (!engine || !dst_buf || dst_cap == 0) return 0;
    const std::string text = engine->RawEngine()->ExportPrometheus();
    const std::size_t n = std::min(text.size(), dst_cap - 1);
    std::memcpy(dst_buf, text.data(), n);
    dst_buf[n] = '\0';
    return n;
}

int kvcache_c_flush(kvcache_engine_t* engine, uint32_t timeout_ms) {
    if (!engine) return static_cast<int>(kvcache::StatusCode::kInvalidArgument);
    return static_cast<int>(engine->RawEngine()->Flush(timeout_ms).code());
}

void kvcache_c_get_stats(kvcache_engine_t* engine, kvcache_c_stats_t* out_stats) {
    if (!engine || !out_stats) return;
    const auto s = engine->RawEngine()->Stats();
    out_stats->l1_hits = s.l1_hits;
    out_stats->shm_hits = s.shm_hits;
    out_stats->peer_p2p_hits = s.peer_p2p_hits;
    out_stats->l2_hits = s.l2_hits;
    out_stats->l3_hits = s.l3_hits;
    out_stats->misses = s.misses;
    out_stats->l1_used_bytes = s.l1_used_bytes;
    out_stats->l2_used_bytes = s.l2_used_bytes;
    out_stats->write_dropped = s.write_dropped;
    out_stats->crc_mismatches = s.crc_mismatches;
    out_stats->compressed_bytes_saved = s.compressed_bytes_saved;
}

size_t kvcache_c_p2p_endpoint(kvcache_engine_t* engine, char* dst_buf, size_t dst_cap) {
    if (!engine || !dst_buf || dst_cap == 0) return 0;
    const std::string ep = engine->RawEngine()->P2PEndpoint();
    const std::size_t n = std::min(ep.size(), dst_cap - 1);
    std::memcpy(dst_buf, ep.data(), n);
    dst_buf[n] = '\0';
    return n;
}

int kvcache_c_push_to_peer(
    kvcache_engine_t* engine,
    const char* peer_endpoint,
    const uint8_t key_32[32],
    const void* data,
    size_t len) {
    if (!engine || !peer_endpoint || !key_32 || !data || len == 0) {
        return static_cast<int>(kvcache::StatusCode::kInvalidArgument);
    }
    auto* raw = engine->RawEngine();
    auto buf_or = raw->AllocateBuffer(len);
    if (!buf_or.ok()) return static_cast<int>(buf_or.status().code());
    auto buf = std::move(buf_or).value();
    std::memcpy(buf.data(), data, len);
    return static_cast<int>(
        raw->PushToPeer(peer_endpoint, KeyFromRaw(key_32), buf).code());
}

int kvcache_c_push_str_to_peer(
    kvcache_engine_t* engine,
    const char* peer_endpoint,
    const char* key_str,
    const void* data,
    size_t len) {
    if (!engine || !peer_endpoint || !key_str) {
        return static_cast<int>(kvcache::StatusCode::kInvalidArgument);
    }
    const auto k = kvcache::HashStringToBlockKey(key_str);
    return kvcache_c_push_to_peer(engine, peer_endpoint, k.bytes.data(), data, len);
}

int kvcache_c_prepare_receive_target(
    kvcache_engine_t* engine,
    size_t capacity_bytes,
    char* out_wire_token,
    size_t wire_cap,
    uint64_t* out_target_id) {
    if (!engine || capacity_bytes == 0 || !out_wire_token || wire_cap == 0) {
        return static_cast<int>(kvcache::StatusCode::kInvalidArgument);
    }
    auto desc_or = engine->RawEngine()->PrepareReceiveTarget(capacity_bytes);
    if (!desc_or.ok()) return static_cast<int>(desc_or.status().code());
    const std::string wire = desc_or.value().ToWireString();
    if (wire.size() + 1 > wire_cap) {
        return static_cast<int>(kvcache::StatusCode::kResourceExhausted);
    }
    std::memcpy(out_wire_token, wire.data(), wire.size() + 1);
    if (out_target_id) *out_target_id = desc_or.value().target_id;
    return 0;
}

int kvcache_c_release_receive_target(
    kvcache_engine_t* engine,
    uint64_t target_id) {
    if (!engine) return static_cast<int>(kvcache::StatusCode::kInvalidArgument);
    return static_cast<int>(engine->RawEngine()->ReleaseReceiveTarget(target_id).code());
}

int kvcache_c_write_peer_target(
    kvcache_engine_t* engine,
    const char* target_wire_token,
    size_t remote_offset,
    const void* src_data,
    size_t len,
    const uint8_t* optional_commit_key_32) {
    if (!engine || !target_wire_token || !src_data || len == 0) {
        return static_cast<int>(kvcache::StatusCode::kInvalidArgument);
    }
    auto desc_or = kvcache::TransferTargetDescriptor::FromWireString(target_wire_token);
    if (!desc_or.ok()) return static_cast<int>(desc_or.status().code());

    auto* raw = engine->RawEngine();
    auto buf_or = raw->AllocateBuffer(len);
    if (!buf_or.ok()) return static_cast<int>(buf_or.status().code());
    auto buf = std::move(buf_or).value();
    std::memcpy(buf.data(), src_data, len);

    std::optional<kvcache::BlockKey> ck = std::nullopt;
    if (optional_commit_key_32) ck = KeyFromRaw(optional_commit_key_32);
    return static_cast<int>(
        raw->WriteToPeerTarget(desc_or.value(), remote_offset, buf, ck).code());
}

int kvcache_c_save_paged_tensors(
    kvcache_engine_t* engine,
    const uint8_t* packed_keys_32,
    size_t num_blocks,
    const void* k_base_ptr,
    const void* v_base_ptr,
    const int32_t* block_ids,
    size_t page_stride_bytes,
    size_t page_copy_bytes) {
    if (!engine) return static_cast<int>(kvcache::StatusCode::kInvalidArgument);
    if (num_blocks == 0) return 0;
    if (!packed_keys_32 || !k_base_ptr || !block_ids) {
        return static_cast<int>(kvcache::StatusCode::kInvalidArgument);
    }
    std::vector<kvcache::BlockKey> keys;
    keys.reserve(num_blocks);
    for (size_t i = 0; i < num_blocks; ++i) {
        keys.push_back(KeyFromRaw(packed_keys_32 + i * 32));
    }
    const auto st = engine->transfer_engine.SavePagedBlocks(
        *engine->RawEngine(),
        keys,
        k_base_ptr,
        v_base_ptr,
        {block_ids, num_blocks},
        page_stride_bytes,
        page_copy_bytes);
    return static_cast<int>(st.code());
}

int kvcache_c_load_paged_tensors(
    kvcache_engine_t* engine,
    const uint8_t* packed_keys_32,
    size_t num_blocks,
    void* k_base_ptr,
    void* v_base_ptr,
    const int32_t* block_ids,
    size_t page_stride_bytes,
    size_t page_copy_bytes,
    size_t* out_loaded_blocks) {
    if (!engine || !out_loaded_blocks) {
        return static_cast<int>(kvcache::StatusCode::kInvalidArgument);
    }
    *out_loaded_blocks = 0;
    if (num_blocks == 0) return 0;
    if (!packed_keys_32 || !k_base_ptr || !block_ids) {
        return static_cast<int>(kvcache::StatusCode::kInvalidArgument);
    }
    std::vector<kvcache::BlockKey> keys;
    keys.reserve(num_blocks);
    for (size_t i = 0; i < num_blocks; ++i) {
        keys.push_back(KeyFromRaw(packed_keys_32 + i * 32));
    }
    auto res = engine->transfer_engine.LoadPagedBlocks(
        *engine->RawEngine(),
        keys,
        k_base_ptr,
        v_base_ptr,
        {block_ids, num_blocks},
        page_stride_bytes,
        page_copy_bytes);
    if (!res.ok()) return static_cast<int>(res.status().code());
    *out_loaded_blocks = res.value();
    return 0;
}

int kvcache_c_push_paged_tensors(
    kvcache_engine_t* engine,
    const char* peer_endpoint,
    const uint8_t* packed_keys_32,
    size_t num_blocks,
    const void* k_base_ptr,
    const void* v_base_ptr,
    const int32_t* block_ids,
    size_t page_stride_bytes,
    size_t page_copy_bytes) {
    if (!engine || !peer_endpoint) {
        return static_cast<int>(kvcache::StatusCode::kInvalidArgument);
    }
    if (num_blocks == 0) return 0;
    if (!packed_keys_32 || !k_base_ptr || !block_ids) {
        return static_cast<int>(kvcache::StatusCode::kInvalidArgument);
    }
    std::vector<kvcache::BlockKey> keys;
    keys.reserve(num_blocks);
    for (size_t i = 0; i < num_blocks; ++i) {
        keys.push_back(KeyFromRaw(packed_keys_32 + i * 32));
    }
    const auto st = engine->transfer_engine.PushPagedBlocksToPeer(
        *engine->RawEngine(),
        peer_endpoint,
        keys,
        k_base_ptr,
        v_base_ptr,
        {block_ids, num_blocks},
        page_stride_bytes,
        page_copy_bytes);
    return static_cast<int>(st.code());
}

int kvcache_c_put_prefix_segment(
    kvcache_engine_t* engine,
    const uint8_t* packed_keys_32,
    size_t num_blocks,
    const void* contiguous_payload,
    size_t per_block_bytes) {
    if (!engine) return static_cast<int>(kvcache::StatusCode::kInvalidArgument);
    if (num_blocks == 0) return 0;
    if (!packed_keys_32 || !contiguous_payload || per_block_bytes == 0) {
        return static_cast<int>(kvcache::StatusCode::kInvalidArgument);
    }
    auto* raw = engine->RawEngine();
    std::vector<kvcache::BlockKey> keys;
    std::vector<kvcache::BufferHandle> bufs;
    keys.reserve(num_blocks);
    bufs.reserve(num_blocks);
    const auto* src = static_cast<const std::uint8_t*>(contiguous_payload);
    for (size_t i = 0; i < num_blocks; ++i) {
        keys.push_back(KeyFromRaw(packed_keys_32 + i * 32));
        auto b_or = raw->AllocateBuffer(per_block_bytes);
        if (!b_or.ok()) return static_cast<int>(b_or.status().code());
        auto b = std::move(b_or).value();
        std::memcpy(b.data(), src + i * per_block_bytes, per_block_bytes);
        bufs.push_back(std::move(b));
    }
    return static_cast<int>(raw->PutPrefixSegment(keys, bufs).code());
}

int kvcache_c_get_prefix_segment(
    kvcache_engine_t* engine,
    const uint8_t* packed_keys_32,
    size_t num_blocks,
    void* dst_contiguous_payload,
    size_t per_block_bytes,
    size_t* out_hit_blocks) {
    if (!engine || !out_hit_blocks) {
        return static_cast<int>(kvcache::StatusCode::kInvalidArgument);
    }
    *out_hit_blocks = 0;
    if (num_blocks == 0) return 0;
    if (!packed_keys_32 || !dst_contiguous_payload || per_block_bytes == 0) {
        return static_cast<int>(kvcache::StatusCode::kInvalidArgument);
    }
    std::vector<kvcache::BlockKey> keys;
    keys.reserve(num_blocks);
    for (size_t i = 0; i < num_blocks; ++i) {
        keys.push_back(KeyFromRaw(packed_keys_32 + i * 32));
    }
    auto res = engine->RawEngine()->GetPrefixSegment(keys);
    auto* dst = static_cast<std::uint8_t*>(dst_contiguous_payload);
    size_t hits = 0;
    for (size_t i = 0; i < res.size(); ++i) {
        if (!res[i].status.ok() || res[i].buffer.size() < per_block_bytes) break;
        std::memcpy(dst + i * per_block_bytes, res[i].buffer.data(), per_block_bytes);
        ++hits;
    }
    *out_hit_blocks = hits;
    return 0;
}

void kvcache_c_compute_chunk_key(
    const char* namespace_id,
    const char* model_id,
    const char* kv_layout_sig,
    uint16_t layer_group_id,
    const int32_t* token_ids,
    size_t num_tokens,
    uint8_t out_key_32[32]) {
    kvcache::ChunkKeyParams p;
    p.namespace_id = namespace_id ? namespace_id : "";
    p.model_id = model_id ? model_id : "";
    p.kv_layout_sig = kv_layout_sig ? kv_layout_sig : "";
    p.layer_group_id = layer_group_id;
    if (token_ids && num_tokens > 0) p.token_ids = {token_ids, num_tokens};
    const auto key = kvcache::ComputeChunkBlockKey(p);
    std::memcpy(out_key_32, key.bytes.data(), 32);
}

int kvcache_c_rope_shift_f32(
    float* key_tensor,
    uint32_t num_tokens,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    int64_t cached_start_pos,
    int64_t target_start_pos,
    float rope_theta,
    int neox_half_split_style) {
    if (!key_tensor) {
        return static_cast<int>(kvcache::StatusCode::kInvalidArgument);
    }
    const size_t total = static_cast<size_t>(num_tokens) * num_kv_heads * head_dim;
    auto st = kvcache::RopePositionConverter::ShiftKeyChunkFp32(
        {key_tensor, total},
        num_tokens,
        num_kv_heads,
        head_dim,
        cached_start_pos,
        target_start_pos,
        rope_theta,
        neox_half_split_style != 0);
    return static_cast<int>(st.code());
}

int kvcache_c_batch_get_buffers_async(
    kvcache_engine_t* engine,
    const uint8_t* packed_keys_32,
    size_t num_blocks,
    kvcache_async_req_t** out_req) {
    if (!engine || !out_req || (num_blocks > 0 && !packed_keys_32)) {
        return static_cast<int>(kvcache::StatusCode::kInvalidArgument);
    }
    std::vector<kvcache::BlockKey> keys;
    keys.reserve(num_blocks);
    for (size_t i = 0; i < num_blocks; ++i) {
        keys.push_back(KeyFromRaw(packed_keys_32 + i * 32));
    }
    auto* req = new kvcache_async_req_t();
    req->owner = engine;
    req->future = engine->RawEngine()->BatchGetAsync(std::move(keys));
    *out_req = req;
    return 0;
}

int kvcache_c_load_paged_tensors_async(
    kvcache_engine_t* engine,
    const uint8_t* packed_keys_32,
    size_t num_blocks,
    void* k_base_ptr,
    void* v_base_ptr,
    const int32_t* block_ids,
    size_t page_stride_bytes,
    size_t page_copy_bytes,
    kvcache_async_req_t** out_req) {
    if (!engine || !out_req) {
        return static_cast<int>(kvcache::StatusCode::kInvalidArgument);
    }
    if (num_blocks > 0 && (!packed_keys_32 || !k_base_ptr || !block_ids || page_stride_bytes == 0)) {
        return static_cast<int>(kvcache::StatusCode::kInvalidArgument);
    }
    std::vector<kvcache::BlockKey> keys;
    keys.reserve(num_blocks);
    for (size_t i = 0; i < num_blocks; ++i) {
        keys.push_back(KeyFromRaw(packed_keys_32 + i * 32));
    }
    auto* req = new kvcache_async_req_t();
    req->owner = engine;
    req->is_paged_scatter = true;
    req->k_base_ptr = k_base_ptr;
    req->v_base_ptr = v_base_ptr;
    if (block_ids && num_blocks > 0) {
        req->block_ids.assign(block_ids, block_ids + num_blocks);
    }
    req->page_stride_bytes = page_stride_bytes;
    req->page_copy_bytes = (page_copy_bytes > 0) ? page_copy_bytes : page_stride_bytes;
    req->future = engine->RawEngine()->BatchGetAsync(std::move(keys));
    *out_req = req;
    return 0;
}

int kvcache_c_async_is_ready(kvcache_async_req_t* req) {
    if (!req) return 0;
    if (req->completed) return 1;
    if (!req->future.valid()) return 1;
    return (req->future.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) ? 1 : 0;
}

int kvcache_c_async_wait(
    kvcache_async_req_t* req,
    uint32_t timeout_ms,
    size_t* out_hit_blocks) {
    if (!req) return static_cast<int>(kvcache::StatusCode::kInvalidArgument);
    if (!req->completed) {
        if (req->future.valid()) {
            if (timeout_ms > 0) {
                auto st = req->future.wait_for(std::chrono::milliseconds(timeout_ms));
                if (st != std::future_status::ready) {
                    return static_cast<int>(kvcache::StatusCode::kTimeout);
                }
            }
            req->results = req->future.get();
        }
        req->completed = true;

        size_t contiguous_hits = 0;
        for (size_t i = 0; i < req->results.size(); ++i) {
            if (!req->results[i].status.ok() || req->results[i].buffer.empty()) break;
            if (req->is_paged_scatter) {
                const size_t expected = (req->v_base_ptr != nullptr)
                    ? (req->page_copy_bytes * 2)
                    : req->page_copy_bytes;
                if (req->results[i].buffer.size() < expected || req->block_ids[i] < 0) break;

                const size_t off = static_cast<size_t>(req->block_ids[i]) * req->page_stride_bytes;
                std::vector<kvcache::PageSlice> slices;
                slices.push_back({req->k_base_ptr, off, req->page_copy_bytes});
                if (req->v_base_ptr != nullptr) {
                    slices.push_back({req->v_base_ptr, off, req->page_copy_bytes});
                }
                if (!req->owner->transfer_engine
                         .ScatterFromBuffer(req->results[i].buffer, slices)
                         .ok()) {
                    break;
                }
            }
            ++contiguous_hits;
        }
        req->hit_blocks = contiguous_hits;
    }
    if (out_hit_blocks) *out_hit_blocks = req->hit_blocks;
    return 0;
}

int kvcache_c_async_take_buffer(
    kvcache_async_req_t* req,
    size_t index,
    kvcache_buffer_t** out_buf,
    int* out_tier) {
    if (!req || !out_buf) {
        return static_cast<int>(kvcache::StatusCode::kInvalidArgument);
    }
    if (!req->completed) {
        (void)kvcache_c_async_wait(req, 0, nullptr);
    }
    if (index >= req->results.size() || !req->results[index].status.ok() ||
        req->results[index].buffer.empty()) {
        *out_buf = nullptr;
        if (out_tier) *out_tier = 0;
        return static_cast<int>(kvcache::StatusCode::kNotFound);
    }
    if (out_tier) *out_tier = static_cast<int>(req->results[index].source_tier);
    auto* wrap = new kvcache_buffer_t();
    wrap->handle = std::move(req->results[index].buffer);
    *out_buf = wrap;
    return 0;
}

void kvcache_c_async_destroy(kvcache_async_req_t* req) {
    if (!req) return;
    if (!req->completed && req->future.valid()) {
        (void)req->future.wait();
    }
    delete req;
}

}  // extern "C"
