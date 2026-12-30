#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct kvcache_engine_t kvcache_engine_t;
typedef struct kvcache_buffer_t kvcache_buffer_t;
typedef struct kvcache_async_req_t kvcache_async_req_t;

typedef struct kvcache_c_config_t {
    size_t l1_max_bytes;
    size_t l1_num_shards;
    const char* l1_shm_name;       // Optional: non-empty enables multi-process SHM L1
    const char* l2_dir_path;       // NULL or "" disables L2 NVMe
    int l2_engine_type;            // 0 = none, 1 = log_segment, 2 = dir_file
    size_t l2_max_bytes;
    size_t l2_segment_bytes;
    int write_policy;              // 0 = async_write_behind, 1 = eviction_spill, 2 = sync
    int compression_type;          // 0 = none, 1 = lz_fast, 2 = int8_quant, 3 = fp8_e4m3, 4 = asym_int4
    const char* l3_fstore_sim_dir; // Optional: non-empty enables FStore Blob backend
    const char* l3_s3_sim_dir;     // Optional: non-empty enables S3/fos local sim backend
    const char* l3_s3_endpoint;    // Optional: non-empty enables real HTTP/SigV4 S3/fos backend
    const char* l3_s3_bucket;
    const char* node_id;           // Optional: distributed node identifier
    const char* master_endpoint;   // Optional: kvcache_master HTTP endpoint (enables distributed dir)
    const char* p2p_bind_host;     // Optional: local TCP P2P bind IP (e.g. "127.0.0.1")
    uint16_t p2p_bind_port;        // 0 = ephemeral port
    uint32_t cluster_lease_ttl_ms; // 0 = default 15000 ms
} kvcache_c_config_t;

typedef struct kvcache_c_stats_t {
    uint64_t l1_hits;
    uint64_t shm_hits;
    uint64_t peer_p2p_hits;
    uint64_t l2_hits;
    uint64_t l3_hits;
    uint64_t misses;
    uint64_t l1_used_bytes;
    uint64_t l2_used_bytes;
    uint64_t write_dropped;
    uint64_t crc_mismatches;
    uint64_t compressed_bytes_saved;
} kvcache_c_stats_t;

void kvcache_c_default_config(kvcache_c_config_t* out_cfg);

// Returns 0 on success, non-zero status code on error.
int kvcache_c_create(const kvcache_c_config_t* cfg, kvcache_engine_t** out_engine);

// Turnkey one-liner open from DSL string (e.g. "memory=auto:20%;disks=/nvme0/kv")
// or NULL / "" to load automatically from KVCACHE_* environment variables!
int kvcache_c_open(const char* dsl_or_null_for_env, kvcache_engine_t** out_engine);

void kvcache_c_destroy(kvcache_engine_t* engine);

// Simple string-key Put/Get (hashes key_str automatically; zero boilerplate for SDKs).
int kvcache_c_put_str(
    kvcache_engine_t* engine,
    const char* key_str,
    const void* data,
    size_t len);

int kvcache_c_get_str(
    kvcache_engine_t* engine,
    const char* key_str,
    void* dst_buf,
    size_t* in_out_len,
    int* out_tier);

// Computes 32-byte prefix block key from tokens + optional 32-byte parent_key (may be NULL).
void kvcache_c_compute_prefix_key(
    const char* namespace_id,
    const char* model_id,
    const char* kv_layout_sig,
    uint16_t layer_group_id,
    const uint8_t* parent_key_32,
    const int32_t* token_ids,
    size_t num_tokens,
    uint8_t out_key_32[32]);

int kvcache_c_put(
    kvcache_engine_t* engine,
    const uint8_t key_32[32],
    const void* data,
    size_t len);

// Copies cached data into dst_buf (capacity *in_out_len). Sets *in_out_len to actual bytes.
// Returns 0 on hit, 1 on miss (NOT_FOUND), >1 on error.
int kvcache_c_get(
    kvcache_engine_t* engine,
    const uint8_t key_32[32],
    void* dst_buf,
    size_t* in_out_len,
    int* out_tier);

// Matches contiguous prefix of N 32-byte keys packed contiguously in keys_32.
int kvcache_c_match_prefix(
    kvcache_engine_t* engine,
    const uint8_t* keys_32,
    size_t num_keys,
    size_t* out_matched_blocks);

// Zero-copy pinned buffer handle APIs (for pybind11 / torch.frombuffer / memoryview).
int kvcache_c_alloc_buffer(kvcache_engine_t* engine, size_t bytes, kvcache_buffer_t** out_buf);
void* kvcache_c_buffer_data(kvcache_buffer_t* buf);
size_t kvcache_c_buffer_size(const kvcache_buffer_t* buf);
void kvcache_c_release_buffer(kvcache_buffer_t* buf);

int kvcache_c_put_buffer(
    kvcache_engine_t* engine,
    const uint8_t key_32[32],
    kvcache_buffer_t* buf);

int kvcache_c_get_buffer(
    kvcache_engine_t* engine,
    const uint8_t key_32[32],
    kvcache_buffer_t** out_buf,
    int* out_tier);

// Exports Prometheus text exposition metrics into dst_buf. Returns actual length written.
size_t kvcache_c_export_prometheus(kvcache_engine_t* engine, char* dst_buf, size_t dst_cap);

int kvcache_c_flush(kvcache_engine_t* engine, uint32_t timeout_ms);
void kvcache_c_get_stats(kvcache_engine_t* engine, kvcache_c_stats_t* out_stats);

// --- v0.4: Prefill-Decode (P/D) Disaggregation Direct Push & One-Sided Target Streaming ---
size_t kvcache_c_p2p_endpoint(kvcache_engine_t* engine, char* dst_buf, size_t dst_cap);

int kvcache_c_push_to_peer(
    kvcache_engine_t* engine,
    const char* peer_endpoint,
    const uint8_t key_32[32],
    const void* data,
    size_t len);

int kvcache_c_push_str_to_peer(
    kvcache_engine_t* engine,
    const char* peer_endpoint,
    const char* key_str,
    const void* data,
    size_t len);

int kvcache_c_prepare_receive_target(
    kvcache_engine_t* engine,
    size_t capacity_bytes,
    char* out_wire_token,
    size_t wire_cap,
    uint64_t* out_target_id);

int kvcache_c_release_receive_target(
    kvcache_engine_t* engine,
    uint64_t target_id);

int kvcache_c_write_peer_target(
    kvcache_engine_t* engine,
    const char* target_wire_token,
    size_t remote_offset,
    const void* src_data,
    size_t len,
    const uint8_t* optional_commit_key_32);

// --- v0.4: Direct Tensor data_ptr() PagedAttention Gather / Scatter / P/D Push ---
int kvcache_c_save_paged_tensors(
    kvcache_engine_t* engine,
    const uint8_t* packed_keys_32,
    size_t num_blocks,
    const void* k_base_ptr,
    const void* v_base_ptr,
    const int32_t* block_ids,
    size_t page_stride_bytes,
    size_t page_copy_bytes);

int kvcache_c_load_paged_tensors(
    kvcache_engine_t* engine,
    const uint8_t* packed_keys_32,
    size_t num_blocks,
    void* k_base_ptr,
    void* v_base_ptr,
    const int32_t* block_ids,
    size_t page_stride_bytes,
    size_t page_copy_bytes,
    size_t* out_loaded_blocks);

int kvcache_c_push_paged_tensors(
    kvcache_engine_t* engine,
    const char* peer_endpoint,
    const uint8_t* packed_keys_32,
    size_t num_blocks,
    const void* k_base_ptr,
    const void* v_base_ptr,
    const int32_t* block_ids,
    size_t page_stride_bytes,
    size_t page_copy_bytes);

// --- Contiguous Prefix Segment API (16x-128x kvcache_master metadata compression) ---
int kvcache_c_put_prefix_segment(
    kvcache_engine_t* engine,
    const uint8_t* packed_keys_32,
    size_t num_blocks,
    const void* contiguous_payload,
    size_t per_block_bytes);

int kvcache_c_get_prefix_segment(
    kvcache_engine_t* engine,
    const uint8_t* packed_keys_32,
    size_t num_blocks,
    void* dst_contiguous_payload,
    size_t per_block_bytes,
    size_t* out_hit_blocks);

// --- v0.6: Position-Independent RAG Chunk Keys, RoPE Re-Encoding & Non-Blocking Async Futures ---
void kvcache_c_compute_chunk_key(
    const char* namespace_id,
    const char* model_id,
    const char* kv_layout_sig,
    uint16_t layer_group_id,
    const int32_t* token_ids,
    size_t num_tokens,
    uint8_t out_key_32[32]);

int kvcache_c_rope_shift_f32(
    float* key_tensor,
    uint32_t num_tokens,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    int64_t cached_start_pos,
    int64_t target_start_pos,
    float rope_theta,
    int neox_half_split_style);

int kvcache_c_batch_get_buffers_async(
    kvcache_engine_t* engine,
    const uint8_t* packed_keys_32,
    size_t num_blocks,
    kvcache_async_req_t** out_req);

int kvcache_c_load_paged_tensors_async(
    kvcache_engine_t* engine,
    const uint8_t* packed_keys_32,
    size_t num_blocks,
    void* k_base_ptr,
    void* v_base_ptr,
    const int32_t* block_ids,
    size_t page_stride_bytes,
    size_t page_copy_bytes,
    kvcache_async_req_t** out_req);

// Returns 1 if completed, 0 if still running in background.
int kvcache_c_async_is_ready(kvcache_async_req_t* req);

// Waits up to `timeout_ms` (0 = infinite) for completion and populates `*out_hit_blocks`
// (longest contiguous prefix hit count for layer loads, or total hits).
int kvcache_c_async_wait(
    kvcache_async_req_t* req,
    uint32_t timeout_ms,
    size_t* out_hit_blocks);

// Transfers ownership of pinned ZeroCopyBuffer at `index` after `kvcache_c_async_wait`.
int kvcache_c_async_take_buffer(
    kvcache_async_req_t* req,
    size_t index,
    kvcache_buffer_t** out_buf,
    int* out_tier);

void kvcache_c_async_destroy(kvcache_async_req_t* req);

#ifdef __cplusplus
}
#endif
