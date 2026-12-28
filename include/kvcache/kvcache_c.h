#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct kvcache_engine_t kvcache_engine_t;

typedef struct kvcache_c_config_t {
    size_t l1_max_bytes;
    size_t l1_num_shards;
    const char* l2_dir_path;       // NULL or "" disables L2 NVMe
    int l2_engine_type;            // 0 = none, 1 = log_segment, 2 = dir_file
    size_t l2_max_bytes;
    size_t l2_segment_bytes;
    int write_policy;              // 0 = async_write_behind, 1 = eviction_spill, 2 = sync
    const char* l3_fstore_sim_dir; // Optional: non-empty enables FStore Blob backend
    const char* l3_s3_sim_dir;     // Optional: non-empty enables S3/fos backend
} kvcache_c_config_t;

typedef struct kvcache_c_stats_t {
    uint64_t l1_hits;
    uint64_t l2_hits;
    uint64_t l3_hits;
    uint64_t misses;
    uint64_t l1_used_bytes;
    uint64_t l2_used_bytes;
    uint64_t write_dropped;
    uint64_t crc_mismatches;
} kvcache_c_stats_t;

void kvcache_c_default_config(kvcache_c_config_t* out_cfg);

// Returns 0 on success, non-zero status code on error.
int kvcache_c_create(const kvcache_c_config_t* cfg, kvcache_engine_t** out_engine);
void kvcache_c_destroy(kvcache_engine_t* engine);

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

int kvcache_c_flush(kvcache_engine_t* engine, uint32_t timeout_ms);
void kvcache_c_get_stats(kvcache_engine_t* engine, kvcache_c_stats_t* out_stats);

#ifdef __cplusplus
}
#endif
