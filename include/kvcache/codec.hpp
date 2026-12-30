#pragma once

#include "kvcache/types.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace kvcache {

enum class CompressionType : std::uint8_t {
    kNone = 0,
    kLzFast = 1,        // Fast lossless byte-level compression
    kInt8Quant = 2,     // Per-group symmetric INT8 quantization for float32 KV tensors (~3.76x)
    kFp8E4M3 = 3,       // Per-group scaled OCP FP8 E4M3 quantization (~3.76x, outlier-resilient)
    kAsymInt4 = 4,      // KIVI-style per-group asymmetric INT4 quantization (~6.4x ratio)
};

struct CodecStats {
    std::size_t raw_bytes = 0;
    std::size_t encoded_bytes = 0;
};

// Compresses/decompresses KVCache block payloads transparently for L2/L3 tiers.
class KvCodec {
public:
    static StatusOr<std::vector<std::byte>> Compress(
        std::span<const std::byte> src,
        CompressionType type,
        std::size_t quant_group_size = 64);

    static StatusOr<std::vector<std::byte>> Decompress(
        std::span<const std::byte> encoded,
        CompressionType* out_type = nullptr);

    // KIVI (ICML'24) 2D Asymmetric 4-bit KV Tensor Quantizer:
    // - `is_key_per_channel = true`: quantizes Key matrix [num_tokens, dim] PER-CHANNEL across
    //   token groups to isolate extreme channel-wise activation outliers.
    // - `is_key_per_channel = false`: quantizes Value matrix [num_tokens, dim] PER-TOKEN across
    //   channel groups.
    static StatusOr<std::vector<std::byte>> QuantizeKivi2dInt4Fp32(
        std::span<const float> matrix,
        std::uint32_t num_tokens,
        std::uint32_t dim,
        bool is_key_per_channel,
        std::uint32_t group_size = 32);

    static StatusOr<std::vector<float>> DequantizeKivi2dInt4Fp32(
        std::span<const std::byte> encoded);
};

// Position-decoupled RAG Chunk RoPE Re-Encoder (CacheBlend-style):
// Shifts a cached Key tensor [num_tokens, num_kv_heads, head_dim] from `cached_start_pos`
// (e.g. 0) to `target_start_pos` via exact orthogonal rotation R(target_start_pos - cached_start_pos).
class RopePositionConverter {
public:
    static Status ShiftKeyChunkFp32(
        std::span<float> key_tensor,
        std::uint32_t num_tokens,
        std::uint32_t num_kv_heads,
        std::uint32_t head_dim,
        std::int64_t cached_start_pos,
        std::int64_t target_start_pos,
        float rope_theta = 10000.0f,
        bool neox_half_split_style = true);
};

// TP-Agnostic KV layout descriptor: [tokens, num_kv_heads_local, head_dim]
struct KvTensorLayout {
    std::uint32_t num_tokens = 0;
    std::uint32_t total_kv_heads = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t elem_bytes = 2;  // 2 = FP16/BF16, 4 = FP32, 1 = FP8
    std::uint32_t tp_size = 1;
    std::uint32_t tp_rank = 0;
};

// Reshards KV blocks across different tensor-parallel (TP) degrees (e.g., TP=8 Prefill -> TP=4 Decode).
class TpLayoutConverter {
public:
    // Merges N source TP shards into a single full-head tensor.
    static StatusOr<std::vector<std::byte>> MergeTpShards(
        const std::vector<std::span<const std::byte>>& tp_shards,
        const KvTensorLayout& full_layout);

    // Slices a full-head tensor into a specific target (dst_tp_size, dst_tp_rank) shard.
    static StatusOr<std::vector<std::byte>> SliceForTpRank(
        std::span<const std::byte> full_tensor,
        const KvTensorLayout& full_layout,
        std::uint32_t dst_tp_size,
        std::uint32_t dst_tp_rank);

    // Direct conversion from source shards covering target rank's heads.
    static StatusOr<std::vector<std::byte>> Reshard(
        const std::vector<std::span<const std::byte>>& src_shards,
        std::uint32_t src_tp_size,
        const KvTensorLayout& base_layout,
        std::uint32_t dst_tp_size,
        std::uint32_t dst_tp_rank);
};

// DeepSeek V2/V3 Multi-head Latent Attention (MLA) asymmetric KV layout:
// Each token stores a TP-invariant shared latent vector (kv_lora_rank + qk_rope_head_dim)
// plus optional TP-sharded auxiliary heads, eliminating 8x TP storage duplication.
struct MlaTensorLayout {
    std::uint32_t num_tokens = 0;
    std::uint32_t latent_dim = 576;       // e.g. 512 (kv_lora_rank) + 64 (qk_rope_head_dim)
    std::uint32_t aux_total_heads = 0;    // Optional head-sharded auxiliary component (0 = pure MLA)
    std::uint32_t aux_head_dim = 0;
    std::uint32_t elem_bytes = 2;         // 2 = BF16/FP16, 1 = FP8
};

class MlaLayoutConverter {
public:
    // Deduplicates shared latent KV from rank-0 and merges optional auxiliary TP shards
    // into a single canonical TP-agnostic MLA block.
    static StatusOr<std::vector<std::byte>> PackCanonical(
        std::span<const std::byte> shared_latent,
        const std::vector<std::span<const std::byte>>& aux_tp_shards,
        const MlaTensorLayout& layout);

    // Extracts (shared_latent, target_rank_aux_slice) for any target Decode TP degree & rank.
    static StatusOr<std::pair<std::vector<std::byte>, std::vector<std::byte>>> UnpackForTpRank(
        std::span<const std::byte> canonical_block,
        const MlaTensorLayout& layout,
        std::uint32_t dst_tp_size,
        std::uint32_t dst_tp_rank);
};

}  // namespace kvcache
