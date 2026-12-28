#include "kvcache/codec.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace kvcache {
namespace {

constexpr std::uint32_t kCodecMagic = 0x4B564344u;  // "KVCD"

struct CodecHeader {
    std::uint32_t magic = kCodecMagic;
    std::uint8_t type = 0;
    std::uint8_t reserved[3]{};
    std::uint64_t raw_size = 0;
    std::uint32_t group_size = 0;
    std::uint32_t pad = 0;
};
static_assert(sizeof(CodecHeader) == 24, "CodecHeader must be 24 bytes");

// Simple, ultra-fast lossless RLE+literal byte compressor (zero external deps).
std::vector<std::byte> EncodeLzFast(std::span<const std::byte> src) {
    std::vector<std::byte> out;
    out.reserve(src.size() / 2 + 16);
    std::size_t i = 0;
    const std::size_t n = src.size();
    while (i < n) {
        // Check for run of identical bytes >= 4.
        std::size_t run = 1;
        while (i + run < n && run < 130 && src[i + run] == src[i]) {
            ++run;
        }
        if (run >= 4) {
            // Control byte >= 128 means run of (ctrl - 125) copies of next byte.
            out.push_back(static_cast<std::byte>(128 + (run - 3)));
            out.push_back(src[i]);
            i += run;
            continue;
        }
        // Literal chunk up to 128 bytes.
        std::size_t lit_start = i;
        std::size_t lit_len = 0;
        while (i < n && lit_len < 128) {
            if (i + 3 < n && src[i] == src[i + 1] && src[i] == src[i + 2] && src[i] == src[i + 3]) {
                break;
            }
            ++i;
            ++lit_len;
        }
        // Control byte 0..127 means (ctrl + 1) literal bytes follow.
        out.push_back(static_cast<std::byte>(lit_len - 1));
        out.insert(out.end(), src.begin() + static_cast<std::ptrdiff_t>(lit_start),
                   src.begin() + static_cast<std::ptrdiff_t>(lit_start + lit_len));
    }
    return out;
}

StatusOr<std::vector<std::byte>> DecodeLzFast(std::span<const std::byte> enc, std::size_t raw_size) {
    std::vector<std::byte> out;
    out.reserve(raw_size);
    std::size_t i = 0;
    while (i < enc.size()) {
        const auto ctrl = static_cast<std::uint8_t>(enc[i++]);
        if (ctrl >= 128) {
            const std::size_t run = static_cast<std::size_t>(ctrl - 128) + 3;
            if (i >= enc.size() || out.size() + run > raw_size) {
                return Status::Corrupted("LzFast run exceeds bounds");
            }
            const std::byte val = enc[i++];
            out.insert(out.end(), run, val);
        } else {
            const std::size_t lit = static_cast<std::size_t>(ctrl) + 1;
            if (i + lit > enc.size() || out.size() + lit > raw_size) {
                return Status::Corrupted("LzFast literal exceeds bounds");
            }
            out.insert(out.end(), enc.begin() + static_cast<std::ptrdiff_t>(i),
                       enc.begin() + static_cast<std::ptrdiff_t>(i + lit));
            i += lit;
        }
    }
    if (out.size() != raw_size) {
        return Status::Corrupted("LzFast decoded size mismatch");
    }
    return out;
}

// Per-group symmetric INT8 quantization for float32 KV tensors (~3.5x-3.8x ratio).
StatusOr<std::vector<std::byte>> EncodeInt8Quant(
    std::span<const std::byte> src, std::size_t group_size) {
    if (src.size() % sizeof(float) != 0) {
        return Status::InvalidArgument("kInt8Quant requires float32-aligned payload size");
    }
    const std::size_t num_floats = src.size() / sizeof(float);
    const std::size_t gs = std::max<std::size_t>(group_size, 8);
    const std::size_t num_groups = (num_floats + gs - 1) / gs;

    std::vector<std::byte> out(num_groups * sizeof(float) + num_floats);
    auto* scales = reinterpret_cast<float*>(out.data());
    auto* quants = reinterpret_cast<std::int8_t*>(out.data() + num_groups * sizeof(float));

    const auto* fdata = reinterpret_cast<const float*>(src.data());
    for (std::size_t g = 0; g < num_groups; ++g) {
        const std::size_t start = g * gs;
        const std::size_t end = std::min(start + gs, num_floats);
        float max_abs = 0.0f;
        for (std::size_t i = start; i < end; ++i) {
            max_abs = std::max(max_abs, std::fabs(fdata[i]));
        }
        const float scale = (max_abs > 1e-12f) ? (max_abs / 127.0f) : 1.0f;
        scales[g] = scale;
        const float inv = 1.0f / scale;
        for (std::size_t i = start; i < end; ++i) {
            const float q = std::round(fdata[i] * inv);
            quants[i] = static_cast<std::int8_t>(std::clamp(q, -127.0f, 127.0f));
        }
    }
    return out;
}

StatusOr<std::vector<std::byte>> DecodeInt8Quant(
    std::span<const std::byte> enc, std::size_t raw_size, std::size_t group_size) {
    if (raw_size % sizeof(float) != 0) {
        return Status::Corrupted("invalid raw size for kInt8Quant");
    }
    const std::size_t num_floats = raw_size / sizeof(float);
    const std::size_t gs = std::max<std::size_t>(group_size, 8);
    const std::size_t num_groups = (num_floats + gs - 1) / gs;
    const std::size_t expected_enc = num_groups * sizeof(float) + num_floats;
    if (enc.size() != expected_enc) {
        return Status::Corrupted("kInt8Quant encoded size mismatch");
    }

    std::vector<std::byte> out(raw_size);
    auto* fdata = reinterpret_cast<float*>(out.data());
    const auto* scales = reinterpret_cast<const float*>(enc.data());
    const auto* quants = reinterpret_cast<const std::int8_t*>(enc.data() + num_groups * sizeof(float));

    for (std::size_t g = 0; g < num_groups; ++g) {
        const std::size_t start = g * gs;
        const std::size_t end = std::min(start + gs, num_floats);
        const float scale = scales[g];
        for (std::size_t i = start; i < end; ++i) {
            fdata[i] = static_cast<float>(quants[i]) * scale;
        }
    }
    return out;
}

}  // namespace

StatusOr<std::vector<std::byte>> KvCodec::Compress(
    std::span<const std::byte> src, CompressionType type, std::size_t quant_group_size) {
    CodecHeader hdr{};
    hdr.magic = kCodecMagic;
    hdr.type = static_cast<std::uint8_t>(type);
    hdr.raw_size = src.size();
    hdr.group_size = static_cast<std::uint32_t>(quant_group_size);

    std::vector<std::byte> body;
    if (type == CompressionType::kNone) {
        body.assign(src.begin(), src.end());
    } else if (type == CompressionType::kLzFast) {
        body = EncodeLzFast(src);
        // Fallback to raw if incompressible (avoid expansion).
        if (body.size() >= src.size()) {
            hdr.type = static_cast<std::uint8_t>(CompressionType::kNone);
            body.assign(src.begin(), src.end());
        }
    } else if (type == CompressionType::kInt8Quant) {
        auto q = EncodeInt8Quant(src, quant_group_size);
        if (!q.ok()) return q.status();
        body = std::move(q).value();
    } else {
        return Status::InvalidArgument("unknown compression type");
    }

    std::vector<std::byte> out(sizeof(CodecHeader) + body.size());
    std::memcpy(out.data(), &hdr, sizeof(hdr));
    if (!body.empty()) {
        std::memcpy(out.data() + sizeof(hdr), body.data(), body.size());
    }
    return out;
}

StatusOr<std::vector<std::byte>> KvCodec::Decompress(
    std::span<const std::byte> encoded, CompressionType* out_type) {
    if (encoded.size() < sizeof(CodecHeader)) {
        return Status::Corrupted("encoded buffer smaller than CodecHeader");
    }
    CodecHeader hdr{};
    std::memcpy(&hdr, encoded.data(), sizeof(hdr));
    if (hdr.magic != kCodecMagic) {
        return Status::Corrupted("invalid CodecHeader magic");
    }

    const auto type = static_cast<CompressionType>(hdr.type);
    if (out_type) *out_type = type;
    const auto body = encoded.subspan(sizeof(CodecHeader));

    if (type == CompressionType::kNone) {
        if (body.size() != hdr.raw_size) {
            return Status::Corrupted("raw payload length mismatch");
        }
        return std::vector<std::byte>(body.begin(), body.end());
    }
    if (type == CompressionType::kLzFast) {
        return DecodeLzFast(body, static_cast<std::size_t>(hdr.raw_size));
    }
    if (type == CompressionType::kInt8Quant) {
        return DecodeInt8Quant(body, static_cast<std::size_t>(hdr.raw_size), hdr.group_size);
    }
    return Status::Corrupted("unknown codec type in header");
}

StatusOr<std::vector<std::byte>> TpLayoutConverter::MergeTpShards(
    const std::vector<std::span<const std::byte>>& tp_shards,
    const KvTensorLayout& full_layout) {
    if (tp_shards.empty() || full_layout.num_tokens == 0 ||
        full_layout.total_kv_heads == 0 || full_layout.head_dim == 0 ||
        full_layout.elem_bytes == 0) {
        return Status::InvalidArgument("invalid TP layout or empty shards");
    }
    const std::size_t src_tp = tp_shards.size();
    if (full_layout.total_kv_heads % src_tp != 0) {
        return Status::InvalidArgument("total_kv_heads must be divisible by src_tp");
    }

    const std::size_t heads_per_shard = full_layout.total_kv_heads / src_tp;
    const std::size_t head_bytes = static_cast<std::size_t>(full_layout.head_dim) * full_layout.elem_bytes;
    const std::size_t shard_token_bytes = heads_per_shard * head_bytes;
    const std::size_t full_token_bytes = full_layout.total_kv_heads * head_bytes;
    const std::size_t expected_shard_bytes = shard_token_bytes * full_layout.num_tokens;

    for (const auto& s : tp_shards) {
        if (s.size() != expected_shard_bytes) {
            return Status::InvalidArgument("TP shard byte size mismatch");
        }
    }

    std::vector<std::byte> full(full_token_bytes * full_layout.num_tokens);
    for (std::size_t tok = 0; tok < full_layout.num_tokens; ++tok) {
        for (std::size_t r = 0; r < src_tp; ++r) {
            std::memcpy(full.data() + tok * full_token_bytes + r * shard_token_bytes,
                        tp_shards[r].data() + tok * shard_token_bytes,
                        shard_token_bytes);
        }
    }
    return full;
}

StatusOr<std::vector<std::byte>> TpLayoutConverter::SliceForTpRank(
    std::span<const std::byte> full_tensor,
    const KvTensorLayout& full_layout,
    std::uint32_t dst_tp_size,
    std::uint32_t dst_tp_rank) {
    if (dst_tp_size == 0 || dst_tp_rank >= dst_tp_size ||
        full_layout.total_kv_heads % dst_tp_size != 0) {
        return Status::InvalidArgument("invalid target TP rank/size");
    }
    const std::size_t head_bytes = static_cast<std::size_t>(full_layout.head_dim) * full_layout.elem_bytes;
    const std::size_t full_token_bytes = full_layout.total_kv_heads * head_bytes;
    if (full_tensor.size() != full_token_bytes * full_layout.num_tokens) {
        return Status::InvalidArgument("full tensor byte size mismatch");
    }

    const std::size_t dst_heads = full_layout.total_kv_heads / dst_tp_size;
    const std::size_t dst_token_bytes = dst_heads * head_bytes;
    const std::size_t head_offset_bytes = dst_tp_rank * dst_token_bytes;

    std::vector<std::byte> shard(dst_token_bytes * full_layout.num_tokens);
    for (std::size_t tok = 0; tok < full_layout.num_tokens; ++tok) {
        std::memcpy(shard.data() + tok * dst_token_bytes,
                    full_tensor.data() + tok * full_token_bytes + head_offset_bytes,
                    dst_token_bytes);
    }
    return shard;
}

StatusOr<std::vector<std::byte>> TpLayoutConverter::Reshard(
    const std::vector<std::span<const std::byte>>& src_shards,
    std::uint32_t src_tp_size,
    const KvTensorLayout& base_layout,
    std::uint32_t dst_tp_size,
    std::uint32_t dst_tp_rank) {
    if (src_shards.size() != src_tp_size) {
        return Status::InvalidArgument("src_shards.size() must match src_tp_size");
    }
    auto merged = MergeTpShards(src_shards, base_layout);
    if (!merged.ok()) return merged.status();
    return SliceForTpRank(merged.value(), base_layout, dst_tp_size, dst_tp_rank);
}

StatusOr<std::vector<std::byte>> MlaLayoutConverter::PackCanonical(
    std::span<const std::byte> shared_latent,
    const std::vector<std::span<const std::byte>>& aux_tp_shards,
    const MlaTensorLayout& layout) {
    if (layout.num_tokens == 0 || layout.latent_dim == 0 || layout.elem_bytes == 0) {
        return Status::InvalidArgument("invalid MlaTensorLayout");
    }
    const std::size_t expected_latent =
        static_cast<std::size_t>(layout.num_tokens) * layout.latent_dim * layout.elem_bytes;
    if (shared_latent.size() != expected_latent) {
        return Status::InvalidArgument("shared_latent byte size mismatch");
    }

    std::vector<std::byte> merged_aux;
    if (layout.aux_total_heads > 0) {
        KvTensorLayout aux_l;
        aux_l.num_tokens = layout.num_tokens;
        aux_l.total_kv_heads = layout.aux_total_heads;
        aux_l.head_dim = layout.aux_head_dim;
        aux_l.elem_bytes = layout.elem_bytes;
        auto m = TpLayoutConverter::MergeTpShards(aux_tp_shards, aux_l);
        if (!m.ok()) return m.status();
        merged_aux = std::move(m).value();
    }

    std::vector<std::byte> out(shared_latent.size() + merged_aux.size());
    std::memcpy(out.data(), shared_latent.data(), shared_latent.size());
    if (!merged_aux.empty()) {
        std::memcpy(out.data() + shared_latent.size(), merged_aux.data(), merged_aux.size());
    }
    return out;
}

StatusOr<std::pair<std::vector<std::byte>, std::vector<std::byte>>> MlaLayoutConverter::UnpackForTpRank(
    std::span<const std::byte> canonical_block,
    const MlaTensorLayout& layout,
    std::uint32_t dst_tp_size,
    std::uint32_t dst_tp_rank) {
    if (dst_tp_size == 0 || dst_tp_rank >= dst_tp_size) {
        return Status::InvalidArgument("invalid dst_tp_rank / dst_tp_size");
    }
    const std::size_t latent_bytes =
        static_cast<std::size_t>(layout.num_tokens) * layout.latent_dim * layout.elem_bytes;
    const std::size_t aux_full_bytes =
        static_cast<std::size_t>(layout.num_tokens) * layout.aux_total_heads *
        layout.aux_head_dim * layout.elem_bytes;

    if (canonical_block.size() != latent_bytes + aux_full_bytes) {
        return Status::InvalidArgument("canonical MLA block size mismatch");
    }

    std::vector<std::byte> latent(canonical_block.begin(),
                                  canonical_block.begin() + static_cast<std::ptrdiff_t>(latent_bytes));
    std::vector<std::byte> aux_slice;
    if (layout.aux_total_heads > 0) {
        KvTensorLayout aux_l;
        aux_l.num_tokens = layout.num_tokens;
        aux_l.total_kv_heads = layout.aux_total_heads;
        aux_l.head_dim = layout.aux_head_dim;
        aux_l.elem_bytes = layout.elem_bytes;
        auto s = TpLayoutConverter::SliceForTpRank(
            canonical_block.subspan(latent_bytes), aux_l, dst_tp_size, dst_tp_rank);
        if (!s.ok()) return s.status();
        aux_slice = std::move(s).value();
    }
    return std::make_pair(std::move(latent), std::move(aux_slice));
}

}  // namespace kvcache
