#include "kvcache/codec.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace kvcache {
namespace {

constexpr std::uint32_t kCodecMagic = 0x4B564344u;   // "KVCD"
constexpr std::uint32_t kKivi2dMagic = 0x4B495634u;  // "KIV4"

struct CodecHeader {
    std::uint32_t magic = kCodecMagic;
    std::uint8_t type = 0;
    std::uint8_t reserved[3]{};
    std::uint64_t raw_size = 0;
    std::uint32_t group_size = 0;
    std::uint32_t pad = 0;
};
static_assert(sizeof(CodecHeader) == 24, "CodecHeader must be 24 bytes");

struct AsymGroupMeta {
    float min_val = 0.0f;
    float scale = 1.0f;
};
static_assert(sizeof(AsymGroupMeta) == 8, "AsymGroupMeta must be 8 bytes");

struct Kivi2dHeader {
    std::uint32_t magic = kKivi2dMagic;
    std::uint32_t num_tokens = 0;
    std::uint32_t dim = 0;
    std::uint32_t group_size = 32;
    std::uint8_t is_key_per_channel = 0;
    std::uint8_t pad[7]{};
};
static_assert(sizeof(Kivi2dHeader) == 24, "Kivi2dHeader must be 24 bytes");

// Simple, ultra-fast lossless RLE+literal byte compressor (zero external deps).
std::vector<std::byte> EncodeLzFast(std::span<const std::byte> src) {
    std::vector<std::byte> out;
    out.reserve(src.size() / 2 + 16);
    std::size_t i = 0;
    const std::size_t n = src.size();
    while (i < n) {
        std::size_t run = 1;
        while (i + run < n && run < 130 && src[i + run] == src[i]) {
            ++run;
        }
        if (run >= 4) {
            out.push_back(static_cast<std::byte>(128 + (run - 3)));
            out.push_back(src[i]);
            i += run;
            continue;
        }
        std::size_t lit_start = i;
        std::size_t lit_len = 0;
        while (i < n && lit_len < 128) {
            if (i + 3 < n && src[i] == src[i + 1] && src[i] == src[i + 2] && src[i] == src[i + 3]) {
                break;
            }
            ++i;
            ++lit_len;
        }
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

// Per-group symmetric INT8 quantization for float32 KV tensors (~3.76x ratio).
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

// --- OCP FP8 E4M3 (1 sign, 4 exp bias=7, 3 mantissa; max finite = 448.0f) ---
constexpr float kFp8E4M3Max = 448.0f;

std::uint8_t FloatToFp8E4M3(float x) noexcept {
    const std::uint8_t sign = std::signbit(x) ? 0x80u : 0x00u;
    const float ax = std::fabs(x);
    if (!(ax > 0.0f)) {
        return std::isnan(ax) ? static_cast<std::uint8_t>(sign | 0x7Fu) : sign;
    }
    if (ax >= kFp8E4M3Max) {
        return static_cast<std::uint8_t>(sign | 0x7Eu);
    }
    // Subnormal region: ax < 2^-6 (0.015625f), step = 2^-9 (1/512).
    if (ax < 0.015625f) {
        const int m = static_cast<int>(std::round(ax * 512.0f));
        if (m >= 8) {
            return static_cast<std::uint8_t>(sign | 0x08u);
        }
        return static_cast<std::uint8_t>(sign | (m & 0x07));
    }

    std::uint32_t bits = 0;
    std::memcpy(&bits, &ax, sizeof(bits));
    const int exp32 = static_cast<int>((bits >> 23) & 0xFFu);
    const std::uint32_t mant23 = bits & 0x7FFFFFu;

    int e4 = (exp32 - 127) + 7;
    std::uint32_t m3 = mant23 >> 20;
    const std::uint32_t round_bit = 1u << 19;
    const std::uint32_t sticky = mant23 & ((1u << 19) - 1u);
    if ((mant23 & round_bit) != 0 && (sticky != 0 || (m3 & 1u) != 0)) {
        ++m3;
        if (m3 == 8u) {
            m3 = 0;
            ++e4;
        }
    }
    if (e4 > 15 || (e4 == 15 && m3 >= 7u)) {
        e4 = 15;
        m3 = 6u;
    }
    return static_cast<std::uint8_t>(sign | ((e4 & 0x0F) << 3) | (m3 & 0x07u));
}

const std::array<float, 256>& Fp8E4M3DecodeTable() {
    static const std::array<float, 256> kTable = []() {
        std::array<float, 256> t{};
        for (int b = 0; b < 256; ++b) {
            const float s = (b & 0x80) ? -1.0f : 1.0f;
            const int e = (b >> 3) & 0x0F;
            const int m = b & 0x07;
            if (e == 0) {
                t[static_cast<std::size_t>(b)] = s * (static_cast<float>(m) / 512.0f);
            } else if (e == 15 && m == 7) {
                t[static_cast<std::size_t>(b)] = s * kFp8E4M3Max;
            } else {
                t[static_cast<std::size_t>(b)] =
                    s * std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
            }
        }
        return t;
    }();
    return kTable;
}

StatusOr<std::vector<std::byte>> EncodeFp8E4M3(
    std::span<const std::byte> src, std::size_t group_size) {
    if (src.size() % sizeof(float) != 0) {
        return Status::InvalidArgument("kFp8E4M3 requires float32-aligned payload size");
    }
    const std::size_t num_floats = src.size() / sizeof(float);
    const std::size_t gs = std::max<std::size_t>(group_size, 8);
    const std::size_t num_groups = (num_floats + gs - 1) / gs;

    std::vector<std::byte> out(num_groups * sizeof(float) + num_floats);
    auto* scales = reinterpret_cast<float*>(out.data());
    auto* fp8_bytes = reinterpret_cast<std::uint8_t*>(out.data() + num_groups * sizeof(float));

    const auto* fdata = reinterpret_cast<const float*>(src.data());
    for (std::size_t g = 0; g < num_groups; ++g) {
        const std::size_t start = g * gs;
        const std::size_t end = std::min(start + gs, num_floats);
        float max_abs = 0.0f;
        for (std::size_t i = start; i < end; ++i) {
            max_abs = std::max(max_abs, std::fabs(fdata[i]));
        }
        const float scale = (max_abs > 1e-12f) ? (max_abs / kFp8E4M3Max) : 1.0f;
        scales[g] = scale;
        const float inv = 1.0f / scale;
        for (std::size_t i = start; i < end; ++i) {
            fp8_bytes[i] = FloatToFp8E4M3(fdata[i] * inv);
        }
    }
    return out;
}

StatusOr<std::vector<std::byte>> DecodeFp8E4M3(
    std::span<const std::byte> enc, std::size_t raw_size, std::size_t group_size) {
    if (raw_size % sizeof(float) != 0) {
        return Status::Corrupted("invalid raw size for kFp8E4M3");
    }
    const std::size_t num_floats = raw_size / sizeof(float);
    const std::size_t gs = std::max<std::size_t>(group_size, 8);
    const std::size_t num_groups = (num_floats + gs - 1) / gs;
    const std::size_t expected_enc = num_groups * sizeof(float) + num_floats;
    if (enc.size() != expected_enc) {
        return Status::Corrupted("kFp8E4M3 encoded size mismatch");
    }

    const auto& lut = Fp8E4M3DecodeTable();
    std::vector<std::byte> out(raw_size);
    auto* fdata = reinterpret_cast<float*>(out.data());
    const auto* scales = reinterpret_cast<const float*>(enc.data());
    const auto* fp8_bytes =
        reinterpret_cast<const std::uint8_t*>(enc.data() + num_groups * sizeof(float));

    for (std::size_t g = 0; g < num_groups; ++g) {
        const std::size_t start = g * gs;
        const std::size_t end = std::min(start + gs, num_floats);
        const float scale = scales[g];
        for (std::size_t i = start; i < end; ++i) {
            fdata[i] = lut[fp8_bytes[i]] * scale;
        }
    }
    return out;
}

// --- KIVI-style Per-Group Asymmetric INT4 Quantization (~6.4x ratio from FP32) ---
StatusOr<std::vector<std::byte>> EncodeAsymInt4(
    std::span<const std::byte> src, std::size_t group_size) {
    if (src.size() % sizeof(float) != 0) {
        return Status::InvalidArgument("kAsymInt4 requires float32-aligned payload size");
    }
    const std::size_t num_floats = src.size() / sizeof(float);
    const std::size_t gs = std::max<std::size_t>(group_size, 8);
    const std::size_t num_groups = (num_floats + gs - 1) / gs;
    const std::size_t packed_bytes = (num_floats + 1) / 2;

    std::vector<std::byte> out(num_groups * sizeof(AsymGroupMeta) + packed_bytes, std::byte{0});
    auto* metas = reinterpret_cast<AsymGroupMeta*>(out.data());
    auto* nibbles = reinterpret_cast<std::uint8_t*>(out.data() + num_groups * sizeof(AsymGroupMeta));

    const auto* fdata = reinterpret_cast<const float*>(src.data());
    for (std::size_t g = 0; g < num_groups; ++g) {
        const std::size_t start = g * gs;
        const std::size_t end = std::min(start + gs, num_floats);
        float min_v = fdata[start];
        float max_v = fdata[start];
        for (std::size_t i = start + 1; i < end; ++i) {
            min_v = std::min(min_v, fdata[i]);
            max_v = std::max(max_v, fdata[i]);
        }
        const float span = max_v - min_v;
        const float scale = (span > 1e-12f) ? (span / 15.0f) : 1.0f;
        const float inv = (span > 1e-12f) ? (1.0f / scale) : 0.0f;
        metas[g] = AsymGroupMeta{min_v, scale};

        for (std::size_t i = start; i < end; ++i) {
            const float qf = std::round((fdata[i] - min_v) * inv);
            const auto q = static_cast<std::uint8_t>(std::clamp(qf, 0.0f, 15.0f));
            if ((i & 1u) == 0) {
                nibbles[i >> 1] |= q;
            } else {
                nibbles[i >> 1] |= static_cast<std::uint8_t>(q << 4);
            }
        }
    }
    return out;
}

StatusOr<std::vector<std::byte>> DecodeAsymInt4(
    std::span<const std::byte> enc, std::size_t raw_size, std::size_t group_size) {
    if (raw_size % sizeof(float) != 0) {
        return Status::Corrupted("invalid raw size for kAsymInt4");
    }
    const std::size_t num_floats = raw_size / sizeof(float);
    const std::size_t gs = std::max<std::size_t>(group_size, 8);
    const std::size_t num_groups = (num_floats + gs - 1) / gs;
    const std::size_t packed_bytes = (num_floats + 1) / 2;
    const std::size_t expected_enc = num_groups * sizeof(AsymGroupMeta) + packed_bytes;
    if (enc.size() != expected_enc) {
        return Status::Corrupted("kAsymInt4 encoded size mismatch");
    }

    std::vector<std::byte> out(raw_size);
    auto* fdata = reinterpret_cast<float*>(out.data());
    const auto* metas = reinterpret_cast<const AsymGroupMeta*>(enc.data());
    const auto* nibbles =
        reinterpret_cast<const std::uint8_t*>(enc.data() + num_groups * sizeof(AsymGroupMeta));

    for (std::size_t g = 0; g < num_groups; ++g) {
        const std::size_t start = g * gs;
        const std::size_t end = std::min(start + gs, num_floats);
        const float min_v = metas[g].min_val;
        const float scale = metas[g].scale;
        for (std::size_t i = start; i < end; ++i) {
            const std::uint8_t byte_v = nibbles[i >> 1];
            const std::uint8_t q = ((i & 1u) == 0) ? (byte_v & 0x0Fu) : ((byte_v >> 4) & 0x0Fu);
            fdata[i] = min_v + static_cast<float>(q) * scale;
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
        if (body.size() >= src.size()) {
            hdr.type = static_cast<std::uint8_t>(CompressionType::kNone);
            body.assign(src.begin(), src.end());
        }
    } else if (type == CompressionType::kInt8Quant) {
        auto q = EncodeInt8Quant(src, quant_group_size);
        if (!q.ok()) return q.status();
        body = std::move(q).value();
    } else if (type == CompressionType::kFp8E4M3) {
        auto q = EncodeFp8E4M3(src, quant_group_size);
        if (!q.ok()) return q.status();
        body = std::move(q).value();
    } else if (type == CompressionType::kAsymInt4) {
        auto q = EncodeAsymInt4(src, quant_group_size);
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
    if (type == CompressionType::kFp8E4M3) {
        return DecodeFp8E4M3(body, static_cast<std::size_t>(hdr.raw_size), hdr.group_size);
    }
    if (type == CompressionType::kAsymInt4) {
        return DecodeAsymInt4(body, static_cast<std::size_t>(hdr.raw_size), hdr.group_size);
    }
    return Status::Corrupted("unknown codec type in header");
}

StatusOr<std::vector<std::byte>> KvCodec::QuantizeKivi2dInt4Fp32(
    std::span<const float> matrix,
    std::uint32_t num_tokens,
    std::uint32_t dim,
    bool is_key_per_channel,
    std::uint32_t group_size) {
    const std::size_t total = static_cast<std::size_t>(num_tokens) * dim;
    if (num_tokens == 0 || dim == 0 || matrix.size() != total) {
        return Status::InvalidArgument("invalid 2D matrix dimensions for QuantizeKivi2dInt4Fp32");
    }
    const std::uint32_t gs = std::max<std::uint32_t>(group_size, 4u);
    const std::size_t num_metas = is_key_per_channel
        ? (static_cast<std::size_t>((num_tokens + gs - 1) / gs) * dim)
        : (static_cast<std::size_t>(num_tokens) * ((dim + gs - 1) / gs));
    const std::size_t packed_bytes = (total + 1) / 2;

    std::vector<std::byte> out(
        sizeof(Kivi2dHeader) + num_metas * sizeof(AsymGroupMeta) + packed_bytes, std::byte{0});

    Kivi2dHeader hdr{};
    hdr.magic = kKivi2dMagic;
    hdr.num_tokens = num_tokens;
    hdr.dim = dim;
    hdr.group_size = gs;
    hdr.is_key_per_channel = is_key_per_channel ? 1 : 0;
    std::memcpy(out.data(), &hdr, sizeof(hdr));

    auto* metas = reinterpret_cast<AsymGroupMeta*>(out.data() + sizeof(Kivi2dHeader));
    auto* nibbles = reinterpret_cast<std::uint8_t*>(
        out.data() + sizeof(Kivi2dHeader) + num_metas * sizeof(AsymGroupMeta));

    auto set_nibble = [nibbles](std::size_t idx, std::uint8_t q) {
        if ((idx & 1u) == 0) {
            nibbles[idx >> 1] |= q;
        } else {
            nibbles[idx >> 1] |= static_cast<std::uint8_t>(q << 4);
        }
    };

    if (is_key_per_channel) {
        // Key tensor: quantize PER-CHANNEL across token windows [tg*gs .. (tg+1)*gs)
        const std::uint32_t t_groups = (num_tokens + gs - 1) / gs;
        for (std::uint32_t tg = 0; tg < t_groups; ++tg) {
            const std::uint32_t t_start = tg * gs;
            const std::uint32_t t_end = std::min(t_start + gs, num_tokens);
            for (std::uint32_t c = 0; c < dim; ++c) {
                float min_v = matrix[static_cast<std::size_t>(t_start) * dim + c];
                float max_v = min_v;
                for (std::uint32_t t = t_start + 1; t < t_end; ++t) {
                    const float v = matrix[static_cast<std::size_t>(t) * dim + c];
                    min_v = std::min(min_v, v);
                    max_v = std::max(max_v, v);
                }
                const float span = max_v - min_v;
                const float scale = (span > 1e-12f) ? (span / 15.0f) : 1.0f;
                const float inv = (span > 1e-12f) ? (1.0f / scale) : 0.0f;
                metas[static_cast<std::size_t>(tg) * dim + c] = AsymGroupMeta{min_v, scale};

                for (std::uint32_t t = t_start; t < t_end; ++t) {
                    const std::size_t flat = static_cast<std::size_t>(t) * dim + c;
                    const float qf = std::round((matrix[flat] - min_v) * inv);
                    set_nibble(flat, static_cast<std::uint8_t>(std::clamp(qf, 0.0f, 15.0f)));
                }
            }
        }
    } else {
        // Value tensor: quantize PER-TOKEN across channel windows [cg*gs .. (cg+1)*gs)
        const std::uint32_t c_groups = (dim + gs - 1) / gs;
        for (std::uint32_t t = 0; t < num_tokens; ++t) {
            for (std::uint32_t cg = 0; cg < c_groups; ++cg) {
                const std::uint32_t c_start = cg * gs;
                const std::uint32_t c_end = std::min(c_start + gs, dim);
                float min_v = matrix[static_cast<std::size_t>(t) * dim + c_start];
                float max_v = min_v;
                for (std::uint32_t c = c_start + 1; c < c_end; ++c) {
                    const float v = matrix[static_cast<std::size_t>(t) * dim + c];
                    min_v = std::min(min_v, v);
                    max_v = std::max(max_v, v);
                }
                const float span = max_v - min_v;
                const float scale = (span > 1e-12f) ? (span / 15.0f) : 1.0f;
                const float inv = (span > 1e-12f) ? (1.0f / scale) : 0.0f;
                metas[static_cast<std::size_t>(t) * c_groups + cg] = AsymGroupMeta{min_v, scale};

                for (std::uint32_t c = c_start; c < c_end; ++c) {
                    const std::size_t flat = static_cast<std::size_t>(t) * dim + c;
                    const float qf = std::round((matrix[flat] - min_v) * inv);
                    set_nibble(flat, static_cast<std::uint8_t>(std::clamp(qf, 0.0f, 15.0f)));
                }
            }
        }
    }
    return out;
}

StatusOr<std::vector<float>> KvCodec::DequantizeKivi2dInt4Fp32(
    std::span<const std::byte> encoded) {
    if (encoded.size() < sizeof(Kivi2dHeader)) {
        return Status::Corrupted("encoded KIVI buffer smaller than header");
    }
    Kivi2dHeader hdr{};
    std::memcpy(&hdr, encoded.data(), sizeof(hdr));
    if (hdr.magic != kKivi2dMagic || hdr.num_tokens == 0 || hdr.dim == 0 || hdr.group_size == 0) {
        return Status::Corrupted("invalid Kivi2dHeader");
    }

    const std::size_t total = static_cast<std::size_t>(hdr.num_tokens) * hdr.dim;
    const bool per_channel = (hdr.is_key_per_channel != 0);
    const std::size_t num_metas = per_channel
        ? (static_cast<std::size_t>((hdr.num_tokens + hdr.group_size - 1) / hdr.group_size) * hdr.dim)
        : (static_cast<std::size_t>(hdr.num_tokens) * ((hdr.dim + hdr.group_size - 1) / hdr.group_size));
    const std::size_t packed_bytes = (total + 1) / 2;

    if (encoded.size() != sizeof(Kivi2dHeader) + num_metas * sizeof(AsymGroupMeta) + packed_bytes) {
        return Status::Corrupted("KIVI 2D encoded byte length mismatch");
    }

    const auto* metas = reinterpret_cast<const AsymGroupMeta*>(encoded.data() + sizeof(Kivi2dHeader));
    const auto* nibbles = reinterpret_cast<const std::uint8_t*>(
        encoded.data() + sizeof(Kivi2dHeader) + num_metas * sizeof(AsymGroupMeta));

    auto get_nibble = [nibbles](std::size_t idx) -> std::uint8_t {
        const std::uint8_t b = nibbles[idx >> 1];
        return ((idx & 1u) == 0) ? (b & 0x0Fu) : ((b >> 4) & 0x0Fu);
    };

    std::vector<float> out(total);
    if (per_channel) {
        for (std::uint32_t t = 0; t < hdr.num_tokens; ++t) {
            const std::uint32_t tg = t / hdr.group_size;
            for (std::uint32_t c = 0; c < hdr.dim; ++c) {
                const auto& m = metas[static_cast<std::size_t>(tg) * hdr.dim + c];
                const std::size_t flat = static_cast<std::size_t>(t) * hdr.dim + c;
                out[flat] = m.min_val + static_cast<float>(get_nibble(flat)) * m.scale;
            }
        }
    } else {
        const std::uint32_t c_groups = (hdr.dim + hdr.group_size - 1) / hdr.group_size;
        for (std::uint32_t t = 0; t < hdr.num_tokens; ++t) {
            for (std::uint32_t c = 0; c < hdr.dim; ++c) {
                const std::uint32_t cg = c / hdr.group_size;
                const auto& m = metas[static_cast<std::size_t>(t) * c_groups + cg];
                const std::size_t flat = static_cast<std::size_t>(t) * hdr.dim + c;
                out[flat] = m.min_val + static_cast<float>(get_nibble(flat)) * m.scale;
            }
        }
    }
    return out;
}

Status RopePositionConverter::ShiftKeyChunkFp32(
    std::span<float> key_tensor,
    std::uint32_t num_tokens,
    std::uint32_t num_kv_heads,
    std::uint32_t head_dim,
    std::int64_t cached_start_pos,
    std::int64_t target_start_pos,
    float rope_theta,
    bool neox_half_split_style) {
    if (num_tokens == 0 || num_kv_heads == 0 || head_dim == 0 || (head_dim % 2) != 0) {
        return Status::InvalidArgument("ShiftKeyChunkFp32 requires non-zero dims and even head_dim");
    }
    const std::size_t expected =
        static_cast<std::size_t>(num_tokens) * num_kv_heads * head_dim;
    if (key_tensor.size() != expected) {
        return Status::InvalidArgument("key_tensor size mismatch in ShiftKeyChunkFp32");
    }
    const std::int64_t delta_pos = target_start_pos - cached_start_pos;
    if (delta_pos == 0) return Status::Ok();

    const std::uint32_t half_dim = head_dim / 2;
    std::vector<float> cos_tbl(half_dim);
    std::vector<float> sin_tbl(half_dim);
    for (std::uint32_t i = 0; i < half_dim; ++i) {
        const double inv_freq = std::pow(
            static_cast<double>(rope_theta),
            -2.0 * static_cast<double>(i) / static_cast<double>(head_dim));
        const double angle = static_cast<double>(delta_pos) * inv_freq;
        cos_tbl[i] = static_cast<float>(std::cos(angle));
        sin_tbl[i] = static_cast<float>(std::sin(angle));
    }

    const std::size_t total_heads = static_cast<std::size_t>(num_tokens) * num_kv_heads;
    for (std::size_t th = 0; th < total_heads; ++th) {
        float* head_ptr = key_tensor.data() + th * head_dim;
        if (neox_half_split_style) {
            for (std::uint32_t i = 0; i < half_dim; ++i) {
                const float x0 = head_ptr[i];
                const float x1 = head_ptr[i + half_dim];
                head_ptr[i] = x0 * cos_tbl[i] - x1 * sin_tbl[i];
                head_ptr[i + half_dim] = x0 * sin_tbl[i] + x1 * cos_tbl[i];
            }
        } else {
            for (std::uint32_t i = 0; i < half_dim; ++i) {
                const float x0 = head_ptr[2 * i];
                const float x1 = head_ptr[2 * i + 1];
                head_ptr[2 * i] = x0 * cos_tbl[i] - x1 * sin_tbl[i];
                head_ptr[2 * i + 1] = x0 * sin_tbl[i] + x1 * cos_tbl[i];
            }
        }
    }
    return Status::Ok();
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
