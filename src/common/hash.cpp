#include "kvcache/types.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>

namespace kvcache {
namespace {

// Self-contained FIPS 180-4 SHA-256 implementation (zero external dependencies).
class Sha256 {
public:
    Sha256() { Reset(); }

    void Reset() {
        state_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                  0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        bit_len_ = 0;
        buf_len_ = 0;
    }

    void Update(const void* data, std::size_t len) {
        const auto* p = static_cast<const std::uint8_t*>(data);
        while (len > 0) {
            const std::size_t take = std::min(len, 64 - buf_len_);
            std::memcpy(buf_.data() + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            len -= take;
            bit_len_ += static_cast<std::uint64_t>(take) * 8;
            if (buf_len_ == 64) {
                Transform(buf_.data());
                buf_len_ = 0;
            }
        }
    }

    void UpdateU32(std::uint32_t v) {
        std::uint8_t b[4] = {
            static_cast<std::uint8_t>((v >> 24) & 0xFF),
            static_cast<std::uint8_t>((v >> 16) & 0xFF),
            static_cast<std::uint8_t>((v >> 8) & 0xFF),
            static_cast<std::uint8_t>(v & 0xFF),
        };
        Update(b, 4);
    }

    void UpdateField(std::string_view s) {
        UpdateU32(static_cast<std::uint32_t>(s.size()));
        if (!s.empty()) Update(s.data(), s.size());
    }

    std::array<std::uint8_t, 32> Finalize() {
        const std::uint64_t total_bits = bit_len_;
        const std::uint8_t pad_one = 0x80;
        Update(&pad_one, 1);
        const std::uint8_t zero = 0x00;
        while (buf_len_ != 56) {
            Update(&zero, 1);
        }
        std::uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[7 - i] = static_cast<std::uint8_t>((total_bits >> (i * 8)) & 0xFF);
        }
        Update(len_be, 8);

        std::array<std::uint8_t, 32> out{};
        for (std::size_t i = 0; i < 8; ++i) {
            out[i * 4 + 0] = static_cast<std::uint8_t>((state_[i] >> 24) & 0xFF);
            out[i * 4 + 1] = static_cast<std::uint8_t>((state_[i] >> 16) & 0xFF);
            out[i * 4 + 2] = static_cast<std::uint8_t>((state_[i] >> 8) & 0xFF);
            out[i * 4 + 3] = static_cast<std::uint8_t>(state_[i] & 0xFF);
        }
        return out;
    }

private:
    static constexpr std::uint32_t Rotr(std::uint32_t x, std::uint32_t n) noexcept {
        return (x >> n) | (x << (32 - n));
    }

    void Transform(const std::uint8_t block[64]) {
        static constexpr std::uint32_t kK[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };

        std::uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<std::uint32_t>(block[i * 4 + 0]) << 24) |
                   (static_cast<std::uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<std::uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<std::uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const std::uint32_t s0 = Rotr(w[i - 15], 7) ^ Rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const std::uint32_t s1 = Rotr(w[i - 2], 17) ^ Rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        std::uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        std::uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];

        for (int i = 0; i < 64; ++i) {
            const std::uint32_t S1 = Rotr(e, 6) ^ Rotr(e, 11) ^ Rotr(e, 25);
            const std::uint32_t ch = (e & f) ^ ((~e) & g);
            const std::uint32_t temp1 = h + S1 + ch + kK[i] + w[i];
            const std::uint32_t S0 = Rotr(a, 2) ^ Rotr(a, 13) ^ Rotr(a, 22);
            const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t temp2 = S0 + maj;

            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }

        state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
        state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
    }

    std::array<std::uint32_t, 8> state_{};
    std::array<std::uint8_t, 64> buf_{};
    std::uint64_t bit_len_ = 0;
    std::size_t buf_len_ = 0;
};

int HexVal(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

}  // namespace

std::string BlockKey::ToHex() const {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (std::size_t i = 0; i < 32; ++i) {
        out[i * 2] = kHex[(bytes[i] >> 4) & 0x0F];
        out[i * 2 + 1] = kHex[bytes[i] & 0x0F];
    }
    return out;
}

std::optional<BlockKey> BlockKey::FromHex(std::string_view hex) {
    if (hex.size() != 64) return std::nullopt;
    BlockKey k;
    for (std::size_t i = 0; i < 32; ++i) {
        const int hi = HexVal(hex[i * 2]);
        const int lo = HexVal(hex[i * 2 + 1]);
        if (hi < 0 || lo < 0) return std::nullopt;
        k.bytes[i] = static_cast<std::uint8_t>((hi << 4) | lo);
    }
    return k;
}

BlockKey ComputePrefixBlockKey(const PrefixKeyParams& params) {
    Sha256 h;
    h.UpdateField("kvcache.v1");
    h.UpdateField(params.namespace_id);
    h.UpdateField(params.model_id);
    h.UpdateField(params.kv_layout_sig);
    h.UpdateU32(params.layer_group_id);
    if (params.parent_key.has_value()) {
        const std::uint8_t has_parent = 1;
        h.Update(&has_parent, 1);
        h.Update(params.parent_key->bytes.data(), params.parent_key->bytes.size());
    } else {
        const std::uint8_t has_parent = 0;
        h.Update(&has_parent, 1);
    }
    h.UpdateU32(static_cast<std::uint32_t>(params.token_ids.size()));
    for (std::int32_t tok : params.token_ids) {
        h.UpdateU32(static_cast<std::uint32_t>(tok));
    }
    BlockKey out;
    out.bytes = h.Finalize();
    return out;
}

BlockKey ComputeChunkBlockKey(const ChunkKeyParams& params) {
    Sha256 h;
    h.UpdateField("kvcache.chunk.v1");
    h.UpdateField(params.namespace_id);
    h.UpdateField(params.model_id);
    h.UpdateField(params.kv_layout_sig);
    h.UpdateU32(params.layer_group_id);
    h.UpdateU32(static_cast<std::uint32_t>(params.token_ids.size()));
    for (std::int32_t tok : params.token_ids) {
        h.UpdateU32(static_cast<std::uint32_t>(tok));
    }
    BlockKey out;
    out.bytes = h.Finalize();
    return out;
}

BlockKey ComputeHybridStateKey(const BlockKey& prefix_tail_key,
                               std::string_view state_tag) {
    Sha256 h;
    h.UpdateField("kvcache.hybrid_state.v1");
    h.Update(prefix_tail_key.bytes.data(), prefix_tail_key.bytes.size());
    h.UpdateField(state_tag);
    BlockKey out;
    out.bytes = h.Finalize();
    return out;
}

BlockKey HashBytesToBlockKey(std::span<const std::byte> data) {
    Sha256 h;
    h.Update(data.data(), data.size());
    BlockKey out;
    out.bytes = h.Finalize();
    return out;
}

BlockKey HashStringToBlockKey(std::string_view s) {
    return HashBytesToBlockKey({reinterpret_cast<const std::byte*>(s.data()), s.size()});
}

}  // namespace kvcache
