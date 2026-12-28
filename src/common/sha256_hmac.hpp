#pragma once

#include "kvcache/types.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <string_view>

namespace kvcache::internal {

// Computes SHA-256 hex digest using the library's built-in SHA-256 engine.
inline std::string Sha256Hex(std::string_view data) {
    return HashStringToBlockKey(data).ToHex();
}

// Computes HMAC-SHA256(key, msg) returning 32 raw bytes (for AWS SigV4 signing).
inline std::array<std::uint8_t, 32> HmacSha256(std::string_view key, std::string_view msg) {
    std::array<std::uint8_t, 64> block{};
    if (key.size() > 64) {
        auto kh = HashStringToBlockKey(key);
        std::memcpy(block.data(), kh.bytes.data(), 32);
    } else {
        std::memcpy(block.data(), key.data(), key.size());
    }

    std::string inner;
    inner.reserve(64 + msg.size());
    for (std::size_t i = 0; i < 64; ++i) {
        inner.push_back(static_cast<char>(block[i] ^ 0x36u));
    }
    inner.append(msg);
    const auto inner_hash = HashStringToBlockKey(inner);

    std::string outer;
    outer.reserve(64 + 32);
    for (std::size_t i = 0; i < 64; ++i) {
        outer.push_back(static_cast<char>(block[i] ^ 0x5cu));
    }
    outer.append(reinterpret_cast<const char*>(inner_hash.bytes.data()), 32);
    return HashStringToBlockKey(outer).bytes;
}

inline std::string BytesToHex(const std::array<std::uint8_t, 32>& b) {
    BlockKey k;
    k.bytes = b;
    return k.ToHex();
}

}  // namespace kvcache::internal
