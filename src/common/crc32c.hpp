#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace kvcache::internal {

std::uint32_t Crc32c(const void* data, std::size_t len, std::uint32_t init = 0) noexcept;

inline std::uint32_t Crc32c(std::span<const std::byte> data, std::uint32_t init = 0) noexcept {
    return Crc32c(data.data(), data.size(), init);
}

}  // namespace kvcache::internal
