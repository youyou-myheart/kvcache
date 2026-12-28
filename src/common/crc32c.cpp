#include "common/crc32c.hpp"

#include <array>

namespace kvcache::internal {
namespace {

constexpr std::uint32_t kPoly = 0x82F63B78u;

const std::array<std::uint32_t, 256>& CrcTable() noexcept {
    static const std::array<std::uint32_t, 256> kTable = [] {
        std::array<std::uint32_t, 256> t{};
        for (std::uint32_t i = 0; i < 256; ++i) {
            std::uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (kPoly ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    return kTable;
}

}  // namespace

std::uint32_t Crc32c(const void* data, std::size_t len, std::uint32_t init) noexcept {
    const auto* p = static_cast<const std::uint8_t*>(data);
    std::uint32_t crc = ~init;
    const auto& table = CrcTable();
    for (std::size_t i = 0; i < len; ++i) {
        crc = table[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
    }
    return ~crc;
}

}  // namespace kvcache::internal
