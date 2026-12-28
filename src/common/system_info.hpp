#pragma once

#include "kvcache/types.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace kvcache::internal {

struct HostResources {
    std::uint64_t total_ram_bytes = 0;
    std::uint64_t available_ram_bytes = 0;
    std::uint32_t cpu_cores = 1;
    std::string hostname;
};

struct DiskSpaceInfo {
    std::uint64_t total_bytes = 0;
    std::uint64_t available_bytes = 0;
};

HostResources DetectHostResources();
StatusOr<DiskSpaceInfo> DetectDiskSpace(const std::string& dir_path);

// Parses human-readable byte specs:
//   - Exact/units: "512MiB", "16GiB", "4GB", "1048576", "0"
//   - Auto percentage of reference_bytes: "auto:25%", "auto", "25%"
StatusOr<std::size_t> ParseByteQuotaSpec(
    std::string_view spec,
    std::uint64_t reference_bytes,
    double default_auto_ratio = 0.25);

std::string DefaultAutoNodeId();

}  // namespace kvcache::internal
