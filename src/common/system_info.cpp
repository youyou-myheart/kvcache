#include "common/system_info.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <sys/statvfs.h>
#include <thread>
#include <unistd.h>

#if defined(__APPLE__)
#include <mach/mach.h>
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <sys/sysinfo.h>
#endif

namespace kvcache::internal {

HostResources DetectHostResources() {
    HostResources res;
    res.cpu_cores = std::max(1u, std::thread::hardware_concurrency());

    char hbuf[256]{};
    if (::gethostname(hbuf, sizeof(hbuf) - 1) == 0) {
        res.hostname = hbuf;
    } else {
        res.hostname = "host";
    }

#if defined(__APPLE__)
    std::uint64_t memsize = 0;
    std::size_t len = sizeof(memsize);
    if (::sysctlbyname("hw.memsize", &memsize, &len, nullptr, 0) == 0 && memsize > 0) {
        res.total_ram_bytes = memsize;
    }
    mach_port_t host_port = mach_host_self();
    vm_size_t page_size = 4096;
    host_page_size(host_port, &page_size);
    vm_statistics64_data_t vm_stat{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(host_port, HOST_VM_INFO64,
                          reinterpret_cast<host_info64_t>(&vm_stat), &count) == KERN_SUCCESS) {
        const std::uint64_t free_or_inactive =
            static_cast<std::uint64_t>(vm_stat.free_count + vm_stat.inactive_count) *
            static_cast<std::uint64_t>(page_size);
        res.available_ram_bytes = std::max<std::uint64_t>(free_or_inactive, res.total_ram_bytes / 4);
    } else {
        res.available_ram_bytes = res.total_ram_bytes / 2;
    }
#elif defined(__linux__)
    struct sysinfo si{};
    if (::sysinfo(&si) == 0) {
        res.total_ram_bytes = static_cast<std::uint64_t>(si.totalram) * si.mem_unit;
        res.available_ram_bytes = static_cast<std::uint64_t>(si.freeram + si.bufferram) * si.mem_unit;
    }
    std::ifstream meminfo("/proc/meminfo");
    std::string key, unit;
    std::uint64_t val_kb = 0;
    while (meminfo >> key >> val_kb) {
        std::getline(meminfo, unit);
        if (key == "MemTotal:") res.total_ram_bytes = val_kb * 1024ULL;
        else if (key == "MemAvailable:") res.available_ram_bytes = val_kb * 1024ULL;
    }
#endif

    if (res.total_ram_bytes == 0) {
        res.total_ram_bytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;
    }
    if (res.available_ram_bytes == 0 || res.available_ram_bytes > res.total_ram_bytes) {
        res.available_ram_bytes = res.total_ram_bytes / 2;
    }
    return res;
}

StatusOr<DiskSpaceInfo> DetectDiskSpace(const std::string& dir_path) {
    if (dir_path.empty()) {
        return Status::InvalidArgument("empty disk path");
    }
    std::error_code ec;
    std::filesystem::create_directories(dir_path, ec);
    if (ec) {
        return Status::IoError("failed to create disk directory '" + dir_path + "': " + ec.message());
    }

    struct statvfs vfs{};
    if (::statvfs(dir_path.c_str(), &vfs) != 0) {
        return Status::IoError("statvfs failed on directory: " + dir_path);
    }
    DiskSpaceInfo info;
    info.total_bytes = static_cast<std::uint64_t>(vfs.f_blocks) * vfs.f_frsize;
    info.available_bytes = static_cast<std::uint64_t>(vfs.f_bavail) * vfs.f_frsize;
    return info;
}

StatusOr<std::size_t> ParseByteQuotaSpec(
    std::string_view spec,
    std::uint64_t reference_bytes,
    double default_auto_ratio) {
    // Trim whitespace
    while (!spec.empty() && std::isspace(static_cast<unsigned char>(spec.front()))) spec.remove_prefix(1);
    while (!spec.empty() && std::isspace(static_cast<unsigned char>(spec.back()))) spec.remove_suffix(1);

    if (spec.empty() || spec == "auto" || spec == "AUTO") {
        return static_cast<std::size_t>(static_cast<double>(reference_bytes) * default_auto_ratio);
    }

    std::string lower;
    lower.reserve(spec.size());
    for (char c : spec) lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));

    if (lower == "0" || lower == "off" || lower == "none" || lower == "disable") {
        return static_cast<std::size_t>(0);
    }

    if (lower.rfind("auto:", 0) == 0) {
        lower = lower.substr(5);
    }

    if (!lower.empty() && lower.back() == '%') {
        try {
            const double pct = std::stod(lower.substr(0, lower.size() - 1));
            if (pct <= 0.0 || pct > 100.0) {
                return Status::InvalidArgument("percentage quota must be in (0, 100]");
            }
            return static_cast<std::size_t>(static_cast<double>(reference_bytes) * (pct / 100.0));
        } catch (...) {
            return Status::InvalidArgument("invalid percentage quota: " + std::string(spec));
        }
    }

    // Parse number + unit suffix (B, K/KB/KiB, M/MB/MiB, G/GB/GiB, T/TB/TiB)
    std::size_t pos = 0;
    while (pos < lower.size() &&
           (std::isdigit(static_cast<unsigned char>(lower[pos])) || lower[pos] == '.')) {
        ++pos;
    }
    if (pos == 0) {
        return Status::InvalidArgument("invalid byte quota spec: " + std::string(spec));
    }

    double val = 0.0;
    try {
        val = std::stod(lower.substr(0, pos));
    } catch (...) {
        return Status::InvalidArgument("invalid numeric quota: " + std::string(spec));
    }

    std::string unit = lower.substr(pos);
    while (!unit.empty() && std::isspace(static_cast<unsigned char>(unit.front()))) {
        unit.erase(unit.begin());
    }

    std::uint64_t mult = 1;
    if (unit.empty() || unit == "b") mult = 1;
    else if (unit == "k" || unit == "kb" || unit == "kib") mult = 1024ULL;
    else if (unit == "m" || unit == "mb" || unit == "mib") mult = 1024ULL * 1024ULL;
    else if (unit == "g" || unit == "gb" || unit == "gib") mult = 1024ULL * 1024ULL * 1024ULL;
    else if (unit == "t" || unit == "tb" || unit == "tib") mult = 1024ULL * 1024ULL * 1024ULL * 1024ULL;
    else return Status::InvalidArgument("unknown byte unit '" + unit + "' in " + std::string(spec));

    return static_cast<std::size_t>(val * static_cast<double>(mult));
}

std::string DefaultAutoNodeId() {
    static std::atomic<std::uint64_t> instance_seq{0};
    const std::uint64_t seq = instance_seq.fetch_add(1, std::memory_order_relaxed);
    auto host = DetectHostResources();
    return host.hostname + "-" + std::to_string(::getpid()) + "-" + std::to_string(seq);
}

}  // namespace kvcache::internal
