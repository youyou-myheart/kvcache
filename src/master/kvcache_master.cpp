#include "kvcache/distributed.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <iostream>
#include <string>
#include <thread>

namespace {

std::atomic<bool> g_stop{false};

void OnSignal(int) {
    g_stop.store(true, std::memory_order_release);
}

void PrintUsage(const char* prog) {
    std::cout << "Usage: " << prog << " [OPTIONS]\n"
              << "  --listen=HOST:PORT       Bind address (default: 0.0.0.0:9200)\n"
              << "  --lease-ttl-ms=N         Default node/block lease TTL in ms (default: 15000)\n"
              << "  --load-penalty=F         PrefixAffinityRouter load penalty weight (default: 4.0)\n"
              << "  --help                   Show this help message\n";
}

}  // namespace

int main(int argc, char** argv) {
    kvcache::DirectoryServerConfig cfg;
    cfg.bind_host = "0.0.0.0";
    cfg.bind_port = 9200;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            PrintUsage(argv[0]);
            return 0;
        }
        if (arg.rfind("--listen=", 0) == 0) {
            std::string hp = arg.substr(9);
            auto colon = hp.rfind(':');
            if (colon == std::string::npos) {
                std::cerr << "Invalid --listen format, expected HOST:PORT\n";
                return 2;
            }
            cfg.bind_host = hp.substr(0, colon);
            cfg.bind_port = static_cast<std::uint16_t>(std::stoi(hp.substr(colon + 1)));
        } else if (arg.rfind("--lease-ttl-ms=", 0) == 0) {
            cfg.default_lease_ttl_ms = static_cast<std::uint32_t>(std::stoul(arg.substr(15)));
        } else if (arg.rfind("--load-penalty=", 0) == 0) {
            cfg.router_load_penalty_weight = std::stod(arg.substr(15));
        } else if (arg.rfind("--state-file=", 0) == 0) {
            cfg.state_file = arg.substr(13);
        }
    }

    auto srv_or = kvcache::ClusterDirectoryServer::Start(cfg);
    if (!srv_or.ok()) {
        std::cerr << "Failed to start kvcache_master: " << srv_or.status().message() << "\n";
        return 1;
    }

    std::signal(SIGINT, OnSignal);
    std::signal(SIGTERM, OnSignal);

    std::cout << "kvcache_master listening on " << srv_or.value()->Endpoint()
              << " (lease_ttl_ms=" << cfg.default_lease_ttl_ms << ")" << std::endl;

    while (!g_stop.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    srv_or.value()->Stop();
    std::cout << "kvcache_master stopped cleanly." << std::endl;
    return 0;
}
