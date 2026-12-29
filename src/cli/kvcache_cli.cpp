#include "common/system_info.hpp"
#include "kvcache/client.hpp"
#include "kvcache/distributed.hpp"

#include <arpa/inet.h>
#include <iomanip>
#include <iostream>
#include <netdb.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

namespace {

void PrintUsage(const char* prog) {
    std::cout
        << "Usage: " << prog << " <command> [options] [args...]\n\n"
        << "Commands:\n"
        << "  inspect-host [DIR...]                 Show detected host RAM, CPUs, and disk free space\n"
        << "  cluster-status --master=URL           Query kvcache_master health, live nodes & metrics\n"
        << "  route --master=URL KEY [KEY...]       Query cache-aware prefix routing decision\n"
        << "  put --config=DSL KEY VALUE            Store a string key/value via turnkey Client\n"
        << "  get --config=DSL KEY                  Retrieve a string key via turnkey Client\n"
        << "  export-pack --config=DSL FILE KEY...  Export keys into a portable .kvpack file\n"
        << "  warmup-pack --config=DSL FILE         Warmup L1/L2/L3 from a .kvpack file\n";
}

std::string HttpGetUrl(const std::string& url, const std::string& path) {
    std::string rest = url;
    if (rest.rfind("http://", 0) == 0) rest = rest.substr(7);
    auto comma = rest.find(',');
    if (comma != std::string::npos) rest = rest.substr(0, comma);
    auto slash = rest.find('/');
    if (slash != std::string::npos) rest = rest.substr(0, slash);

    std::string host = rest;
    std::string port = "9200";
    auto colon = rest.rfind(':');
    if (colon != std::string::npos) {
        host = rest.substr(0, colon);
        port = rest.substr(colon + 1);
    }

    struct addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo* res = nullptr;
    if (::getaddrinfo(host.c_str(), port.c_str(), &hints, &res) != 0 || !res) return "";

    int fd = -1;
    for (auto* p = res; p != nullptr; p = p->ai_next) {
        fd = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (fd < 0) continue;
        if (::connect(fd, p->ai_addr, p->ai_addrlen) == 0) break;
        ::close(fd);
        fd = -1;
    }
    ::freeaddrinfo(res);
    if (fd < 0) return "";

    std::string req = "GET " + path + " HTTP/1.1\r\nHost: " + rest + "\r\nConnection: close\r\n\r\n";
    (void)::send(fd, req.data(), req.size(), 0);
    std::string raw;
    char buf[4096];
    while (true) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<std::size_t>(n));
    }
    ::close(fd);

    auto hdr_end = raw.find("\r\n\r\n");
    return (hdr_end == std::string::npos) ? "" : raw.substr(hdr_end + 4);
}

double ToGiB(std::uint64_t bytes) {
    return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        PrintUsage(argv[0]);
        return 1;
    }

    std::string cmd = argv[1];
    if (cmd == "--help" || cmd == "-h" || cmd == "help") {
        PrintUsage(argv[0]);
        return 0;
    }

    std::string master_url;
    std::string config_dsl;
    std::vector<std::string> pos;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a.rfind("--master=", 0) == 0) master_url = a.substr(9);
        else if (a.rfind("--config=", 0) == 0) config_dsl = a.substr(9);
        else pos.push_back(a);
    }

    if (cmd == "inspect-host") {
        const auto h = kvcache::internal::DetectHostResources();
        std::cout << std::fixed << std::setprecision(2)
                  << "hostname: " << h.hostname << "\n"
                  << "cpu_cores: " << h.cpu_cores << "\n"
                  << "total_ram_gib: " << ToGiB(h.total_ram_bytes) << "\n"
                  << "available_ram_gib: " << ToGiB(h.available_ram_bytes) << "\n";
        for (const auto& d : pos) {
            auto sp = kvcache::internal::DetectDiskSpace(d);
            if (!sp.ok()) {
                std::cerr << "disk_error[" << d << "]: " << sp.status().message() << "\n";
                return 2;
            }
            std::cout << "disk[" << d << "]: free=" << ToGiB(sp.value().available_bytes)
                      << " GiB / total=" << ToGiB(sp.value().total_bytes) << " GiB\n";
        }
        return 0;
    }

    if (cmd == "cluster-status") {
        if (master_url.empty()) {
            std::cerr << "cluster-status requires --master=TOPOLOGY\n";
            return 2;
        }
        std::istringstream shard_ss(master_url);
        std::string shard_spec;
        std::size_t shard_idx = 0;
        bool any_reachable = false;
        while (std::getline(shard_ss, shard_spec, '|')) {
            if (shard_spec.empty()) continue;
            std::istringstream rep_ss(shard_spec);
            std::string rep_ep;
            bool shard_ok = false;
            while (std::getline(rep_ss, rep_ep, ',')) {
                const std::string health = HttpGetUrl(rep_ep, "/healthz");
                if (!health.empty()) {
                    any_reachable = true;
                    shard_ok = true;
                    std::cout << "=== Shard #" << shard_idx << " (" << rep_ep << ") ===\n"
                              << "Health: " << health
                              << "--- Live Nodes ---\n" << HttpGetUrl(rep_ep, "/v1/nodes")
                              << "--- Metrics ---\n" << HttpGetUrl(rep_ep, "/metrics");
                    break;
                }
            }
            if (!shard_ok) {
                std::cerr << "Shard #" << shard_idx << " (" << shard_spec << ") UNREACHABLE\n";
            }
            ++shard_idx;
        }
        if (!any_reachable) {
            std::cerr << "Failed reaching any kvcache_master shard in " << master_url << "\n";
            return 1;
        }
        return 0;
    }

    if (cmd == "route") {
        if (master_url.empty() || pos.empty()) {
            std::cerr << "route requires --master=URL and >=1 KEY\n";
            return 2;
        }
        auto dir_or = kvcache::CreateHttpClusterDirectory(master_url);
        if (!dir_or.ok()) {
            std::cerr << dir_or.status().message() << "\n";
            return 1;
        }
        std::vector<kvcache::BlockKey> bks;
        for (const auto& s : pos) bks.push_back(kvcache::HashStringToBlockKey(s));
        auto dec = dir_or.value()->RoutePrefix(bks);
        if (!dec.ok()) {
            std::cerr << "Route failed: " << dec.status().message() << "\n";
            return 1;
        }
        std::cout << "node_id=" << dec.value().node_id << "\n"
                  << "endpoint=" << dec.value().endpoint << "\n"
                  << "estimated_prefix_hits=" << dec.value().estimated_prefix_hits << "\n"
                  << "score=" << dec.value().score << "\n";
        return 0;
    }

    auto cli_or = config_dsl.empty()
        ? kvcache::Client::OpenFromEnv()
        : kvcache::Client::Open(std::string_view(config_dsl));
    if (!cli_or.ok()) {
        std::cerr << "Client::Open failed: " << cli_or.status().message() << "\n";
        return 1;
    }
    auto& cli = *cli_or.value();

    if (cmd == "put") {
        if (pos.size() < 2) {
            std::cerr << "put requires KEY VALUE\n";
            return 2;
        }
        auto s = cli.PutStr(pos[0], pos[1]);
        if (!s.ok()) {
            std::cerr << "put failed: " << s.message() << "\n";
            return 1;
        }
        (void)cli.Flush(5000);
        std::cout << "OK\n";
        return 0;
    }

    if (cmd == "get") {
        if (pos.empty()) {
            std::cerr << "get requires KEY\n";
            return 2;
        }
        kvcache::Tier tier = kvcache::Tier::kNone;
        auto v = cli.GetStr(pos[0], &tier);
        if (!v.ok()) {
            std::cerr << "MISS (" << v.status().message() << ")\n";
            return 1;
        }
        std::cout << v.value() << "\n";
        return 0;
    }

    if (cmd == "export-pack") {
        if (pos.size() < 2) {
            std::cerr << "export-pack requires FILE KEY...\n";
            return 2;
        }
        std::vector<std::string_view> keys;
        for (std::size_t i = 1; i < pos.size(); ++i) keys.push_back(pos[i]);
        auto n = cli.ExportPack(keys, pos[0]);
        if (!n.ok()) {
            std::cerr << "export-pack failed: " << n.status().message() << "\n";
            return 1;
        }
        std::cout << "exported=" << n.value() << "\n";
        return 0;
    }

    if (cmd == "warmup-pack") {
        if (pos.empty()) {
            std::cerr << "warmup-pack requires FILE\n";
            return 2;
        }
        auto n = cli.WarmupFromPack(pos[0], /*pin_in_l1=*/true);
        if (!n.ok()) {
            std::cerr << "warmup-pack failed: " << n.status().message() << "\n";
            return 1;
        }
        (void)cli.Flush(5000);
        std::cout << "warmed=" << n.value() << "\n";
        return 0;
    }

    std::cerr << "Unknown command: " << cmd << "\n";
    PrintUsage(argv[0]);
    return 2;
}
