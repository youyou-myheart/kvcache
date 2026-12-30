#include "kvcache/distributed.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <mutex>
#include <sstream>
#include <string>
#include <sys/file.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#if defined(__linux__)
#include <dlfcn.h>
#include <time.h>
#endif

namespace kvcache {
namespace {

std::uint64_t SteadyNowNs() noexcept {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

std::vector<std::string> SplitChar(const std::string& s, char delim) {
    std::vector<std::string> cols;
    std::istringstream ss(s);
    std::string item;
    while (std::getline(ss, item, delim)) {
        cols.push_back(item);
    }
    return cols;
}

[[maybe_unused]] std::unordered_map<std::string, std::string> ParseQueryParams(
    const std::string& query) {
    std::unordered_map<std::string, std::string> out;
    for (const auto& kv : SplitChar(query, '&')) {
        auto eq = kv.find('=');
        if (eq != std::string::npos) {
            out[kv.substr(0, eq)] = kv.substr(eq + 1);
        }
    }
    return out;
}

struct ShardRecord {
    std::uint64_t term = 0;
    std::string leader_id;
    std::string leader_endpoint;
    std::uint64_t expire_ns = 0;
};

struct PersistedClusterState {
    std::uint64_t config_epoch = 1;
    std::uint32_t num_shards = 1;
    std::vector<ShardRecord> shards;
};

// Multi-process / multi-thread atomic POSIX-locked consensus store implementing
// FStore FMeta KV (Lease + ConditionalWrite CAS) and 5-Voter FHA Read-Window semantics
// for local deployments and deterministic split-brain / failover verification.
class LocalAtomicFStoreCoordinator final : public IMasterCoordinator {
public:
    LocalAtomicFStoreCoordinator(std::string dir_path, bool fha_mode)
        : dir_(std::move(dir_path)), fha_mode_(fha_mode) {}

    Status Init() {
        if (dir_.empty()) {
            return Status::InvalidArgument("coordinator local directory path is empty");
        }
        std::error_code ec;
        std::filesystem::create_directories(dir_, ec);
        if (ec) {
            return Status::IoError("failed to create coordinator dir: " + ec.message());
        }
        lock_path_ = (std::filesystem::path(dir_) / ".fstore_coord.lock").string();
        state_path_ = (std::filesystem::path(dir_) / "consensus_state.tsv").string();
        return Status::Ok();
    }

    std::string ModeName() const override {
        return fha_mode_ ? "fstore-fha" : "fstore-kv";
    }

    StatusOr<ShardLeaderLease> CampaignOrRenew(
        std::uint32_t shard_id,
        std::uint32_t total_shards,
        const std::string& candidate_id,
        const std::string& candidate_endpoint,
        std::uint32_t lease_ttl_ms) override {
        if (candidate_id.empty() || candidate_endpoint.empty()) {
            return Status::InvalidArgument("candidate_id and candidate_endpoint required");
        }
        const std::uint32_t eff_ttl_ms = std::max<std::uint32_t>(lease_ttl_ms, 200u);
        const std::uint64_t sent_ns = SteadyNowNs();

        FileLockGuard guard(lock_path_);
        if (!guard.ok()) return guard.status();

        PersistedClusterState st = LoadLocked();
        bool dirty = false;

        const std::uint32_t req_shards = std::max<std::uint32_t>({1u, total_shards, shard_id + 1});
        if (req_shards > st.num_shards) {
            st.num_shards = req_shards;
            ++st.config_epoch;
            dirty = true;
        }
        if (st.shards.size() < st.num_shards) {
            st.shards.resize(st.num_shards);
            dirty = true;
        }

        const std::uint64_t now_ns = SteadyNowNs();
        const std::uint64_t deadline_ns =
            sent_ns + static_cast<std::uint64_t>(eff_ttl_ms) * 1000000ULL;
        auto& slot = st.shards[shard_id];

        ShardLeaderLease out;
        out.shard_id = shard_id;
        out.config_epoch = st.config_epoch;

        if (slot.leader_id == candidate_id && slot.expire_ns > now_ns) {
            // Active leader lease renewal (KeepAlive / FHA ReadWindow extension).
            slot.leader_endpoint = candidate_endpoint;
            slot.expire_ns = deadline_ns;
            dirty = true;

            out.term = slot.term;
            out.leader_id = slot.leader_id;
            out.leader_endpoint = slot.leader_endpoint;
            out.lease_deadline_ns = deadline_ns;
            out.is_leader = true;
        } else if (slot.leader_id.empty() || slot.expire_ns <= now_ns) {
            // Vacant or expired lease -> CAS / FHA Quorum Election Win with strictly higher term!
            const std::uint64_t next_seq = (slot.term & 0xFFFFFFFFULL) + 1;
            slot.term = fha_mode_ ? ((st.config_epoch << 32) | next_seq) : (slot.term + 1);
            slot.leader_id = candidate_id;
            slot.leader_endpoint = candidate_endpoint;
            slot.expire_ns = deadline_ns;
            dirty = true;

            out.term = slot.term;
            out.leader_id = slot.leader_id;
            out.leader_endpoint = slot.leader_endpoint;
            out.lease_deadline_ns = deadline_ns;
            out.is_leader = true;
        } else {
            // Another live leader holds a valid lease -> Standby Follower!
            out.term = slot.term;
            out.leader_id = slot.leader_id;
            out.leader_endpoint = slot.leader_endpoint;
            out.lease_deadline_ns = 0;
            out.is_leader = false;
        }

        if (dirty) {
            Status s = SaveLocked(st);
            if (!s.ok()) return s;
        }
        return out;
    }

    Status StepDown(std::uint32_t shard_id, const std::string& candidate_id) override {
        FileLockGuard guard(lock_path_);
        if (!guard.ok()) return guard.status();

        PersistedClusterState st = LoadLocked();
        if (shard_id < st.shards.size() && st.shards[shard_id].leader_id == candidate_id) {
            st.shards[shard_id].leader_id.clear();
            st.shards[shard_id].leader_endpoint.clear();
            st.shards[shard_id].expire_ns = 0;
            return SaveLocked(st);
        }
        return Status::Ok();
    }

    StatusOr<ClusterShardTopology> FetchTopology() override {
        FileLockGuard guard(lock_path_);
        if (!guard.ok()) return guard.status();

        const PersistedClusterState st = LoadLocked();
        const std::uint64_t now_ns = SteadyNowNs();

        ClusterShardTopology topo;
        topo.config_epoch = st.config_epoch;
        topo.num_shards = std::max<std::uint32_t>(1u, st.num_shards);
        topo.shard_leaders.resize(topo.num_shards);
        for (std::uint32_t i = 0; i < topo.num_shards && i < st.shards.size(); ++i) {
            if (!st.shards[i].leader_id.empty() && st.shards[i].expire_ns > now_ns) {
                topo.shard_leaders[i] = st.shards[i].leader_endpoint;
            }
        }
        return topo;
    }

    Status PublishShardCount(std::uint32_t new_num_shards) override {
        if (new_num_shards == 0) {
            return Status::InvalidArgument("new_num_shards must be >= 1");
        }
        FileLockGuard guard(lock_path_);
        if (!guard.ok()) return guard.status();

        PersistedClusterState st = LoadLocked();
        if (new_num_shards != st.num_shards) {
            st.num_shards = new_num_shards;
            if (st.shards.size() < new_num_shards) {
                st.shards.resize(new_num_shards);
            }
            ++st.config_epoch;
            return SaveLocked(st);
        }
        return Status::Ok();
    }

private:
    class FileLockGuard {
    public:
        explicit FileLockGuard(const std::string& path) {
            fd_ = ::open(path.c_str(), O_RDWR | O_CREAT, 0644);
            if (fd_ < 0) {
                st_ = Status::IoError("failed to open coordinator lock file: " + path);
                return;
            }
            if (::flock(fd_, LOCK_EX) != 0) {
                ::close(fd_);
                fd_ = -1;
                st_ = Status::IoError("flock failed on coordinator lock file");
            }
        }
        ~FileLockGuard() {
            if (fd_ >= 0) {
                (void)::flock(fd_, LOCK_UN);
                ::close(fd_);
            }
        }
        bool ok() const noexcept { return st_.ok(); }
        const Status& status() const noexcept { return st_; }

    private:
        int fd_ = -1;
        Status st_ = Status::Ok();
    };

    PersistedClusterState LoadLocked() const {
        PersistedClusterState st;
        st.shards.resize(1);
        std::ifstream ifs(state_path_);
        if (!ifs.is_open()) return st;

        std::string line;
        while (std::getline(ifs, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            const auto cols = SplitChar(line, '\t');
            if (cols.empty()) continue;
            if (cols[0] == "META" && cols.size() >= 3) {
                st.config_epoch = std::stoull(cols[1]);
                st.num_shards = std::max<std::uint32_t>(1u, static_cast<std::uint32_t>(std::stoul(cols[2])));
                if (st.shards.size() < st.num_shards) st.shards.resize(st.num_shards);
            } else if (cols[0] == "SHARD" && cols.size() >= 6) {
                const auto sid = static_cast<std::uint32_t>(std::stoul(cols[1]));
                if (sid >= st.shards.size()) st.shards.resize(sid + 1);
                ShardRecord rec;
                rec.term = std::stoull(cols[2]);
                rec.leader_id = cols[3];
                rec.leader_endpoint = cols[4];
                rec.expire_ns = std::stoull(cols[5]);
                st.shards[sid] = std::move(rec);
            }
        }
        if (st.num_shards < st.shards.size()) {
            st.num_shards = static_cast<std::uint32_t>(st.shards.size());
        }
        return st;
    }

    Status SaveLocked(const PersistedClusterState& st) const {
        const std::string tmp = state_path_ + ".tmp." + std::to_string(::getpid());
        std::ofstream ofs(tmp, std::ios::trunc);
        if (!ofs.is_open()) {
            return Status::IoError("failed to write coordinator state file: " + tmp);
        }
        ofs << "META\t" << st.config_epoch << "\t" << st.num_shards << "\n";
        for (std::size_t i = 0; i < st.shards.size(); ++i) {
            ofs << "SHARD\t" << i << "\t" << st.shards[i].term << "\t"
                << st.shards[i].leader_id << "\t" << st.shards[i].leader_endpoint << "\t"
                << st.shards[i].expire_ns << "\n";
        }
        ofs.close();
        if (!ofs) {
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            return Status::IoError("failed flushing coordinator state file");
        }
        std::error_code ec;
        std::filesystem::rename(tmp, state_path_, ec);
        if (ec) {
            std::filesystem::remove(tmp, ec);
            return Status::IoError("failed atomic rename of coordinator state file");
        }
        return Status::Ok();
    }

    std::string dir_;
    bool fha_mode_ = false;
    std::string lock_path_;
    std::string state_path_;
};

#if defined(__linux__)
// --- Dynamic Linux `libfstore_c.so` C ABI Loader (FStore ABI v1: FMeta KV & 5-Voter FHA) ---
// Matches `/Users/bytedance/.gemini/antigravity/scratch/FStore/src/sdk/c/fstore.h` & `fstore_fha.h`
// and runs all C ABI operations on ONE dedicated pinned owner thread!
struct CAbiFStoreBytes {
    const void* data;
    std::size_t size;
};
struct CAbiFStoreError {
    std::int32_t category;
    std::int32_t code;
    char message[512];
};
struct CAbiFStoreMutation {
    std::uint32_t operation;
    CAbiFStoreBytes key;
    CAbiFStoreBytes value;
};
struct CAbiFStoreCompare {
    std::uint32_t flags;
    std::uint32_t exists;
    CAbiFStoreBytes key;
    CAbiFStoreBytes value;
};
struct CAbiFStoreOptions {
    std::uint32_t version;
    std::uint32_t size;
    CAbiFStoreBytes master;
    CAbiFStoreBytes pool;
    std::uint32_t connect_timeout_ms;
    std::uint32_t timeout_ms;
    std::uint32_t max_pending;
};
struct CAbiFStoreRequest {
    std::uint32_t version, size, operation, flags;
    CAbiFStoreBytes route, key, value, request_id, start, end, after, cursor, session;
    const CAbiFStoreMutation* mutations;
    std::size_t mutation_count;
    const CAbiFStoreCompare* compares;
    std::size_t compare_count;
    std::uint64_t seq_id, writer, offset, length, revision, lease_id, generation;
    std::uint32_t shard_id, limit, ttl_ms, wait_ms;
};
struct CAbiFStoreEntry {
    CAbiFStoreBytes key, value;
    std::uint64_t length, revision;
    std::uint32_t flags;
};
struct CAbiFStoreResult {
    std::uint64_t id;
    CAbiFStoreError error;
    CAbiFStoreBytes value, cursor;
    const CAbiFStoreEntry* entries;
    std::size_t entry_count;
    std::uint64_t lsn, group_revision, seq_id, writer, length, next_after, lease_id, generation;
    std::uint32_t shard_id, found, matched, failed_compare, more, finalized, freeze_pending, cleanup_complete, ttl_ms;
};

// FHA ABI v1 structs (`fstore_fha.h`)
using CAbiFhaCallback = int (*)(std::uintptr_t user, std::uint32_t event, std::uint64_t lsn,
                                CAbiFStoreBytes data, void* image, CAbiFStoreError* error);
struct CAbiFhaOptions {
    std::uint32_t version, size;
    const char* group;
    const char* node_id;
    const char* master;
    std::uint32_t shard_id, provision;
    const char* voters[5];
    std::uint32_t timeout_ms, auto_elect;
    std::uintptr_t user;
    CAbiFhaCallback callback;
};
struct CAbiFhaStatus {
    std::uint64_t config_epoch, slot, last_lsn, applied_lsn, checkpoint_lsn;
    std::uint32_t leader, readable;
};
struct CAbiFhaTerm {
    std::uint64_t config_epoch, slot;
};
struct CAbiFhaWindow {
    CAbiFhaTerm term;
    std::int64_t sent_ns, deadline_ns;
};
struct CAbiFhaResult {
    std::uint64_t id, lsn;
    CAbiFStoreError error;
};

std::int64_t BoottimeNowNs() noexcept {
    struct timespec ts{};
    ::clock_gettime(CLOCK_BOOTTIME, &ts);
    return static_cast<std::int64_t>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}

// Single-Owner-Thread Executor mandated by FStore C ABI (`fstore.h` & `fstore_fha.h`).
class PinnedOwnerThread {
public:
    PinnedOwnerThread() {
        th_ = std::thread([this] { Loop(); });
    }
    ~PinnedOwnerThread() { Stop(); }

    template <typename Fn>
    auto RunSync(Fn&& fn) -> decltype(fn()) {
        using R = decltype(fn());
        auto prom = std::make_shared<std::promise<R>>();
        auto fut = prom->get_future();
        {
            std::lock_guard<std::mutex> lk(mu_);
            queue_.push_back([f = std::forward<Fn>(fn), prom]() mutable {
                prom->set_value(f());
            });
        }
        cv_.notify_one();
        return fut.get();
    }

    void Stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_) return;
            stop_ = true;
        }
        cv_.notify_all();
        if (th_.joinable()) th_.join();
    }

private:
    void Loop() {
        while (true) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this] { return stop_ || !queue_.empty(); });
                if (stop_ && queue_.empty()) return;
                task = std::move(queue_.front());
                queue_.pop_front();
            }
            if (task) task();
        }
    }

    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::function<void()>> queue_;
    bool stop_ = false;
    std::thread th_;
};

// Native FStore FMeta KV Coordinator speaking to `libfstore_c.so` (GrantLease + KeepAlive + CAS).
class DynamicFStoreKvCoordinator final : public IMasterCoordinator {
public:
    DynamicFStoreKvCoordinator(std::string master_ep, std::string pool)
        : master_ep_(std::move(master_ep)), pool_(std::move(pool)) {}

    ~DynamicFStoreKvCoordinator() override {
        owner_.RunSync([this]() {
            if (client_ && close_fn_) {
                CAbiFStoreError err{};
                (void)close_fn_(client_, &err);
                client_ = nullptr;
            }
            if (lib_) {
                ::dlclose(lib_);
                lib_ = nullptr;
            }
            return 0;
        });
        owner_.Stop();
    }

    Status Init() {
        return owner_.RunSync([this]() -> Status {
            lib_ = ::dlopen("libfstore_c.so", RTLD_NOW | RTLD_LOCAL);
            if (!lib_) {
                return Status::Unavailable(
                    "libfstore_c.so not found in LD_LIBRARY_PATH; install FStore C SDK or use fstore-kv:///local/dir");
            }
            open_fn_ = reinterpret_cast<OpenFn>(::dlsym(lib_, "fstore_open"));
            submit_fn_ = reinterpret_cast<SubmitFn>(::dlsym(lib_, "fstore_submit"));
            poll_fn_ = reinterpret_cast<PollFn>(::dlsym(lib_, "fstore_poll"));
            release_fn_ = reinterpret_cast<ReleaseFn>(::dlsym(lib_, "fstore_release_result"));
            close_fn_ = reinterpret_cast<CloseFn>(::dlsym(lib_, "fstore_close"));
            if (!open_fn_ || !submit_fn_ || !poll_fn_ || !release_fn_ || !close_fn_) {
                return Status::Unavailable("libfstore_c.so missing FStore ABI v1 symbols");
            }

            CAbiFStoreOptions opts{};
            opts.version = 1u;
            opts.size = sizeof(opts);
            opts.master = {master_ep_.data(), master_ep_.size()};
            opts.pool = {pool_.data(), pool_.size()};
            opts.connect_timeout_ms = 1000;
            opts.timeout_ms = 3000;
            opts.max_pending = 32;

            CAbiFStoreError err{};
            if (open_fn_(&opts, &client_, &err) != 0 || !client_) {
                return Status::Unavailable(std::string("fstore_open failed: ") + err.message);
            }
            return Status::Ok();
        });
    }

    std::string ModeName() const override { return "fstore-kv-native"; }

    StatusOr<ShardLeaderLease> CampaignOrRenew(
        std::uint32_t shard_id,
        std::uint32_t total_shards,
        const std::string& candidate_id,
        const std::string& candidate_endpoint,
        std::uint32_t lease_ttl_ms) override {
        return owner_.RunSync([&]() -> StatusOr<ShardLeaderLease> {
            const std::uint64_t sent_ns = SteadyNowNs();
            const std::uint32_t eff_ttl = std::max<std::uint32_t>(lease_ttl_ms, 500u);

            // 1. Ensure active FMeta lease (GrantLease or KeepAlive).
            if (lease_id_ == 0 || !RenewLeaseOnOwner(eff_ttl)) {
                if (!GrantLeaseOnOwner(eff_ttl)) {
                    return Status::Unavailable("FStore FMeta GrantLease failed");
                }
            }

            // 2. Ensure `/kvcache/coord/meta` reflects at least `max(total_shards, shard_id + 1)`.
            std::uint64_t epoch = 1;
            std::uint32_t num_shards = std::max<std::uint32_t>({1u, total_shards, shard_id + 1});
            std::string meta_val;
            if (GetKeyOnOwner("/kvcache/coord/meta", &meta_val, nullptr)) {
                const auto cols = SplitChar(meta_val, '\t');
                if (cols.size() >= 2) {
                    epoch = std::stoull(cols[0]);
                    const auto cur_n = static_cast<std::uint32_t>(std::stoul(cols[1]));
                    if (num_shards > cur_n) {
                        ++epoch;
                        PutKeyOnOwner("/kvcache/coord/meta",
                                      std::to_string(epoch) + "\t" + std::to_string(num_shards));
                    } else {
                        num_shards = cur_n;
                    }
                }
            } else {
                PutKeyOnOwner("/kvcache/coord/meta",
                              std::to_string(epoch) + "\t" + std::to_string(num_shards));
            }

            // 3. Campaign or renew `/kvcache/coord/shards/<shard_id>` via Lease-Guarded CAS!
            const std::string skey = "/kvcache/coord/shards/" + std::to_string(shard_id);
            std::string cur_val;
            std::uint64_t cur_rev = 0;
            const bool exists = GetKeyOnOwner(skey, &cur_val, &cur_rev);

            std::uint64_t cur_term = 0;
            std::string cur_leader;
            std::string cur_ep;
            if (exists) {
                const auto cols = SplitChar(cur_val, '\t');
                if (cols.size() >= 3) {
                    cur_term = std::stoull(cols[0]);
                    cur_leader = cols[1];
                    cur_ep = cols[2];
                }
            }

            ShardLeaderLease out;
            out.shard_id = shard_id;
            out.config_epoch = epoch;

            if (!exists || cur_leader == candidate_id) {
                const std::uint64_t target_term = (!exists) ? (last_seen_term_ + 1) : cur_term;
                const std::string new_val = std::to_string(target_term) + "\t" +
                                            candidate_id + "\t" + candidate_endpoint;
                if (CasKeyWithLeaseOnOwner(skey, exists, cur_val, new_val)) {
                    last_seen_term_ = std::max(last_seen_term_, target_term);
                    out.term = target_term;
                    out.leader_id = candidate_id;
                    out.leader_endpoint = candidate_endpoint;
                    out.lease_deadline_ns =
                        sent_ns + static_cast<std::uint64_t>(eff_ttl) * 1000000ULL;
                    out.is_leader = true;
                    return out;
                }
                // Lost race: re-read winner
                if (GetKeyOnOwner(skey, &cur_val, &cur_rev)) {
                    const auto cols = SplitChar(cur_val, '\t');
                    if (cols.size() >= 3) {
                        cur_term = std::stoull(cols[0]);
                        cur_leader = cols[1];
                        cur_ep = cols[2];
                    }
                }
            }

            last_seen_term_ = std::max(last_seen_term_, cur_term);
            out.term = cur_term;
            out.leader_id = cur_leader;
            out.leader_endpoint = cur_ep;
            out.is_leader = false;
            return out;
        });
    }

    Status StepDown(std::uint32_t, const std::string&) override {
        return owner_.RunSync([this]() -> Status {
            if (lease_id_ != 0) {
                CAbiFStoreRequest req{};
                req.version = 1u;
                req.size = sizeof(req);
                req.operation = 9;  // FSTORE_REVOKE_LEASE
                req.lease_id = lease_id_;
                req.generation = lease_gen_;
                CAbiFStoreResult res{};
                if (CallSyncOnOwner(req, &res)) {
                    ReleaseResOnOwner(res.id);
                }
                lease_id_ = 0;
                lease_gen_ = 0;
            }
            return Status::Ok();
        });
    }

    StatusOr<ClusterShardTopology> FetchTopology() override {
        return owner_.RunSync([this]() -> StatusOr<ClusterShardTopology> {
            ClusterShardTopology topo;
            std::string meta_val;
            if (GetKeyOnOwner("/kvcache/coord/meta", &meta_val, nullptr)) {
                const auto cols = SplitChar(meta_val, '\t');
                if (cols.size() >= 2) {
                    topo.config_epoch = std::stoull(cols[0]);
                    topo.num_shards = std::max<std::uint32_t>(
                        1u, static_cast<std::uint32_t>(std::stoul(cols[1])));
                }
            }
            topo.shard_leaders.resize(topo.num_shards);
            for (std::uint32_t i = 0; i < topo.num_shards; ++i) {
                std::string sval;
                if (GetKeyOnOwner("/kvcache/coord/shards/" + std::to_string(i), &sval, nullptr)) {
                    const auto cols = SplitChar(sval, '\t');
                    if (cols.size() >= 3) topo.shard_leaders[i] = cols[2];
                }
            }
            return topo;
        });
    }

    Status PublishShardCount(std::uint32_t new_num_shards) override {
        if (new_num_shards == 0) return Status::InvalidArgument("new_num_shards must be >= 1");
        return owner_.RunSync([this, new_num_shards]() -> Status {
            std::uint64_t epoch = 1;
            std::string meta_val;
            if (GetKeyOnOwner("/kvcache/coord/meta", &meta_val, nullptr)) {
                const auto cols = SplitChar(meta_val, '\t');
                if (!cols.empty()) epoch = std::stoull(cols[0]) + 1;
            }
            PutKeyOnOwner("/kvcache/coord/meta",
                          std::to_string(epoch) + "\t" + std::to_string(new_num_shards));
            return Status::Ok();
        });
    }

private:
    using OpenFn = int (*)(const CAbiFStoreOptions*, void**, CAbiFStoreError*);
    using SubmitFn = int (*)(void*, const CAbiFStoreRequest*, std::uint64_t*, CAbiFStoreError*);
    using PollFn = int (*)(void*, int, CAbiFStoreResult*, CAbiFStoreError*);
    using ReleaseFn = int (*)(void*, std::uint64_t, CAbiFStoreError*);
    using CloseFn = int (*)(void*, CAbiFStoreError*);

    bool CallSyncOnOwner(const CAbiFStoreRequest& req, CAbiFStoreResult* out) {
        std::uint64_t id = 0;
        CAbiFStoreError err{};
        if (submit_fn_(client_, &req, &id, &err) != 0) return false;
        while (true) {
            const int rc = poll_fn_(client_, 1, out, &err);
            if (rc < 0) return false;
            if (rc == 1 && out->id == id) {
                if (out->error.code != 0) {
                    ReleaseResOnOwner(out->id);
                    return false;
                }
                return true;
            }
            if (rc == 1) ReleaseResOnOwner(out->id);
        }
    }

    void ReleaseResOnOwner(std::uint64_t id) {
        CAbiFStoreError err{};
        (void)release_fn_(client_, id, &err);
    }

    bool GrantLeaseOnOwner(std::uint32_t ttl_ms) {
        CAbiFStoreRequest req{};
        req.version = 1u;
        req.size = sizeof(req);
        req.operation = 7;  // FSTORE_GRANT_LEASE
        req.ttl_ms = ttl_ms;
        CAbiFStoreResult res{};
        if (!CallSyncOnOwner(req, &res)) return false;
        lease_id_ = res.lease_id;
        lease_gen_ = res.generation;
        ReleaseResOnOwner(res.id);
        return lease_id_ != 0;
    }

    bool RenewLeaseOnOwner(std::uint32_t ttl_ms) {
        CAbiFStoreRequest req{};
        req.version = 1u;
        req.size = sizeof(req);
        req.operation = 8;  // FSTORE_KEEP_ALIVE
        req.lease_id = lease_id_;
        req.generation = lease_gen_;
        req.ttl_ms = ttl_ms;
        CAbiFStoreResult res{};
        if (!CallSyncOnOwner(req, &res)) return false;
        ReleaseResOnOwner(res.id);
        return true;
    }

    bool GetKeyOnOwner(const std::string& key, std::string* out_val, std::uint64_t* out_rev) {
        CAbiFStoreRequest req{};
        req.version = 1u;
        req.size = sizeof(req);
        req.operation = 1;  // FSTORE_GET
        req.key = {key.data(), key.size()};
        CAbiFStoreResult res{};
        if (!CallSyncOnOwner(req, &res)) return false;
        const bool found = (res.found != 0);
        if (found && out_val) {
            out_val->assign(static_cast<const char*>(res.value.data), res.value.size);
        }
        if (found && out_rev) *out_rev = res.group_revision;
        ReleaseResOnOwner(res.id);
        return found;
    }

    bool PutKeyOnOwner(const std::string& key, const std::string& val) {
        CAbiFStoreMutation mut{0u, {key.data(), key.size()}, {val.data(), val.size()}};
        CAbiFStoreRequest req{};
        req.version = 1u;
        req.size = sizeof(req);
        req.operation = 2;  // FSTORE_WRITE
        req.route = {key.data(), key.size()};
        req.flags = 1u;     // FSTORE_ROUTE
        req.mutations = &mut;
        req.mutation_count = 1;
        CAbiFStoreResult res{};
        if (!CallSyncOnOwner(req, &res)) return false;
        ReleaseResOnOwner(res.id);
        return true;
    }

    bool CasKeyWithLeaseOnOwner(const std::string& key,
                                bool expect_exists,
                                const std::string& expected_val,
                                const std::string& new_val) {
        CAbiFStoreCompare cmp{};
        cmp.flags = expect_exists ? (1u | 2u) : 1u;  // FSTORE_COMPARE_EXISTS [| FSTORE_COMPARE_VALUE]
        cmp.exists = expect_exists ? 1u : 0u;
        cmp.key = {key.data(), key.size()};
        if (expect_exists) cmp.value = {expected_val.data(), expected_val.size()};

        CAbiFStoreMutation mut{0u, {key.data(), key.size()}, {new_val.data(), new_val.size()}};
        CAbiFStoreRequest req{};
        req.version = 1u;
        req.size = sizeof(req);
        req.operation = 3;          // FSTORE_CONDITIONAL_WRITE
        req.flags = 1u | 64u;       // FSTORE_ROUTE | FSTORE_LEASE_GUARD
        req.route = {key.data(), key.size()};
        req.lease_id = lease_id_;
        req.generation = lease_gen_;
        req.compares = &cmp;
        req.compare_count = 1;
        req.mutations = &mut;
        req.mutation_count = 1;

        CAbiFStoreResult res{};
        if (!CallSyncOnOwner(req, &res)) return false;
        const bool matched = (res.matched != 0);
        ReleaseResOnOwner(res.id);
        return matched;
    }

    std::string master_ep_;
    std::string pool_;
    PinnedOwnerThread owner_;
    void* lib_ = nullptr;
    void* client_ = nullptr;
    std::uint64_t lease_id_ = 0;
    std::uint64_t lease_gen_ = 0;
    std::uint64_t last_seen_term_ = 0;
    OpenFn open_fn_ = nullptr;
    SubmitFn submit_fn_ = nullptr;
    PollFn poll_fn_ = nullptr;
    ReleaseFn release_fn_ = nullptr;
    CloseFn close_fn_ = nullptr;
};

// Native FStore 5-Voter FHA Coordinator (`libfstore_c.so` `fstore_fha_*` on Metaspace Express Lane).
class DynamicFStoreFhaCoordinator final : public IMasterCoordinator {
public:
    DynamicFStoreFhaCoordinator(std::string master_ep,
                                std::string group_name,
                                std::vector<std::string> voters,
                                bool bootstrap)
        : master_ep_(std::move(master_ep)),
          group_name_(std::move(group_name)),
          voters_(std::move(voters)),
          bootstrap_(bootstrap) {}

    ~DynamicFStoreFhaCoordinator() override {
        owner_.RunSync([this]() {
            if (fha_ && close_fn_) {
                CAbiFStoreError err{};
                (void)close_fn_(fha_, &err);
                fha_ = nullptr;
            }
            if (lib_) {
                ::dlclose(lib_);
                lib_ = nullptr;
            }
            return 0;
        });
        owner_.Stop();
    }

    Status Init() {
        if (voters_.size() != 5) {
            return Status::InvalidArgument("fstore-fha requires exactly 5 voter endpoints (?voters=v1,v2,v3,v4,v5)");
        }
        return owner_.RunSync([this]() -> Status {
            lib_ = ::dlopen("libfstore_c.so", RTLD_NOW | RTLD_LOCAL);
            if (!lib_) {
                return Status::Unavailable(
                    "libfstore_c.so not found in LD_LIBRARY_PATH; install FStore C SDK or use fstore-fha:///local/dir");
            }
            open_fn_ = reinterpret_cast<OpenFn>(::dlsym(lib_, "fstore_fha_open"));
            ctrl_fn_ = reinterpret_cast<CtrlFn>(::dlsym(lib_, "fstore_fha_control"));
            inspect_fn_ = reinterpret_cast<InspectFn>(::dlsym(lib_, "fstore_fha_inspect"));
            win_fn_ = reinterpret_cast<WinFn>(::dlsym(lib_, "fstore_fha_read_window"));
            submit_fn_ = reinterpret_cast<SubmitFn>(::dlsym(lib_, "fstore_fha_submit"));
            poll_fn_ = reinterpret_cast<PollFn>(::dlsym(lib_, "fstore_fha_poll"));
            img_fn_ = reinterpret_cast<ImgAppendFn>(::dlsym(lib_, "fstore_fha_image_append"));
            close_fn_ = reinterpret_cast<CloseFn>(::dlsym(lib_, "fstore_fha_close"));
            if (!open_fn_ || !ctrl_fn_ || !inspect_fn_ || !win_fn_ || !submit_fn_ ||
                !poll_fn_ || !img_fn_ || !close_fn_) {
                return Status::Unavailable("libfstore_c.so missing FStore FHA ABI v1 symbols");
            }

            node_id_ = "kvcache-fha-" + std::to_string(::getpid());
            CAbiFhaOptions opts{};
            opts.version = 1u;
            opts.size = sizeof(opts);
            opts.group = group_name_.c_str();
            opts.node_id = node_id_.c_str();
            opts.master = master_ep_.empty() ? nullptr : master_ep_.c_str();
            opts.shard_id = master_ep_.empty() ? 1u : 0u;
            opts.provision = bootstrap_ ? 1u : 0u;
            for (int i = 0; i < 5; ++i) opts.voters[i] = voters_[static_cast<std::size_t>(i)].c_str();
            opts.timeout_ms = 3000;
            opts.auto_elect = 1u;
            opts.user = reinterpret_cast<std::uintptr_t>(this);
            opts.callback = &DynamicFStoreFhaCoordinator::FsmCallback;

            CAbiFStoreError err{};
            if (open_fn_(&opts, &fha_, &err) != 0 || !fha_) {
                return Status::Unavailable(std::string("fstore_fha_open failed: ") + err.message);
            }
            if (bootstrap_) {
                (void)ctrl_fn_(fha_, 1u /*FSTORE_FHA_BOOTSTRAP*/, &err);
            }
            (void)ctrl_fn_(fha_, 3u /*FSTORE_FHA_TICK*/, &err);
            return Status::Ok();
        });
    }

    std::string ModeName() const override { return "fstore-fha-native"; }

    StatusOr<ShardLeaderLease> CampaignOrRenew(
        std::uint32_t shard_id,
        std::uint32_t total_shards,
        const std::string& candidate_id,
        const std::string& candidate_endpoint,
        std::uint32_t) override {
        return owner_.RunSync([&]() -> StatusOr<ShardLeaderLease> {
            CAbiFStoreError err{};
            (void)ctrl_fn_(fha_, 3u /*FSTORE_FHA_TICK*/, &err);

            CAbiFhaWindow win{};
            const int has_win = win_fn_(fha_, &win);
            const std::int64_t boot_now = BoottimeNowNs();

            ShardLeaderLease out;
            out.shard_id = shard_id;
            out.config_epoch = fsm_state_.config_epoch;

            if (has_win == 1 && boot_now >= win.sent_ns && boot_now < win.deadline_ns) {
                const std::uint64_t fha_term = (win.term.config_epoch << 32) | win.term.slot;
                const bool need_publish =
                    (shard_id >= fsm_state_.shards.size()) ||
                    (fsm_state_.shards[shard_id].leader_id != candidate_id) ||
                    (fsm_state_.shards[shard_id].leader_endpoint != candidate_endpoint) ||
                    (total_shards > fsm_state_.num_shards);
                if (need_publish) {
                    std::ostringstream cmd;
                    cmd << "CLAIM\t" << shard_id << "\t" << total_shards << "\t"
                        << fha_term << "\t" << candidate_id << "\t" << candidate_endpoint;
                    (void)ProposeSyncOnOwner(cmd.str());
                    (void) win_fn_(fha_, &win);
                }
                const std::uint64_t rem_ns =
                    (win.deadline_ns > boot_now)
                        ? static_cast<std::uint64_t>(win.deadline_ns - boot_now)
                        : 0ULL;
                out.config_epoch = fsm_state_.config_epoch;
                out.term = fha_term;
                out.leader_id = candidate_id;
                out.leader_endpoint = candidate_endpoint;
                out.lease_deadline_ns = SteadyNowNs() + rem_ns;
                out.is_leader = (rem_ns > 0);
                return out;
            }

            (void)ctrl_fn_(fha_, 6u /*FSTORE_FHA_CATCH_UP*/, &err);
            if (shard_id < fsm_state_.shards.size()) {
                out.term = fsm_state_.shards[shard_id].term;
                out.leader_id = fsm_state_.shards[shard_id].leader_id;
                out.leader_endpoint = fsm_state_.shards[shard_id].leader_endpoint;
            }
            out.is_leader = false;
            return out;
        });
    }

    Status StepDown(std::uint32_t, const std::string&) override {
        return owner_.RunSync([this]() -> Status {
            CAbiFStoreError err{};
            (void)ctrl_fn_(fha_, 4u /*FSTORE_FHA_STEP_DOWN*/, &err);
            return Status::Ok();
        });
    }

    StatusOr<ClusterShardTopology> FetchTopology() override {
        return owner_.RunSync([this]() -> StatusOr<ClusterShardTopology> {
            CAbiFStoreError err{};
            (void)ctrl_fn_(fha_, 3u /*FSTORE_FHA_TICK*/, &err);
            (void)ctrl_fn_(fha_, 6u /*FSTORE_FHA_CATCH_UP*/, &err);

            ClusterShardTopology topo;
            topo.config_epoch = fsm_state_.config_epoch;
            topo.num_shards = std::max<std::uint32_t>(1u, fsm_state_.num_shards);
            topo.shard_leaders.resize(topo.num_shards);
            for (std::uint32_t i = 0; i < topo.num_shards && i < fsm_state_.shards.size(); ++i) {
                topo.shard_leaders[i] = fsm_state_.shards[i].leader_endpoint;
            }
            return topo;
        });
    }

    Status PublishShardCount(std::uint32_t new_num_shards) override {
        if (new_num_shards == 0) return Status::InvalidArgument("new_num_shards must be >= 1");
        return owner_.RunSync([this, new_num_shards]() -> Status {
            return ProposeSyncOnOwner("SCALE\t" + std::to_string(new_num_shards))
                       ? Status::Ok()
                       : Status::Unavailable("FHA PublishShardCount requires active leader");
        });
    }

private:
    using OpenFn = int (*)(const CAbiFhaOptions*, void**, CAbiFStoreError*);
    using CtrlFn = int (*)(void*, std::uint32_t, CAbiFStoreError*);
    using InspectFn = int (*)(void*, CAbiFhaStatus*, CAbiFStoreError*);
    using WinFn = int (*)(void*, CAbiFhaWindow*);
    using SubmitFn = int (*)(void*, CAbiFStoreBytes, std::uint64_t*, CAbiFStoreError*);
    using PollFn = int (*)(void*, int, CAbiFhaResult*, CAbiFStoreError*);
    using ImgAppendFn = int (*)(void*, CAbiFStoreBytes);
    using CloseFn = int (*)(void*, CAbiFStoreError*);

    static int FsmCallback(std::uintptr_t user,
                           std::uint32_t event,
                           std::uint64_t,
                           CAbiFStoreBytes data,
                           void* image,
                           CAbiFStoreError*) {
        auto* self = reinterpret_cast<DynamicFStoreFhaCoordinator*>(user);
        const std::string payload(
            data.data ? static_cast<const char*>(data.data) : "", data.size);
        if (event == 1u /*VALIDATE*/) return 0;
        if (event == 2u /*APPLY*/) {
            const auto cols = SplitChar(payload, '\t');
            if (cols.empty()) return 0;
            if (cols[0] == "CLAIM" && cols.size() >= 6) {
                const auto sid = static_cast<std::uint32_t>(std::stoul(cols[1]));
                const auto tot = static_cast<std::uint32_t>(std::stoul(cols[2]));
                if (tot > self->fsm_state_.num_shards) {
                    self->fsm_state_.num_shards = tot;
                    ++self->fsm_state_.config_epoch;
                }
                if (self->fsm_state_.shards.size() <= sid) {
                    self->fsm_state_.shards.resize(sid + 1);
                }
                self->fsm_state_.shards[sid].term = std::stoull(cols[3]);
                self->fsm_state_.shards[sid].leader_id = cols[4];
                self->fsm_state_.shards[sid].leader_endpoint = cols[5];
            } else if (cols[0] == "SCALE" && cols.size() >= 2) {
                self->fsm_state_.num_shards =
                    std::max<std::uint32_t>(1u, static_cast<std::uint32_t>(std::stoul(cols[1])));
                if (self->fsm_state_.shards.size() < self->fsm_state_.num_shards) {
                    self->fsm_state_.shards.resize(self->fsm_state_.num_shards);
                }
                ++self->fsm_state_.config_epoch;
            }
            return 0;
        }
        if (event == 3u /*SNAPSHOT*/) {
            std::ostringstream ss;
            ss << self->fsm_state_.config_epoch << "\t" << self->fsm_state_.num_shards << "\n";
            for (std::size_t i = 0; i < self->fsm_state_.shards.size(); ++i) {
                ss << i << "\t" << self->fsm_state_.shards[i].term << "\t"
                   << self->fsm_state_.shards[i].leader_id << "\t"
                   << self->fsm_state_.shards[i].leader_endpoint << "\n";
            }
            const std::string snap = ss.str();
            return self->img_fn_(image, {snap.data(), snap.size()});
        }
        if (event == 4u /*RESTORE*/) {
            self->fsm_state_ = PersistedClusterState{};
            if (payload.empty()) return 0;
            std::istringstream iss(payload);
            std::string line;
            if (std::getline(iss, line)) {
                const auto hdr = SplitChar(line, '\t');
                if (hdr.size() >= 2) {
                    self->fsm_state_.config_epoch = std::stoull(hdr[0]);
                    self->fsm_state_.num_shards =
                        static_cast<std::uint32_t>(std::stoul(hdr[1]));
                    self->fsm_state_.shards.resize(self->fsm_state_.num_shards);
                }
            }
            while (std::getline(iss, line)) {
                const auto cols = SplitChar(line, '\t');
                if (cols.size() >= 4) {
                    const auto sid = static_cast<std::uint32_t>(std::stoul(cols[0]));
                    if (sid >= self->fsm_state_.shards.size()) {
                        self->fsm_state_.shards.resize(sid + 1);
                    }
                    self->fsm_state_.shards[sid].term = std::stoull(cols[1]);
                    self->fsm_state_.shards[sid].leader_id = cols[2];
                    self->fsm_state_.shards[sid].leader_endpoint = cols[3];
                }
            }
            return 0;
        }
        return 0;
    }

    bool ProposeSyncOnOwner(const std::string& cmd) {
        std::uint64_t id = 0;
        CAbiFStoreError err{};
        if (submit_fn_(fha_, {cmd.data(), cmd.size()}, &id, &err) != 0) return false;
        while (true) {
            CAbiFhaResult res{};
            const int rc = poll_fn_(fha_, 1, &res, &err);
            if (rc < 0) return false;
            if (rc == 1 && res.id == id) {
                return res.error.code == 0;
            }
        }
    }

    std::string master_ep_;
    std::string group_name_;
    std::vector<std::string> voters_;
    bool bootstrap_ = false;
    std::string node_id_;
    PersistedClusterState fsm_state_;
    PinnedOwnerThread owner_;
    void* lib_ = nullptr;
    void* fha_ = nullptr;
    OpenFn open_fn_ = nullptr;
    CtrlFn ctrl_fn_ = nullptr;
    InspectFn inspect_fn_ = nullptr;
    WinFn win_fn_ = nullptr;
    SubmitFn submit_fn_ = nullptr;
    PollFn poll_fn_ = nullptr;
    ImgAppendFn img_fn_ = nullptr;
    CloseFn close_fn_ = nullptr;
};
#endif  // defined(__linux__)

}  // namespace

StatusOr<std::shared_ptr<IMasterCoordinator>> CreateMasterCoordinator(
    const std::string& coordinator_uri) {
    bool is_fha = false;
    std::string rest;
    if (coordinator_uri.rfind("fstore-kv://", 0) == 0) {
        is_fha = false;
        rest = coordinator_uri.substr(12);
    } else if (coordinator_uri.rfind("fstore-fha://", 0) == 0) {
        is_fha = true;
        rest = coordinator_uri.substr(13);
    } else {
        return Status::InvalidArgument(
            "unsupported coordinator URI (expected fstore-kv:// or fstore-fha://): " +
            coordinator_uri);
    }

    if (rest.empty()) {
        return Status::InvalidArgument("empty path/endpoint in coordinator URI: " + coordinator_uri);
    }

    // Local atomic simulation mode (`fstore-kv:///path/to/dir` or `fstore-fha:///path/to/dir`)
    if (rest.front() == '/') {
        auto qpos = rest.find('?');
        const std::string dir_path = (qpos == std::string::npos) ? rest : rest.substr(0, qpos);
        auto coord = std::make_shared<LocalAtomicFStoreCoordinator>(dir_path, is_fha);
        Status s = coord->Init();
        if (!s.ok()) return s;
        return std::shared_ptr<IMasterCoordinator>(std::move(coord));
    }

    // Remote FStore cluster mode (`fstore-kv://host:port/pool` or `fstore-fha://host:port/group?voters=...`)
#if defined(__linux__)
    std::string path_part = rest;
    std::string query_part;
    const auto qpos = rest.find('?');
    if (qpos != std::string::npos) {
        path_part = rest.substr(0, qpos);
        query_part = rest.substr(qpos + 1);
    }
    const auto slash = path_part.find('/');
    const std::string host_port = (slash == std::string::npos) ? path_part : path_part.substr(0, slash);
    const std::string target_name =
        (slash != std::string::npos && slash + 1 < path_part.size())
            ? path_part.substr(slash + 1)
            : "kvcache-coord";

    if (!is_fha) {
        auto coord = std::make_shared<DynamicFStoreKvCoordinator>(host_port, target_name);
        Status s = coord->Init();
        if (!s.ok()) return s;
        return std::shared_ptr<IMasterCoordinator>(std::move(coord));
    } else {
        auto qmap = ParseQueryParams(query_part);
        const auto voters = SplitChar(qmap["voters"], ',');
        const bool bootstrap = (qmap["bootstrap"] == "1" || qmap["bootstrap"] == "true");
        auto coord = std::make_shared<DynamicFStoreFhaCoordinator>(
            host_port == "standalone" ? "" : host_port, target_name, voters, bootstrap);
        Status s = coord->Init();
        if (!s.ok()) return s;
        return std::shared_ptr<IMasterCoordinator>(std::move(coord));
    }
#else
    return Status::NotSupported(
        "remote FStore C SDK (libfstore_c.so) requires Linux; use fstore-kv:///local/dir on macOS");
#endif
}

}  // namespace kvcache
