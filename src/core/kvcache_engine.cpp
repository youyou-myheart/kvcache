#include "kvcache/kvcache.hpp"

#include "common/circuit_breaker.hpp"
#include "memory/memory_tier.hpp"
#include "memory/shm_slab_pool.hpp"
#include "memory/slab_pool.hpp"
#include "nvme/nvme_engine.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <future>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace kvcache {
namespace {

struct PendingTask {
    BlockKey key;
    BufferHandle buffer;
    PutOptions opts;
};

class NegativeCache {
public:
    NegativeCache(std::size_t capacity, std::uint32_t ttl_ms)
        : capacity_(capacity), ttl_(ttl_ms) {}

    bool Contains(const BlockKey& key) {
        if (capacity_ == 0 || ttl_.count() == 0) return false;
        std::lock_guard<std::mutex> lock(mu_);
        auto it = map_.find(key);
        if (it == map_.end()) return false;
        if (std::chrono::steady_clock::now() >= it->second) {
            map_.erase(it);
            return false;
        }
        return true;
    }

    void Insert(const BlockKey& key) {
        if (capacity_ == 0 || ttl_.count() == 0) return;
        std::lock_guard<std::mutex> lock(mu_);
        if (map_.size() >= capacity_) {
            map_.clear();
        }
        map_[key] = std::chrono::steady_clock::now() + ttl_;
    }

    void Erase(const BlockKey& key) {
        if (capacity_ == 0) return;
        std::lock_guard<std::mutex> lock(mu_);
        map_.erase(key);
    }

private:
    std::size_t capacity_;
    std::chrono::milliseconds ttl_;
    std::mutex mu_;
    std::unordered_map<BlockKey, std::chrono::steady_clock::time_point, BlockKeyHash> map_;
};

class BoundedWorkerPool {
public:
    using Handler = std::function<void(PendingTask&&)>;

    BoundedWorkerPool(std::size_t num_threads,
                      std::size_t max_queue_size,
                      Handler handler,
                      std::atomic<std::uint64_t>* dropped_counter)
        : max_queue_size_(max_queue_size),
          handler_(std::move(handler)),
          dropped_counter_(dropped_counter) {
        const std::size_t n = std::max<std::size_t>(num_threads, 1);
        workers_.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            workers_.emplace_back([this] { WorkerLoop(); });
        }
    }

    ~BoundedWorkerPool() { Stop(); }

    bool Enqueue(PendingTask task) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (stopping_ || queue_.size() >= max_queue_size_) {
                if (dropped_counter_) {
                    dropped_counter_->fetch_add(1, std::memory_order_relaxed);
                }
                return false;
            }
            queue_.push_back(std::move(task));
        }
        cv_.notify_one();
        return true;
    }

    bool Flush(std::uint32_t timeout_ms) {
        std::unique_lock<std::mutex> lock(mu_);
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        return drained_cv_.wait_until(lock, deadline, [this] {
            return queue_.empty() && active_workers_ == 0;
        });
    }

    void Stop() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (stopping_) return;
            stopping_ = true;
        }
        cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
    }

private:
    void WorkerLoop() {
        while (true) {
            PendingTask task;
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
                if (stopping_ && queue_.empty()) return;
                task = std::move(queue_.front());
                queue_.pop_front();
                ++active_workers_;
            }

            if (handler_) handler_(std::move(task));

            {
                std::lock_guard<std::mutex> lock(mu_);
                --active_workers_;
                if (queue_.empty() && active_workers_ == 0) {
                    drained_cv_.notify_all();
                }
            }
        }
    }

    std::size_t max_queue_size_;
    Handler handler_;
    std::atomic<std::uint64_t>* dropped_counter_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable drained_cv_;
    std::deque<PendingTask> queue_;
    std::size_t active_workers_ = 0;
    bool stopping_ = false;
    std::vector<std::thread> workers_;
};

}  // namespace

struct KVCacheEngine::Impl {
    EngineConfig config;
    std::shared_ptr<internal::AlignedSlabPool> slab_pool;
    std::unique_ptr<internal::MemoryTier> l1;
    std::unique_ptr<internal::ShmMemoryTier> shm_l1;
    std::unique_ptr<internal::INvmeEngine> l2;
    std::shared_ptr<IStorageBackend> l3;
    std::shared_ptr<IClusterDirectory> cluster_dir;
    std::shared_ptr<IP2PTransport> p2p;
    std::unique_ptr<internal::CircuitBreaker> l3_cb;
    std::unique_ptr<NegativeCache> neg_cache;
    std::unique_ptr<BoundedWorkerPool> l2_pool;
    std::unique_ptr<BoundedWorkerPool> l3_pool;

    LatencyTracker l1_latency;
    LatencyTracker l2_latency;
    LatencyTracker l3_latency;

    struct InFlight {
        std::shared_future<GetResult> future;
    };
    std::mutex sf_mu;
    std::unordered_map<BlockKey, InFlight, BlockKeyHash> in_flight;

    std::atomic<std::uint64_t> l1_hits{0};
    std::atomic<std::uint64_t> shm_hits{0};
    std::atomic<std::uint64_t> peer_p2p_hits{0};
    std::atomic<std::uint64_t> l2_hits{0};
    std::atomic<std::uint64_t> l3_hits{0};
    std::atomic<std::uint64_t> misses{0};
    std::atomic<std::uint64_t> l2_writes{0};
    std::atomic<std::uint64_t> l3_writes{0};
    std::atomic<std::uint64_t> write_dropped{0};
    std::atomic<std::uint64_t> crc_mismatches{0};
    std::atomic<std::uint64_t> singleflight_dedup{0};
    std::atomic<std::uint64_t> negative_cache_hits{0};
    std::atomic<std::uint64_t> compressed_bytes_saved{0};
    std::atomic<bool> shutdown_called{false};

    std::mutex hb_mu;
    std::condition_variable hb_cv;
    bool hb_stop = false;
    std::thread hb_thread;

    void StartHeartbeatLoop() {
        if (!cluster_dir || !p2p) return;
        NodeRoutingProfile prof{config.node_id, p2p->ListenEndpoint(), config.initial_load_factor};
        (void)cluster_dir->SendHeartbeat(prof, config.cluster_lease_ttl_ms);

        if (config.heartbeat_interval_ms == 0) return;
        hb_thread = std::thread([this] {
            while (true) {
                std::unique_lock<std::mutex> lk(hb_mu);
                hb_cv.wait_for(lk, std::chrono::milliseconds(config.heartbeat_interval_ms),
                               [this] { return hb_stop; });
                if (hb_stop) return;
                lk.unlock();

                NodeRoutingProfile p{config.node_id, p2p->ListenEndpoint(),
                                     config.initial_load_factor};
                (void)cluster_dir->SendHeartbeat(p, config.cluster_lease_ttl_ms);
            }
        });
    }

    void StopHeartbeatLoop() {
        {
            std::lock_guard<std::mutex> lk(hb_mu);
            hb_stop = true;
        }
        hb_cv.notify_all();
        if (hb_thread.joinable()) hb_thread.join();
    }

    Status Init() {
        slab_pool = std::make_shared<internal::AlignedSlabPool>(
            config.l1.max_bytes, config.l1.slab_alignment, config.l1.use_cuda_pinned);

        neg_cache = std::make_unique<NegativeCache>(
            config.pipeline.negative_cache_capacity,
            config.pipeline.negative_cache_ttl_ms);

        l3_cb = std::make_unique<internal::CircuitBreaker>(
            config.pipeline.circuit_breaker_failure_threshold,
            config.pipeline.circuit_breaker_reset_ms);

        // Optional same-host multi-process SHM L1 pool.
        if (!config.l1.shm_name.empty()) {
            auto r = internal::ShmMemoryTier::Open(
                config.l1.shm_name, config.l1.shm_max_bytes, config.l1.shm_slot_bytes);
            if (!r.ok()) return r.status();
            shm_l1 = std::move(r).value();
        }

        // Optional L2 NVMe engine.
        if (config.l2.engine == NvmeEngineType::kLogSegment) {
            auto r = internal::CreateLogSegmentNvmeEngine(config.l2);
            if (!r.ok()) return r.status();
            l2 = std::move(r).value();
        } else if (config.l2.engine == NvmeEngineType::kDirFile) {
            auto r = internal::CreateDirFileNvmeEngine(config.l2);
            if (!r.ok()) return r.status();
            l2 = std::move(r).value();
        }

        if (l2) {
            l2_pool = std::make_unique<BoundedWorkerPool>(
                config.pipeline.l2_worker_threads,
                config.pipeline.max_pending_l2_items,
                [this](PendingTask&& task) { WriteL2(task.key, task.buffer); },
                &write_dropped);
        }
        if (l3) {
            l3_pool = std::make_unique<BoundedWorkerPool>(
                config.pipeline.l3_worker_threads,
                config.pipeline.max_pending_l3_items,
                [this](PendingTask&& task) { WriteL3(task.key, task.buffer, task.opts); },
                &write_dropped);
        }

        // L1 eviction hook: deregister from cluster directory + spill if configured.
        internal::MemoryTier::EvictionCallback evict_cb =
            [this](const BlockKey& k, BufferHandle buf) {
                if (cluster_dir) {
                    (void)cluster_dir->UnregisterBlock(k, config.node_id);
                }
                if (config.write_policy == WritePolicy::kEvictionSpill) {
                    if (l2_pool) {
                        l2_pool->Enqueue(PendingTask{k, buf, {}});
                    } else if (l3_pool) {
                        l3_pool->Enqueue(PendingTask{k, buf, {}});
                    }
                }
            };
        l1 = std::make_unique<internal::MemoryTier>(config.l1, std::move(evict_cb));

        // Start P2P server and background cluster heartbeat if configured.
        if (p2p) {
            Status s = p2p->StartServer([this](const BlockKey& k) -> std::optional<BufferHandle> {
                return l1->Get(k);
            });
            if (!s.ok()) return s;
            StartHeartbeatLoop();
        }
        return Status::Ok();
    }

    BufferHandle MaybeCompress(const BufferHandle& raw) {
        if (config.l2_l3_compression == CompressionType::kNone || raw.empty()) {
            return raw;
        }
        auto enc_or = KvCodec::Compress(raw.span(), config.l2_l3_compression, config.quant_group_size);
        if (!enc_or.ok()) return raw;
        const auto& enc = enc_or.value();
        auto out_or = slab_pool->Allocate(enc.size());
        if (!out_or.ok()) return raw;
        BufferHandle out = std::move(out_or).value();
        std::memcpy(out.data(), enc.data(), enc.size());
        if (raw.size() > enc.size()) {
            compressed_bytes_saved.fetch_add(raw.size() - enc.size(), std::memory_order_relaxed);
        }
        return out;
    }

    StatusOr<BufferHandle> MaybeDecompress(BufferHandle stored) {
        if (config.l2_l3_compression == CompressionType::kNone || stored.empty()) {
            return stored;
        }
        auto dec_or = KvCodec::Decompress(stored.span());
        if (!dec_or.ok()) return dec_or.status();
        const auto& dec = dec_or.value();
        auto out_or = slab_pool->Allocate(dec.size());
        if (!out_or.ok()) return out_or.status();
        BufferHandle out = std::move(out_or).value();
        std::memcpy(out.data(), dec.data(), dec.size());
        return out;
    }

    void RegisterLocalReplica(const BlockKey& key, const BufferHandle& buffer) {
        if (!cluster_dir || !p2p || buffer.empty()) return;
        RemoteBlockLocation loc;
        loc.node_id = config.node_id;
        loc.endpoint = p2p->ListenEndpoint();
        loc.tier = Tier::kL1Memory;
        loc.remote_addr = reinterpret_cast<std::uint64_t>(buffer.data());
        loc.rkey = buffer.backing() ? buffer.backing()->rdma_rkey : 0;
        loc.byte_length = buffer.size();
        (void)cluster_dir->RegisterBlock(key, loc, config.cluster_lease_ttl_ms);
    }

    void WriteL2(const BlockKey& key, const BufferHandle& buf) {
        if (!l2 || buf.empty()) return;
        BufferHandle to_store = MaybeCompress(buf);
        Status s = l2->Put(key, to_store);
        if (s.ok()) l2_writes.fetch_add(1, std::memory_order_relaxed);
    }

    void WriteL3(const BlockKey& key, const BufferHandle& buf, const PutOptions& opts) {
        if (!l3 || buf.empty()) return;
        if (!l3_cb->AllowRequest()) {
            write_dropped.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        BufferHandle to_store = MaybeCompress(buf);
        Status s = l3->Put(key, to_store, opts);
        if (s.ok()) {
            l3_cb->RecordSuccess();
            l3_writes.fetch_add(1, std::memory_order_relaxed);
        } else {
            l3_cb->RecordFailure();
        }
    }

    GetResult LoadFromLowerTiers(const BlockKey& key, const RequestOptions& opts) {
        // 1. Try same-host SHM L1 pool first.
        if (shm_l1) {
            auto r = shm_l1->Get(key, *slab_pool);
            if (r.ok()) {
                BufferHandle buf = std::move(r).value();
                l1->Put(key, buf, opts.priority);
                shm_hits.fetch_add(1, std::memory_order_relaxed);
                return {Status::Ok(), Tier::kShmL1, std::move(buf)};
            }
        }

        // 2. Try cross-node Peer L1 via ClusterDirectory + P2P/RDMA transport.
        if (opts.allow_peer_p2p && cluster_dir && p2p) {
            auto locs_or = cluster_dir->Lookup(key);
            if (locs_or.ok()) {
                for (const auto& loc : locs_or.value()) {
                    if (loc.node_id == config.node_id) continue;
                    const std::size_t alloc_sz =
                        loc.byte_length > 0 ? loc.byte_length : (1024ULL * 1024ULL);
                    auto buf_or = slab_pool->Allocate(alloc_sz);
                    if (!buf_or.ok()) break;
                    BufferHandle buf = std::move(buf_or).value();
                    std::size_t actual_len = 0;
                    Status s = p2p->FetchRemote(loc, key, buf, &actual_len);
                    if (s.ok()) {
                        BufferHandle exact = buf.Slice(0, actual_len);
                        if (config.pipeline.promote_on_peer_hit_to_l1) {
                            l1->Put(key, exact, opts.priority);
                            // Hotspot multi-replica diffusion: register our promoted L1 copy
                            // so subsequent Decode peers load-balance across us too!
                            RegisterLocalReplica(key, exact);
                        }
                        peer_p2p_hits.fetch_add(1, std::memory_order_relaxed);
                        return {Status::Ok(), Tier::kPeerL1, std::move(exact)};
                    }
                }
            }
        }

        // 3. Try L2 NVMe.
        if (opts.allow_l2 && l2) {
            auto t0 = std::chrono::steady_clock::now();
            auto r = l2->Get(key, *slab_pool);
            if (r.ok()) {
                auto dec_or = MaybeDecompress(std::move(r).value());
                if (dec_or.ok()) {
                    BufferHandle buf = std::move(dec_or).value();
                    if (config.pipeline.promote_on_l2_hit) {
                        l1->Put(key, buf, opts.priority);
                    }
                    l2_hits.fetch_add(1, std::memory_order_relaxed);
                    l2_latency.RecordUs(std::chrono::duration<double, std::micro>(
                                            std::chrono::steady_clock::now() - t0)
                                            .count());
                    return {Status::Ok(), Tier::kL2Nvme, std::move(buf)};
                }
                crc_mismatches.fetch_add(1, std::memory_order_relaxed);
                (void)l2->Remove(key);
            } else if (r.status().code() == StatusCode::kCorrupted) {
                crc_mismatches.fetch_add(1, std::memory_order_relaxed);
            }
        }

        // 4. Try L3 Backend.
        if (opts.allow_l3 && l3) {
            if (neg_cache->Contains(key)) {
                negative_cache_hits.fetch_add(1, std::memory_order_relaxed);
                misses.fetch_add(1, std::memory_order_relaxed);
                return {Status::NotFound("negative cache hit"), Tier::kNone, {}};
            }
            if (!l3_cb->AllowRequest()) {
                misses.fetch_add(1, std::memory_order_relaxed);
                return {Status::Unavailable("L3 circuit breaker open"), Tier::kNone, {}};
            }

            auto t0 = std::chrono::steady_clock::now();
            std::size_t alloc_sz = std::min<std::size_t>(
                std::max<std::size_t>(config.l1.slab_alignment, 1024ULL * 1024ULL),
                config.l1.max_bytes);
            auto buf_or = slab_pool->Allocate(alloc_sz);
            if (!buf_or.ok()) {
                misses.fetch_add(1, std::memory_order_relaxed);
                return {buf_or.status(), Tier::kNone, {}};
            }
            BufferHandle buf = std::move(buf_or).value();

            IoContext io_ctx{opts.timeout_ms, opts.priority};
            std::size_t actual_len = 0;
            Status s = l3->Get(key, buf, &actual_len, io_ctx);
            if (s.code() == StatusCode::kResourceExhausted && actual_len > buf.size()) {
                auto bigger = slab_pool->Allocate(actual_len);
                if (bigger.ok()) {
                    buf = std::move(bigger).value();
                    s = l3->Get(key, buf, &actual_len, io_ctx);
                }
            }

            if (s.ok()) {
                l3_cb->RecordSuccess();
                BufferHandle stored_exact = buf.Slice(0, actual_len);
                auto dec_or = MaybeDecompress(stored_exact);
                if (!dec_or.ok()) {
                    crc_mismatches.fetch_add(1, std::memory_order_relaxed);
                    (void)l3->Delete(key, io_ctx);
                    misses.fetch_add(1, std::memory_order_relaxed);
                    return {Status::NotFound("corrupted compressed payload"), Tier::kNone, {}};
                }
                BufferHandle exact = std::move(dec_or).value();
                if (config.pipeline.promote_on_l3_hit_to_l1) {
                    l1->Put(key, exact, opts.priority);
                    RegisterLocalReplica(key, exact);
                }
                if (config.pipeline.promote_on_l3_hit_to_l2 && l2_pool) {
                    l2_pool->Enqueue(PendingTask{key, exact, {}});
                }
                l3_hits.fetch_add(1, std::memory_order_relaxed);
                l3_latency.RecordUs(std::chrono::duration<double, std::micro>(
                                        std::chrono::steady_clock::now() - t0)
                                        .count());
                return {Status::Ok(), Tier::kL3Backend, std::move(exact)};
            }

            if (s.IsNotFound()) {
                l3_cb->RecordSuccess();
                neg_cache->Insert(key);
            } else if (s.code() == StatusCode::kCorrupted) {
                crc_mismatches.fetch_add(1, std::memory_order_relaxed);
                (void)l3->Delete(key, io_ctx);
            } else {
                l3_cb->RecordFailure();
            }
        }

        misses.fetch_add(1, std::memory_order_relaxed);
        return {Status::NotFound("cache miss"), Tier::kNone, {}};
    }

    GetResult GetWithSingleflight(const BlockKey& key, const RequestOptions& opts) {
        auto t0 = std::chrono::steady_clock::now();
        if (auto hit = l1->Get(key); hit.has_value()) {
            l1_hits.fetch_add(1, std::memory_order_relaxed);
            l1_latency.RecordUs(std::chrono::duration<double, std::micro>(
                                    std::chrono::steady_clock::now() - t0)
                                    .count());
            return {Status::Ok(), Tier::kL1Memory, std::move(*hit)};
        }

        std::promise<GetResult> leader_promise;
        std::shared_future<GetResult> wait_future;
        bool is_leader = false;

        {
            std::lock_guard<std::mutex> lock(sf_mu);
            auto it = in_flight.find(key);
            if (it != in_flight.end()) {
                wait_future = it->second.future;
                singleflight_dedup.fetch_add(1, std::memory_order_relaxed);
            } else {
                is_leader = true;
                wait_future = leader_promise.get_future().share();
                in_flight.emplace(key, InFlight{wait_future});
            }
        }

        if (!is_leader) return wait_future.get();

        GetResult res = LoadFromLowerTiers(key, opts);
        {
            std::lock_guard<std::mutex> lock(sf_mu);
            in_flight.erase(key);
        }
        leader_promise.set_value(res);
        return res;
    }
};

KVCacheEngine::KVCacheEngine(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

KVCacheEngine::~KVCacheEngine() {
    (void)Shutdown();
}

StatusOr<std::unique_ptr<KVCacheEngine>> KVCacheEngine::Create(
    const EngineConfig& config,
    std::shared_ptr<IStorageBackend> l3_backend,
    std::shared_ptr<IClusterDirectory> cluster_dir,
    std::shared_ptr<IP2PTransport> p2p_transport) {
    auto impl = std::make_unique<Impl>();
    impl->config = config;
    impl->l3 = std::move(l3_backend);
    impl->cluster_dir = std::move(cluster_dir);
    impl->p2p = std::move(p2p_transport);
    Status s = impl->Init();
    if (!s.ok()) return s;
    return std::unique_ptr<KVCacheEngine>(new KVCacheEngine(std::move(impl)));
}

StatusOr<BufferHandle> KVCacheEngine::AllocateBuffer(std::size_t bytes) {
    return impl_->slab_pool->Allocate(bytes);
}

StatusOr<MatchResult> KVCacheEngine::MatchPrefix(
    std::span<const BlockKey> prefix_keys, const RequestOptions& opts) {
    MatchResult result;
    result.block_tiers.reserve(prefix_keys.size());

    // Step 1: Local fast check (L1 -> SHM -> L2). Stop at first local miss or check peer L1 in batch.
    std::size_t idx = 0;
    while (idx < prefix_keys.size()) {
        if (impl_->l1->Exists(prefix_keys[idx])) {
            result.block_tiers.push_back(Tier::kL1Memory);
            ++idx;
            continue;
        }
        if (impl_->shm_l1 && impl_->shm_l1->Exists(prefix_keys[idx])) {
            result.block_tiers.push_back(Tier::kShmL1);
            ++idx;
            continue;
        }
        break;
    }

    // Step 2: Single BatchLookup against distributed cluster directory for remaining suffix.
    if (idx < prefix_keys.size()) {
        std::vector<bool> peer_hit(prefix_keys.size() - idx, false);
        if (opts.allow_peer_p2p && impl_->cluster_dir && impl_->p2p) {
            auto batch_or = impl_->cluster_dir->BatchLookup(prefix_keys.subspan(idx));
            if (batch_or.ok()) {
                const auto& lists = batch_or.value();
                for (std::size_t i = 0; i < lists.size() && i < peer_hit.size(); ++i) {
                    for (const auto& loc : lists[i]) {
                        if (loc.node_id != impl_->config.node_id) {
                            peer_hit[i] = true;
                            break;
                        }
                    }
                }
            }
        }

        std::size_t rel = 0;
        while (idx < prefix_keys.size()) {
            if (impl_->l1->Exists(prefix_keys[idx])) {
                result.block_tiers.push_back(Tier::kL1Memory);
            } else if (impl_->shm_l1 && impl_->shm_l1->Exists(prefix_keys[idx])) {
                result.block_tiers.push_back(Tier::kShmL1);
            } else if (peer_hit[rel]) {
                result.block_tiers.push_back(Tier::kPeerL1);
            } else if (opts.allow_l2 && impl_->l2 && impl_->l2->Exists(prefix_keys[idx])) {
                result.block_tiers.push_back(Tier::kL2Nvme);
            } else {
                break;
            }
            ++idx;
            ++rel;
        }
    }

    if (idx < prefix_keys.size() && opts.allow_l3 && impl_->l3 &&
        impl_->l3_cb->AllowRequest()) {
        std::size_t probe_end = idx;
        while (probe_end < prefix_keys.size()) {
            if (impl_->neg_cache->Contains(prefix_keys[probe_end])) {
                impl_->negative_cache_hits.fetch_add(1, std::memory_order_relaxed);
                break;
            }
            ++probe_end;
        }

        if (probe_end > idx) {
            IoContext io_ctx{opts.timeout_ms, opts.priority};
            auto exists_or = impl_->l3->BatchExists(
                prefix_keys.subspan(idx, probe_end - idx), io_ctx);
            if (exists_or.ok()) {
                impl_->l3_cb->RecordSuccess();
                const auto& flags = exists_or.value();
                for (std::size_t i = 0; i < flags.size(); ++i) {
                    const BlockKey& k = prefix_keys[idx + i];
                    if (impl_->l1->Exists(k)) {
                        result.block_tiers.push_back(Tier::kL1Memory);
                    } else if (opts.allow_l2 && impl_->l2 && impl_->l2->Exists(k)) {
                        result.block_tiers.push_back(Tier::kL2Nvme);
                    } else if (flags[i]) {
                        result.block_tiers.push_back(Tier::kL3Backend);
                    } else {
                        impl_->neg_cache->Insert(k);
                        break;
                    }
                }
            } else {
                impl_->l3_cb->RecordFailure();
            }
        }
    }

    result.matched_blocks = result.block_tiers.size();
    return result;
}

GetResult KVCacheEngine::Get(const BlockKey& key, const RequestOptions& opts) {
    return impl_->GetWithSingleflight(key, opts);
}

std::vector<GetResult> KVCacheEngine::BatchGet(
    std::span<const BlockKey> keys, const RequestOptions& opts) {
    std::vector<GetResult> results;
    results.reserve(keys.size());
    for (const auto& k : keys) {
        results.push_back(impl_->GetWithSingleflight(k, opts));
    }
    return results;
}

Status KVCacheEngine::Put(const BlockKey& key, BufferHandle buffer, const PutOptions& opts) {
    if (buffer.empty()) {
        return Status::InvalidArgument("cannot put empty buffer");
    }
    impl_->neg_cache->Erase(key);
    impl_->l1->Put(key, buffer, opts.priority);

    // Populate same-host SHM pool if configured.
    if (impl_->shm_l1) {
        (void)impl_->shm_l1->Put(key, buffer);
    }

    // Publish L1 presence to cluster directory for peer P2P / RDMA direct reads.
    impl_->RegisterLocalReplica(key, buffer);

    if (impl_->config.write_policy == WritePolicy::kAsyncWriteBehind) {
        if (impl_->l2_pool) impl_->l2_pool->Enqueue(PendingTask{key, buffer, opts});
        if (impl_->l3_pool) impl_->l3_pool->Enqueue(PendingTask{key, buffer, opts});
    } else if (impl_->config.write_policy == WritePolicy::kSyncWriteThrough) {
        impl_->WriteL2(key, buffer);
        impl_->WriteL3(key, buffer, opts);
    }
    return Status::Ok();
}

Status KVCacheEngine::BatchPut(std::span<const PutItem> items) {
    for (const auto& item : items) {
        Status s = Put(item.key, item.buffer, item.opts);
        if (!s.ok()) return s;
    }
    return Status::Ok();
}

std::future<Status> KVCacheEngine::PrefetchAsync(
    std::vector<BlockKey> keys, const RequestOptions& opts) {
    return std::async(std::launch::async, [this, keys = std::move(keys), opts]() -> Status {
        for (const auto& k : keys) {
            if (impl_->l1->Exists(k)) continue;
            (void)impl_->GetWithSingleflight(k, opts);
        }
        return Status::Ok();
    });
}

void KVCacheEngine::EvictL1(const BlockKey& key) {
    impl_->l1->Remove(key);
    if (impl_->cluster_dir) {
        (void)impl_->cluster_dir->UnregisterBlock(key, impl_->config.node_id);
    }
}

void KVCacheEngine::ClearL1() {
    impl_->l1->Clear();
}

Status KVCacheEngine::Flush(std::uint32_t timeout_ms) {
    bool ok = true;
    if (impl_->l2_pool) ok = impl_->l2_pool->Flush(timeout_ms) && ok;
    if (impl_->l3_pool) ok = impl_->l3_pool->Flush(timeout_ms) && ok;
    return ok ? Status::Ok() : Status::Timeout("flush timed out waiting for background queues");
}

EngineStats KVCacheEngine::Stats() const {
    EngineStats s;
    s.l1_hits = impl_->l1_hits.load(std::memory_order_relaxed);
    s.shm_hits = impl_->shm_hits.load(std::memory_order_relaxed);
    s.peer_p2p_hits = impl_->peer_p2p_hits.load(std::memory_order_relaxed);
    s.l2_hits = impl_->l2_hits.load(std::memory_order_relaxed);
    s.l3_hits = impl_->l3_hits.load(std::memory_order_relaxed);
    s.misses = impl_->misses.load(std::memory_order_relaxed);
    s.l1_used_bytes = impl_->l1->UsedBytes();
    s.l1_entries = impl_->l1->EntryCount();
    s.l1_evictions = impl_->l1->EvictionCount();
    if (impl_->l2) {
        s.l2_used_bytes = impl_->l2->UsedBytes();
        s.l2_entries = impl_->l2->EntryCount();
        s.l2_reclaims = impl_->l2->ReclaimCount();
        s.l2_reinsertions = impl_->l2->ReinsertionCount();
    }
    s.l2_writes = impl_->l2_writes.load(std::memory_order_relaxed);
    s.l3_writes = impl_->l3_writes.load(std::memory_order_relaxed);
    s.write_dropped = impl_->write_dropped.load(std::memory_order_relaxed);
    s.crc_mismatches = impl_->crc_mismatches.load(std::memory_order_relaxed);
    s.singleflight_dedup = impl_->singleflight_dedup.load(std::memory_order_relaxed);
    s.negative_cache_hits = impl_->negative_cache_hits.load(std::memory_order_relaxed);
    s.compressed_bytes_saved = impl_->compressed_bytes_saved.load(std::memory_order_relaxed);
    s.l3_circuit_open = impl_->l3_cb->IsOpen();
    return s;
}

std::string KVCacheEngine::ExportPrometheus() const {
    return ExportPrometheusMetrics(
        Stats(),
        impl_->config.node_id,
        impl_->l1_latency.Percentile(99.0),
        impl_->l2_latency.Percentile(99.0),
        impl_->l3_latency.Percentile(99.0));
}

Status KVCacheEngine::Shutdown() {
    bool expected = false;
    if (!impl_->shutdown_called.compare_exchange_strong(expected, true)) {
        return Status::Ok();
    }
    impl_->StopHeartbeatLoop();
    if (impl_->cluster_dir && impl_->p2p) {
        (void)impl_->cluster_dir->NodeLeave(impl_->config.node_id);
    }
    if (impl_->p2p) impl_->p2p->StopServer();
    if (impl_->l2_pool) impl_->l2_pool->Stop();
    if (impl_->l3_pool) impl_->l3_pool->Stop();
    return Status::Ok();
}

}  // namespace kvcache
