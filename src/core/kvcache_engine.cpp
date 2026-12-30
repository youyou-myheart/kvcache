#include "kvcache/kvcache.hpp"

#include "common/circuit_breaker.hpp"
#include "memory/memory_tier.hpp"
#include "memory/shm_slab_pool.hpp"
#include "memory/slab_pool.hpp"
#include "nvme/nvme_engine.hpp"

#include <algorithm>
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
        if (map_.size() >= capacity_) map_.clear();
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

// Micro-batching bounded async worker pool: drains up to `max_batch_size` queued
// items per wakeup so L3 backends pack multiple KV blocks into a single chunk/object!
class BoundedBatchWorkerPool {
public:
    using BatchHandler = std::function<void(std::vector<PendingTask>&&)>;

    BoundedBatchWorkerPool(std::size_t num_threads,
                           std::size_t max_queue_size,
                           std::size_t max_batch_size,
                           BatchHandler handler,
                           std::atomic<std::uint64_t>* dropped_counter)
        : max_queue_size_(max_queue_size),
          max_batch_size_(std::max<std::size_t>(max_batch_size, 1)),
          handler_(std::move(handler)),
          dropped_counter_(dropped_counter) {
        const std::size_t n = std::max<std::size_t>(num_threads, 1);
        workers_.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            workers_.emplace_back([this] { WorkerLoop(); });
        }
    }

    ~BoundedBatchWorkerPool() { Stop(); }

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

    std::size_t EnqueueBatch(std::vector<PendingTask> tasks) {
        std::size_t accepted = 0;
        {
            std::lock_guard<std::mutex> lock(mu_);
            for (auto& t : tasks) {
                if (stopping_ || queue_.size() >= max_queue_size_) {
                    if (dropped_counter_) {
                        dropped_counter_->fetch_add(1, std::memory_order_relaxed);
                    }
                    continue;
                }
                queue_.push_back(std::move(t));
                ++accepted;
            }
        }
        if (accepted > 0) cv_.notify_all();
        return accepted;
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
            std::vector<PendingTask> batch;
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
                if (stopping_ && queue_.empty()) return;

                const std::size_t take = std::min(queue_.size(), max_batch_size_);
                batch.reserve(take);
                for (std::size_t i = 0; i < take; ++i) {
                    batch.push_back(std::move(queue_.front()));
                    queue_.pop_front();
                }
                ++active_workers_;
            }

            if (handler_ && !batch.empty()) {
                handler_(std::move(batch));
            }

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
    std::size_t max_batch_size_;
    BatchHandler handler_;
    std::atomic<std::uint64_t>* dropped_counter_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable drained_cv_;
    std::deque<PendingTask> queue_;
    std::size_t active_workers_ = 0;
    bool stopping_ = false;
    std::vector<std::thread> workers_;
};

class AsyncJobPool {
public:
    AsyncJobPool(std::size_t num_threads, std::size_t max_queue_size)
        : max_queue_size_(std::max<std::size_t>(max_queue_size, 16)) {
        const std::size_t n = std::max<std::size_t>(num_threads, 1);
        workers_.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            workers_.emplace_back([this] { Loop(); });
        }
    }

    ~AsyncJobPool() { Stop(); }

    bool Submit(std::function<void()> fn) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stopping_ || queue_.size() >= max_queue_size_) {
                return false;
            }
            queue_.push_back(std::move(fn));
        }
        cv_.notify_one();
        return true;
    }

    void Stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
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
    void Loop() {
        while (true) {
            std::function<void()> job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this] { return stopping_ || !queue_.empty(); });
                if (stopping_ && queue_.empty()) return;
                job = std::move(queue_.front());
                queue_.pop_front();
            }
            if (job) job();
        }
    }

    std::size_t max_queue_size_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::function<void()>> queue_;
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
    std::unique_ptr<BoundedBatchWorkerPool> l2_pool;
    std::unique_ptr<BoundedBatchWorkerPool> l3_pool;
    std::unique_ptr<AsyncJobPool> async_fetch_pool;

    LatencyTracker l1_latency;
    LatencyTracker l2_latency;
    LatencyTracker l3_latency;

    struct InFlight {
        std::shared_future<GetResult> future;
    };
    std::mutex sf_mu;
    std::unordered_map<BlockKey, InFlight, BlockKeyHash> in_flight;

    std::atomic<double> live_load_factor{0.0};
    std::atomic<std::uint64_t> l1_hits{0};
    std::atomic<std::uint64_t> shm_hits{0};
    std::atomic<std::uint64_t> peer_p2p_hits{0};
    std::atomic<std::uint64_t> l2_hits{0};
    std::atomic<std::uint64_t> l3_hits{0};
    std::atomic<std::uint64_t> misses{0};
    std::atomic<std::uint64_t> l2_writes{0};
    std::atomic<std::uint64_t> l3_writes{0};
    std::atomic<std::uint64_t> l3_batch_flushes{0};
    std::atomic<std::uint64_t> l3_coalesced_gets{0};
    std::atomic<std::uint64_t> dir_batch_registrations{0};
    std::atomic<std::uint64_t> dir_segment_registrations{0};
    std::atomic<std::uint64_t> peer_segment_hits{0};
    std::atomic<std::uint64_t> p2p_pushes{0};
    std::atomic<std::uint64_t> p2p_direct_target_writes{0};
    std::atomic<std::uint64_t> write_dropped{0};
    std::atomic<std::uint64_t> crc_mismatches{0};
    std::atomic<std::uint64_t> singleflight_dedup{0};
    std::atomic<std::uint64_t> negative_cache_hits{0};
    std::atomic<std::uint64_t> compressed_bytes_saved{0};
    std::atomic<std::uint64_t> async_batch_gets{0};
    std::atomic<bool> shutdown_called{false};

    std::mutex hb_mu;
    std::condition_variable hb_cv;
    bool hb_stop = false;
    std::thread hb_thread;

    void StartHeartbeatLoop() {
        if (!cluster_dir || !p2p) return;
        NodeRoutingProfile prof{config.node_id, p2p->ListenEndpoint(),
                                live_load_factor.load(std::memory_order_relaxed)};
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
                                     live_load_factor.load(std::memory_order_relaxed)};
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
        live_load_factor.store(config.initial_load_factor, std::memory_order_relaxed);
        slab_pool = std::make_shared<internal::AlignedSlabPool>(
            config.l1.max_bytes,
            config.l1.slab_alignment,
            config.l1.use_cuda_pinned,
            p2p ? p2p->MemoryRegistrar() : nullptr);

        neg_cache = std::make_unique<NegativeCache>(
            config.pipeline.negative_cache_capacity,
            config.pipeline.negative_cache_ttl_ms);

        l3_cb = std::make_unique<internal::CircuitBreaker>(
            config.pipeline.circuit_breaker_failure_threshold,
            config.pipeline.circuit_breaker_reset_ms);

        if (!config.l1.shm_name.empty()) {
            auto r = internal::ShmMemoryTier::Open(
                config.l1.shm_name, config.l1.shm_max_bytes, config.l1.shm_slot_bytes);
            if (!r.ok()) return r.status();
            shm_l1 = std::move(r).value();
        }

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
            const std::size_t num_l2_stripes = std::max<std::size_t>(1, config.l2.dir_paths.size());
            const std::size_t effective_l2_threads =
                std::max<std::size_t>(1, std::min(config.pipeline.l2_worker_threads, num_l2_stripes));
            l2_pool = std::make_unique<BoundedBatchWorkerPool>(
                effective_l2_threads,
                config.pipeline.max_pending_l2_items,
                /*max_batch_size=*/16,
                [this](std::vector<PendingTask>&& batch) {
                    WriteL2Batch(std::move(batch));
                },
                &write_dropped);
        }
        if (l3) {
            l3_pool = std::make_unique<BoundedBatchWorkerPool>(
                config.pipeline.l3_worker_threads,
                config.pipeline.max_pending_l3_items,
                /*max_batch_size=*/32,
                [this](std::vector<PendingTask>&& batch) { WriteL3Batch(std::move(batch)); },
                &write_dropped);
        }
        async_fetch_pool = std::make_unique<AsyncJobPool>(
            config.pipeline.async_fetch_threads,
            config.pipeline.max_pending_async_fetches);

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

        if (p2p) {
            p2p->SetIncomingBlockHandler(
                [this](const BlockKey& k, const void* data, std::size_t len) -> Status {
                    if (!data || len == 0) return Status::InvalidArgument("empty pushed block");
                    auto buf_or = slab_pool->Allocate(len);
                    if (!buf_or.ok()) return buf_or.status();
                    BufferHandle buf = std::move(buf_or).value();
                    std::memcpy(buf.data(), data, len);
                    neg_cache->Erase(k);
                    l1->Put(k, buf);
                    if (shm_l1) (void)shm_l1->Put(k, buf);
                    RegisterLocalReplica(k, buf);
                    return Status::Ok();
                });

            p2p->SetTargetCommitHandler(
                [this](const BlockKey& k, BufferHandle preallocated_buf) -> Status {
                    if (preallocated_buf.empty()) {
                        return Status::InvalidArgument("empty committed target buffer");
                    }
                    neg_cache->Erase(k);
                    l1->Put(k, preallocated_buf);
                    if (shm_l1) (void)shm_l1->Put(k, preallocated_buf);
                    RegisterLocalReplica(k, preallocated_buf);
                    return Status::Ok();
                });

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

    RemoteBlockLocation MakeLocalLocation(const BufferHandle& buffer) const {
        RemoteBlockLocation loc;
        loc.node_id = config.node_id;
        loc.endpoint = p2p ? p2p->ListenEndpoint() : "";
        loc.tier = Tier::kL1Memory;
        loc.remote_addr = reinterpret_cast<std::uint64_t>(buffer.data());
        loc.rkey = buffer.backing() ? buffer.backing()->rdma_rkey : 0;
        loc.byte_length = buffer.size();
        return loc;
    }

    void RegisterLocalReplica(const BlockKey& key, const BufferHandle& buffer) {
        if (!cluster_dir || !p2p || buffer.empty()) return;
        (void)cluster_dir->RegisterBlock(key, MakeLocalLocation(buffer), config.cluster_lease_ttl_ms);
    }

    void BatchRegisterLocalReplicas(const std::vector<BlockRegistration>& regs) {
        if (!cluster_dir || !p2p || regs.empty()) return;
        if (regs.size() == 1) {
            (void)cluster_dir->RegisterBlock(regs[0].key, regs[0].loc, config.cluster_lease_ttl_ms);
            return;
        }
        if (cluster_dir->BatchRegisterBlocks(regs, config.cluster_lease_ttl_ms).ok()) {
            dir_batch_registrations.fetch_add(1, std::memory_order_relaxed);
        }
    }

    void WriteL2(const BlockKey& key, const BufferHandle& buf) {
        if (!l2 || buf.empty()) return;
        BufferHandle to_store = MaybeCompress(buf);
        Status s = l2->Put(key, to_store);
        if (s.ok()) l2_writes.fetch_add(1, std::memory_order_relaxed);
    }

    void WriteL2Batch(const std::vector<PendingTask>& batch) {
        if (!l2 || batch.empty()) return;
        if (batch.size() == 1) {
            WriteL2(batch[0].key, batch[0].buffer);
            return;
        }
        std::vector<std::pair<BlockKey, BufferHandle>> items;
        items.reserve(batch.size());
        for (const auto& t : batch) {
            if (t.buffer.empty()) continue;
            items.emplace_back(t.key, MaybeCompress(t.buffer));
        }
        if (items.empty()) return;
        Status s = l2->BatchPut(items);
        if (s.ok()) {
            l2_writes.fetch_add(items.size(), std::memory_order_relaxed);
        }
    }

    void WriteL3Batch(std::vector<PendingTask> batch) {
        if (!l3 || batch.empty()) return;
        if (!l3_cb->AllowRequest()) {
            write_dropped.fetch_add(batch.size(), std::memory_order_relaxed);
            return;
        }

        std::vector<BufferHandle> compressed_holders;
        compressed_holders.reserve(batch.size());
        std::vector<PutRequest> reqs;
        reqs.reserve(batch.size());

        for (auto& item : batch) {
            if (item.buffer.empty()) continue;
            compressed_holders.push_back(MaybeCompress(item.buffer));
            reqs.push_back({item.key, compressed_holders.back(), item.opts});
        }
        if (reqs.empty()) return;

        auto statuses = (reqs.size() == 1)
            ? std::vector<Status>{l3->Put(reqs[0].key, reqs[0].src, reqs[0].opts)}
            : l3->BatchPut(reqs);

        if (reqs.size() > 1) {
            l3_batch_flushes.fetch_add(1, std::memory_order_relaxed);
        }

        bool any_ok = false;
        for (const auto& s : statuses) {
            if (s.ok()) {
                any_ok = true;
                l3_writes.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (any_ok) {
            l3_cb->RecordSuccess();
        } else {
            l3_cb->RecordFailure();
        }
    }

    GetResult LoadFromLowerTiers(const BlockKey& key, const RequestOptions& opts) {
        if (shm_l1) {
            auto r = shm_l1->Get(key, *slab_pool);
            if (r.ok()) {
                BufferHandle buf = std::move(r).value();
                l1->Put(key, buf, opts.priority);
                shm_hits.fetch_add(1, std::memory_order_relaxed);
                return {Status::Ok(), Tier::kShmL1, std::move(buf)};
            }
        }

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
                            RegisterLocalReplica(key, exact);
                        }
                        peer_p2p_hits.fetch_add(1, std::memory_order_relaxed);
                        return {Status::Ok(), Tier::kPeerL1, std::move(exact)};
                    }
                }
            }
        }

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
                (void)l2->Remove(key);
            }
        }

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

    if (idx < prefix_keys.size()) {
        std::vector<bool> peer_hit(prefix_keys.size() - idx, false);
        if (opts.allow_peer_p2p && impl_->cluster_dir && impl_->p2p) {
            if (idx == 0 && prefix_keys.size() > 1) {
                auto segs_or = impl_->cluster_dir->LookupPrefixSegment(
                    prefix_keys.front(),
                    prefix_keys.back(),
                    static_cast<std::uint32_t>(prefix_keys.size()));
                if (segs_or.ok()) {
                    for (const auto& seg : segs_or.value()) {
                        if (seg.base_loc.node_id != impl_->config.node_id) {
                            std::fill(peer_hit.begin(), peer_hit.end(), true);
                            break;
                        }
                    }
                }
            }
            if (!peer_hit.front()) {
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

// Tier-aware Coalesced BatchGet:
//   1. Resolves L1 DRAM & SHM hits locally
//   2. Resolves Peer P2P hits via a single BatchLookup + parallel pooled fetches
//   3. Resolves L2 NVMe hits
//   4. Dispatches remaining L3 misses in ONE l3->BatchGet() call (triggering
//      FStoreBlob Chunk Coalescing & S3 HTTP 206 Coalesced Range Read!)
std::vector<GetResult> KVCacheEngine::BatchGet(
    std::span<const BlockKey> keys, const RequestOptions& opts) {
    if (keys.size() <= 1) {
        std::vector<GetResult> single;
        if (keys.size() == 1) single.push_back(impl_->GetWithSingleflight(keys[0], opts));
        return single;
    }

    std::vector<GetResult> results(keys.size());
    std::vector<std::size_t> unresolved;
    unresolved.reserve(keys.size());

    // Pass 1: Local L1 & SHM
    for (std::size_t i = 0; i < keys.size(); ++i) {
        auto t0 = std::chrono::steady_clock::now();
        if (auto hit = impl_->l1->Get(keys[i]); hit.has_value()) {
            impl_->l1_hits.fetch_add(1, std::memory_order_relaxed);
            impl_->l1_latency.RecordUs(std::chrono::duration<double, std::micro>(
                                           std::chrono::steady_clock::now() - t0)
                                           .count());
            results[i] = {Status::Ok(), Tier::kL1Memory, std::move(*hit)};
            continue;
        }
        if (impl_->shm_l1) {
            auto sr = impl_->shm_l1->Get(keys[i], *impl_->slab_pool);
            if (sr.ok()) {
                BufferHandle buf = std::move(sr).value();
                impl_->l1->Put(keys[i], buf, opts.priority);
                impl_->shm_hits.fetch_add(1, std::memory_order_relaxed);
                results[i] = {Status::Ok(), Tier::kShmL1, std::move(buf)};
                continue;
            }
        }
        unresolved.push_back(i);
    }

    // Pass 2: Peer L1 P2P (single BatchLookup + parallel fetch)
    if (!unresolved.empty() && opts.allow_peer_p2p && impl_->cluster_dir && impl_->p2p) {
        std::vector<BlockKey> peer_keys;
        peer_keys.reserve(unresolved.size());
        for (std::size_t idx : unresolved) peer_keys.push_back(keys[idx]);

        auto batch_or = impl_->cluster_dir->BatchLookup(peer_keys);
        if (batch_or.ok()) {
            const auto& loc_lists = batch_or.value();
            std::vector<std::size_t> next_unresolved;
            for (std::size_t m = 0; m < unresolved.size(); ++m) {
                const std::size_t orig_idx = unresolved[m];
                bool fetched = false;
                if (m < loc_lists.size()) {
                    for (const auto& loc : loc_lists[m]) {
                        if (loc.node_id == impl_->config.node_id) continue;
                        const std::size_t alloc_sz =
                            loc.byte_length > 0 ? loc.byte_length : (1024ULL * 1024ULL);
                        auto buf_or = impl_->slab_pool->Allocate(alloc_sz);
                        if (!buf_or.ok()) break;
                        BufferHandle buf = std::move(buf_or).value();
                        std::size_t actual_len = 0;
                        if (impl_->p2p->FetchRemote(loc, keys[orig_idx], buf, &actual_len).ok()) {
                            BufferHandle exact = buf.Slice(0, actual_len);
                            if (impl_->config.pipeline.promote_on_peer_hit_to_l1) {
                                impl_->l1->Put(keys[orig_idx], exact, opts.priority);
                                impl_->RegisterLocalReplica(keys[orig_idx], exact);
                            }
                            impl_->peer_p2p_hits.fetch_add(1, std::memory_order_relaxed);
                            results[orig_idx] = {Status::Ok(), Tier::kPeerL1, std::move(exact)};
                            fetched = true;
                            break;
                        }
                    }
                }
                if (!fetched) next_unresolved.push_back(orig_idx);
            }
            unresolved = std::move(next_unresolved);
        }
    }

    // Pass 3: Local L2 NVMe (batched across multi-disk stripes / Linux io_uring)
    if (!unresolved.empty() && opts.allow_l2 && impl_->l2) {
        auto t0 = std::chrono::steady_clock::now();
        std::vector<BlockKey> l2_keys;
        l2_keys.reserve(unresolved.size());
        for (std::size_t orig_idx : unresolved) l2_keys.push_back(keys[orig_idx]);

        auto l2_res = impl_->l2->BatchGet(l2_keys, *impl_->slab_pool);
        const double per_item_us =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0)
                .count() /
            static_cast<double>(std::max<std::size_t>(1, l2_keys.size()));

        std::vector<std::size_t> next_unresolved;
        for (std::size_t j = 0; j < unresolved.size(); ++j) {
            const std::size_t orig_idx = unresolved[j];
            auto& r = l2_res[j];
            if (r.ok()) {
                auto dec_or = impl_->MaybeDecompress(std::move(r).value());
                if (dec_or.ok()) {
                    BufferHandle buf = std::move(dec_or).value();
                    if (impl_->config.pipeline.promote_on_l2_hit) {
                        impl_->l1->Put(keys[orig_idx], buf, opts.priority);
                    }
                    impl_->l2_hits.fetch_add(1, std::memory_order_relaxed);
                    impl_->l2_latency.RecordUs(per_item_us);
                    results[orig_idx] = {Status::Ok(), Tier::kL2Nvme, std::move(buf)};
                    continue;
                }
                impl_->crc_mismatches.fetch_add(1, std::memory_order_relaxed);
                (void)impl_->l2->Remove(keys[orig_idx]);
            } else if (r.status().code() == StatusCode::kCorrupted) {
                impl_->crc_mismatches.fetch_add(1, std::memory_order_relaxed);
                (void)impl_->l2->Remove(keys[orig_idx]);
            }
            next_unresolved.push_back(orig_idx);
        }
        unresolved = std::move(next_unresolved);
    }

    // Pass 4: Coalesced L3 Backend BatchGet
    if (!unresolved.empty() && opts.allow_l3 && impl_->l3) {
        if (!impl_->l3_cb->AllowRequest()) {
            for (std::size_t orig_idx : unresolved) {
                impl_->misses.fetch_add(1, std::memory_order_relaxed);
                results[orig_idx] = {Status::Unavailable("L3 circuit breaker open"), Tier::kNone, {}};
            }
            return results;
        }

        std::vector<std::size_t> l3_indices;
        std::vector<BufferHandle> l3_bufs;
        std::vector<std::size_t> l3_lens;
        std::vector<GetRequest> l3_reqs;

        const std::size_t default_alloc = std::min<std::size_t>(
            std::max<std::size_t>(impl_->config.l1.slab_alignment, 1024ULL * 1024ULL),
            impl_->config.l1.max_bytes);

        for (std::size_t orig_idx : unresolved) {
            if (impl_->neg_cache->Contains(keys[orig_idx])) {
                impl_->negative_cache_hits.fetch_add(1, std::memory_order_relaxed);
                impl_->misses.fetch_add(1, std::memory_order_relaxed);
                results[orig_idx] = {Status::NotFound("negative cache hit"), Tier::kNone, {}};
                continue;
            }
            auto buf_or = impl_->slab_pool->Allocate(default_alloc);
            if (!buf_or.ok()) {
                impl_->misses.fetch_add(1, std::memory_order_relaxed);
                results[orig_idx] = {buf_or.status(), Tier::kNone, {}};
                continue;
            }
            l3_indices.push_back(orig_idx);
            l3_bufs.push_back(std::move(buf_or).value());
        }

        l3_lens.resize(l3_indices.size(), 0);
        l3_reqs.reserve(l3_indices.size());
        for (std::size_t i = 0; i < l3_indices.size(); ++i) {
            l3_reqs.push_back({keys[l3_indices[i]], l3_bufs[i], &l3_lens[i]});
        }

        if (!l3_reqs.empty()) {
            auto t0 = std::chrono::steady_clock::now();
            IoContext io_ctx{opts.timeout_ms, opts.priority};
            auto statuses = impl_->l3->BatchGet(l3_reqs, io_ctx);
            if (l3_reqs.size() > 1) {
                impl_->l3_coalesced_gets.fetch_add(1, std::memory_order_relaxed);
            }
            const double per_item_us =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0)
                    .count() /
                static_cast<double>(l3_reqs.size());

            bool any_hard_err = false;
            bool any_ok_or_notfound = false;

            for (std::size_t i = 0; i < l3_indices.size(); ++i) {
                const std::size_t orig_idx = l3_indices[i];
                const BlockKey& k = keys[orig_idx];
                Status s = statuses[i];
                BufferHandle buf = l3_bufs[i];
                std::size_t actual_len = l3_lens[i];

                // Dynamic resize retry if individual block exceeded 1 MiB initial buffer.
                if (s.code() == StatusCode::kResourceExhausted && actual_len > buf.size()) {
                    auto bigger = impl_->slab_pool->Allocate(actual_len);
                    if (bigger.ok()) {
                        buf = std::move(bigger).value();
                        s = impl_->l3->Get(k, buf, &actual_len, io_ctx);
                    }
                }

                if (s.ok()) {
                    any_ok_or_notfound = true;
                    auto dec_or = impl_->MaybeDecompress(buf.Slice(0, actual_len));
                    if (!dec_or.ok()) {
                        impl_->crc_mismatches.fetch_add(1, std::memory_order_relaxed);
                        (void)impl_->l3->Delete(k, io_ctx);
                        impl_->misses.fetch_add(1, std::memory_order_relaxed);
                        results[orig_idx] = {Status::NotFound("corrupted compressed payload"),
                                             Tier::kNone, {}};
                        continue;
                    }
                    BufferHandle exact = std::move(dec_or).value();
                    if (impl_->config.pipeline.promote_on_l3_hit_to_l1) {
                        impl_->l1->Put(k, exact, opts.priority);
                        impl_->RegisterLocalReplica(k, exact);
                    }
                    if (impl_->config.pipeline.promote_on_l3_hit_to_l2 && impl_->l2_pool) {
                        impl_->l2_pool->Enqueue(PendingTask{k, exact, {}});
                    }
                    impl_->l3_hits.fetch_add(1, std::memory_order_relaxed);
                    impl_->l3_latency.RecordUs(per_item_us);
                    results[orig_idx] = {Status::Ok(), Tier::kL3Backend, std::move(exact)};
                } else if (s.IsNotFound()) {
                    any_ok_or_notfound = true;
                    impl_->neg_cache->Insert(k);
                    impl_->misses.fetch_add(1, std::memory_order_relaxed);
                    results[orig_idx] = {Status::NotFound("cache miss"), Tier::kNone, {}};
                } else if (s.code() == StatusCode::kCorrupted) {
                    impl_->crc_mismatches.fetch_add(1, std::memory_order_relaxed);
                    (void)impl_->l3->Delete(k, io_ctx);
                    impl_->misses.fetch_add(1, std::memory_order_relaxed);
                    results[orig_idx] = {Status::NotFound("corrupted block"), Tier::kNone, {}};
                } else {
                    any_hard_err = true;
                    impl_->misses.fetch_add(1, std::memory_order_relaxed);
                    results[orig_idx] = {s, Tier::kNone, {}};
                }
            }

            if (any_ok_or_notfound) impl_->l3_cb->RecordSuccess();
            else if (any_hard_err) impl_->l3_cb->RecordFailure();
        }
        return results;
    }

    for (std::size_t orig_idx : unresolved) {
        impl_->misses.fetch_add(1, std::memory_order_relaxed);
        results[orig_idx] = {Status::NotFound("cache miss"), Tier::kNone, {}};
    }
    return results;
}

Status KVCacheEngine::Put(const BlockKey& key, BufferHandle buffer, const PutOptions& opts) {
    if (buffer.empty()) {
        return Status::InvalidArgument("cannot put empty buffer");
    }
    impl_->neg_cache->Erase(key);
    impl_->l1->Put(key, buffer, opts.priority);

    if (impl_->shm_l1) {
        (void)impl_->shm_l1->Put(key, buffer);
    }
    impl_->RegisterLocalReplica(key, buffer);

    if (impl_->config.write_policy == WritePolicy::kAsyncWriteBehind) {
        if (impl_->l2_pool) impl_->l2_pool->Enqueue(PendingTask{key, buffer, opts});
        if (impl_->l3_pool) impl_->l3_pool->Enqueue(PendingTask{key, buffer, opts});
    } else if (impl_->config.write_policy == WritePolicy::kSyncWriteThrough) {
        impl_->WriteL2(key, buffer);
        impl_->WriteL3Batch({PendingTask{key, buffer, opts}});
    }
    return Status::Ok();
}

// BatchPut enqueues the entire batch atomically into L2/L3 pools so L3 workers
// pack all blocks together in a single l3->BatchPut() call!
Status KVCacheEngine::BatchPut(std::span<const PutItem> items) {
    for (const auto& item : items) {
        if (item.buffer.empty()) return Status::InvalidArgument("cannot put empty buffer");
    }

    std::vector<PendingTask> tasks;
    tasks.reserve(items.size());
    std::vector<BlockRegistration> regs;
    if (impl_->cluster_dir && impl_->p2p) regs.reserve(items.size());

    for (const auto& item : items) {
        impl_->neg_cache->Erase(item.key);
        impl_->l1->Put(item.key, item.buffer, item.opts.priority);
        if (impl_->shm_l1) (void)impl_->shm_l1->Put(item.key, item.buffer);
        if (impl_->cluster_dir && impl_->p2p) {
            regs.push_back({item.key, impl_->MakeLocalLocation(item.buffer)});
        }
        tasks.push_back({item.key, item.buffer, item.opts});
    }
    if (!regs.empty()) {
        impl_->BatchRegisterLocalReplicas(regs);
    }

    if (impl_->config.write_policy == WritePolicy::kAsyncWriteBehind) {
        if (impl_->l2_pool) impl_->l2_pool->EnqueueBatch(tasks);
        if (impl_->l3_pool) impl_->l3_pool->EnqueueBatch(std::move(tasks));
    } else if (impl_->config.write_policy == WritePolicy::kSyncWriteThrough) {
        impl_->WriteL2Batch(tasks);
        impl_->WriteL3Batch(std::move(tasks));
    }
    return Status::Ok();
}

std::future<std::vector<GetResult>> KVCacheEngine::BatchGetAsync(
    std::vector<BlockKey> keys, const RequestOptions& opts) {
    impl_->async_batch_gets.fetch_add(1, std::memory_order_relaxed);
    auto prom = std::make_shared<std::promise<std::vector<GetResult>>>();
    auto fut = prom->get_future();

    auto job = [this, keys = std::move(keys), opts, prom]() {
        prom->set_value(BatchGet(keys, opts));
    };

    if (!impl_->async_fetch_pool || !impl_->async_fetch_pool->Submit(job)) {
        job();
    }
    return fut;
}

Status KVCacheEngine::PutHybridCheckpoint(const BlockKey& prefix_tail_key,
                                          BufferHandle recurrent_state,
                                          std::span<const PutItem> window_kv_items,
                                          std::string_view state_tag,
                                          const PutOptions& state_opts) {
    if (recurrent_state.empty()) {
        return Status::InvalidArgument("PutHybridCheckpoint recurrent_state cannot be empty");
    }
    std::vector<PutItem> combined;
    combined.reserve(window_kv_items.size() + 1);
    for (const auto& item : window_kv_items) {
        if (item.buffer.empty()) {
            return Status::InvalidArgument("PutHybridCheckpoint KV block cannot be empty");
        }
        combined.push_back(item);
    }
    combined.push_back(PutItem{
        ComputeHybridStateKey(prefix_tail_key, state_tag),
        std::move(recurrent_state),
        state_opts,
    });
    return BatchPut(combined);
}

StatusOr<HybridMatchResult> KVCacheEngine::RestoreHybridCheckpoint(
    std::span<const BlockKey> prefix_keys,
    std::size_t swa_window_blocks,
    std::string_view state_tag,
    const RequestOptions& opts) {
    HybridMatchResult out;
    if (prefix_keys.empty()) return out;

    const std::size_t n = prefix_keys.size();
    std::vector<BlockKey> state_keys(n);
    std::vector<bool> has_state(n, false);
    std::vector<std::size_t> remote_probe_idx;

    for (std::size_t i = 0; i < n; ++i) {
        state_keys[i] = ComputeHybridStateKey(prefix_keys[i], state_tag);
        if (impl_->l1->Exists(state_keys[i]) ||
            (impl_->shm_l1 && impl_->shm_l1->Exists(state_keys[i])) ||
            (opts.allow_l2 && impl_->l2 && impl_->l2->Exists(state_keys[i]))) {
            has_state[i] = true;
        } else {
            remote_probe_idx.push_back(i);
        }
    }

    if (!remote_probe_idx.empty() && opts.allow_peer_p2p && impl_->cluster_dir && impl_->p2p) {
        std::vector<BlockKey> pkeys;
        pkeys.reserve(remote_probe_idx.size());
        for (std::size_t idx : remote_probe_idx) pkeys.push_back(state_keys[idx]);
        auto batch_or = impl_->cluster_dir->BatchLookup(pkeys);
        if (batch_or.ok()) {
            const auto& lists = batch_or.value();
            for (std::size_t j = 0; j < remote_probe_idx.size() && j < lists.size(); ++j) {
                for (const auto& loc : lists[j]) {
                    if (loc.node_id != impl_->config.node_id) {
                        has_state[remote_probe_idx[j]] = true;
                        break;
                    }
                }
            }
        }
    }

    if (!remote_probe_idx.empty() && opts.allow_l3 && impl_->l3 && impl_->l3_cb->AllowRequest()) {
        std::vector<BlockKey> l3_keys;
        std::vector<std::size_t> l3_map;
        for (std::size_t idx : remote_probe_idx) {
            if (!has_state[idx] && !impl_->neg_cache->Contains(state_keys[idx])) {
                l3_keys.push_back(state_keys[idx]);
                l3_map.push_back(idx);
            }
        }
        if (!l3_keys.empty()) {
            IoContext io_ctx{opts.timeout_ms, opts.priority};
            auto ex_or = impl_->l3->BatchExists(l3_keys, io_ctx);
            if (ex_or.ok()) {
                const auto& flags = ex_or.value();
                for (std::size_t j = 0; j < l3_map.size() && j < flags.size(); ++j) {
                    if (flags[j]) has_state[l3_map[j]] = true;
                }
            }
        }
    }

    // Scan from longest prefix boundary downwards so we restore maximum context!
    for (std::size_t t = n; t >= 1; --t) {
        if (!has_state[t - 1]) continue;
        const std::size_t win_start =
            (swa_window_blocks > 0 && t > swa_window_blocks) ? (t - swa_window_blocks) : 0;
        const std::size_t win_len = t - win_start;

        std::vector<BlockKey> fetch_keys;
        fetch_keys.reserve(1 + win_len);
        fetch_keys.push_back(state_keys[t - 1]);
        for (std::size_t b = win_start; b < t; ++b) {
            fetch_keys.push_back(prefix_keys[b]);
        }

        auto fetched = BatchGet(fetch_keys, opts);
        if (fetched.size() != fetch_keys.size() || !fetched[0].status.ok()) {
            continue;
        }
        bool all_window_ok = true;
        for (std::size_t j = 1; j < fetched.size(); ++j) {
            if (!fetched[j].status.ok()) {
                all_window_ok = false;
                break;
            }
        }
        if (!all_window_ok) continue;

        out.matched_prefix_blocks = t;
        out.window_start_block = win_start;
        out.recurrent_state = std::move(fetched[0]);
        out.window_kv_blocks.reserve(win_len);
        for (std::size_t j = 1; j < fetched.size(); ++j) {
            out.window_kv_blocks.push_back(std::move(fetched[j]));
        }
        return out;
    }
    return out;
}

Status KVCacheEngine::PutPrefixSegment(std::span<const BlockKey> keys,
                                       std::span<const BufferHandle> equal_sized_blocks,
                                       const PutOptions& opts) {
    if (keys.empty()) return Status::Ok();
    if (keys.size() != equal_sized_blocks.size()) {
        return Status::InvalidArgument("PutPrefixSegment keys.size() != blocks.size()");
    }
    const std::size_t block_bytes = equal_sized_blocks[0].size();
    if (block_bytes == 0) {
        return Status::InvalidArgument("PutPrefixSegment block cannot be empty");
    }
    for (const auto& b : equal_sized_blocks) {
        if (b.size() != block_bytes) {
            return Status::InvalidArgument("PutPrefixSegment requires equal-sized blocks");
        }
    }
    if (keys.size() == 1) {
        return Put(keys[0], equal_sized_blocks[0], opts);
    }

    const std::size_t total_bytes = keys.size() * block_bytes;
    auto seg_slab_or = impl_->slab_pool->Allocate(total_bytes);
    if (!seg_slab_or.ok()) return seg_slab_or.status();
    BufferHandle seg_slab = std::move(seg_slab_or).value();

    std::vector<PendingTask> tasks;
    tasks.reserve(keys.size());
    for (std::size_t i = 0; i < keys.size(); ++i) {
        std::memcpy(seg_slab.data() + i * block_bytes,
                    equal_sized_blocks[i].data(),
                    block_bytes);
        BufferHandle slice = seg_slab.Slice(i * block_bytes, block_bytes);
        impl_->neg_cache->Erase(keys[i]);
        impl_->l1->Put(keys[i], slice, opts.priority);
        if (impl_->shm_l1) (void)impl_->shm_l1->Put(keys[i], slice);
        tasks.push_back({keys[i], std::move(slice), opts});
    }

    // Register ONE single Merkle-committed PrefixSegment record on kvcache_master!
    if (impl_->cluster_dir && impl_->p2p) {
        PrefixSegmentRegistration seg_reg;
        seg_reg.head_key = keys.front();
        seg_reg.tail_key = keys.back();
        seg_reg.block_count = static_cast<std::uint32_t>(keys.size());
        seg_reg.stride_bytes = static_cast<std::uint32_t>(block_bytes);
        seg_reg.base_loc = impl_->MakeLocalLocation(seg_slab.Slice(0, block_bytes));
        if (impl_->cluster_dir->RegisterPrefixSegment(
                seg_reg, impl_->config.cluster_lease_ttl_ms).ok()) {
            impl_->dir_segment_registrations.fetch_add(1, std::memory_order_relaxed);
        }
    }

    if (impl_->config.write_policy == WritePolicy::kAsyncWriteBehind) {
        if (impl_->l2_pool) impl_->l2_pool->EnqueueBatch(tasks);
        if (impl_->l3_pool) impl_->l3_pool->EnqueueBatch(std::move(tasks));
    } else if (impl_->config.write_policy == WritePolicy::kSyncWriteThrough) {
        impl_->WriteL2Batch(tasks);
        impl_->WriteL3Batch(std::move(tasks));
    }
    return Status::Ok();
}

std::vector<GetResult> KVCacheEngine::GetPrefixSegment(
    std::span<const BlockKey> keys, const RequestOptions& opts) {
    if (keys.empty()) return {};
    if (keys.size() == 1) return {Get(keys[0], opts)};

    // Fast path 1: check if entire segment is already resident in local L1 DRAM.
    std::vector<GetResult> local_hits;
    local_hits.reserve(keys.size());
    bool all_l1 = true;
    for (const auto& k : keys) {
        if (auto h = impl_->l1->Get(k); h.has_value()) {
            local_hits.push_back({Status::Ok(), Tier::kL1Memory, std::move(*h)});
        } else {
            all_l1 = false;
            break;
        }
    }
    if (all_l1) {
        impl_->l1_hits.fetch_add(keys.size(), std::memory_order_relaxed);
        return local_hits;
    }

    // Fast path 2: 1-RPC PrefixSegment lookup + 1-DMA contiguous segment read!
    if (opts.allow_peer_p2p && impl_->cluster_dir && impl_->p2p) {
        auto segs_or = impl_->cluster_dir->LookupPrefixSegment(
            keys.front(),
            keys.back(),
            static_cast<std::uint32_t>(keys.size()));
        if (segs_or.ok()) {
            for (const auto& seg : segs_or.value()) {
                if (seg.base_loc.node_id == impl_->config.node_id) continue;
                const std::size_t stride = seg.stride_bytes;
                const std::size_t per_blk =
                    seg.base_loc.byte_length > 0 ? seg.base_loc.byte_length : stride;
                const std::size_t total_bytes = keys.size() * stride;
                if (total_bytes == 0 || per_blk > stride) continue;

                auto dst_or = impl_->slab_pool->Allocate(total_bytes);
                if (!dst_or.ok()) break;
                BufferHandle dst_slab = std::move(dst_or).value();

                Status seg_st = impl_->p2p->FetchRemoteSegment(
                    seg.base_loc, keys.front(), total_bytes, dst_slab);
                if (!seg_st.ok() && seg.base_loc.remote_addr != 0) {
                    // If a concurrent duplicate PutPrefixSegment refreshed the peer's slab address
                    // (triggering RDMA ABA guard), retry once via keyed segment resolution.
                    RemoteBlockLocation keyed_loc = seg.base_loc;
                    keyed_loc.remote_addr = 0;
                    keyed_loc.rkey = 0;
                    seg_st = impl_->p2p->FetchRemoteSegment(
                        keyed_loc, keys.front(), total_bytes, dst_slab);
                }
                if (seg_st.ok()) {
                    std::vector<GetResult> out;
                    out.reserve(keys.size());
                    for (std::size_t i = 0; i < keys.size(); ++i) {
                        BufferHandle slice = dst_slab.Slice(i * stride, per_blk);
                        if (impl_->config.pipeline.promote_on_peer_hit_to_l1) {
                            impl_->l1->Put(keys[i], slice, opts.priority);
                        }
                        out.push_back({Status::Ok(), Tier::kPeerL1, std::move(slice)});
                    }
                    if (impl_->config.pipeline.promote_on_peer_hit_to_l1) {
                        PrefixSegmentRegistration replica_seg = seg;
                        replica_seg.base_loc = impl_->MakeLocalLocation(dst_slab.Slice(0, per_blk));
                        if (impl_->cluster_dir->RegisterPrefixSegment(
                                replica_seg, impl_->config.cluster_lease_ttl_ms).ok()) {
                            impl_->dir_segment_registrations.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                    impl_->peer_segment_hits.fetch_add(1, std::memory_order_relaxed);
                    impl_->peer_p2p_hits.fetch_add(keys.size(), std::memory_order_relaxed);
                    return out;
                }
            }
        }
    }

    // Fallback: tier-coalesced per-block BatchGet (L1 -> Peer P2P -> L2 -> L3).
    return BatchGet(keys, opts);
}

std::future<Status> KVCacheEngine::PrefetchAsync(
    std::vector<BlockKey> keys, const RequestOptions& opts) {
    return std::async(std::launch::async, [this, keys = std::move(keys), opts]() -> Status {
        std::vector<BlockKey> missing;
        missing.reserve(keys.size());
        for (const auto& k : keys) {
            if (!impl_->l1->Exists(k)) missing.push_back(k);
        }
        if (!missing.empty()) {
            (void)BatchGet(missing, opts);
        }
        return Status::Ok();
    });
}

bool KVCacheEngine::Pin(const BlockKey& key) {
    return impl_->l1->Pin(key);
}

bool KVCacheEngine::Unpin(const BlockKey& key) {
    return impl_->l1->Unpin(key);
}

bool KVCacheEngine::IsPinned(const BlockKey& key) const {
    return impl_->l1->IsPinned(key);
}

void KVCacheEngine::ResizeL1(std::size_t new_max_bytes) {
    impl_->l1->ResizeMaxBytes(new_max_bytes);
}

void KVCacheEngine::SetLoadFactor(double load_factor) {
    const double clamped = std::clamp(load_factor, 0.0, 1.0);
    impl_->live_load_factor.store(clamped, std::memory_order_relaxed);
    if (impl_->cluster_dir && impl_->p2p) {
        NodeRoutingProfile p{impl_->config.node_id, impl_->p2p->ListenEndpoint(), clamped};
        (void)impl_->cluster_dir->SendHeartbeat(p, impl_->config.cluster_lease_ttl_ms);
    }
}

std::string KVCacheEngine::P2PEndpoint() const {
    return impl_->p2p ? impl_->p2p->ListenEndpoint() : "";
}

bool KVCacheEngine::SupportsRdma() const noexcept {
    return impl_->p2p && impl_->p2p->SupportsRdma();
}

Status KVCacheEngine::PushToPeer(const std::string& peer_endpoint,
                                 const BlockKey& key,
                                 const BufferHandle& buffer) {
    PushBlockItem item{key, buffer};
    return BatchPushToPeer(peer_endpoint, {&item, 1});
}

Status KVCacheEngine::BatchPushToPeer(const std::string& peer_endpoint,
                                      std::span<const PushBlockItem> items) {
    if (!impl_->p2p) {
        return Status::Unavailable("P2P/RDMA transport is not enabled on this KVCacheEngine");
    }
    if (items.empty()) return Status::Ok();
    Status s = impl_->p2p->BatchPushRemote(peer_endpoint, items);
    if (s.ok()) {
        impl_->p2p_pushes.fetch_add(items.size(), std::memory_order_relaxed);
    }
    return s;
}

StatusOr<TransferTargetDescriptor> KVCacheEngine::PrepareReceiveTarget(std::size_t capacity_bytes) {
    if (!impl_->p2p) {
        return Status::Unavailable("P2P/RDMA transport is not enabled on this KVCacheEngine");
    }
    auto buf_or = impl_->slab_pool->Allocate(capacity_bytes);
    if (!buf_or.ok()) return buf_or.status();
    return impl_->p2p->ExportReceiveTarget(impl_->config.node_id, std::move(buf_or).value());
}

Status KVCacheEngine::ReleaseReceiveTarget(std::uint64_t target_id) {
    if (!impl_->p2p) return Status::Ok();
    return impl_->p2p->UnexportReceiveTarget(target_id);
}

Status KVCacheEngine::WriteToPeerTarget(const TransferTargetDescriptor& target,
                                        std::size_t remote_offset,
                                        const BufferHandle& slice,
                                        const std::optional<BlockKey>& commit_key) {
    if (!impl_->p2p) {
        return Status::Unavailable("P2P/RDMA transport is not enabled on this KVCacheEngine");
    }
    if (slice.empty()) {
        return Status::InvalidArgument("cannot write empty slice to peer target");
    }
    const BlockKey* ck = commit_key.has_value() ? &(*commit_key) : nullptr;
    Status s = impl_->p2p->WriteRemoteTarget(target, remote_offset, slice.data(), slice.size(), ck);
    if (s.ok()) {
        impl_->p2p_direct_target_writes.fetch_add(1, std::memory_order_relaxed);
    }
    return s;
}

std::future<Status> KVCacheEngine::WriteToPeerTargetAsync(
    TransferTargetDescriptor target,
    std::size_t remote_offset,
    BufferHandle slice,
    std::optional<BlockKey> commit_key) {
    return std::async(std::launch::async,
                      [this, t = std::move(target), remote_offset,
                       buf = std::move(slice), ck = std::move(commit_key)]() {
                          return WriteToPeerTarget(t, remote_offset, buf, ck);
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
    s.l1_pinned_bytes = impl_->l1->PinnedBytes();
    s.l1_entries = impl_->l1->EntryCount();
    s.l1_evictions = impl_->l1->EvictionCount();
    if (impl_->l2) {
        s.l2_used_bytes = impl_->l2->UsedBytes();
        s.l2_entries = impl_->l2->EntryCount();
        s.l2_reclaims = impl_->l2->ReclaimCount();
        s.l2_reinsertions = impl_->l2->ReinsertionCount();
        s.l2_direct_io_active = impl_->l2->DirectIoActive();
        s.l2_io_uring_active = impl_->l2->IoUringActive();
    }
    s.l2_writes = impl_->l2_writes.load(std::memory_order_relaxed);
    s.l3_writes = impl_->l3_writes.load(std::memory_order_relaxed);
    s.l3_batch_flushes = impl_->l3_batch_flushes.load(std::memory_order_relaxed);
    s.l3_coalesced_gets = impl_->l3_coalesced_gets.load(std::memory_order_relaxed);
    s.dir_batch_registrations = impl_->dir_batch_registrations.load(std::memory_order_relaxed);
    s.dir_segment_registrations = impl_->dir_segment_registrations.load(std::memory_order_relaxed);
    s.peer_segment_hits = impl_->peer_segment_hits.load(std::memory_order_relaxed);
    s.p2p_pushes = impl_->p2p_pushes.load(std::memory_order_relaxed);
    s.p2p_direct_target_writes = impl_->p2p_direct_target_writes.load(std::memory_order_relaxed);
    s.rdma_registered_slabs = impl_->slab_pool ? impl_->slab_pool->RegisteredRdmaSlabCount() : 0;
    s.write_dropped = impl_->write_dropped.load(std::memory_order_relaxed);
    s.crc_mismatches = impl_->crc_mismatches.load(std::memory_order_relaxed);
    s.singleflight_dedup = impl_->singleflight_dedup.load(std::memory_order_relaxed);
    s.negative_cache_hits = impl_->negative_cache_hits.load(std::memory_order_relaxed);
    s.compressed_bytes_saved = impl_->compressed_bytes_saved.load(std::memory_order_relaxed);
    s.async_batch_gets = impl_->async_batch_gets.load(std::memory_order_relaxed);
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
    if (impl_->async_fetch_pool) impl_->async_fetch_pool->Stop();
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
