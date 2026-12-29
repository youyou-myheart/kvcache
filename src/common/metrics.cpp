#include "kvcache/metrics.hpp"

#include <algorithm>
#include <iomanip>
#include <sstream>

namespace kvcache {

void LatencyTracker::RecordUs(double us) {
    std::lock_guard<std::mutex> lock(mu_);
    if (samples_.size() < kMaxWindow) {
        samples_.push_back(us);
    } else {
        samples_[total_count_ % kMaxWindow] = us;
    }
    ++total_count_;
}

double LatencyTracker::Percentile(double p) const {
    std::vector<double> copy;
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (samples_.empty()) return 0.0;
        copy = samples_;
    }
    std::sort(copy.begin(), copy.end());
    const double clamped = std::clamp(p, 0.0, 100.0);
    const std::size_t idx = static_cast<std::size_t>(
        (clamped / 100.0) * static_cast<double>(copy.size() - 1));
    return copy[idx];
}

std::uint64_t LatencyTracker::Count() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return total_count_;
}

std::string ExportPrometheusMetrics(
    const EngineStats& s,
    const std::string& instance,
    double l1_p99_us,
    double l2_p99_us,
    double l3_p99_us) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(3);

    out << "# HELP kvcache_hits_total Total KVCache hits by storage tier.\n"
        << "# TYPE kvcache_hits_total counter\n"
        << "kvcache_hits_total{instance=\"" << instance << "\",tier=\"l1\"} " << s.l1_hits << "\n"
        << "kvcache_hits_total{instance=\"" << instance << "\",tier=\"shm\"} " << s.shm_hits << "\n"
        << "kvcache_hits_total{instance=\"" << instance << "\",tier=\"peer_p2p\"} " << s.peer_p2p_hits << "\n"
        << "kvcache_hits_total{instance=\"" << instance << "\",tier=\"l2\"} " << s.l2_hits << "\n"
        << "kvcache_hits_total{instance=\"" << instance << "\",tier=\"l3\"} " << s.l3_hits << "\n";

    out << "# HELP kvcache_misses_total Total KVCache misses.\n"
        << "# TYPE kvcache_misses_total counter\n"
        << "kvcache_misses_total{instance=\"" << instance << "\"} " << s.misses << "\n";

    out << "# HELP kvcache_used_bytes Current bytes occupied per local tier.\n"
        << "# TYPE kvcache_used_bytes gauge\n"
        << "kvcache_used_bytes{instance=\"" << instance << "\",tier=\"l1\"} " << s.l1_used_bytes << "\n"
        << "kvcache_used_bytes{instance=\"" << instance << "\",tier=\"l1_pinned\"} " << s.l1_pinned_bytes << "\n"
        << "kvcache_used_bytes{instance=\"" << instance << "\",tier=\"l2\"} " << s.l2_used_bytes << "\n";

    out << "# HELP kvcache_l3_batches_total Coalesced L3 batch reads and flushes.\n"
        << "# TYPE kvcache_l3_batches_total counter\n"
        << "kvcache_l3_batches_total{instance=\"" << instance << "\",op=\"batch_flush\"} " << s.l3_batch_flushes << "\n"
        << "kvcache_l3_batches_total{instance=\"" << instance << "\",op=\"coalesced_get\"} " << s.l3_coalesced_gets << "\n";

    out << "# HELP kvcache_pd_transfers_total Prefill-Decode disaggregation pushes, one-sided target writes, and directory batches.\n"
        << "# TYPE kvcache_pd_transfers_total counter\n"
        << "kvcache_pd_transfers_total{instance=\"" << instance << "\",op=\"p2p_push\"} " << s.p2p_pushes << "\n"
        << "kvcache_pd_transfers_total{instance=\"" << instance << "\",op=\"direct_target_write\"} " << s.p2p_direct_target_writes << "\n"
        << "kvcache_pd_transfers_total{instance=\"" << instance << "\",op=\"dir_batch_register\"} " << s.dir_batch_registrations << "\n"
        << "kvcache_pd_transfers_total{instance=\"" << instance << "\",op=\"dir_segment_register\"} " << s.dir_segment_registrations << "\n"
        << "kvcache_pd_transfers_total{instance=\"" << instance << "\",op=\"peer_segment_hit\"} " << s.peer_segment_hits << "\n";

    out << "# HELP kvcache_rdma_registered_slabs Slab memory regions currently registered with RDMA PD.\n"
        << "# TYPE kvcache_rdma_registered_slabs gauge\n"
        << "kvcache_rdma_registered_slabs{instance=\"" << instance << "\"} " << s.rdma_registered_slabs << "\n";

    out << "# HELP kvcache_evictions_total Evictions and segment reclaims.\n"
        << "# TYPE kvcache_evictions_total counter\n"
        << "kvcache_evictions_total{instance=\"" << instance << "\",kind=\"l1_evict\"} " << s.l1_evictions << "\n"
        << "kvcache_evictions_total{instance=\"" << instance << "\",kind=\"l2_reclaim\"} " << s.l2_reclaims << "\n"
        << "kvcache_evictions_total{instance=\"" << instance << "\",kind=\"l2_reinsert\"} " << s.l2_reinsertions << "\n";

    out << "# HELP kvcache_errors_total Dropped writes and CRC mismatches.\n"
        << "# TYPE kvcache_errors_total counter\n"
        << "kvcache_errors_total{instance=\"" << instance << "\",kind=\"write_dropped\"} " << s.write_dropped << "\n"
        << "kvcache_errors_total{instance=\"" << instance << "\",kind=\"crc_mismatch\"} " << s.crc_mismatches << "\n";

    out << "# HELP kvcache_compressed_bytes_saved_total Bytes saved via L2/L3 KV compression.\n"
        << "# TYPE kvcache_compressed_bytes_saved_total counter\n"
        << "kvcache_compressed_bytes_saved_total{instance=\"" << instance << "\"} " << s.compressed_bytes_saved << "\n";

    out << "# HELP kvcache_l3_circuit_open Whether L3 circuit breaker is currently open (1=open).\n"
        << "# TYPE kvcache_l3_circuit_open gauge\n"
        << "kvcache_l3_circuit_open{instance=\"" << instance << "\"} " << (s.l3_circuit_open ? 1 : 0) << "\n";

    out << "# HELP kvcache_read_p99_microseconds P99 read latency in microseconds by tier.\n"
        << "# TYPE kvcache_read_p99_microseconds gauge\n"
        << "kvcache_read_p99_microseconds{instance=\"" << instance << "\",tier=\"l1\"} " << l1_p99_us << "\n"
        << "kvcache_read_p99_microseconds{instance=\"" << instance << "\",tier=\"l2\"} " << l2_p99_us << "\n"
        << "kvcache_read_p99_microseconds{instance=\"" << instance << "\",tier=\"l3\"} " << l3_p99_us << "\n";

    return out.str();
}

PrefixAffinityRouter::PrefixAffinityRouter(double load_penalty_weight)
    : load_penalty_weight_(load_penalty_weight) {}

void PrefixAffinityRouter::UpdateNodeProfile(const NodeRoutingProfile& profile) {
    std::lock_guard<std::mutex> lock(mu_);
    auto& state = nodes_[profile.node_id];
    state.profile = profile;
}

void PrefixAffinityRouter::ReportNodePrefixCached(
    const std::string& node_id, const BlockKey& key, Tier tier) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = nodes_.find(node_id);
    if (it == nodes_.end()) return;
    it->second.cached_keys[key] = tier;
}

void PrefixAffinityRouter::ReportNodePrefixEvicted(
    const std::string& node_id, const BlockKey& key) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = nodes_.find(node_id);
    if (it == nodes_.end()) return;
    it->second.cached_keys.erase(key);
}

StatusOr<RoutingDecision> PrefixAffinityRouter::Route(
    std::span<const BlockKey> prefix_keys) const {
    std::lock_guard<std::mutex> lock(mu_);
    if (nodes_.empty()) {
        return Status::Unavailable("no inference nodes registered in PrefixAffinityRouter");
    }

    bool has_best = false;
    RoutingDecision best;

    for (const auto& [id, state] : nodes_) {
        std::size_t hits = 0;
        double affinity = 0.0;
        for (const auto& k : prefix_keys) {
            auto it = state.cached_keys.find(k);
            if (it == state.cached_keys.end()) break;  // Contiguous prefix semantics
            ++hits;
            if (it->second == Tier::kL1Memory || it->second == Tier::kShmL1) {
                affinity += 2.0;
            } else if (it->second == Tier::kL2Nvme) {
                affinity += 1.0;
            } else {
                affinity += 0.3;
            }
        }
        const double score = affinity - load_penalty_weight_ * state.profile.load_factor;
        if (!has_best || score > best.score) {
            has_best = true;
            best.node_id = state.profile.node_id;
            best.endpoint = state.profile.endpoint;
            best.estimated_prefix_hits = hits;
            best.score = score;
        }
    }
    return best;
}

}  // namespace kvcache
