#pragma once

#include "kvcache/types.hpp"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace kvcache {

// Lightweight latency histogram for Prometheus export and P50/P95/P99 reporting.
class LatencyTracker {
public:
    void RecordUs(double us);
    double Percentile(double p) const;
    std::uint64_t Count() const noexcept;

private:
    mutable std::mutex mu_;
    std::vector<double> samples_;
    std::uint64_t total_count_ = 0;
    static constexpr std::size_t kMaxWindow = 4096;
};

// Formats EngineStats + latency percentiles as Prometheus text exposition format.
std::string ExportPrometheusMetrics(
    const EngineStats& stats,
    const std::string& instance_label = "default",
    double l1_p99_us = 0.0,
    double l2_p99_us = 0.0,
    double l3_p99_us = 0.0);

struct NodeRoutingProfile {
    std::string node_id;
    std::string endpoint;
    double load_factor = 0.0;  // 0.0 (idle) .. 1.0 (saturated)
};

struct RoutingDecision {
    std::string node_id;
    std::string endpoint;
    std::size_t estimated_prefix_hits = 0;
    double score = 0.0;
};

// Cache-Aware Inference Request Router: routes incoming prompts to the node
// with the highest prefix cache affinity balanced against active compute load.
class PrefixAffinityRouter {
public:
    explicit PrefixAffinityRouter(double load_penalty_weight = 4.0);

    void UpdateNodeProfile(const NodeRoutingProfile& profile);
    void ReportNodePrefixCached(const std::string& node_id, const BlockKey& key, Tier tier);
    void ReportNodePrefixEvicted(const std::string& node_id, const BlockKey& key);

    StatusOr<RoutingDecision> Route(std::span<const BlockKey> prefix_keys) const;

private:
    struct NodeState {
        NodeRoutingProfile profile;
        std::unordered_map<BlockKey, Tier, BlockKeyHash> cached_keys;
    };

    double load_penalty_weight_;
    mutable std::mutex mu_;
    std::unordered_map<std::string, NodeState> nodes_;
};

}  // namespace kvcache
