#pragma once

#include <chrono>
#include <cstdint>
#include <mutex>

namespace kvcache::internal {

class CircuitBreaker {
public:
    CircuitBreaker(std::uint32_t failure_threshold, std::uint32_t reset_ms);

    bool AllowRequest();
    void RecordSuccess();
    void RecordFailure();
    bool IsOpen() const;

private:
    enum class State { kClosed, kOpen, kHalfOpen };

    mutable std::mutex mu_;
    std::uint32_t failure_threshold_;
    std::chrono::milliseconds reset_duration_;
    State state_ = State::kClosed;
    std::uint32_t consecutive_failures_ = 0;
    std::chrono::steady_clock::time_point opened_at_{};
};

}  // namespace kvcache::internal
