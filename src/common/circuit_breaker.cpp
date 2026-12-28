#include "common/circuit_breaker.hpp"

namespace kvcache::internal {

CircuitBreaker::CircuitBreaker(std::uint32_t failure_threshold, std::uint32_t reset_ms)
    : failure_threshold_(failure_threshold == 0 ? 1 : failure_threshold),
      reset_duration_(reset_ms) {}

bool CircuitBreaker::AllowRequest() {
    std::lock_guard<std::mutex> lock(mu_);
    if (state_ == State::kClosed) {
        return true;
    }
    if (state_ == State::kOpen) {
        const auto now = std::chrono::steady_clock::now();
        if (now - opened_at_ >= reset_duration_) {
            state_ = State::kHalfOpen;
            return true;
        }
        return false;
    }
    // Half-open: allow probe requests.
    return true;
}

void CircuitBreaker::RecordSuccess() {
    std::lock_guard<std::mutex> lock(mu_);
    consecutive_failures_ = 0;
    state_ = State::kClosed;
}

void CircuitBreaker::RecordFailure() {
    std::lock_guard<std::mutex> lock(mu_);
    ++consecutive_failures_;
    if (state_ == State::kHalfOpen || consecutive_failures_ >= failure_threshold_) {
        state_ = State::kOpen;
        opened_at_ = std::chrono::steady_clock::now();
    }
}

bool CircuitBreaker::IsOpen() const {
    std::lock_guard<std::mutex> lock(mu_);
    if (state_ != State::kOpen) return false;
    const auto now = std::chrono::steady_clock::now();
    return (now - opened_at_) < reset_duration_;
}

}  // namespace kvcache::internal
