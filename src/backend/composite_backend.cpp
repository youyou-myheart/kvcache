#include "kvcache/backend.hpp"

#include <string>
#include <utility>
#include <vector>

namespace kvcache {
namespace {

// Composes ordered L3 backends (e.g. L3a = FStore Blob hot pool, L3b = S3/fos
// cold pool) with fallback read and optional promotion into higher L3 tiers.
class CompositeBackend final : public IStorageBackend {
public:
    CompositeBackend(std::vector<std::shared_ptr<IStorageBackend>> backends,
                     CompositeWriteMode write_mode,
                     bool promote_on_fallback_hit)
        : backends_(std::move(backends)),
          write_mode_(write_mode),
          promote_on_fallback_hit_(promote_on_fallback_hit) {}

    std::string Name() const override {
        std::string n = "composite[";
        for (std::size_t i = 0; i < backends_.size(); ++i) {
            if (i > 0) n += "+";
            n += backends_[i]->Name();
        }
        n += "]";
        return n;
    }

    BackendCapabilities Capabilities() const override {
        if (backends_.empty()) return {};
        return backends_.front()->Capabilities();
    }

    StatusOr<std::vector<bool>> BatchExists(
        std::span<const BlockKey> keys, const IoContext& ctx) override {
        std::vector<bool> merged(keys.size(), false);
        for (const auto& b : backends_) {
            auto r = b->BatchExists(keys, ctx);
            if (!r.ok()) continue;
            for (std::size_t i = 0; i < keys.size() && i < r.value().size(); ++i) {
                if (r.value()[i]) merged[i] = true;
            }
        }
        return merged;
    }

    Status Get(const BlockKey& key, BufferHandle dst, std::size_t* out_len,
               const IoContext& ctx) override {
        Status last_err = Status::NotFound("not found in any composite backend");
        for (std::size_t i = 0; i < backends_.size(); ++i) {
            std::size_t len = 0;
            Status s = backends_[i]->Get(key, dst, &len, ctx);
            if (s.ok()) {
                if (out_len) *out_len = len;
                if (promote_on_fallback_hit_ && i > 0) {
                    // Best-effort promote to primary L3 tier.
                    (void)backends_[0]->Put(key, dst.Slice(0, len), {}, ctx);
                }
                return Status::Ok();
            }
            if (!s.IsNotFound()) {
                last_err = s;
            }
        }
        return last_err;
    }

    Status Put(const BlockKey& key, BufferHandle src, const PutOptions& opts,
               const IoContext& ctx) override {
        if (backends_.empty()) {
            return Status::InvalidArgument("composite backend has no children");
        }
        if (write_mode_ == CompositeWriteMode::kPrimaryOnly) {
            return backends_.front()->Put(key, std::move(src), opts, ctx);
        }
        Status first_err = Status::Ok();
        for (const auto& b : backends_) {
            Status s = b->Put(key, src, opts, ctx);
            if (!s.ok() && first_err.ok()) {
                first_err = s;
            }
        }
        return first_err;
    }

    Status Delete(const BlockKey& key, const IoContext& ctx) override {
        Status first_err = Status::Ok();
        for (const auto& b : backends_) {
            Status s = b->Delete(key, ctx);
            if (!s.ok() && first_err.ok()) first_err = s;
        }
        return first_err;
    }

private:
    std::vector<std::shared_ptr<IStorageBackend>> backends_;
    CompositeWriteMode write_mode_;
    bool promote_on_fallback_hit_;
};

}  // namespace

std::shared_ptr<IStorageBackend> CreateCompositeBackend(
    std::vector<std::shared_ptr<IStorageBackend>> backends,
    CompositeWriteMode write_mode,
    bool promote_on_fallback_hit) {
    return std::make_shared<CompositeBackend>(
        std::move(backends), write_mode, promote_on_fallback_hit);
}

}  // namespace kvcache
