#include "basalt/spec/suffix_source.hpp"

#include <algorithm>
#include <bit>
#include <limits>

namespace basalt::spec {

SuffixSource::SuffixSource(size_t bytes)
    : cap_(std::min(bytes / 8, size_t{std::numeric_limits<uint32_t>::max() - 1})) {
    const size_t buckets = std::bit_floor((bytes - cap_ * sizeof(int32_t)) / sizeof(Bucket));
    tokens_.reserve(cap_);
    buckets_.resize(buckets);
}

size_t SuffixSource::bytes() const {
    return tokens_.capacity() * sizeof(int32_t) + buckets_.capacity() * sizeof(Bucket);
}

size_t SuffixSource::bucket(std::span<const int32_t> key) const {
    uint64_t hash = 0x9e3779b97f4a7c15ull;
    for (int32_t token : key) hash = (hash ^ uint32_t(token)) * 0x100000001b3ull;
    hash ^= hash >> 33;
    hash *= 0xff51afd7ed558ccdull;
    return (hash ^ (hash >> 33)) & (buckets_.size() - 1);
}

bool SuffixSource::append(int32_t token) {
    const size_t pos = tokens_.size();
    if (pos == cap_ || buckets_.empty()) return false;
    if (token < 0) segment_ = pos + 1;
    else if (pos - segment_ >= order) {
        auto& b = buckets_[bucket(std::span(tokens_).subspan(pos - order, order))];
        std::move_backward(b.begin(), b.end() - 1, b.end());
        b.front() = uint32_t(pos);
    }
    tokens_.push_back(token);
    return true;
}

int SuffixSource::propose(std::span<const int32_t> tail, int cap, int32_t* out, int& match) const {
    match = 0;
    if (tail.size() < order || cap <= 0 || buckets_.empty() || tokens_.size() <= order) return 0;
    tail = tail.last(std::min(tail.size(), max_match));
    size_t best = 0;
    int count = 0;
    for (size_t pos : buckets_[bucket(tail.last(order))]) {
        if (!pos) break;
        size_t length = 0;
        while (length < std::min(pos, tail.size()) && tokens_[pos - length - 1] >= 0 &&
               tokens_[pos - length - 1] == tail[tail.size() - length - 1]) ++length;
        if (length < order || int(length) < match) continue;
        int next = 0;
        while (next < cap && pos + next < tokens_.size() && tokens_[pos + next] >= 0) ++next;
        if (int(length) == match && next <= count) continue;
        best = pos;
        match = int(length);
        count = next;
        if (length == tail.size() && count == cap) break;
    }
    if (count) std::copy_n(tokens_.data() + best, count, out);
    return count;
}

void ThinkShadow::emit(int32_t token) {
    if (token == open_) {
        thinking_ = true;
        thought_.clear();
        source_.reset();
    } else if (token == close_) {
        if (thinking_ && thought_.size() > 6) {
            source_ = std::make_unique<SuffixSource>(32 * thought_.size());
            for (int32_t id : thought_) source_->append(id);
        }
        thought_.clear();
        thinking_ = false;
        answer_ = 0;
    } else if (thinking_) {
        if (thought_.size() < max_thought) thought_.push_back(token);
    } else if (source_) {
        ++answer_;
    }
}

int ThinkShadow::propose(std::span<const int32_t> tail, int cap, int32_t* out, int& match) const {
    match = 0;
    return source_ ? source_->propose(tail.last(std::min(tail.size(), answer_)), cap, out, match) : 0;
}

SuffixOrigin offer_suffix(const SuffixSource* workspace, const ThinkShadow* shadow,
                          std::span<const int32_t> tail, int cap, int32_t* out, int& count, int& match) {
    std::array<int32_t, 8> proposal;
    cap = std::min(cap, int(proposal.size()));
    SuffixOrigin origin = SuffixOrigin::none;
    auto consider = [&](const auto* source, SuffixOrigin kind) {
        if (!source) return;
        int length = 0;
        const int n = source->propose(tail, cap, proposal.data(), length);
        if (n < 2 || length <= match) return;
        std::copy_n(proposal.data(), n, out);
        count = n;
        match = length;
        origin = kind;
    };
    consider(shadow, SuffixOrigin::shadow);
    consider(workspace, SuffixOrigin::workspace);
    return origin;
}

}  // namespace basalt::spec
