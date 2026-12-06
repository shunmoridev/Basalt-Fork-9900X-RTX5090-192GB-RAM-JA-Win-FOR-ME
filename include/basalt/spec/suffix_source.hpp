#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace basalt::spec {

// Bounded index over disjoint token sequences. Lookups check the original tokens
// and visit a fixed number of positions even when an anchor is very common.
class SuffixSource {
public:
    explicit SuffixSource(size_t bytes);
    bool append(int32_t token);
    void boundary() { append(-1); }
    int propose(std::span<const int32_t> tail, int cap, int32_t* out, int& match) const;
    size_t tokens() const { return tokens_.size(); }
    size_t bytes() const;

private:
    static constexpr size_t order = 6;
    static constexpr size_t max_match = 64;
    using Bucket = std::array<uint32_t, 4>;
    size_t bucket(std::span<const int32_t> key) const;
    size_t cap_;
    size_t segment_ = 0;
    std::vector<int32_t> tokens_;
    std::vector<Bucket> buckets_;
};

struct SuffixHits {
    int workspace = 0;
    int shadow = 0;
};

// A shadow starts at the current reply's opening marker. Only committed
// thought tokens are indexed. The answer tail cannot include the delimiter.
class ThinkShadow {
public:
    ThinkShadow(int32_t open, int32_t close, bool thinking)
        : open_(open), close_(close), thinking_(thinking) {}
    void emit(int32_t token);
    int propose(std::span<const int32_t> tail, int cap, int32_t* out, int& match) const;

private:
    static constexpr size_t max_thought = 32768;
    int32_t open_, close_;
    bool thinking_;
    size_t answer_ = 0;
    std::vector<int32_t> thought_;
    std::unique_ptr<SuffixSource> source_;
};

enum class SuffixOrigin { none, workspace, shadow };
// Keep the existing candidate on a tie. Hits are counted only if the verifier
// uses the new source.
SuffixOrigin offer_suffix(const SuffixSource* workspace, const ThinkShadow* shadow,
                          std::span<const int32_t> tail, int cap, int32_t* out, int& count, int& match);

}  // namespace basalt::spec
