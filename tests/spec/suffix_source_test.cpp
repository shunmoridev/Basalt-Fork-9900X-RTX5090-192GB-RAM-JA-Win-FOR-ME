#include "basalt/spec/suffix_source.hpp"

#include <array>
#include <cstdio>

int run_suffix_source_test() {
    using namespace basalt::spec;
    int failures = 0;
    auto check = [&](bool ok, const char* label) {
        if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); ++failures; }
    };
    const std::array<int32_t, 7> tail{9, 1, 2, 3, 4, 5, 6};
    std::array<int32_t, 8> proposal{};
    SuffixSource index(4096);
    for (auto id : tail) index.append(id);
    index.append(7);
    index.append(8);
    index.boundary();
    for (auto id : std::span(tail).last(6)) index.append(id);
    index.append(10);
    index.boundary();
    index.append(11);
    int match = 0;
    check(index.propose(tail, 8, proposal.data(), match) == 2 && match == 7 &&
          proposal[0] == 7 && proposal[1] == 8, "longer exact match stops at document boundary");
    const std::array<int32_t, 6> absent{6, 10, -1, 11, 9, 12};
    check(index.propose(absent, 8, proposal.data(), match) == 0 && match == 0, "no cross-document matches");
    check(index.bytes() <= 4096, "index stays within its storage budget");
    SuffixSource bounded(64);
    for (int i = 0; i < 8; ++i) check(bounded.append(i), "token fits");
    check(!bounded.append(8) && bounded.bytes() <= 64, "index stops at capacity");

    ThinkShadow shadow(100, 101, true);
    for (auto id : tail) shadow.emit(id);
    shadow.emit(20);
    shadow.emit(21);
    check(shadow.propose(tail, 8, proposal.data(), match) == 0, "no lookups inside thought");
    shadow.emit(101);
    for (size_t i = 0; i < tail.size() - 2; ++i) shadow.emit(tail[i]);
    check(shadow.propose(tail, 8, proposal.data(), match) == 0, "answer tail cannot borrow thought tokens");
    shadow.emit(5);
    shadow.emit(6);
    int count = 0;
    check(offer_suffix(&index, &shadow, tail, 8, proposal.data(), count, match) == SuffixOrigin::shadow &&
          count == 2 && proposal[0] == 20, "shadow wins matching workspace source");
    shadow.emit(100);
    shadow.emit(101);
    check(shadow.propose(tail, 8, proposal.data(), match) == 0, "opening another span drops the prior thought");
    return failures ? 1 : 0;
}
