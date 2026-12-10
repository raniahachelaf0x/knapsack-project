// dp.hpp : the two dynamic programming algorithms for the 0/1 knapsack
//
// State      : f(i, w) = best value using items i..n-1 with remaining capacity w
//              (bottom-up uses the mirror formulation: first i items, capacity w)
// Recurrence : f(i, w) = max( f(i+1, w),                      // skip item i
//                             p_i + f(i+1, w - w_i) )         // take item i (only if w_i <= w)
// Base case  : f(n, w) = 0  and  f(i, 0) = 0   (assumes every weight >= 1)
//
// Both versions return the optimal value AND the selected items.
#pragma once
#include <algorithm>
#include <cstdint>
#include <unordered_map>

#include "solver.hpp"

// ---------------------------------------------------------------------------
// Bottom-up with tabulation.
//   - one row of values dp[0..W], updated in place (w goes from W down to w_i)
//   - one BIT per (item, capacity) remembers "item i improved dp[w]" -> this is
//     what allows reconstructing the solution with n*(W+1)/8 bytes instead of
//     8*n*(W+1) bytes for a full table.
// Time O(n*W), memory O(W + n*W/8 bytes).
// ---------------------------------------------------------------------------
inline Result dpBottomUp(const Instance& in, const Limits& lim) {
    Result res;
    const int n = static_cast<int>(in.items.size());
    const unsigned long long width = static_cast<unsigned long long>(in.capacity) + 1;
    const unsigned long long cells = static_cast<unsigned long long>(n) * width;
    const unsigned long long bytes = (cells + 7) / 8 + 8ull * width;
    res.memKB = static_cast<double>(bytes) / 1024.0;
    if (bytes > lim.maxBytes) { res.status = "memout"; return res; }

    Deadline dl(lim.timeLimitSec);
    std::vector<long long> dp(width, 0);
    std::vector<uint64_t> keep((cells + 63) / 64, 0);

    for (int i = 0; i < n; ++i) {
        if (dl.expired()) { res.status = "timeout"; return res; }
        const long long wi = in.items[i].w;
        const long long pi = in.items[i].p;
        const unsigned long long base = static_cast<unsigned long long>(i) * width;
        for (long long w = in.capacity; w >= wi; --w) {
            const long long cand = dp[w - wi] + pi;
            if (cand > dp[w]) {
                dp[w] = cand;
                const unsigned long long b = base + static_cast<unsigned long long>(w);
                keep[b >> 6] |= (1ull << (b & 63));
            }
        }
    }

    res.value = dp[in.capacity];

    // Reconstruction: walk the items backwards.
    long long w = in.capacity;
    for (int i = n - 1; i >= 0; --i) {
        const unsigned long long b = static_cast<unsigned long long>(i) * width + static_cast<unsigned long long>(w);
        if ((keep[b >> 6] >> (b & 63)) & 1ull) {
            res.chosen.push_back(in.items[i].idx);
            w -= in.items[i].w;
        }
    }
    std::reverse(res.chosen.begin(), res.chosen.end());
    return res;
}

// ---------------------------------------------------------------------------
// Top-down with memoization (recursion + hash map).
//   Only the states that are really reached are computed and stored, but each
//   one costs a hash-map entry (~48 bytes here) and a recursive call.
// Recursion depth is at most n.
// ---------------------------------------------------------------------------
class TopDownSolver {
   public:
    TopDownSolver(const Instance& in, const Limits& lim)
        : in_(in),
          n_(static_cast<int>(in.items.size())),
          width_(static_cast<unsigned long long>(in.capacity) + 1),
          dl_(lim.timeLimitSec),
          maxEntries_(lim.maxBytes / kBytesPerEntry) {}

    Result solve() {
        Result res;
        const long long best = f(0, in_.capacity);
        res.memKB = static_cast<double>(memo_.size()) * kBytesPerEntry / 1024.0;
        if (memout_) { res.status = "memout"; return res; }
        if (timedOut_) { res.status = "timeout"; return res; }
        res.value = best;

        // Reconstruction: item i is taken iff taking it strictly improves f(i, w).
        // (all the states visited here are already memoized)
        long long w = in_.capacity;
        for (int i = 0; i < n_ && w > 0; ++i) {
            if (f(i, w) != f(i + 1, w)) {
                res.chosen.push_back(in_.items[i].idx);
                w -= in_.items[i].w;
            }
        }
        return res;
    }

   private:
    static constexpr unsigned long long kBytesPerEntry = 48;  // estimate: key + value + node + allocator

    const Instance& in_;
    int n_;
    unsigned long long width_;
    Deadline dl_;
    unsigned long long maxEntries_;
    std::unordered_map<unsigned long long, long long> memo_;
    unsigned long long calls_ = 0;
    bool timedOut_ = false;
    bool memout_ = false;

    long long f(int i, long long w) {
        if (i == n_ || w <= 0) return 0;
        if (timedOut_ || memout_) return 0;

        const unsigned long long key = static_cast<unsigned long long>(i) * width_ + static_cast<unsigned long long>(w);
        const auto it = memo_.find(key);
        if (it != memo_.end()) return it->second;

        if ((++calls_ & 0xFFF) == 0 && dl_.expired()) { timedOut_ = true; return 0; }

        long long best = f(i + 1, w);                       // skip item i
        const Item& x = in_.items[i];
        if (x.w <= w) {                                     // take item i
            const long long t = x.p + f(i + 1, w - x.w);
            if (t > best) best = t;
        }
        if (memo_.size() >= maxEntries_) { memout_ = true; return best; }
        memo_[key] = best;
        return best;
    }
};
