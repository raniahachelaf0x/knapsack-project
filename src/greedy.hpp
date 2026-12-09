// greedy.hpp : the three greedy strategies for the FRACTIONAL knapsack
//   Strategy 1: highest value (profit) first
//   Strategy 2: lowest weight first
//   Strategy 3: highest value-to-weight ratio first  (optimal)
//
// Ratio comparison is EXACT (cross-multiplication p1*w2 vs p2*w1 with 128-bit
// integers, no floating point). Ties are broken by the smaller item index, so
// results are deterministic.
#pragma once
#include <algorithm>
#include <numeric>
#include <utility>
#include <vector>

#include "knapsack.hpp"

enum class GreedyStrategy { HighestValue, LowestWeight, BestRatio };

struct FractionalSolution {
    long double value = 0;                        // total value obtained
    std::vector<std::pair<int, double>> taken;    // (item index, fraction in (0,1])
};

inline FractionalSolution greedyFractional(const Instance& in, GreedyStrategy s) {
    const std::vector<Item>& it = in.items;

    std::vector<int> order(it.size());
    std::iota(order.begin(), order.end(), 0);

    auto before = [&](int a, int b) {
        const Item& x = it[a];
        const Item& y = it[b];
        switch (s) {
            case GreedyStrategy::HighestValue:
                if (x.p != y.p) return x.p > y.p;
                break;
            case GreedyStrategy::LowestWeight:
                if (x.w != y.w) return x.w < y.w;
                break;
            case GreedyStrategy::BestRatio: {
                const __int128 l = static_cast<__int128>(x.p) * y.w;  // p_x / w_x > p_y / w_y
                const __int128 r = static_cast<__int128>(y.p) * x.w;
                if (l != r) return l > r;
                break;
            }
        }
        return x.idx < y.idx;  // tie-break
    };
    std::sort(order.begin(), order.end(), before);

    FractionalSolution sol;
    long long rem = in.capacity;
    for (int i : order) {
        if (rem <= 0) break;
        const Item& x = it[i];
        if (x.w <= rem) {                                   // whole item fits
            sol.taken.push_back({x.idx, 1.0});
            sol.value += x.p;
            rem -= x.w;
        } else {                                            // take a fraction, knapsack is full
            sol.taken.push_back({x.idx, static_cast<double>(rem) / static_cast<double>(x.w)});
            sol.value += static_cast<long double>(x.p) * rem / x.w;
            rem = 0;
        }
    }
    return sol;
}
