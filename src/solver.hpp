// solver.hpp : types shared by all 0/1 knapsack solvers (DP now, DFS/BFS later)
#pragma once
#include <chrono>
#include <string>
#include <vector>

#include "knapsack.hpp"

// Resource limits for one run of one algorithm.
struct Limits {
    double timeLimitSec = 60.0;                            // beyond this -> status "timeout"
    unsigned long long maxBytes = 1024ull * 1024 * 1024;   // beyond this -> status "memout"
};

// Result of one run. For a 0/1 problem, `chosen` holds the item_index values
// (as in the CSV) of the selected items.
struct Result {
    std::string status = "ok";   // ok | timeout | memout
    long long value = -1;        // optimal value (only meaningful if status == "ok")
    std::vector<int> chosen;     // selected items
    double memKB = 0;            // memory allocated by the algorithm's main structures (estimate)
};

class Deadline {
    using clock = std::chrono::steady_clock;
    clock::time_point end_;

   public:
    explicit Deadline(double seconds)
        : end_(clock::now() + std::chrono::duration_cast<clock::duration>(std::chrono::duration<double>(seconds))) {}
    bool expired() const { return clock::now() >= end_; }
};

// Validation of a 0/1 solution: no duplicate item, total weight <= capacity,
// total profit == claimed value.
inline bool verify01(const Instance& in, const Result& r) {
    const int n = static_cast<int>(in.items.size());
    std::vector<const Item*> byIdx(n + 1, nullptr);
    for (const Item& x : in.items) {
        if (x.idx < 1 || x.idx > n) return false;
        byIdx[x.idx] = &x;
    }
    std::vector<char> seen(n + 1, 0);
    long long totalW = 0, totalP = 0;
    for (int idx : r.chosen) {
        if (idx < 1 || idx > n || seen[idx] || !byIdx[idx]) return false;
        seen[idx] = 1;
        totalW += byIdx[idx]->w;
        totalP += byIdx[idx]->p;
    }
    return totalW <= in.capacity && totalP == r.value;
}
