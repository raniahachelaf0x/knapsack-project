// exhaustive.hpp : the three exhaustive-search algorithms for the 0/1 knapsack
//
// COMMON DECISION-TREE MODEL
//   A node at level i = "decisions already taken for items 0..i-1".
//   Its two children decide item i:   exclude (left)  /  include (right).
//   A node stores: current weight w, current value v (+ the way to rebuild the chosen items).
//   Leaves are at level n. The answer is the best leaf.
//   Only one cut is made: the "include" child is not created when it would
//   exceed the capacity (infeasible). There is NO bounding / no other pruning,
//   so the search is still exhaustive over all feasible solutions: O(2^n) worst case.
//
//   DFS recursive : recursion, call stack            -> memory O(n)
//   DFS iterative : explicit stack simulating the recursion -> memory O(n)
//   BFS           : level by level with a queue; every node keeps a link to its
//                   parent (needed to rebuild the solution) -> memory O(2^n)
#pragma once
#include <algorithm>
#include <cstdint>

#include "solver.hpp"

// ---------------------------------------------------------------------------
// 1) Recursive DFS
// ---------------------------------------------------------------------------
class RecursiveDfs {
   public:
    RecursiveDfs(const Instance& in, const Limits& lim)
        : in_(in), n_(static_cast<int>(in.items.size())), dl_(lim.timeLimitSec) {}

    Result solve() {
        Result res;
        path_.reserve(n_);
        dfs(0, 0, 0);
        res.memKB = static_cast<double>(n_) * kFrameBytes / 1024.0;  // estimate: n stack frames
        if (timedOut_) { res.status = "timeout"; return res; }
        res.value = best_;
        res.chosen = bestPath_;
        return res;
    }

   private:
    static constexpr double kFrameBytes = 64;  // rough size of one call frame

    const Instance& in_;
    int n_;
    Deadline dl_;
    long long best_ = -1;
    std::vector<int> path_, bestPath_;
    unsigned long long nodes_ = 0;
    bool timedOut_ = false;

    void dfs(int i, long long w, long long v) {
        if (timedOut_) return;
        if (i == n_) {                                    // leaf
            if (v > best_) { best_ = v; bestPath_ = path_; }
            return;
        }
        if ((++nodes_ & 0xFFF) == 0 && dl_.expired()) { timedOut_ = true; return; }

        dfs(i + 1, w, v);                                 // exclude item i
        const Item& x = in_.items[i];
        if (w + x.w <= in_.capacity) {                    // include item i
            path_.push_back(x.idx);
            dfs(i + 1, w + x.w, v + x.p);
            path_.pop_back();
        }
    }
};

// ---------------------------------------------------------------------------
// 2) Iterative DFS : the recursion is simulated with an explicit stack.
//    Each frame remembers where it is: stage 0 = nothing done yet,
//    stage 1 = "exclude" branch finished, stage 2 = "include" branch finished.
// ---------------------------------------------------------------------------
class IterativeDfs {
   public:
    IterativeDfs(const Instance& in, const Limits& lim)
        : in_(in), n_(static_cast<int>(in.items.size())), dl_(lim.timeLimitSec) {}

    Result solve() {
        Result res;
        struct Frame { int i; long long w, v; int stage; };
        std::vector<Frame> st;
        st.reserve(n_ + 2);
        std::vector<int> path, bestPath;
        long long best = -1;
        unsigned long long nodes = 0;

        st.push_back({0, 0, 0, 0});
        while (!st.empty()) {
            if ((++nodes & 0xFFF) == 0 && dl_.expired()) {
                res.memKB = static_cast<double>(st.capacity() * sizeof(Frame)) / 1024.0;
                res.status = "timeout";
                return res;
            }
            const Frame f = st.back();            // copy: the stack may change below
            if (f.i == n_) {                      // leaf
                if (f.v > best) { best = f.v; bestPath = path; }
                st.pop_back();
                continue;
            }
            const Item& x = in_.items[f.i];
            if (f.stage == 0) {                   // go to the "exclude" child
                st.back().stage = 1;
                st.push_back({f.i + 1, f.w, f.v, 0});
            } else if (f.stage == 1) {            // go to the "include" child (if feasible)
                if (f.w + x.w <= in_.capacity) {
                    st.back().stage = 2;
                    path.push_back(x.idx);
                    st.push_back({f.i + 1, f.w + x.w, f.v + x.p, 0});
                } else {
                    st.pop_back();
                }
            } else {                              // both children done: go back up
                path.pop_back();
                st.pop_back();
            }
        }
        res.memKB = static_cast<double>(st.capacity() * sizeof(Frame)) / 1024.0;
        res.value = best;
        res.chosen = bestPath;
        return res;
    }

   private:
    const Instance& in_;
    int n_;
    Deadline dl_;
};

// ---------------------------------------------------------------------------
// 3) BFS : the tree is explored level by level.
//    Every created node is kept in `arena` with the index of its parent, so the
//    chosen items can be rebuilt from the best leaf by following parent links.
// ---------------------------------------------------------------------------
class Bfs {
   public:
    Bfs(const Instance& in, const Limits& lim)
        : in_(in), n_(static_cast<int>(in.items.size())), lim_(lim), dl_(lim.timeLimitSec) {}

    Result solve() {
        Result res;
        arena_.push_back({-1, 0, 0, false});          // root
        std::vector<int> cur{0}, nxt;

        for (int i = 0; i < n_; ++i) {
            const Item& x = in_.items[i];
            nxt.clear();
            for (int id : cur) {
                const Node nd = arena_[id];           // copy: arena_ may be reallocated
                arena_.push_back({id, nd.w, nd.v, false});            // exclude
                nxt.push_back(static_cast<int>(arena_.size()) - 1);
                if (nd.w + x.w <= in_.capacity) {                     // include
                    arena_.push_back({id, nd.w + x.w, nd.v + x.p, true});
                    nxt.push_back(static_cast<int>(arena_.size()) - 1);
                }
                if ((++nodes_ & 0xFFF) == 0) {
                    const unsigned long long b = bytes(cur, nxt);
                    peak_ = std::max(peak_, b);
                    if (dl_.expired()) return fail(res, "timeout");
                    if (b > lim_.maxBytes) return fail(res, "memout");
                }
            }
            std::swap(cur, nxt);
            peak_ = std::max(peak_, bytes(cur, nxt));
        }

        int bestId = cur[0];                           // best leaf
        for (int id : cur)
            if (arena_[id].v > arena_[bestId].v) bestId = id;
        res.value = arena_[bestId].v;
        int id = bestId;                               // follow the parent links up
        for (int k = n_ - 1; k >= 0; --k) {
            const Node& nd = arena_[id];
            if (nd.took) res.chosen.push_back(in_.items[k].idx);
            id = nd.parent;
        }
        std::reverse(res.chosen.begin(), res.chosen.end());
        res.memKB = static_cast<double>(peak_) / 1024.0;
        return res;
    }

   private:
    struct Node { int parent; long long w, v; bool took; };

    const Instance& in_;
    int n_;
    Limits lim_;
    Deadline dl_;
    std::vector<Node> arena_;
    unsigned long long nodes_ = 0;
    unsigned long long peak_ = 0;

    unsigned long long bytes(const std::vector<int>& a, const std::vector<int>& b) const {
        return arena_.capacity() * sizeof(Node) + (a.capacity() + b.capacity()) * sizeof(int);
    }
    Result& fail(Result& res, const char* status) {
        res.status = status;
        res.memKB = static_cast<double>(peak_) / 1024.0;
        return res;
    }
};
