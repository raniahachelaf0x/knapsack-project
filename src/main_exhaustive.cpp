// main_exhaustive.cpp : runs recursive DFS, iterative DFS and BFS on every instance
// of one size n, prints results as CSV on stdout (warnings go to stderr).
//
// Build : g++ -O2 -std=c++17 src/main_exhaustive.cpp -o bin/exh_demo
// Run   : ./bin/exh_demo data 20 [maxReplicate=100] [repeats=3] [timeLimitSec=60] [memLimitMB=1024] > results/exh_n0020.csv
//
// Exhaustive search is O(2^n): use it only for small n (10, 20, 30, maybe 50 to
// SHOW the timeouts, with a small maxReplicate and a small time limit).
//
// Validation: all three must return the same value, each returned solution must
// be valid, and the value must match DP bottom-up (used here as reference).
#include <chrono>
#include <iomanip>
#include <iostream>

#include "dp.hpp"
#include "exhaustive.hpp"
#include "knapsack.hpp"
#include "solver.hpp"

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: " << argv[0]
                  << " <data_root> <n> [maxReplicate=100] [repeats=3] [timeLimitSec=60] [memLimitMB=1024]\n";
        return 1;
    }
    const std::string root = argv[1];
    const int n = std::atoi(argv[2]);
    const int maxReplicate = argc > 3 ? std::atoi(argv[3]) : 100;
    const int repeats = argc > 4 ? std::atoi(argv[4]) : 3;
    Limits lim;
    if (argc > 5) lim.timeLimitSec = std::atof(argv[5]);
    if (argc > 6) lim.maxBytes = static_cast<unsigned long long>(std::atof(argv[6]) * 1024.0 * 1024.0);

    const char* names[3] = {"dfs_recursive", "dfs_iterative", "bfs"};

    std::cout << "variant,algorithm,instance_id,family,n,capacity,run,time_ms,memory_kb,value,status\n";
    std::cout << std::fixed << std::setprecision(6);

    int failures = 0;
    const int count = forEachInstance(root, n, maxReplicate, [&](const Instance& in) {
        const Result ref = dpBottomUp(in, Limits{});   // reference value (not timed, not printed)
        Result last[3];
        for (int a = 0; a < 3; ++a) {
            Result res;
            for (int run = 1; run <= repeats; ++run) {
                const auto t0 = std::chrono::steady_clock::now();
                if (a == 0) { RecursiveDfs s(in, lim); res = s.solve(); }
                else if (a == 1) { IterativeDfs s(in, lim); res = s.solve(); }
                else { Bfs s(in, lim); res = s.solve(); }
                const auto t1 = std::chrono::steady_clock::now();
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                if (res.status == "memout") ms = -1;

                std::cout << "01," << names[a] << ',' << in.id << ',' << in.family << ',' << in.n << ','
                          << in.capacity << ',' << run << ',' << ms << ',' << res.memKB << ','
                          << (res.status == "ok" ? res.value : -1) << ',' << res.status << '\n';
                if (res.status != "ok") break;
            }
            last[a] = res;

            if (res.status == "ok") {
                if (!verify01(in, res)) {
                    ++failures;
                    std::cerr << "SOLUTION INVALID (" << names[a] << ") on " << in.id << "\n";
                }
                if (ref.status == "ok" && res.value != ref.value) {
                    ++failures;
                    std::cerr << "VALUE MISMATCH (" << names[a] << ") on " << in.id << ": " << res.value
                              << " vs DP " << ref.value << "\n";
                }
            }
        }
    });

    std::cerr << "Instances processed: " << count << " | validation failures: " << failures << "\n";
    return count < 0 ? 1 : 0;
}
