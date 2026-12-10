// main_dp.cpp : runs DP bottom-up and DP top-down on every instance of one size n
// and prints results as CSV on stdout (warnings go to stderr).
//
// Build : g++ -O2 -std=c++17 src/main_dp.cpp -o bin/dp_demo
// Run   : ./bin/dp_demo data 10 [maxReplicate=100] [repeats=5] [timeLimitSec=60] [memLimitMB=1024] > results/dp_n0010.csv
//
// For every run: status = ok | timeout | memout. Timeouts and memouts are
// REPORTED (value = -1), never estimated. After the first failed run of an
// algorithm on an instance, its remaining repetitions are skipped.
#include <chrono>
#include <iomanip>
#include <iostream>

#include "dp.hpp"
#include "knapsack.hpp"
#include "solver.hpp"

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: " << argv[0]
                  << " <data_root> <n> [maxReplicate=100] [repeats=5] [timeLimitSec=60] [memLimitMB=1024]\n";
        return 1;
    }
    const std::string root = argv[1];
    const int n = std::atoi(argv[2]);
    const int maxReplicate = argc > 3 ? std::atoi(argv[3]) : 100;
    const int repeats = argc > 4 ? std::atoi(argv[4]) : 5;
    Limits lim;
    if (argc > 5) lim.timeLimitSec = std::atof(argv[5]);
    if (argc > 6) lim.maxBytes = static_cast<unsigned long long>(std::atof(argv[6]) * 1024.0 * 1024.0);

    const char* names[2] = {"dp_bottom_up", "dp_top_down"};

    std::cout << "variant,algorithm,instance_id,family,n,capacity,run,time_ms,memory_kb,value,status\n";
    std::cout << std::fixed << std::setprecision(6);

    int failures = 0;
    const int count = forEachInstance(root, n, maxReplicate, [&](const Instance& in) {
        Result last[2];
        for (int a = 0; a < 2; ++a) {
            Result res;
            for (int run = 1; run <= repeats; ++run) {
                const auto t0 = std::chrono::steady_clock::now();
                if (a == 0) {
                    res = dpBottomUp(in, lim);
                } else {
                    TopDownSolver solver(in, lim);
                    res = solver.solve();
                }
                const auto t1 = std::chrono::steady_clock::now();
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                if (res.status == "memout") ms = -1;  // refused / aborted: no meaningful time

                std::cout << "01," << names[a] << ',' << in.id << ',' << in.family << ',' << in.n << ','
                          << in.capacity << ',' << run << ',' << ms << ',' << res.memKB << ','
                          << (res.status == "ok" ? res.value : -1) << ',' << res.status << '\n';
                if (res.status != "ok") break;
            }
            last[a] = res;

            // Validation of the returned solution (weight, duplicates, total value)
            if (res.status == "ok" && !verify01(in, res)) {
                ++failures;
                std::cerr << "SOLUTION INVALID (" << names[a] << ") on " << in.id << "\n";
            }
        }
        // Both algorithms must return the same optimal value
        if (last[0].status == "ok" && last[1].status == "ok" && last[0].value != last[1].value) {
            ++failures;
            std::cerr << "VALUE MISMATCH on " << in.id << ": " << last[0].value << " vs " << last[1].value << "\n";
        }
    });

    std::cerr << "Instances processed: " << count << " | validation failures: " << failures << "\n";
    return count < 0 ? 1 : 0;
}
