// main_greedy.cpp : runs the 3 greedy strategies on every instance of one size n
// and prints results as CSV on stdout (warnings go to stderr).
//
// Build : g++ -O2 -std=c++17 src/main_greedy.cpp -o bin/greedy_demo
// Run   : ./bin/greedy_demo data 10 [maxReplicate=100] [repeats=5] > results/greedy_n0010.csv
#include <chrono>
#include <iomanip>
#include <iostream>

#include "greedy.hpp"
#include "knapsack.hpp"

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: " << argv[0] << " <data_root> <n> [maxReplicate=100] [repeats=5]\n";
        return 1;
    }
    const std::string root = argv[1];
    const int n = std::atoi(argv[2]);
    const int maxReplicate = argc > 3 ? std::atoi(argv[3]) : 100;
    const int repeats = argc > 4 ? std::atoi(argv[4]) : 5;

    const char* names[3] = {"greedy_value", "greedy_weight", "greedy_ratio"};
    const GreedyStrategy strategies[3] = {GreedyStrategy::HighestValue,
                                          GreedyStrategy::LowestWeight,
                                          GreedyStrategy::BestRatio};

    std::cout << "variant,algorithm,instance_id,family,n,capacity,run,time_ms,memory_kb,value,status\n";
    std::cout << std::fixed << std::setprecision(6);

    int violations = 0;
    const int count = forEachInstance(root, n, maxReplicate, [&](const Instance& in) {
        long double value[3] = {0, 0, 0};
        for (int s = 0; s < 3; ++s) {
            FractionalSolution sol;
            for (int run = 1; run <= repeats; ++run) {
                const auto t0 = std::chrono::steady_clock::now();
                sol = greedyFractional(in, strategies[s]);
                const auto t1 = std::chrono::steady_clock::now();
                const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

                // memory_kb = -1 : not measured yet
                std::cout << "frac," << names[s] << ',' << in.id << ',' << in.family << ',' << in.n << ','
                          << in.capacity << ',' << run << ',' << ms << ",-1," << static_cast<double>(sol.value)
                          << ",ok\n";
            }
            value[s] = sol.value;
        }
        // Validation: the ratio strategy is optimal for the fractional problem,
        // so it can never be worse than the two others.
        const long double eps = 1e-9L * (value[2] > 1 ? value[2] : 1);
        if (value[2] + eps < value[0] || value[2] + eps < value[1]) {
            ++violations;
            std::cerr << "VALIDATION FAILED on " << in.id << "\n";
        }
    });

    std::cerr << "Instances processed: " << count << " | validation failures: " << violations << "\n";
    return count < 0 ? 1 : 0;
}
