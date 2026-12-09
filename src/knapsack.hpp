// knapsack.hpp : common types + streaming CSV loader for the benchmark dataset
//
// Dataset layout (one folder per n):
//   <root>/knapsack_n0010/instances_n0010.csv   -> instance_id,family,n,replicate,capacity
//   <root>/knapsack_n0010/items_n0010.csv       -> instance_id,item_index,weight,profit
//
// The items file can be huge (85 MB for n=4000, more for n=10000), so it is
// STREAMED: only one instance is kept in memory at a time.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

struct Item {
    int idx;        // item_index from the CSV (1-based)
    long long w;    // weight
    long long p;    // profit (value)
};

struct Instance {
    std::string id;       // e.g. KB000001
    std::string family;   // e.g. uncorrelated
    int n = 0;
    int replicate = 0;
    long long capacity = 0;
    std::vector<Item> items;
};

namespace detail {

inline std::vector<std::string> splitCsv(const std::string& line) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : line) {
        if (c == ',') { out.push_back(cur); cur.clear(); }
        else if (c != '\r') cur += c;
    }
    out.push_back(cur);
    return out;
}

inline std::string csvPath(const std::string& root, int n, const char* kind) {
    char buf[96];
    std::snprintf(buf, sizeof buf, "/knapsack_n%04d/%s_n%04d.csv", n, kind, n);
    return root + buf;
}

}  // namespace detail

// Calls fn(instance) for every instance of size n whose replicate <= maxReplicate
// (use maxReplicate = 100 for ALL instances, a smaller value to take a subset
// of every family). Returns the number of instances processed, or -1 on error.
// Also performs an integrity check: number of items read == n.
inline int forEachInstance(const std::string& root, int n, int maxReplicate,
                           const std::function<void(const Instance&)>& fn) {
    // 1) metadata (small file)
    const std::string instPath = detail::csvPath(root, n, "instances");
    std::ifstream fi(instPath);
    if (!fi) { std::cerr << "Cannot open " << instPath << "\n"; return -1; }

    std::unordered_map<std::string, Instance> wanted;
    std::string line;
    std::getline(fi, line);  // header
    while (std::getline(fi, line)) {
        if (line.empty() || line == "\r") continue;
        auto f = detail::splitCsv(line);
        if (f.size() < 5) { std::cerr << "Bad line in " << instPath << ": " << line << "\n"; continue; }
        Instance in;
        in.id = f[0];
        in.family = f[1];
        in.n = std::atoi(f[2].c_str());
        in.replicate = std::atoi(f[3].c_str());
        in.capacity = std::atoll(f[4].c_str());
        if (in.replicate <= maxReplicate) wanted[in.id] = in;
    }

    // 2) items (big file), streamed. Rows of one instance are contiguous.
    const std::string itemsPath = detail::csvPath(root, n, "items");
    std::ifstream fm(itemsPath);
    if (!fm) { std::cerr << "Cannot open " << itemsPath << "\n"; return -1; }
    std::getline(fm, line);  // header

    std::string curId;
    Instance* cur = nullptr;
    int processed = 0;

    auto flush = [&]() {
        if (!cur) return;
        if (static_cast<int>(cur->items.size()) != cur->n)
            std::cerr << "INTEGRITY: " << cur->id << " has " << cur->items.size()
                      << " items, expected " << cur->n << "\n";
        fn(*cur);
        cur->items.clear();
        cur->items.shrink_to_fit();
        ++processed;
        cur = nullptr;
    };

    while (std::getline(fm, line)) {
        if (line.empty()) continue;
        const size_t c1 = line.find(',');
        if (c1 == std::string::npos) continue;

        if (line.compare(0, c1, curId) != 0) {  // new instance starts
            flush();
            curId = line.substr(0, c1);
            auto it = wanted.find(curId);
            cur = (it == wanted.end()) ? nullptr : &it->second;
            if (cur) cur->items.reserve(cur->n);
        }
        if (!cur) continue;  // instance not selected: skip the row

        // item_index,weight,profit
        const char* p = line.c_str() + c1 + 1;
        char* end = nullptr;
        const int idx = static_cast<int>(std::strtol(p, &end, 10));
        const long long w = std::strtoll(end + 1, &end, 10);
        const long long pr = std::strtoll(end + 1, &end, 10);
        cur->items.push_back({idx, w, pr});
    }
    flush();
    return processed;
}
