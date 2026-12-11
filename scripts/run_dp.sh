#!/bin/bash
# run_dp.sh : runs the DP benchmark (bottom-up + top-down) on the remaining sizes.
# Usage, from the project folder:   bash scripts/run_dp.sh
#
# n = 10 and n = 20 are already done (all 1000 instances).
# The bigger the size, the fewer instances (replicates per family) and repeats,
# otherwise the top-down version (hash map) would run for hours.
# Timeouts / memouts are recorded in the CSV (column "status"), never estimated.
# If a size is already done (file exists) it is skipped, so you can re-run the
# script after an interruption. Delete a results/dp_nXXXX.csv file to redo it.

mkdir -p results

run() {   # run <n> <replicates per family> <repeats> <time limit in seconds>
    local n=$1
    local out
    out="results/dp_n$(printf %04d "$n").csv"
    if [ -s "$out" ]; then
        echo "skip n=$n (already done: $out)"
        return
    fi
    echo "=== n=$n | replicates<=$2 | repeats=$3 | time limit=$4 s ==="
    ./bin/dp_demo data "$n" "$2" "$3" "$4" > "$out.tmp" && mv "$out.tmp" "$out"
}

#   n      replicates  repeats  timeLimit
run 30     100         5        60
run 50     100         5        60
run 75     20          3        60
run 100    20          3        60
run 150    5           3        60
run 250    3           3        60
run 400    1           2        30
run 650    1           2        30
run 1000   1           2        30
run 1600   1           1        30
run 2500   1           1        30
run 4000   1           1        30
run 10000  1           1        30

echo "All done. Check with:  wc -l results/dp_n*.csv"
