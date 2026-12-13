"""
analysis_greedy.py : tables and figures for the FRACTIONAL KNAPSACK part
(the three greedy strategies).

Usage (from the project folder):
    python scripts/analysis_greedy.py            # reads results/greedy_n*.csv

Outputs:
    tables/greedy_time.csv/.tex        mean time per size and strategy (+ ns per n*log2(n))
    tables/greedy_quality.csv/.tex     gap to the optimum per size (strategies 1 and 2)
    tables/greedy_family.csv/.tex      gap to the optimum per instance family
    figures/greedy_time_vs_n           GRAPH REQUIRED BY THE PROJECT: time of the three strategies
    figures/greedy_quality_vs_n        gap to the optimum and % of instances solved optimally
    figures/greedy_gap_by_family       gap to the optimum per family

Definitions
  * Strategy 3 (value/weight ratio) is optimal for the fractional problem, so the quality gap of a
    strategy is  100 * (V3 - V) / V3  (in %), where V is the total value it obtains.
  * "Same solution" is tested on the total value (the CSV stores the value, not the item list).
  * The time of a strategy on an instance = mean over the repetitions; the tables average over the instances.
"""
import glob
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RES = sys.argv[1] if len(sys.argv) > 1 else "results"
FIG, TAB = "figures", "tables"
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

S1, S2, S3 = "greedy_value", "greedy_weight", "greedy_ratio"
ALGOS = [S1, S2, S3]
LABEL = {S1: "Strategy 1: highest value first", S2: "Strategy 2: lowest weight first", S3: "Strategy 3: highest value/weight ratio first"}
COLOR = {S1: "tab:blue", S2: "tab:orange", S3: "tab:green"}
MARK = {S1: "o", S2: "s", S3: "^"}
TOL = 1e-9

files = sorted(glob.glob(os.path.join(RES, "greedy_n*.csv")))
if not files:
    sys.exit(f"No file greedy_n*.csv found in '{RES}'.")
df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
df = df[df["algorithm"].isin(ALGOS)]
print(f"{len(files)} files, {len(df)} rows, sizes: {sorted(df['n'].unique())}")

inst = (
    df.groupby(["n", "family", "instance_id", "algorithm"])
    .agg(time_ms=("time_ms", "mean"), value=("value", "first"))
    .reset_index()
)
val = inst.pivot_table(index=["n", "family", "instance_id"], columns="algorithm", values="value").reset_index()
tim = inst.pivot_table(index=["n", "family", "instance_id"], columns="algorithm", values="time_ms").reset_index()
val = val.dropna(subset=ALGOS)

# ------------------------------------------------------------ validation + gaps
eps = TOL * np.maximum(1.0, val[S3])
bad = ((val[S3] + eps) < val[S1]) | ((val[S3] + eps) < val[S2])
print(f"\nValidation: strategy 3 is the best on every instance -> violations: {int(bad.sum())} / {len(val)}")
for s, col in ((S1, "gap1"), (S2, "gap2")):
    val[col] = np.where(val[S3] > 0, 100.0 * (val[S3] - val[s]) / val[S3], 0.0)
val["opt1"] = val["gap1"] <= 100 * TOL
val["opt2"] = val["gap2"] <= 100 * TOL
val["all_same"] = (val["opt1"]) & (val["opt2"])


# ------------------------------------------------------------ latex helper
def fmt(x, nd=3):
    if pd.isna(x):
        return "--"
    if abs(x) >= 1000:
        return f"{x:,.0f}".replace(",", "\\,")
    return f"{x:.{nd}g}"


def write_tex(path, header, rows, caption, label, colspec):
    lines = ["\\begin{table}[ht]", "\\centering", "\\small", f"\\begin{{tabular}}{{{colspec}}}", "\\hline",
             " & ".join(header) + " \\\\", "\\hline"]
    lines += [" & ".join(str(c) for c in r) + " \\\\" for r in rows]
    lines += ["\\hline", "\\end{tabular}", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\end{table}"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=200)
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    plt.close(fig)
    print("saved", name)


# ------------------------------------------------------------ time table
rows = []
for (n, a), g in inst.groupby(["n", "algorithm"]):
    nlogn = n * math.log2(n) if n > 1 else float("nan")
    rows.append({"n": n, "algorithm": a, "instances": len(g), "mean_time_ms": g["time_ms"].mean(),
                 "std_time_ms": g["time_ms"].std(), "ns_per_nlogn": g["time_ms"].mean() * 1e6 / nlogn})
tt = pd.DataFrame(rows)
tt["algorithm"] = pd.Categorical(tt["algorithm"], ALGOS, ordered=True)
tt = tt.sort_values(["n", "algorithm"]).reset_index(drop=True)
tt.to_csv(os.path.join(TAB, "greedy_time.csv"), index=False)
print("\n", tt.to_string(index=False))
write_tex(
    os.path.join(TAB, "greedy_time.tex"),
    ["$n$", "Strategy", "Instances", "Mean time (ms)", "Std (ms)", "ns per $n\\log_2 n$"],
    [[int(r.n), {S1: "1 (value)", S2: "2 (weight)", S3: "3 (ratio)"}[r.algorithm], r.instances,
      fmt(r.mean_time_ms), fmt(r.std_time_ms), fmt(r.ns_per_nlogn)] for r in tt.itertuples()],
    "Execution time of the three greedy strategies (mean over the instances of each size).",
    "tab:greedy-time", "rlrrrr",
)

# ------------------------------------------------------------ quality table
q = val.groupby("n").agg(
    instances=("instance_id", "count"),
    gap1_mean=("gap1", "mean"), gap1_max=("gap1", "max"), opt1=("opt1", "mean"),
    gap2_mean=("gap2", "mean"), gap2_max=("gap2", "max"), opt2=("opt2", "mean"),
    all_same=("all_same", "mean"),
).reset_index()
for c in ("opt1", "opt2", "all_same"):
    q[c] = 100.0 * q[c]
q.to_csv(os.path.join(TAB, "greedy_quality.csv"), index=False)
print("\n", q.to_string(index=False))
write_tex(
    os.path.join(TAB, "greedy_quality.tex"),
    ["$n$", "Instances", "S1 mean gap (\\%)", "S1 max gap (\\%)", "S1 optimal (\\%)", "S2 mean gap (\\%)", "S2 max gap (\\%)", "S2 optimal (\\%)", "All 3 equal (\\%)"],
    [[int(r.n), int(r.instances), fmt(r.gap1_mean), fmt(r.gap1_max), f"{r.opt1:.1f}", fmt(r.gap2_mean), fmt(r.gap2_max),
      f"{r.opt2:.1f}", f"{r.all_same:.1f}"] for r in q.itertuples()],
    "Quality of strategies 1 and 2 compared with the optimal strategy 3 (gap = relative loss of total value).",
    "tab:greedy-quality", "rrrrrrrrr",
)

# ------------------------------------------------------------ family table (all sizes pooled)
fam = val.groupby("family").agg(
    instances=("instance_id", "count"),
    gap1_mean=("gap1", "mean"), opt1=("opt1", "mean"), gap2_mean=("gap2", "mean"), opt2=("opt2", "mean"),
).reset_index()
fam["opt1"] *= 100.0
fam["opt2"] *= 100.0
fam = fam.sort_values("gap1_mean", ascending=False)
fam.to_csv(os.path.join(TAB, "greedy_family.csv"), index=False)
print("\n", fam.to_string(index=False))
write_tex(
    os.path.join(TAB, "greedy_family.tex"),
    ["Family", "Instances", "S1 mean gap (\\%)", "S1 optimal (\\%)", "S2 mean gap (\\%)", "S2 optimal (\\%)"],
    [[r.family.replace("_", "\\_"), int(r.instances), fmt(r.gap1_mean), f"{r.opt1:.1f}", fmt(r.gap2_mean), f"{r.opt2:.1f}"]
     for r in fam.itertuples()],
    "Quality of strategies 1 and 2 per instance family (all sizes pooled).",
    "tab:greedy-family", "lrrrrr",
)

# ------------------------------------------------------------ figure 1: time vs n (required graph)
fig, ax = plt.subplots(figsize=(7.2, 4.6))
for a in ALGOS:
    s = tt[tt["algorithm"] == a]
    ax.plot(s["n"], s["mean_time_ms"], marker=MARK[a], color=COLOR[a], label=LABEL[a])
s3 = tt[tt["algorithm"] == S3]
if len(s3) > 1:
    n0, t0 = s3["n"].iloc[-1], s3["mean_time_ms"].iloc[-1]
    xs = np.array(sorted(tt["n"].unique()), dtype=float)
    ax.plot(xs, t0 * (xs * np.log2(xs)) / (n0 * math.log2(n0)), "--", color="gray", lw=1, label=r"Reference $\propto n \log_2 n$")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Number of items $n$")
ax.set_ylabel("Mean execution time (ms)")
ax.set_title("Fractional knapsack: execution time of the three greedy strategies")
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=8)
save(fig, "greedy_time_vs_n")

# ------------------------------------------------------------ figure 2: quality vs n
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.3))
axs[0].plot(q["n"], q["gap1_mean"], marker=MARK[S1], color=COLOR[S1], label="Strategy 1 (value)")
axs[0].plot(q["n"], q["gap2_mean"], marker=MARK[S2], color=COLOR[S2], label="Strategy 2 (weight)")
axs[0].axhline(0, color=COLOR[S3], lw=1.5, label="Strategy 3 (ratio): optimal, gap = 0")
axs[0].set_xscale("log")
axs[0].set_xlabel("Number of items $n$")
axs[0].set_ylabel("Mean loss of total value (%)")
axs[0].set_title("Gap to the optimum")
axs[0].grid(True, which="both", alpha=0.3)
axs[0].legend(fontsize=8)
axs[1].plot(q["n"], q["opt1"], marker=MARK[S1], color=COLOR[S1], label="Strategy 1 (value)")
axs[1].plot(q["n"], q["opt2"], marker=MARK[S2], color=COLOR[S2], label="Strategy 2 (weight)")
axs[1].set_xscale("log")
axs[1].set_ylim(-3, 103)
axs[1].set_xlabel("Number of items $n$")
axs[1].set_ylabel("Instances solved optimally (%)")
axs[1].set_title("Share of instances where the strategy is optimal")
axs[1].grid(True, which="both", alpha=0.3)
axs[1].legend(fontsize=8)
save(fig, "greedy_quality_vs_n")

# ------------------------------------------------------------ figure 3: gap per family
fig, ax = plt.subplots(figsize=(8, 4.8))
f2 = fam.set_index("family")[["gap1_mean", "gap2_mean"]].iloc[::-1]
f2.plot(kind="barh", ax=ax, color=[COLOR[S1], COLOR[S2]], width=0.8)
ax.set_xlabel("Mean loss of total value compared with strategy 3 (%)")
ax.set_ylabel("")
ax.set_title("Greedy strategies 1 and 2: gap to the optimum per family")
ax.legend(["Strategy 1 (value)", "Strategy 2 (weight)"], fontsize=8)
ax.grid(True, axis="x", alpha=0.3)
save(fig, "greedy_gap_by_family")

print("\nDone. Figures in 'figures/', tables in 'tables/'.")
