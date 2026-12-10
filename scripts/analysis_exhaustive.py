"""
analysis_exhaustive.py : tables and figures for the EXHAUSTIVE SEARCH part
(recursive DFS, iterative DFS, BFS).

Usage (from the project folder):
    python scripts/analysis_exhaustive.py            # reads results/exh_n*.csv
    python scripts/analysis_exhaustive.py results    # same, explicit folder

Outputs:
    tables/exh_summary.csv   tables/exh_summary.tex
    tables/exh_max_size.tex
    figures/exh_time_vs_n.png/.pdf        (F1: execution time of the 3 algorithms)
    figures/exh_memory_vs_n.png/.pdf      (DFS vs BFS memory)
    figures/exh_solved_vs_n.png/.pdf      (% instances solved within the limits)
    figures/exh_time_by_family.png/.pdf   (time per instance family)

Rules followed (as required by the project):
  * the time of an algorithm = mean over the repeated runs of each instance,
    then mean over the instances SOLVED (status ok);
  * timeouts / memouts are REPORTED (counts, markers), never estimated.
"""
import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

RES = sys.argv[1] if len(sys.argv) > 1 else "results"
FIG, TAB = "figures", "tables"
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

ALGOS = ["dfs_recursive", "dfs_iterative", "bfs"]
LABEL = {"dfs_recursive": "Recursive DFS", "dfs_iterative": "Iterative DFS", "bfs": "BFS"}
COLOR = {"dfs_recursive": "tab:blue", "dfs_iterative": "tab:orange", "bfs": "tab:green"}
MARK = {"dfs_recursive": "o", "dfs_iterative": "s", "bfs": "^"}

# ----------------------------------------------------------------- load data
files = sorted(glob.glob(os.path.join(RES, "exh_n*.csv")))
if not files:
    sys.exit(f"No file results/exh_n*.csv found in '{RES}'.")
df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
df = df[df["algorithm"].isin(ALGOS)].copy()
print(f"{len(files)} files, {len(df)} rows")


def instance_status(s):
    bad = [x for x in s if x != "ok"]
    return bad[0] if bad else "ok"


# one row per (algorithm, n, instance): status + mean time/memory over the runs
inst = (
    df.groupby(["algorithm", "n", "family", "instance_id"])
    .agg(status=("status", instance_status), time_ms=("time_ms", "mean"), memory_kb=("memory_kb", "mean"))
    .reset_index()
)
ok = inst[inst["status"] == "ok"]

# ------------------------------------------------------------- summary table
rows = []
for (a, n), g in inst.groupby(["algorithm", "n"]):
    g_ok = g[g["status"] == "ok"]
    rows.append(
        {
            "n": n,
            "algorithm": a,
            "instances": len(g),
            "ok": int((g["status"] == "ok").sum()),
            "timeout": int((g["status"] == "timeout").sum()),
            "memout": int((g["status"] == "memout").sum()),
            "mean_time_ms": g_ok["time_ms"].mean() if len(g_ok) else float("nan"),
            "std_time_ms": g_ok["time_ms"].std() if len(g_ok) > 1 else float("nan"),
            "mean_memory_kb": g_ok["memory_kb"].mean() if len(g_ok) else float("nan"),
        }
    )
summ = pd.DataFrame(rows)
summ["algorithm"] = pd.Categorical(summ["algorithm"], ALGOS, ordered=True)
summ = summ.sort_values(["n", "algorithm"]).reset_index(drop=True)
summ.to_csv(os.path.join(TAB, "exh_summary.csv"), index=False)
print(summ.to_string(index=False))


def fmt(x, nd=3):
    if pd.isna(x):
        return "--"
    if abs(x) >= 1000:
        return f"{x:,.0f}".replace(",", "\\,")
    return f"{x:.{nd}g}"


def write_tex(path, header, body_rows, caption, label, colspec):
    lines = [
        "\\begin{table}[ht]",
        "\\centering",
        "\\small",
        f"\\begin{{tabular}}{{{colspec}}}",
        "\\hline",
        " & ".join(header) + " \\\\",
        "\\hline",
    ]
    lines += [" & ".join(str(c) for c in r) + " \\\\" for r in body_rows]
    lines += ["\\hline", "\\end{tabular}", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\end{table}"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


write_tex(
    os.path.join(TAB, "exh_summary.tex"),
    ["$n$", "Algorithm", "Solved", "Timeout", "Memout", "Mean time (ms)", "Mean memory (KB)"],
    [
        [
            int(r.n),
            LABEL[r.algorithm],
            f"{r.ok}/{r.instances}",
            r.timeout,
            r.memout,
            fmt(r.mean_time_ms),
            fmt(r.mean_memory_kb),
        ]
        for r in summ.itertuples()
    ],
    "Exhaustive search: results per instance size $n$ (time and memory are averaged over the solved instances only).",
    "tab:exh-summary",
    "rlrrrrr",
)

# largest size fully solved / solved at least once
size_rows = []
for a in ALGOS:
    s = summ[summ["algorithm"] == a]
    full = s[s["ok"] == s["instances"]]["n"]
    some = s[s["ok"] > 0]["n"]
    size_rows.append(
        [LABEL[a], int(full.max()) if len(full) else "--", int(some.max()) if len(some) else "--"]
    )
write_tex(
    os.path.join(TAB, "exh_max_size.tex"),
    ["Algorithm", "Largest $n$ with all instances solved", "Largest $n$ with at least one instance solved"],
    size_rows,
    "Largest instance size handled by each exhaustive search algorithm within the time and memory limits.",
    "tab:exh-max-size",
    "lrr",
)
print("\nLargest n:", size_rows)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=200)
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    plt.close(fig)
    print("saved", name)


# ---------------------------------------------------- F1: time vs n (log-log)
fig, ax = plt.subplots(figsize=(7, 4.5))
for a in ALGOS:
    s = summ[summ["algorithm"] == a]
    s_ok = s[s["ok"] > 0]
    ax.plot(s_ok["n"], s_ok["mean_time_ms"], marker=MARK[a], color=COLOR[a], label=LABEL[a])
    # timeouts: measured time at the moment the run was stopped (the limit), not an estimate
    to = inst[(inst["algorithm"] == a) & (inst["status"] == "timeout")].groupby("n")["time_ms"].mean()
    if len(to):
        ax.scatter(to.index, to.values, marker="x", s=70, color=COLOR[a], label=f"{LABEL[a]}: timeout (stopped at the limit)")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Number of items $n$")
ax.set_ylabel("Execution time (ms)")
ax.set_title("Exhaustive search: execution time vs problem size")
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=8)
save(fig, "exh_time_vs_n")

# ------------------------------------------------------- memory vs n (log-log)
fig, ax = plt.subplots(figsize=(7, 4.5))
for a in ALGOS:
    s = summ[summ["algorithm"] == a]
    s_ok = s[s["ok"] > 0]
    ax.plot(s_ok["n"], s_ok["mean_memory_kb"], marker=MARK[a], color=COLOR[a], label=LABEL[a])
    mo = inst[(inst["algorithm"] == a) & (inst["status"] == "memout")].groupby("n")["memory_kb"].mean()
    if len(mo):
        ax.scatter(mo.index, mo.values, marker="x", s=70, color=COLOR[a], label=f"{LABEL[a]}: memory limit reached")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Number of items $n$")
ax.set_ylabel("Memory of the main data structures (KB)")
ax.set_title("Exhaustive search: memory vs problem size")
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=8)
save(fig, "exh_memory_vs_n")

# --------------------------------------------------- % solved vs n (grouped bars)
ns = sorted(summ["n"].unique())
fig, ax = plt.subplots(figsize=(7, 4.5))
w = 0.8 / len(ALGOS)
for k, a in enumerate(ALGOS):
    s = summ[summ["algorithm"] == a].set_index("n")
    pct = [100.0 * s.loc[n, "ok"] / s.loc[n, "instances"] if n in s.index else 0 for n in ns]
    ax.bar([i + k * w for i in range(len(ns))], pct, width=w, color=COLOR[a], label=LABEL[a])
ax.set_xticks([i + w for i in range(len(ns))])
ax.set_xticklabels([str(n) for n in ns])
ax.set_xlabel("Number of items $n$")
ax.set_ylabel("Instances solved within the limits (%)")
ax.set_ylim(0, 105)
ax.set_title("Exhaustive search: share of instances solved")
ax.legend(fontsize=8)
save(fig, "exh_solved_vs_n")

# ------------------------------------------ time by family (largest common n)
common = [n for n in ns if all(((summ["n"] == n) & (summ["algorithm"] == a) & (summ["ok"] == summ["instances"])).any() for a in ALGOS)]
if common:
    n0 = max(common)
    g = ok[ok["n"] == n0].groupby(["family", "algorithm"])["time_ms"].mean().unstack("algorithm")[ALGOS]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    g.plot(kind="bar", ax=ax, color=[COLOR[a] for a in ALGOS], width=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("Instance family")
    ax.set_ylabel("Mean execution time (ms)")
    ax.set_title(f"Exhaustive search: time per family, n = {n0}")
    ax.legend([LABEL[a] for a in ALGOS], fontsize=8)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    save(fig, "exh_time_by_family")
else:
    print("No size where all 3 algorithms solve every instance: family figure skipped.")

print("\nDone. Figures in 'figures/', tables in 'tables/'.")
