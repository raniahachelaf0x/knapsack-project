"""
analysis_dp.py : tables and figures for the DYNAMIC PROGRAMMING part
(Top-Down vs Bottom-Up) and for the EXHAUSTIVE SEARCH vs DP comparison.

Usage (from the project folder):
    python scripts/analysis_dp.py                 # reads results/dp_n*.csv (+ results/exh_n*.csv if present)
    python scripts/analysis_dp.py results 100     # same, family figures drawn for n = 100

Outputs (tables/ and figures/):
    tables/dp_summary.csv/.tex       tables/dp_ratio.csv/.tex
    tables/exh_vs_dp.csv/.tex        tables/max_size.tex
    figures/dp_time_vs_n         Top-Down vs Bottom-Up, time
    figures/dp_memory_vs_n       estimated memory
    figures/dp_status_vs_n       solved / timeout / memout per size
    figures/dp_ratio_vs_n        Top-Down time / Bottom-Up time
    figures/dp_time_by_family    time per family (one size)
    figures/dp_capacity_effect   time and memory versus n*W, and time versus W for one size
    figures/exh_vs_dp_time       exhaustive search vs DP on the instances ALL algorithms solved

Rules (same as the exhaustive analysis): the time of an algorithm is the mean over the
repetitions of each instance, then the mean over the SOLVED instances (status ok).
Timeouts and memouts are counted and marked, never estimated.
"""
import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RES = sys.argv[1] if len(sys.argv) > 1 else "results"
N_FAMILY = int(sys.argv[2]) if len(sys.argv) > 2 else None
FIG, TAB = "figures", "tables"
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

DP = ["dp_bottom_up", "dp_top_down"]
EXH = ["dfs_recursive", "dfs_iterative", "bfs"]
LABEL = {
    "dp_bottom_up": "DP Bottom-Up", "dp_top_down": "DP Top-Down",
    "dfs_recursive": "Recursive DFS", "dfs_iterative": "Iterative DFS", "bfs": "BFS",
}
COLOR = {
    "dp_bottom_up": "tab:red", "dp_top_down": "tab:purple",
    "dfs_recursive": "tab:blue", "dfs_iterative": "tab:orange", "bfs": "tab:green",
}
MARK = {"dp_bottom_up": "o", "dp_top_down": "s", "dfs_recursive": "^", "dfs_iterative": "v", "bfs": "D"}


# ----------------------------------------------------------------- load data
def load(prefix, algos):
    files = sorted(glob.glob(os.path.join(RES, f"{prefix}_n*.csv")))
    if not files:
        return None
    d = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    return d[d["algorithm"].isin(algos)].copy()


def status_of(s):
    bad = [x for x in s if x != "ok"]
    return bad[0] if bad else "ok"


def per_instance(d):
    return (
        d.groupby(["algorithm", "n", "family", "instance_id"])
        .agg(capacity=("capacity", "first"), status=("status", status_of),
             time_ms=("time_ms", "mean"), memory_kb=("memory_kb", "mean"))
        .reset_index()
    )


dp_raw = load("dp", DP)
if dp_raw is None:
    sys.exit(f"No file dp_n*.csv found in '{RES}'.")
exh_raw = load("exh", EXH)
dp = per_instance(dp_raw)
exh = per_instance(exh_raw) if exh_raw is not None else None
allinst = pd.concat([dp] + ([exh] if exh is not None else []), ignore_index=True)
print(f"DP rows: {len(dp_raw)} | sizes: {sorted(dp['n'].unique())}")


def summarize(inst, algos):
    rows = []
    for (a, n), g in inst.groupby(["algorithm", "n"]):
        ok = g[g["status"] == "ok"]
        rows.append({
            "n": n, "algorithm": a, "instances": len(g), "ok": len(ok),
            "timeout": int((g["status"] == "timeout").sum()), "memout": int((g["status"] == "memout").sum()),
            "mean_time_ms": ok["time_ms"].mean() if len(ok) else np.nan,
            "std_time_ms": ok["time_ms"].std() if len(ok) > 1 else np.nan,
            "mean_memory_kb": ok["memory_kb"].mean() if len(ok) else np.nan,
        })
    s = pd.DataFrame(rows)
    s["algorithm"] = pd.Categorical(s["algorithm"], algos, ordered=True)
    return s.sort_values(["n", "algorithm"]).reset_index(drop=True)


summ = summarize(dp, DP)
summ.to_csv(os.path.join(TAB, "dp_summary.csv"), index=False)
print(summ.to_string(index=False))


# ------------------------------------------------------------------ latex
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


write_tex(
    os.path.join(TAB, "dp_summary.tex"),
    ["$n$", "Algorithm", "Solved", "Timeout", "Memout", "Mean time (ms)", "Mean memory (KB)"],
    [[int(r.n), LABEL[r.algorithm], f"{r.ok}/{r.instances}", r.timeout, r.memout,
      fmt(r.mean_time_ms), fmt(r.mean_memory_kb)] for r in summ.itertuples()],
    "Dynamic programming results per instance size (means over the solved instances only).",
    "tab:dp-summary", "rlrrrrr",
)

# ---------------------------------------------------- figure: time vs n
def line_plot(ax, s, algo, col, status_col, status_name, status_label):
    s_ok = s[(s["algorithm"] == algo) & (s["ok"] > 0)]
    ax.plot(s_ok["n"], s_ok[col], "-", color=COLOR[algo], lw=1.5)
    full = s_ok[s_ok["ok"] == s_ok["instances"]]
    part = s_ok[s_ok["ok"] < s_ok["instances"]]
    ax.scatter(full["n"], full[col], marker=MARK[algo], color=COLOR[algo], s=45, label=LABEL[algo], zorder=3)
    if len(part):
        ax.scatter(part["n"], part[col], marker=MARK[algo], facecolors="white", edgecolors=COLOR[algo],
                   s=60, zorder=3, label=f"{LABEL[algo]}: only part of the instances solved")


fig, ax = plt.subplots(figsize=(7.2, 4.6))
for a in DP:
    line_plot(ax, summ, a, "mean_time_ms", None, None, None)
    to = dp[(dp["algorithm"] == a) & (dp["status"] == "timeout")].groupby("n")["time_ms"].mean()
    if len(to):
        ax.scatter(to.index, to.values, marker="x", s=80, color=COLOR[a], label=f"{LABEL[a]}: timeout (stopped at the limit)")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Number of items $n$")
ax.set_ylabel("Mean execution time (ms)")
ax.set_title("Dynamic programming: execution time vs problem size")
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=7)
save(fig, "dp_time_vs_n")

# ---------------------------------------------------- figure: memory vs n
fig, ax = plt.subplots(figsize=(7.2, 4.6))
for a in DP:
    line_plot(ax, summ, a, "mean_memory_kb", None, None, None)
    mo = dp[(dp["algorithm"] == a) & (dp["status"] == "memout")].groupby("n")["memory_kb"].mean()
    if len(mo):
        ax.scatter(mo.index, mo.values, marker="x", s=80, color=COLOR[a], label=f"{LABEL[a]}: memory limit exceeded")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Number of items $n$")
ax.set_ylabel("Estimated memory of the main structures (KB)")
ax.set_title("Dynamic programming: memory vs problem size")
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=7)
save(fig, "dp_memory_vs_n")

# ---------------------------------------------------- figure: status per size (stacked)
ns = sorted(dp["n"].unique())
fig, ax = plt.subplots(figsize=(8, 4.6))
w = 0.38
for k, a in enumerate(DP):
    s = summ[summ["algorithm"] == a].set_index("n")
    xs = np.arange(len(ns)) + (k - 0.5) * w
    ok = np.array([100.0 * s.loc[n, "ok"] / s.loc[n, "instances"] if n in s.index else 0 for n in ns])
    to = np.array([100.0 * s.loc[n, "timeout"] / s.loc[n, "instances"] if n in s.index else 0 for n in ns])
    mo = np.array([100.0 * s.loc[n, "memout"] / s.loc[n, "instances"] if n in s.index else 0 for n in ns])
    ax.bar(xs, ok, w, color="tab:green", edgecolor="black", linewidth=0.4, label="solved" if k == 0 else None)
    ax.bar(xs, to, w, bottom=ok, color="tab:orange", edgecolor="black", linewidth=0.4, label="timeout" if k == 0 else None)
    ax.bar(xs, mo, w, bottom=ok + to, color="tab:red", edgecolor="black", linewidth=0.4, label="memout" if k == 0 else None)
    for x in xs:
        ax.text(x, -7, "BU" if k == 0 else "TD", ha="center", fontsize=6)
ax.set_xticks(np.arange(len(ns)))
ax.set_xticklabels([str(n) for n in ns], fontsize=8)
ax.tick_params(axis="x", pad=12)
ax.set_xlabel("Number of items $n$   (BU = Bottom-Up, TD = Top-Down)")
ax.set_ylabel("Instances (%)")
ax.set_ylim(0, 105)
ax.set_title("Dynamic programming: outcome of the runs")
ax.legend(fontsize=8)
save(fig, "dp_status_vs_n")

# ---------------------------------------------------- Top-Down vs Bottom-Up on common solved instances
bu = dp[(dp["algorithm"] == "dp_bottom_up") & (dp["status"] == "ok")][["n", "instance_id", "family", "capacity", "time_ms", "memory_kb"]]
td = dp[(dp["algorithm"] == "dp_top_down") & (dp["status"] == "ok")][["n", "instance_id", "time_ms", "memory_kb"]]
both = bu.merge(td, on=["n", "instance_id"], suffixes=("_bu", "_td"))
ratio_rows = []
if len(both):
    both["ratio"] = both["time_ms_td"] / both["time_ms_bu"]
    for n, g in both.groupby("n"):
        ratio_rows.append({
            "n": n, "common": len(g),
            "mean_bu": g["time_ms_bu"].mean(), "mean_td": g["time_ms_td"].mean(),
            "median_ratio": g["ratio"].median(), "pct_bu_faster": 100.0 * (g["ratio"] > 1).mean(),
        })
rt = pd.DataFrame(ratio_rows)
if len(rt):
    rt.to_csv(os.path.join(TAB, "dp_ratio.csv"), index=False)
    print(rt.to_string(index=False))
    write_tex(
        os.path.join(TAB, "dp_ratio.tex"),
        ["$n$", "Common instances", "Mean Bottom-Up (ms)", "Mean Top-Down (ms)", "Median ratio TD/BU", "Bottom-Up faster (\\%)"],
        [[int(r.n), int(r.common), fmt(r.mean_bu), fmt(r.mean_td), fmt(r.median_ratio), f"{r.pct_bu_faster:.1f}"] for r in rt.itertuples()],
        "Top-Down versus Bottom-Up on the instances solved by both (ratio = Top-Down time / Bottom-Up time).",
        "tab:dp-ratio", "rrrrrr",
    )
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.plot(rt["n"], rt["median_ratio"], "o-", color="tab:purple", label="median of TD / BU")
    ax.axhline(1.0, color="gray", ls="--", lw=1, label="equal speed")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of items $n$")
    ax.set_ylabel("Time ratio  Top-Down / Bottom-Up")
    ax.set_title("Top-Down vs Bottom-Up (above the dashed line: Bottom-Up is faster)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    save(fig, "dp_ratio_vs_n")

# ---------------------------------------------------- time by family at one size
okp = dp[dp["status"] == "ok"]
common_n = [n for n in ns if all(((summ["n"] == n) & (summ["algorithm"] == a) & (summ["ok"] == summ["instances"])).any() for a in DP)]
n_fam = N_FAMILY if N_FAMILY in ns else (max(common_n) if common_n else None)
if n_fam is not None:
    g = okp[okp["n"] == n_fam].groupby(["family", "algorithm"])["time_ms"].mean().unstack("algorithm")
    g = g[[a for a in DP if a in g.columns]]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    g.plot(kind="bar", ax=ax, color=[COLOR[a] for a in g.columns], width=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("Instance family")
    ax.set_ylabel("Mean execution time (ms)")
    ax.set_title(f"Dynamic programming: time per family, n = {n_fam}")
    ax.legend([LABEL[a] for a in g.columns], fontsize=8)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    save(fig, "dp_time_by_family")

# ---------------------------------------------------- effect of the capacity
okd = dp[dp["status"] == "ok"].copy()
okd["nW"] = okd["n"] * (okd["capacity"] + 1)
if len(okd):
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.4))
    for a in DP:
        g = okd[okd["algorithm"] == a]
        axs[0].scatter(g["nW"], g["time_ms"], s=6, alpha=0.35, color=COLOR[a], label=LABEL[a])
        axs[1].scatter(g["nW"], g["memory_kb"], s=6, alpha=0.35, color=COLOR[a], label=LABEL[a])
    for ax, yl, ttl in ((axs[0], "Execution time (ms)", "Time vs n·(W+1)"), (axs[1], "Estimated memory (KB)", "Memory vs n·(W+1)")):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("n · (W + 1)   (number of DP cells)")
        ax.set_ylabel(yl)
        ax.set_title(ttl)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8, markerscale=3)
    if n_fam is not None:
        g0 = okd[okd["n"] == n_fam]
        fams = sorted(g0["family"].unique())
        cmap = plt.get_cmap("tab10")
        for i, f in enumerate(fams):
            gf = g0[(g0["family"] == f) & (g0["algorithm"] == "dp_bottom_up")]
            axs[2].scatter(gf["capacity"], gf["time_ms"], s=10, color=cmap(i), label=f)
        axs[2].set_xscale("log")
        axs[2].set_yscale("log")
        axs[2].set_xlabel("Capacity W")
        axs[2].set_ylabel("Bottom-Up time (ms)")
        axs[2].set_title(f"Time vs capacity, n = {n_fam}")
        axs[2].grid(True, which="both", alpha=0.3)
        axs[2].legend(fontsize=6, ncol=2)
    save(fig, "dp_capacity_effect")
    # correlation between log(time) and log(n*W) : a slope close to 1 = proportional to n*W
    for a in DP:
        g = okd[(okd["algorithm"] == a) & (okd["time_ms"] > 0)]
        if len(g) > 10:
            slope = np.polyfit(np.log(g["nW"]), np.log(g["time_ms"]), 1)[0]
            print(f"log-log slope of time vs n*(W+1) for {LABEL[a]}: {slope:.2f}  (1.0 = proportional)")

# ---------------------------------------------------- exhaustive vs DP on common instances
if exh is not None:
    five = pd.concat([dp, exh], ignore_index=True)
    okf = five[five["status"] == "ok"]
    rows, curves = [], {a: [] for a in EXH + DP}
    for n in sorted(set(dp["n"]) & set(exh["n"])):
        g = okf[okf["n"] == n]
        have = g.groupby("instance_id")["algorithm"].nunique()
        common = have[have == len(EXH) + len(DP)].index
        if len(common) == 0:
            continue
        gc = g[g["instance_id"].isin(common)]
        means = gc.groupby("algorithm")["time_ms"].mean()
        row = {"n": n, "common": len(common)}
        for a in EXH + DP:
            row[a] = means.get(a, np.nan)
            curves[a].append((n, row[a]))
        rows.append(row)
    ev = pd.DataFrame(rows)
    if len(ev):
        ev.to_csv(os.path.join(TAB, "exh_vs_dp.csv"), index=False)
        print(ev.to_string(index=False))
        write_tex(
            os.path.join(TAB, "exh_vs_dp.tex"),
            ["$n$", "Common instances"] + [LABEL[a] + " (ms)" for a in EXH + DP],
            [[int(r["n"]), int(r["common"])] + [fmt(r[a]) for a in EXH + DP] for _, r in ev.iterrows()],
            "Mean execution time on the instances solved by ALL five algorithms.",
            "tab:exh-vs-dp", "rr" + "r" * (len(EXH) + len(DP)),
        )
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        for a in EXH + DP:
            xs, ys = zip(*curves[a])
            ax.plot(xs, ys, marker=MARK[a], color=COLOR[a], label=LABEL[a], ls="-" if a in DP else "--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Number of items $n$")
        ax.set_ylabel("Mean execution time (ms)")
        ax.set_title("Exhaustive search vs dynamic programming\n(instances solved by all algorithms)")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
        save(fig, "exh_vs_dp_time")
    else:
        print("No instance is solved by all five algorithms: exh_vs_dp figure skipped.")

# ---------------------------------------------------- largest size handled per algorithm
rows = []
sall = summarize(allinst, EXH + DP)
for a in EXH + DP:
    s = sall[sall["algorithm"] == a]
    if s.empty:
        continue
    full = s[s["ok"] == s["instances"]]["n"]
    some = s[s["ok"] > 0]["n"]
    rows.append([LABEL[a], int(full.max()) if len(full) else "--", int(some.max()) if len(some) else "--"])
write_tex(
    os.path.join(TAB, "max_size.tex"),
    ["Algorithm", "Largest $n$, all instances solved", "Largest $n$, at least one instance solved"],
    rows,
    "Largest instance size handled by each algorithm within the time and memory limits (among the sizes tested).",
    "tab:max-size", "lrr",
)
print("\nLargest n:", rows)
print("\nDone. Figures in 'figures/', tables in 'tables/'.")
