import io
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def load_safe_csv(path):
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        lines = f.readlines()

    # Drop trailing lines if an interrupted write left an unclosed quote
    dropped = 0
    while lines and "".join(lines).count('"') % 2 != 0:
        lines.pop()
        dropped += 1

    if dropped > 0:
        print(f"[Warning] Dropped {dropped} incomplete trailing line(s) in {os.path.basename(path)}")

    return pd.read_csv(io.StringIO("".join(lines)))


script_dir = os.path.dirname(os.path.abspath(__file__))

# Expected CSV filenames and their time / profit column names
ALGORITHMS = {
    "DFS Recursive": ("results_dfs_recursive.csv", "avg_ms", "best_val"),
    "DFS Iterative": ("results_dfs_iterative.csv", "avg_ms", "best_val"),
    "BFS": ("results_task1b_bfs.csv", "time_ms", "max_profit"),
    "Top-Down DP": ("results_task2a_topdown_dp.csv", "time_ms", "max_profit"),
    "Bottom-Up DP": ("results_task2b_bottomup_dp.csv", "time_ms", "max_profit"),
}

dfs = {}
for label, (fname, tcol, pcol) in ALGORITHMS.items():
    fpath = os.path.join(script_dir, fname)
    if not os.path.exists(fpath):
        print(f"[Notice] '{fname}' not found in folder — skipping {label}.")
        continue

    df = load_safe_csv(fpath)
    df["time_ms_num"] = pd.to_numeric(df[tcol], errors="coerce")
    df["profit_num"] = pd.to_numeric(df[pcol], errors="coerce")
    df["is_timeout"] = df[tcol].astype(str).str.strip() == "TIMEOUT"

    if "capped" in df.columns:
        df["is_capped"] = pd.to_numeric(df["capped"], errors="coerce").fillna(0) == 1
    elif "skipped_mem_cap" in df.columns:
        df["is_capped"] = pd.to_numeric(df["skipped_mem_cap"], errors="coerce").fillna(0) == 1
    else:
        df["is_capped"] = False

    df["solved"] = df["time_ms_num"].notna() & (~df["is_capped"])

    # Estimate peak RAM in MB from data structures used in C++
    if "DFS" in label:
        df["est_ram_mb"] = (df["n"] * 64) / (1024 ** 2)  # O(n) stack
    elif label == "BFS":
        if "nodes_generated" in df.columns:
            nodes = pd.to_numeric(df["nodes_generated"], errors="coerce")
            df["est_ram_mb"] = (nodes * 32) / (1024 ** 2)  # ~32 B per BfsNode
        else:
            df["est_ram_mb"] = np.nan
    elif label == "Top-Down DP":
        cells = (df["n"] + 1) * (df["capacity"] + 1)
        df["est_ram_mb"] = np.where(df["is_capped"], np.nan, (cells * 9) / (1024 ** 2))
    elif label == "Bottom-Up DP":
        cells = (df["n"] + 1) * (df["capacity"] + 1)
        df["est_ram_mb"] = np.where(df["is_capped"], np.nan, (cells * 8) / (1024 ** 2))

    dfs[label] = df

if not dfs:
    raise FileNotFoundError("No result CSV files found in the script directory.")

# ---------------------------------------------------------------------------
# 1. Summary Table & Cross-Algorithm Correctness Check
# ---------------------------------------------------------------------------
print("\n=== PART 3: EXHAUSTIVE SEARCH vs. DYNAMIC PROGRAMMING SUMMARY ===")
rows = []
for label, df in dfs.items():
    solved_df = df[df["solved"]]
    rows.append({
        "Algorithm": label,
        "Total": len(df),
        "Solved": int(df["solved"].sum()),
        "TIMEOUT (5s)": int(df["is_timeout"].sum()),
        "Mem/Node Cap": int(df["is_capped"].sum()),
        "Max n Solved": int(solved_df["n"].max()) if not solved_df.empty else 0,
        "Mean Time (ms)": round(solved_df["time_ms_num"].mean(), 3),
        "Max Est. RAM (MB)": round(df["est_ram_mb"].max(), 2),
    })

print(pd.DataFrame(rows).to_string(index=False))

# Check optimal profit consistency on mutually solved instances
names = list(dfs.keys())
merged_all = dfs[names[0]][["instance_id", "n", "capacity", "profit_num", "solved"]].rename(
    columns={"profit_num": f"p_{names[0]}", "solved": f"s_{names[0]}"}
)
for label in names[1:]:
    sub = dfs[label][["instance_id", "profit_num", "solved"]].rename(
        columns={"profit_num": f"p_{label}", "solved": f"s_{label}"}
    )
    merged_all = pd.merge(merged_all, sub, on="instance_id", how="inner")

mismatches = 0
pairs_checked = 0
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        a, b = names[i], names[j]
        both = merged_all[merged_all[f"s_{a}"] & merged_all[f"s_{b}"]]
        pairs_checked += len(both)
        mismatches += int((both[f"p_{a}"] != both[f"p_{b}"]).sum())

print(f"\nCorrectness Check: {pairs_checked} pairwise solved comparisons -> {mismatches} profit mismatches.")

# ---------------------------------------------------------------------------
# 2. Graph 1: Execution Time Scaling (Exhaustive Search vs. DP)
# ---------------------------------------------------------------------------
STYLES = {
    "DFS Recursive": ("^", "--", "#d62728"),
    "DFS Iterative": ("v", "--", "#ff7f0e"),
    "BFS": ("D", "-.", "#9467bd"),
    "Top-Down DP": ("o", "-", "#1f77b4"),
    "Bottom-Up DP": ("s", "-", "#2ca02c"),
}

plt.figure(figsize=(10, 5.8))
for label, df in dfs.items():
    solved_df = df[df["solved"]]
    if solved_df.empty:
        continue
    grp = solved_df.groupby("n", as_index=False)["time_ms_num"].mean()
    marker, ls, color = STYLES.get(label, ("o", "-", None))
    plt.plot(
        grp["n"], grp["time_ms_num"],
        marker=marker, linestyle=ls, color=color, linewidth=2.2, markersize=6,
        label=label
    )

plt.axhline(5000.0, color="black", linestyle=":", linewidth=1.4, label="Timeout Threshold (5000 ms)")
plt.title("Exhaustive Search vs. Dynamic Programming: Mean Execution Time vs. n")
plt.xlabel("Number of Items (n)")
plt.ylabel("Mean Execution Time (ms) [Log Scale]")
plt.yscale("log")
plt.grid(True, which="both", linestyle="--", alpha=0.4)
plt.legend()
plt.tight_layout()

out_runtime = os.path.join(script_dir, "exhaustive_vs_dp_runtime.png")
plt.savefig(out_runtime, dpi=300)
print(f"Saved -> {out_runtime}")

# ---------------------------------------------------------------------------
# 3. Graph 2: Memory Consumption & Maximum Problem Size Solvability
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))

# Left: Estimated Peak Memory vs. n
for label, df in dfs.items():
    mem_grp = df.dropna(subset=["est_ram_mb"]).groupby("n", as_index=False)["est_ram_mb"].mean()
    if mem_grp.empty:
        continue
    marker, ls, color = STYLES.get(label, ("o", "-", None))
    axes[0].plot(
        mem_grp["n"], mem_grp["est_ram_mb"],
        marker=marker, linestyle=ls, color=color, linewidth=2, label=label
    )

axes[0].set_title("Estimated Peak Memory Consumption vs. n")
axes[0].set_xlabel("Number of Items (n)")
axes[0].set_ylabel("Estimated Peak RAM (MB) [Log Scale]")
axes[0].set_yscale("log")
axes[0].grid(True, which="both", linestyle="--", alpha=0.4)
axes[0].legend()

# Right: Percentage of Instances Solved Within Time & Memory Limits
for label, df in dfs.items():
    rate_grp = df.groupby("n", as_index=False)["solved"].mean()
    rate_grp["pct"] = rate_grp["solved"] * 100.0
    marker, ls, color = STYLES.get(label, ("o", "-", None))
    axes[1].plot(
        rate_grp["n"], rate_grp["pct"],
        marker=marker, linestyle=ls, color=color, linewidth=2, label=label
    )

axes[1].set_title("Solve Rate Within Limits (5s Timeout & RAM Cap) vs. n")
axes[1].set_xlabel("Number of Items (n)")
axes[1].set_ylabel("Instances Solved (%)")
axes[1].set_ylim(-5, 105)
axes[1].grid(True, linestyle="--", alpha=0.4)
axes[1].legend()

plt.tight_layout()
out_mem = os.path.join(script_dir, "exhaustive_vs_dp_memory_and_solvability.png")
plt.savefig(out_mem, dpi=300)
print(f"Saved -> {out_mem}")