import io
import os
import pandas as pd
import matplotlib.pyplot as plt


def load_safe_csv(path):
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        lines = f.readlines()

    # Drop trailing lines until quotes are balanced (handles truncated EOF mid-string)
    dropped = 0
    while lines and "".join(lines).count('"') % 2 != 0:
        lines.pop()
        dropped += 1

    if dropped > 0:
        print(f"[Warning] Dropped {dropped} incomplete trailing line(s) in {os.path.basename(path)}")

    return pd.read_csv(io.StringIO("".join(lines)))


script_dir = os.path.dirname(os.path.abspath(__file__))
td_path = os.path.join(script_dir, "results_task2a_topdown_dp.csv")
bu_path = os.path.join(script_dir, "results_task2b_bottomup_dp.csv")

if not os.path.exists(td_path) or not os.path.exists(bu_path):
    raise FileNotFoundError(
         "Make sure both 'results_task2a_topdown_dp.csv' and "
        "'results_task2b_bottomup_dp.csv' are in the same folder as this script."
    )

df_td = load_safe_csv(td_path)
df_bu = load_safe_csv(bu_path)

for df in (df_td, df_bu):
    df["time_ms_num"] = pd.to_numeric(df["time_ms"], errors="coerce")
    df["profit_num"] = pd.to_numeric(df["max_profit"], errors="coerce")
    df["is_timeout"] = df["time_ms"].astype(str).str.strip() == "TIMEOUT"
    df["is_skipped"] = pd.to_numeric(df["skipped_mem_cap"], errors="coerce").fillna(0) == 1
    df["solved"] = df["time_ms_num"].notna() & (~df["is_skipped"])

merged = pd.merge(
    df_td,
    df_bu,
    on=["folder", "instance_id", "family", "n", "capacity"],
    suffixes=("_td", "_bu"),
)

both = merged[merged["solved_td"] & merged["solved_bu"]].copy()
both["state_space"] = both["n"] * both["capacity"]
both["same_profit"] = both["profit_num_td"] == both["profit_num_bu"]
both["same_items"] = (
    both["selected_items_td"].fillna("").astype(str).str.strip()
    == both["selected_items_bu"].fillna("").astype(str).str.strip()
)
both["faster"] = both.apply(
    lambda r: "Top-Down" if r["time_ms_num_td"] < r["time_ms_num_bu"]
    else ("Bottom-Up" if r["time_ms_num_bu"] < r["time_ms_num_td"] else "Tie"),
    axis=1,
)

print("=== TOP-DOWN vs. BOTTOM-UP DP SUMMARY ===")
print(f"Total instances compared      : {len(merged)}")
print(f"Solved by Top-Down DP         : {merged['solved_td'].sum()}")
print(f"Solved by Bottom-Up DP        : {merged['solved_bu'].sum()}")
print(f"Solved by BOTH DP versions    : {len(both)}")
print(f"Top-Down TIMEOUTs             : {merged['is_timeout_td'].sum()}")
print(f"Bottom-Up TIMEOUTs            : {merged['is_timeout_bu'].sum()}")
print(f"Skipped (MAX_TABLE_CELLS)     : {merged['is_skipped_td'].sum()}")
print(f"Matching optimal max_profit   : {both['same_profit'].sum()} / {len(both)}")
print(f"Matching selected_items list  : {both['same_items'].sum()} / {len(both)}")
print("\nFaster count on mutually solved instances:")
print(both["faster"].value_counts().to_string())

by_n = both.groupby("n", as_index=False).agg(
    instances=("instance_id", "count"),
    top_down_ms=("time_ms_num_td", "mean"),
    bottom_up_ms=("time_ms_num_bu", "mean"),
)
print("\nMean Execution Time (ms) by n:")
print(by_n.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

axes[0].plot(
    by_n["n"], by_n["top_down_ms"],
    marker="o", linewidth=2, label="Top-Down DP (Recursive Memoization)"
)
axes[0].plot(
    by_n["n"], by_n["bottom_up_ms"],
    marker="s", linewidth=2, label="Bottom-Up DP (Iterative Tabulation)"
)
axes[0].set_title("Top-Down vs. Bottom-Up DP: Mean Time vs. n")
axes[0].set_xlabel("Number of Items (n)")
axes[0].set_ylabel("Mean Execution Time (ms)")
axes[0].set_yscale("log")
axes[0].grid(True, which="both", linestyle="--", alpha=0.4)
axes[0].legend()

valid_ss = both[both["state_space"] > 0]
axes[1].scatter(
    valid_ss["state_space"], valid_ss["time_ms_num_td"],
    alpha=0.65, s=26, label="Top-Down DP (Recursive)"
)
axes[1].scatter(
    valid_ss["state_space"], valid_ss["time_ms_num_bu"],
    alpha=0.65, s=26, marker="s", label="Bottom-Up DP (Iterative)"
)
axes[1].set_title("Top-Down vs. Bottom-Up DP: Time vs. Table Size (n × W)")
axes[1].set_xlabel("DP Table Size (n × capacity)")
axes[1].set_ylabel("Execution Time (ms)")
axes[1].set_xscale("log")
axes[1].set_yscale("log")
axes[1].grid(True, which="both", linestyle="--", alpha=0.4)
axes[1].legend()

plt.tight_layout()
out_img = os.path.join(script_dir, "dp_comparison.png")
plt.savefig(out_img, dpi=300)
print(f"\nSaved graph -> {out_img}")