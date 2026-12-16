import csv
import io
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_csv_safe(filepath: str) -> pd.DataFrame:
    """Charge un CSV en ignorant une éventuelle dernière ligne incomplète."""
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    if lines and lines[-1].count('"') % 2 != 0:
        lines = lines[:-1]

    reader = csv.reader(io.StringIO("".join(lines)))
    rows = list(reader)
    if not rows:
        return pd.DataFrame()

    header = rows[0]
    valid_rows = [r for r in rows[1:] if len(r) == len(header)]
    return pd.DataFrame(valid_rows, columns=header)


def plot_exhaustive_search(
    rec_path: str = "results_dfs_recursive.csv",
    iter_path: str = "results_dfs_iterative.csv",
    bfs_path: str = "results_task1b_bfs.csv",
    out_file: str = "graph_exhaustive_search.png",
) -> None:
    df_rec = load_csv_safe(rec_path)
    df_iter = load_csv_safe(iter_path)
    df_bfs = load_csv_safe(bfs_path)

    df_rec["n"] = pd.to_numeric(df_rec["n"], errors="coerce")
    df_rec["time_ms"] = pd.to_numeric(df_rec["avg_ms"], errors="coerce")

    df_iter["n"] = pd.to_numeric(df_iter["n"], errors="coerce")
    df_iter["time_ms"] = pd.to_numeric(df_iter["avg_ms"], errors="coerce")

    df_bfs["n"] = pd.to_numeric(df_bfs["n"], errors="coerce")
    df_bfs["time_ms"] = pd.to_numeric(df_bfs["time_ms"], errors="coerce")

    rec_means = df_rec.dropna(subset=["n", "time_ms"]).groupby("n")["time_ms"].mean()
    iter_means = df_iter.dropna(subset=["n", "time_ms"]).groupby("n")["time_ms"].mean()
    bfs_means = df_bfs.dropna(subset=["n", "time_ms"]).groupby("n")["time_ms"].mean()

    plt.figure(figsize=(9, 5.5))

    plt.plot(
        rec_means.index,
        np.maximum(rec_means.values, 1e-3),
        marker="o",
        linewidth=2,
        label="Recursive DFS (mean ms)",
    )
    plt.plot(
        iter_means.index,
        np.maximum(iter_means.values, 1e-3),
        marker="s",
        linewidth=2,
        label="Iterative DFS (mean ms)",
    )
    plt.plot(
        bfs_means.index,
        np.maximum(bfs_means.values, 1e-3),
        marker="^",
        linewidth=2,
        label="BFS (mean ms)",
    )

    plt.yscale("log")
    plt.xlabel("Number of items (n)")
    plt.ylabel("Mean Execution Time (ms, log scale)")
    plt.title("Exhaustive Search Execution Time Comparison (0/1 Knapsack)")
    plt.grid(True, which="both", linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"Graphique sauvegardé : {out_file}")


if __name__ == "__main__":
    plot_exhaustive_search()