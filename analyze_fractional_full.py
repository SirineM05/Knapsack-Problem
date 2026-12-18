import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 1. Load the three result CSV files
df1 = pd.read_csv("results_task3_fractional_greedy1.csv")  # Strategy 1: Highest Value
df2 = pd.read_csv("results_task3_fractional_greedy2.csv")  # Strategy 2: Lowest Weight
df3 = pd.read_csv("results_task3_fractional_greedy3.csv")  # Strategy 3: Highest Ratio (Optimal)

# Standardize execution time to milliseconds (ms)
for df in [df1, df2, df3]:
    if 'time_us' in df.columns:
        df['time_ms'] = df['time_us'] / 1000.0

# 2. Merge results on instance_id for direct instance-by-instance comparison
m = df3[['instance_id', 'family', 'n', 'capacity', 'max_profit', 'time_ms']].rename(
    columns={'max_profit': 'p3', 'time_ms': 't3'}
)
m = m.merge(
    df1[['instance_id', 'max_profit', 'time_ms']].rename(columns={'max_profit': 'p1', 'time_ms': 't1'}),
    on='instance_id'
)
m = m.merge(
    df2[['instance_id', 'max_profit', 'time_ms']].rename(columns={'max_profit': 'p2', 'time_ms': 't2'}),
    on='instance_id'
)

# Calculate solution quality (% of the optimal profit achieved by Strategy 3)
m['qual_s1'] = (m['p1'] / m['p3']) * 100.0
m['qual_s2'] = (m['p2'] / m['p3']) * 100.0
m['qual_s3'] = 100.0

# Calculate relative optimality gap (%)
m['gap_s1'] = 100.0 - m['qual_s1']
m['gap_s2'] = 100.0 - m['qual_s2']

# 3. Print statistical summary tables for the report
print("=== 1. Overall Summary Across All Instances ===")
print(f"Total instances evaluated: {len(m)}")
print(f"Mean Solution Quality - Strategy 1 (Highest Value): {m['qual_s1'].mean():.2f}% (Mean Gap: {m['gap_s1'].mean():.2f}%)")
print(f"Mean Solution Quality - Strategy 2 (Lowest Weight): {m['qual_s2'].mean():.2f}% (Mean Gap: {m['gap_s2'].mean():.2f}%)")
print(f"Mean Solution Quality - Strategy 3 (Highest Ratio): {m['qual_s3'].mean():.2f}% (Always Optimal)")
print(f"Instances where Strategy 1 matched Optimal: {np.isclose(m['p1'], m['p3']).sum()} / {len(m)}")
print(f"Instances where Strategy 2 matched Optimal: {np.isclose(m['p2'], m['p3']).sum()} / {len(m)}\n")

print("=== 2. Performance by Dataset Family ===")
fam_table = m.groupby('family')[['qual_s1', 'qual_s2', 'qual_s3', 't1', 't2', 't3']].mean()
print(fam_table.round(4).to_string())

print("\n=== 3. Performance by Number of Items (n) ===")
n_table = m.groupby('n')[['qual_s1', 'qual_s2', 'qual_s3', 't1', 't2', 't3']].mean()
print(n_table.round(4).to_string())

# 4. Plot Figure 1: Solution Quality and Execution Time vs. n
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

# Left plot: Solution Quality (% of Optimal) vs. n
ax1.plot(n_table.index, n_table['qual_s3'], marker='^', linewidth=2, color='green', label='Strategy 3: Highest Ratio (Optimal)')
ax1.plot(n_table.index, n_table['qual_s1'], marker='o', linewidth=2, color='tab:blue', label='Strategy 1: Highest Value First')
ax1.plot(n_table.index, n_table['qual_s2'], marker='s', linewidth=2, color='tab:orange', label='Strategy 2: Lowest Weight First')
ax1.set_xscale('log')
ax1.set_xlabel('Number of Items (n) [Log Scale]')
ax1.set_ylabel('Mean Solution Quality (% of Optimal Profit)')
ax1.set_title('Fractional Knapsack: Solution Quality vs. n')
ax1.set_ylim(0, 105)
ax1.grid(True, which="both", ls="--", alpha=0.5)
ax1.legend()

# Right plot: Mean Execution Time vs. n
ax2.plot(n_table.index, n_table['t3'], marker='^', linewidth=2, color='green', label='Strategy 3: Highest Ratio')
ax2.plot(n_table.index, n_table['t1'], marker='o', linewidth=2, color='tab:blue', label='Strategy 1: Highest Value')
ax2.plot(n_table.index, n_table['t2'], marker='s', linewidth=2, color='tab:orange', label='Strategy 2: Lowest Weight')
ax2.set_xscale('log')
ax2.set_yscale('log')
ax2.set_xlabel('Number of Items (n) [Log Scale]')
ax2.set_ylabel('Mean Execution Time (ms) [Log Scale]')
ax2.set_title('Fractional Knapsack: Mean Execution Time vs. n')
ax2.grid(True, which="both", ls="--", alpha=0.5)
ax2.legend()

plt.tight_layout()
plt.savefig("figure_fractional_vs_n.png", dpi=300)
plt.show()

# 5. Plot Figure 2: Solution Quality Across Dataset Families
ax = fam_table[['qual_s1', 'qual_s2', 'qual_s3']].plot(kind='bar', figsize=(10, 5), color=['tab:blue', 'tab:orange', 'green'])
ax.set_ylabel('Mean Solution Quality (% of Optimal)')
ax.set_xlabel('Dataset Correlation Family')
ax.set_title('Solution Quality Across Different Instance Families')
ax.set_ylim(0, 110)
plt.xticks(rotation=15)
plt.grid(axis='y', ls='--', alpha=0.5)
plt.legend(['Strategy 1 (Highest Value)', 'Strategy 2 (Lowest Weight)', 'Strategy 3 (Highest Ratio)'])
plt.tight_layout()
plt.savefig("figure_fractional_by_family.png", dpi=300)
plt.show()
