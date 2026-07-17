import pandas as pd

df = pd.read_csv("castagna_baseline_results.csv")
df["washout"] = df["CALI"] - df["BS"]

print("Washout (CALI minus BS, inches) by well -- large positive values indicate hole enlargement:")
washout_summary = df.groupby("WELL")["washout"].agg(["mean", "median", lambda x: (x > 2).mean() * 100])
washout_summary.columns = ["mean_washout", "median_washout", "pct_rows_washout_gt_2in"]
print(washout_summary.sort_values("pct_rows_washout_gt_2in", ascending=False))