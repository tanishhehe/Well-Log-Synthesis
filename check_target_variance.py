import pandas as pd

df = pd.read_csv("castagna_baseline_results.csv")

print("True DTS variability per well (checking if low variance explains the bad R2 wells):")
summary = df.groupby("WELL")["DTS"].agg(["std", "min", "max", "mean"])
summary["range"] = summary["max"] - summary["min"]
print(summary.sort_values("std"))