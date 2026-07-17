import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score

df = pd.read_csv("dts_model_ready.csv")

# convert slowness (us/ft) to velocity (km/s)
df["Vp_kms"] = 304.8 / df["DTC"]
df["Vs_true_kms"] = 304.8 / df["DTS"]

# Castagna's original mudrock-line coefficients
def castagna_vs(vp):
    return 0.862 * vp - 1.172

df["Vs_pred_kms"] = castagna_vs(df["Vp_kms"])

# convert predicted velocity back to slowness, to compare directly against true DTS
df["DTS_pred_castagna"] = 304.8 / df["Vs_pred_kms"]

valid = df[(df["Vs_pred_kms"] > 0) & df["DTS_pred_castagna"].notna()].copy()

print(f"Rows usable for Castagna baseline check: {len(valid)} of {len(df)}")
print(f"\nOverall Castagna baseline performance (all wells pooled):")
mae = mean_absolute_error(valid["DTS"], valid["DTS_pred_castagna"])
r2 = r2_score(valid["DTS"], valid["DTS_pred_castagna"])
print(f"  MAE: {mae:.2f} us/ft")
print(f"  R2: {r2:.4f}")

print(f"\nPer-well Castagna baseline performance:")
for well, group in valid.groupby("WELL"):
    w_mae = mean_absolute_error(group["DTS"], group["DTS_pred_castagna"])
    w_r2 = r2_score(group["DTS"], group["DTS_pred_castagna"])
    print(f"  {well:12} MAE={w_mae:6.2f} us/ft, R2={w_r2:6.3f} (n={len(group)})")

valid.to_csv("castagna_baseline_results.csv", index=False)
print("\nSaved castagna_baseline_results.csv")