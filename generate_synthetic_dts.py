import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# Train the final model on ALL labeled data
train_df = pd.read_csv("dts_model_ready.csv")
train_df["Vp_kms"] = 304.8 / train_df["DTC"]
train_df["Vs_true_kms"] = 304.8 / train_df["DTS"]

final_model = LinearRegression().fit(train_df[["Vp_kms"]], train_df["Vs_true_kms"])
print(f"Final recalibrated coefficients: slope={final_model.coef_[0]:.4f}, intercept={final_model.intercept_:.4f}")
print(f"(For reference -- Castagna's original published coefficients: slope=0.862, intercept=-1.172)")

# Apply to the 8 deployment wells
deploy_df = pd.read_csv("dts_deployment_wells.csv")
deploy_df["Vp_kms"] = 304.8 / deploy_df["DTC"]

valid_deploy = deploy_df.dropna(subset=["Vp_kms"]).copy()
print(f"\nDeployment rows with usable DTC: {len(valid_deploy)} of {len(deploy_df)}")

vs_pred = final_model.predict(valid_deploy[["Vp_kms"]])
valid_deploy["DTS_synthetic"] = 304.8 / vs_pred

print("\nSynthetic DTS generated per deployment well:")
print(valid_deploy.groupby("WELL")["DTS_synthetic"].agg(["count", "mean", "min", "max"]))

valid_deploy.to_csv("deployment_wells_with_synthetic_dts.csv", index=False)
print("\nSaved deployment_wells_with_synthetic_dts.csv")

# Plot one example well's synthetic log against depth, alongside DTC for context
example_well = valid_deploy["WELL"].unique()[0]
example = valid_deploy[valid_deploy["WELL"] == example_well].sort_values("DEPTH_MD")

fig, ax = plt.subplots(figsize=(6, 9))
ax.plot(example["DTC"], example["DEPTH_MD"], label="DTC (measured)", color="#3b7ac9", linewidth=0.8)
ax.plot(example["DTS_synthetic"], example["DEPTH_MD"], label="DTS (synthetic)", color="#c93b3b", linewidth=0.8)
ax.invert_yaxis()
ax.set_xlabel("Slowness (us/ft)")
ax.set_ylabel("Depth MD (m)")
ax.set_title(f"{example_well}: Measured DTC and Synthetic DTS")
ax.legend()
plt.tight_layout()
plt.savefig("example_synthetic_log.png", dpi=150)
print(f"\nSaved example_synthetic_log.png for well {example_well}")