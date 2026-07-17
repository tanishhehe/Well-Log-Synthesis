import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

df = pd.read_csv("dts_model_ready.csv")
df["Vp_kms"] = 304.8 / df["DTC"]
df["Vs_true_kms"] = 304.8 / df["DTS"]

# Recalibrate per well, walk-forward isn't needed here (not time-series) --
# but we must never let a well "see itself": fit on the other 12, test on the 1 held out.
results = []
wells = df["WELL"].unique()

for test_well in wells:
    train = df[df["WELL"] != test_well]
    test = df[df["WELL"] == test_well]

    model = LinearRegression().fit(train[["Vp_kms"]], train["Vs_true_kms"])
    vs_pred = model.predict(test[["Vp_kms"]])
    dts_pred = 304.8 / vs_pred

    mae = mean_absolute_error(test["DTS"], dts_pred)
    r2 = r2_score(test["DTS"], dts_pred)
    results.append({"well": test_well, "mae": mae, "r2": r2,
                     "slope": model.coef_[0], "intercept": model.intercept_})
    print(f"{test_well:12} MAE={mae:6.2f} us/ft, R2={r2:6.3f}  (recalibrated slope={model.coef_[0]:.3f}, intercept={model.intercept_:.3f})")

results_df = pd.DataFrame(results)
print(f"\nOverall recalibrated MAE (mean across wells): {results_df['mae'].mean():.2f} us/ft")
print(f"Compare to original fixed-Castagna pooled MAE: 27.08 us/ft")
results_df.to_csv("recalibrated_castagna_results.csv", index=False)