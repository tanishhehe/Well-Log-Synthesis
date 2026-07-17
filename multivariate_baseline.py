import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score

df = pd.read_csv("dts_model_ready.csv")
df["Vp_kms"] = 304.8 / df["DTC"]
df["Vs_true_kms"] = 304.8 / df["DTS"]
df["log_RMED"] = np.log(df["RMED"].clip(lower=0.01))
df["log_RDEP"] = np.log(df["RDEP"].clip(lower=0.01))

feature_cols = ["Vp_kms", "GR", "RHOB", "NPHI", "PEF", "CALI", "log_RMED", "log_RDEP"]

results = []
wells = df["WELL"].unique()

for test_well in wells:
    train = df[df["WELL"] != test_well].dropna(subset=feature_cols + ["Vs_true_kms"])
    test = df[df["WELL"] == test_well].dropna(subset=feature_cols + ["DTS"])
    if len(test) == 0:
        continue

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train[feature_cols])
    X_test = scaler.transform(test[feature_cols])

    model = LinearRegression().fit(X_train, train["Vs_true_kms"])
    vs_pred = model.predict(X_test)
    dts_pred = 304.8 / vs_pred

    mae = mean_absolute_error(test["DTS"], dts_pred)
    r2 = r2_score(test["DTS"], dts_pred)
    results.append({"well": test_well, "mae": mae, "r2": r2, "n": len(test)})
    print(f"{test_well:12} MAE={mae:6.2f} us/ft, R2={r2:6.3f}  (n={len(test)})")

results_df = pd.DataFrame(results)
print(f"\nOverall multivariate MAE (mean across wells): {results_df['mae'].mean():.2f} us/ft")
print(f"Compare -- recalibrated Castagna (Vp only): 17.36 us/ft")
print(f"Compare -- fixed original Castagna: 27.08 us/ft")

# which features actually matter? Fit once on everything to check coefficient magnitudes
scaler_full = StandardScaler()
X_full = scaler_full.fit_transform(df.dropna(subset=feature_cols + ["Vs_true_kms"])[feature_cols])
y_full = df.dropna(subset=feature_cols + ["Vs_true_kms"])["Vs_true_kms"]
full_model = LinearRegression().fit(X_full, y_full)
print("\nStandardized coefficients (larger magnitude = more influence, since inputs are scaled):")
for feat, coef in sorted(zip(feature_cols, full_model.coef_), key=lambda x: -abs(x[1])):
    print(f"  {feat:10} {coef:8.4f}")

results_df.to_csv("multivariate_results.csv", index=False)