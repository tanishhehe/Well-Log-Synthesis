import pandas as pd

df = pd.read_csv("all_wells_combined.csv")
well_df = df[df["WELL"] == "34/6-1 S"]

feature_cols = ["DTC", "GR", "RDEP", "RMED", "CALI", "RHOB", "DRHO", "PEF", "NPHI"]

print(f"Total rows for 34/6-1 S: {len(well_df)}")
print("\nAvailability per feature for this well specifically:")
for col in feature_cols:
    pct = 100 * well_df[col].notna().mean()
    print(f"  {col:8} {pct:5.1f}% populated ({well_df[col].notna().sum()} of {len(well_df)})")