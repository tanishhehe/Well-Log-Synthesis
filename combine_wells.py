import pandas as pd
from pathlib import Path
import glob

csv_files = glob.glob("*.csv")
print(f"Found {len(csv_files)} well files:")
for f in csv_files:
    print(f"  {f}")

all_wells = []
for f in csv_files:
    df = pd.read_csv(f)
    if "WELL" not in df.columns:
        well_name = Path(f).stem
        df["WELL"] = well_name
    all_wells.append(df)

combined = pd.concat(all_wells, ignore_index=True)
print(f"\nCombined shape: {combined.shape}")
print(f"Unique wells: {combined['WELL'].nunique()}")
print(f"\nColumns: {combined.columns.tolist()}")

if "DTC" in combined.columns:
    print(f"\nDTC availability: {combined['DTC'].notna().sum()} of {len(combined)} rows ({100*combined['DTC'].notna().mean():.1f}%)")
    print("DTC availability per well:")
    print(combined.groupby("WELL")["DTC"].apply(lambda x: f"{x.notna().sum()}/{len(x)}"))
else:
    print("\nDTC not found as a column name -- check the printed column list above for the actual sonic log mnemonic used in this file.")

combined.to_csv("all_wells_combined.csv", index=False)
print("\nSaved all_wells_combined.csv")