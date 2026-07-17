import pandas as pd

df = pd.read_csv("all_wells_combined.csv")

# drop the obvious junk columns first
df = df.drop(columns=[c for c in ["Unnamed: 0", "DEPT"] if c in df.columns])

print("DTS (shear sonic) availability -- checking if this might be a better 'genuinely scarce' target:")
print(f"  {df['DTS'].notna().sum()} of {len(df)} rows ({100*df['DTS'].notna().mean():.1f}%)")
print(df.groupby("WELL")["DTS"].apply(lambda x: f"{x.notna().sum()}/{len(x)}"))

print("\nMissingness across all logging curves (candidate input features):")
log_cols = ["CALI", "RSHA", "RMED", "RDEP", "RHOB", "GR", "SGR", "NPHI", "PEF",
            "SP", "BS", "ROP", "DCAL", "DRHO", "MUDWEIGHT", "RMIC", "ROPA", "RXO"]
for col in log_cols:
    if col in df.columns:
        pct = 100 * df[col].notna().mean()
        print(f"  {col:12} {pct:5.1f}% populated")

df.to_csv("all_wells_combined.csv", index=False)