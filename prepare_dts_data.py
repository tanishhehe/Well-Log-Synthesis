import pandas as pd
import numpy as np

df = pd.read_csv("all_wells_combined.csv")

feature_cols = ["DTC", "GR", "RDEP", "RMED", "CALI", "RHOB", "PEF", "NPHI"]
target_col = "DTS"

wells_with_dts = df.groupby("WELL")["DTS"].apply(lambda x: x.notna().sum() > 0)
labeled_wells = wells_with_dts[wells_with_dts].index.tolist()
unlabeled_wells = wells_with_dts[~wells_with_dts].index.tolist()

print(f"Wells with usable DTS (train/validation candidates): {len(labeled_wells)}")
print(labeled_wells)
print(f"\nWells with zero DTS (deployment targets, never used for training): {len(unlabeled_wells)}")
print(unlabeled_wells)

labeled_df = df[df["WELL"].isin(labeled_wells)].copy()
unlabeled_df = df[df["WELL"].isin(unlabeled_wells)].copy()

# for the labeled set: need complete rows on features AND target to train/validate fairly
model_df = labeled_df.dropna(subset=feature_cols + [target_col]).copy()
print(f"\nLabeled rows before dropping missing values: {len(labeled_df)}")
print(f"Labeled rows with complete features + DTS: {len(model_df)} ({100*len(model_df)/len(labeled_df):.1f}% retained)")

print("\nRows retained per well after requiring complete features + DTS:")
print(model_df.groupby("WELL").size())

model_df.to_csv("dts_model_ready.csv", index=False)
unlabeled_df.to_csv("dts_deployment_wells.csv", index=False)
print("\nSaved dts_model_ready.csv and dts_deployment_wells.csv")