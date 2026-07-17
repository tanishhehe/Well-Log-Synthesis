import pandas as pd

df = pd.read_csv("castagna_baseline_results.csv")

lithology_numbers = {
    30000: 'Sandstone', 65030: 'Sandstone/Shale', 65000: 'Shale', 80000: 'Marl',
    74000: 'Dolomite', 70000: 'Limestone', 70032: 'Chalk', 88000: 'Halite',
    86000: 'Anhydrite', 99000: 'Tuff', 90000: 'Coal', 93000: 'Basement'
}
df["LITH"] = df["FORCE_2020_LITHOFACIES_LITHOLOGY"].map(lithology_numbers)

siliciclastic = {"Sandstone", "Shale", "Sandstone/Shale"}
df["is_siliciclastic"] = df["LITH"].isin(siliciclastic)

print("Lithology composition per well (percent siliciclastic vs. other):")
well_lith = df.groupby("WELL")["is_siliciclastic"].mean() * 100
print(well_lith.sort_values(ascending=False))

print("\nDetailed lithology breakdown for the two worst-performing wells:")
for well in ["25/10-10", "31/2-21 S"]:
    print(f"\n{well}:")
    print(df[df["WELL"] == well]["LITH"].value_counts(normalize=True) * 100)

print("\nDetailed lithology breakdown for the best-performing well:")
print(df[df["WELL"] == "35/6-2 S"]["LITH"].value_counts(normalize=True) * 100)