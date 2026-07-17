import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

recalib = pd.read_csv("recalibrated_castagna_results.csv")
multivar = pd.read_csv("multivariate_results.csv")

fixed_mae = 27.08
recalib_mae = recalib["mae"].mean()
multivar_mae = multivar["mae"].mean()

print(f"Fixed Castagna (literature coefficients):     {fixed_mae:.2f} us/ft")
print(f"Recalibrated Castagna (Vp only, this field):   {recalib_mae:.2f} us/ft")
print(f"Multivariate (Vp + 7 other logs):              {multivar_mae:.2f} us/ft")
print(f"\nRecalibration improvement over fixed:          {100*(fixed_mae-recalib_mae)/fixed_mae:.1f}%")
print(f"Multivariate improvement over recalibrated:    {100*(recalib_mae-multivar_mae)/recalib_mae:.1f}%  <- did NOT earn its complexity")

fig, ax = plt.subplots(figsize=(7, 5))
methods = ["Fixed\nCastagna", "Recalibrated\nCastagna\n(final model)", "Multivariate\n(rejected)"]
values = [fixed_mae, recalib_mae, multivar_mae]
colors = ["#c93b3b", "#3bc97a", "#999999"]
bars = ax.bar(methods, values, color=colors, width=0.55)
for bar, val in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.4, f"{val:.1f}", ha='center', fontweight='bold')
ax.set_ylabel("Mean Absolute Error (us/ft), averaged across 13 wells")
ax.set_title("Synthetic DTS Generation: Method Comparison")
plt.tight_layout()
plt.savefig("final_method_comparison.png", dpi=150)
print("\nSaved final_method_comparison.png")

fig2, ax2 = plt.subplots(figsize=(9, 5))
wells = recalib["well"]
x = np.arange(len(wells))
ax2.bar(x - 0.2, recalib["mae"], 0.4, label="Recalibrated Castagna", color="#3bc97a")
ax2.bar(x + 0.2, multivar["mae"], 0.4, label="Multivariate", color="#999999")
ax2.set_xticks(x)
ax2.set_xticklabels(wells, rotation=45, ha="right", fontsize=8)
ax2.set_ylabel("MAE (us/ft)")
ax2.set_title("Per-Well Comparison: Final Model vs. Rejected Alternative")
ax2.legend()
plt.tight_layout()
plt.savefig("per_well_comparison.png", dpi=150)
print("Saved per_well_comparison.png")