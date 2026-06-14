import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score
from scipy import stats

pred_df = pd.read_csv("svr_predictions.csv")
cv_df   = pd.read_csv("cv_predictions.csv")

# PLOT 1: PREDICTED SHEAR VS BULK SCATTER
fig, ax = plt.subplots(figsize=(8, 7))

ax.scatter(pred_df["predicted_B"], pred_df["predicted_G"],
           alpha=0.3, s=8, color="dimgray", label="All compounds")

high_mask = (pred_df["predicted_B"] >= 300) & (pred_df["predicted_G"] >= 150)
ax.scatter(pred_df.loc[high_mask, "predicted_B"],
           pred_df.loc[high_mask, "predicted_G"],
           alpha=0.7, s=15, color="steelblue",
           label=f"B≥300 & G≥150 ({high_mask.sum()})")

ax.axvline(x=300, color="black", linestyle="--", linewidth=0.8)
ax.axhline(y=150, color="black", linestyle="--", linewidth=0.8)

# top 2 hardest compounds by predicted G
top2 = pred_df.nlargest(2, "predicted_G")
for _, row in top2.iterrows():
    ax.scatter(row["predicted_B"], row["predicted_G"],
               s=80, color="red", zorder=5)
    ax.annotate(f"{row['formula']}\n(SG {int(row['spacegroup_num'])})",
                xy=(row["predicted_B"], row["predicted_G"]),
                xytext=(10, 5), textcoords="offset points",
                fontsize=8, color="red",
                arrowprops=dict(arrowstyle="->", color="red", lw=0.8))

ax.set_xlabel("Predicted B (GPa)", fontsize=12)
ax.set_ylabel("Predicted G (GPa)", fontsize=12)
ax.set_title("SVR Predicted Shear vs Bulk Modulus", fontsize=13)
ax.legend(fontsize=9)
ax.set_xlim(left=0)
ax.set_ylim(bottom=0)
plt.tight_layout()
plt.savefig("plot1_shear_vs_bulk.png", dpi=150)
plt.show()

# PLOT 2: PREDICTED VS REAL VALUES
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for ax, x_col, y_col, color, label, lim in [
    (axes[0], "B_DFT", "B_CV_pred", "teal",    "Bulk Modulus",  500),
    (axes[1], "G_DFT", "G_CV_pred", "darkred", "Shear Modulus", 400),
]:
    x = cv_df[x_col]
    y = cv_df[y_col]

    ax.scatter(x, y, alpha=0.4, s=10, color=color)

    # ideal 1:1 line
    ax.plot([0, lim], [0, lim], "k--", linewidth=1.2, label="Ideal 1:1")

    # linear fit line following the data
    slope, intercept, r, p, se = stats.linregress(x, y)
    x_fit = np.linspace(x.min(), x.max(), 200)
    y_fit = slope * x_fit + intercept
    ax.plot(x_fit, y_fit, color=color, linewidth=1.5,
            label=f"Fit (slope={slope:.2f})")

    rmse = np.sqrt(mean_squared_error(x, y))
    r2   = r2_score(x, y)

    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel(f"DFT {label} (GPa)", fontsize=12)
    ax.set_ylabel(f"CV Predicted {label} (GPa)", fontsize=12)
    ax.set_title(f"{label}\nRMSECV={rmse:.1f} GPa   R²={r2:.3f}", fontsize=12)
    ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig("plot2_predicted_vs_real.png", dpi=150)
plt.show()

# PLOT 3: FRACTION OF COMPOUNDS VS PERCENT ERROR 
fig, axes = plt.subplots(1, 2, figsize=(13, 4))

B_pct_err = ((cv_df["B_CV_pred"] - cv_df["B_DFT"]) / cv_df["B_DFT"]) * 100
G_pct_err = ((cv_df["G_CV_pred"] - cv_df["G_DFT"]) / cv_df["G_DFT"]) * 100

B_clipped = B_pct_err.clip(-100, 100)
G_clipped = G_pct_err.clip(-100, 100)

n_total = len(cv_df)

for ax, err, color, label in [
    (axes[0], B_clipped, "steelblue", "Bulk Modulus"),
    (axes[1], G_clipped, "steelblue", "Shear Modulus"),
]:
    bins             = np.arange(-100, 101, 12.5)
    counts, edges    = np.histogram(err, bins=bins)
    fractions        = counts / n_total
    centers          = (edges[:-1] + edges[1:]) / 2
    width            = edges[1] - edges[0]

    ax.bar(centers, fractions, width=width * 0.9,
           color=color, edgecolor="white", linewidth=0.5)
    ax.axvline(x=0, color="black", linewidth=0.8, linestyle="-")

    within_20     = (err.abs() <= 20).mean() * 100
    within_20_str = f"{within_20:.1f}% within ±20%"

    ax.set_xlabel("Percent Error", fontsize=12)
    ax.set_ylabel("Fraction of Compounds", fontsize=12)
    ax.set_title(f"{label} CV Error\n{within_20_str}", fontsize=12)
    ax.set_xlim(-100, 100)
    ax.set_ylim(0, 0.55)
    ax.set_xticks([-100, -75, -50, -25, 0, 25, 50, 75, 100])

    if label == "Bulk Modulus":
        ax.text(0.97, 0.95, "Paper: 86% within ±20%",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=8, color="gray")
    else:
        ax.text(0.97, 0.95, "Paper: 61% within ±20%",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=8, color="gray")

plt.tight_layout()
plt.savefig("plot3_error_distribution.png", dpi=150)
plt.show()

# SUMMARY
print("\nSUMMARY: ")
print(f"Total compounds predicted  : {len(pred_df)}")
print(f"B≥300 & G≥150              : {high_mask.sum()}")
print(f"\nTop 2 hardest compounds:")
print(top2[["formula", "spacegroup_num",
            "predicted_B", "predicted_G"]].to_string())
print(f"\nB within ±20%: {(B_pct_err.abs() <= 20).mean()*100:.1f}%  "
      f"(paper: 86%)")
print(f"G within ±20%: {(G_pct_err.abs() <= 20).mean()*100:.1f}%  "
      f"(paper: 61%)")