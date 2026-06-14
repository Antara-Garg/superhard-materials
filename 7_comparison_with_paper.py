import pandas as pd
import numpy as np

pred_df = pd.read_csv("svr_predictions.csv")

df = pred_df[
    pred_df["paper_B_GPa"].notna() &
    pred_df["paper_G_GPa"].notna()
].copy().reset_index(drop=True)

print(f"Compounds with paper values available: {len(df)}")

df["B_difference"]  = df["predicted_B"]   - df["paper_B_GPa"]
df["G_difference"]  = df["predicted_G"]   - df["paper_G_GPa"]
df["B_error_pct"]   = (df["B_difference"] / df["paper_B_GPa"]) * 100
df["G_error_pct"]   = (df["G_difference"] / df["paper_G_GPa"]) * 100
df["B_abs_err_pct"] = df["B_error_pct"].abs()
df["G_abs_err_pct"] = df["G_error_pct"].abs()

print(f"{'Formula':<25} {'SG':>4} | "
      f"{'B_paper':>8} {'B_pred':>8} {'B_diff':>8} {'B_err%':>8} | "
      f"{'G_paper':>8} {'G_pred':>8} {'G_diff':>8} {'G_err%':>8}")

for _, row in df.iterrows():
    print(f"{row['formula']:<25} {int(row['spacegroup_num']):>4} | "
          f"{row['paper_B_GPa']:>8.2f} {row['predicted_B']:>8.2f} "
          f"{row['B_difference']:>+8.2f} {row['B_error_pct']:>+8.2f}% | "
          f"{row['paper_G_GPa']:>8.2f} {row['predicted_G']:>8.2f} "
          f"{row['G_difference']:>+8.2f} {row['G_error_pct']:>+8.2f}%")

print("\nSUMMARY STATS: ")
print(f"{'Metric':<35} {'Bulk':>10} {'Shear':>10}")
print(f"{'Mean absolute error (GPa)':<35} "
      f"{df['B_difference'].abs().mean():>10.2f} "
      f"{df['G_difference'].abs().mean():>10.2f}")
print(f"{'Mean signed error (GPa)':<35} "
      f"{df['B_difference'].mean():>10.2f} "
      f"{df['G_difference'].mean():>10.2f}")
print(f"{'Mean abs error %':<35} "
      f"{df['B_abs_err_pct'].mean():>10.2f} "
      f"{df['G_abs_err_pct'].mean():>10.2f}")
print(f"{'Median abs error %':<35} "
      f"{df['B_abs_err_pct'].median():>10.2f} "
      f"{df['G_abs_err_pct'].median():>10.2f}")
print(f"{'Max abs error %':<35} "
      f"{df['B_abs_err_pct'].max():>10.2f} "
      f"{df['G_abs_err_pct'].max():>10.2f}")
print(f"{'Compounds within ±10% B':<35} "
      f"{(df['B_abs_err_pct'] <= 10).sum():>10} "
      f"{'':>10}")
print(f"{'Compounds within ±10% G':<35} "
      f"{'':>10} "
      f"{(df['G_abs_err_pct'] <= 10).sum():>10}")
print(f"{'Compounds within ±20% B':<35} "
      f"{(df['B_abs_err_pct'] <= 20).sum():>10} "
      f"{'':>10}")
print(f"{'Compounds within ±20% G':<35} "
      f"{'':>10} "
      f"{(df['G_abs_err_pct'] <= 20).sum():>10}")

output_cols = [
    "formula", "spacegroup_num",
    "paper_B_GPa", "predicted_B", "B_difference", "B_error_pct",
    "paper_G_GPa", "predicted_G", "G_difference", "G_error_pct",
]
df[output_cols].to_csv("paper_comparison.csv", index=False)
print("\nSaved paper_comparison.csv")