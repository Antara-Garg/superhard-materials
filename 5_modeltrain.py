import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import joblib
import time
import warnings
warnings.filterwarnings('ignore')

from sklearn.svm import SVR
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold

# LOADING NORMALIZED DATA 
train_df = pd.read_csv("train_normalized.csv")
pred_df = pd.read_csv("predict_normalized.csv")

print(f"B_GPa range: {train_df['B_GPa'].min():.1f} - {train_df['B_GPa'].max():.1f} GPa")
print(f"G_GPa range: {train_df['G_GPa'].min():.1f} - {train_df['G_GPa'].max():.1f} GPa")

NON_FEATURE_COLS = [
    "material_id", "formula", "formula_query", "sg_query",
    "spacegroup_num", "spacegroup_sym", "crystal_system", "point_group",
    "theoretical", "B_GPa", "G_GPa", "Y_GPA", "poisson",
    "paper_B_GPa", "paper_G_GPa",
]

feature_cols = [c for c in train_df.columns if c not in NON_FEATURE_COLS]

# TRAINING DATA 
X_raw = train_df[feature_cols].select_dtypes(include=[np.number])
feature_cols = X_raw.columns.tolist()

X = X_raw.values
y_B = train_df["B_GPa"].values
y_G = train_df["G_GPa"].values

imputer = SimpleImputer(strategy="mean")
X = imputer.fit_transform(X)

# zero variance features are removed
vt = VarianceThreshold(threshold=0.0)
X = vt.fit_transform(X)
feature_cols = [feature_cols[i] for i in vt.get_support(indices=True)]

X_scaled = X
print(f"\nFinal feature matrix : {X_scaled.shape}")

# PREDICTION/SCREENING DATA 
pred_feature_cols = [c for c in feature_cols if c in pred_df.columns]
missing_cols = [c for c in feature_cols if c not in pred_df.columns]
if missing_cols:
    print(f"Filling {len(missing_cols)} missing pred columns with 0")
    for col in missing_cols:
        pred_df[col] = 0.0

X_pred_raw = pred_df[pred_feature_cols].select_dtypes(include=[np.number]).values
X_pred = imputer.transform(X_pred_raw)
X_pred = vt.transform(X_pred)

# SVR PARAMETERS
kf = KFold(n_splits=10, shuffle=True, random_state=42)
svr_params = dict(kernel="rbf", C=10, gamma=0.01, epsilon=0.1)

print()
print("Bulk Modulus: ")
t0        = time.time()
svr_B     = SVR(**svr_params)
B_CV_pred = cross_val_predict(svr_B, X_scaled, y_B, cv=kf, n_jobs=-1)
r2_B      = r2_score(y_B, B_CV_pred)
rmse_B    = np.sqrt(mean_squared_error(y_B, B_CV_pred))
print(f"  B  r2={r2_B:.4f}  RMSECV={rmse_B:.2f} GPa  ({time.time()-t0:.0f}s)")
print()

print("Shear Modulus: ")
t0        = time.time()
svr_G     = SVR(**svr_params)
G_CV_pred = cross_val_predict(svr_G, X_scaled, y_G, cv=kf, n_jobs=-1)
r2_G      = r2_score(y_G, G_CV_pred)
rmse_G    = np.sqrt(mean_squared_error(y_G, G_CV_pred))
print(f"  G  r2={r2_G:.4f}  RMSECV={rmse_G:.2f} GPa  ({time.time()-t0:.0f}s)")

svr_B.fit(X_scaled, y_B)
svr_G.fit(X_scaled, y_G)

# CV PREDICTIONS
cv_df = pd.DataFrame({
    "formula"   : train_df["formula"],
    "B_DFT"     : y_B,
    "B_CV_pred" : B_CV_pred,
    "G_DFT"     : y_G,
    "G_CV_pred" : G_CV_pred,
})
cv_df.to_csv("cv_predictions.csv", index=False)

# PARITY PLOTS 
def plot_results(y_true, y_pred, label, color, paper_r2, paper_rmse):
    rel_errors = (y_pred - y_true) / (y_true + 1e-9) * 100
    fig = plt.figure(figsize=(13, 5))
    gs  = gridspec.GridSpec(1, 2)

    # parity plot
    ax1  = fig.add_subplot(gs[0])
    ax1.scatter(y_true, y_pred, alpha=0.3, s=8,
                color=color, edgecolors="none", rasterized=True)
    lims = [0, max(y_true.max(), y_pred.max()) * 1.05]
    ax1.plot(lims, lims, "k--", lw=1,   label="Ideal 1:1")
    m, b_ = np.polyfit(y_true, y_pred, 1)
    ax1.plot(lims, [m*x + b_ for x in lims], "k-", lw=1.5,
             label=f"Fit slope={m:.2f}")
    ax1.set_xlim(lims); ax1.set_ylim(lims)
    ax1.set_xlabel(f"{label}_DFT (GPa)", fontsize=12)
    ax1.set_ylabel(f"CV predicted {label}_SVR (GPa)", fontsize=12)
    r2   = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    ax1.set_title(f"(a) {label}: r2={r2:.3f} | RMSECV={rmse:.1f} GPa\n"
                  f"Paper: r2={paper_r2} | RMSECV={paper_rmse} GPa", fontsize=10)
    ax1.legend(fontsize=9)

    # error histogram
    ax2   = fig.add_subplot(gs[1])
    total = len(rel_errors)
    bins  = np.arange(-100, 105, 12.5)
    ax2.hist(rel_errors.clip(-100, 100), bins=bins,
             color=color, alpha=0.8, edgecolor="white",
             weights=np.ones(total)/total)
    within20 = np.mean(np.abs(rel_errors) <= 20) * 100
    ax2.axvline(-20, color="gray", ls="--", alpha=0.6)
    ax2.axvline( 20, color="gray", ls="--", alpha=0.6,
                label=f"{within20:.0f}% within +/-20%")
    ax2.set_ylabel("Fraction of compounds", fontsize=12)
    ax2.set_xlabel("Percent error", fontsize=12)
    ax2.set_title(f"(b) Relative error distribution — {label}", fontsize=10)
    ax2.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(f"{label}_results.png", dpi=150, bbox_inches="tight")
    plt.show()

plot_results(y_B, B_CV_pred, "B", "#2196F3", paper_r2=0.94, paper_rmse=17.2)
plot_results(y_G, G_CV_pred, "G", "#E91E63", paper_r2=0.84, paper_rmse=16.5)

# PREDICTING ON SCREENING DATASET 
B_pred  = svr_B.predict(X_pred)
G_pred  = svr_G.predict(X_pred)
E_pred  = 9 * B_pred * G_pred / (3 * B_pred + G_pred)
nu_pred = (3 * B_pred - 2 * G_pred) / (2 * (3 * B_pred + G_pred))
pugh    = G_pred / B_pred

# RESULTS DATAFRAME 
results_df = pd.DataFrame({
    "formula"        : pred_df["formula"].values,
    "spacegroup_num" : pred_df["spacegroup_num"].values,
    "predicted_B"    : B_pred,
    "predicted_G"    : G_pred,
    "predicted_E"    : E_pred,
    "predicted_nu"   : nu_pred,
    "pugh_ratio"     : pugh,
})

if "paper_B_GPa" in pred_df.columns:
    results_df["paper_B_GPa"] = pred_df["paper_B_GPa"].values
    results_df["paper_G_GPa"] = pred_df["paper_G_GPa"].values

if "B_GPa" in pred_df.columns:
    results_df["mp_B_GPa"] = pred_df["B_GPa"].values
if "G_GPa" in pred_df.columns:
    results_df["mp_G_GPa"] = pred_df["G_GPa"].values

results_df.sort_values("predicted_G", ascending=False, inplace=True)
results_df.reset_index(drop=True, inplace=True)

results_df.to_csv("svr_predictions.csv", index=False)

# SCREENING PLOT 
candidates = results_df[
    (results_df["predicted_B"] >= 300) &
    (results_df["predicted_G"] >= 150)
]

fig, ax = plt.subplots(figsize=(8, 7))
ax.scatter(results_df["predicted_B"], results_df["predicted_G"],
           s=5, alpha=0.25, color="#455A64",
           rasterized=True, label="All compounds")
ax.scatter(candidates["predicted_B"], candidates["predicted_G"],
           s=30, color="#FF5722", zorder=5,
           label=f"Candidates ({len(candidates)})")
ax.axvline(300, color="navy",    ls="--", lw=1.2, label="B = 300 GPa")
ax.axhline(150, color="darkred", ls="--", lw=1.2, label="G = 150 GPa")
ax.set_xlabel("B_SVR (GPa)", fontsize=13)
ax.set_ylabel("G_SVR (GPa)", fontsize=13)
ax.set_title("SVR Predicted G vs B — Figure 3 replication", fontsize=11)
ax.legend(fontsize=9)
ax.set_xlim(left=0)
ax.set_ylim(bottom=0)
plt.tight_layout()
plt.savefig("screening_plot.png", dpi=150, bbox_inches="tight")
plt.show()

print()
print(f"{'Metric':<28} {'Our Model':>12} {'Paper':>12}")
print(f"{'Samples':<28} {len(y_B):>12} {'2572':>12}")
print(f"{'Features':<28} {X_scaled.shape[1]:>12} {'150':>12}")
print(f"{'B r2 10-fold CV':<28} {r2_B:>12.3f} {'0.940':>12}")
print(f"{'B RMSECV GPa':<28} {rmse_B:>12.2f} {'17.20':>12}")
print(f"{'G r2 10-fold CV':<28} {r2_G:>12.3f} {'0.840':>12}")
print(f"{'G RMSECV GPa':<28} {rmse_G:>12.2f} {'16.50':>12}")

print(f"\nTop 10 predicted compounds (sorted by G):")
print(results_df[["formula", "spacegroup_num",
                  "predicted_B", "predicted_G"]].head(10).to_string())