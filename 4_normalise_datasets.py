from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np

# TRAINING AND SCREENING DATASETS
train_df   = pd.read_csv("superhard_training_clean.csv")
predict_df = pd.read_csv("table_s1_screening_clean.csv")

# TARGET FEATURES ARE DISCARDED 
# non feature columns are also discarded
NON_FEATURE_COLS = [
    "material_id",
    "formula",
    "formula_query",
    "sg_query",
    "spacegroup_num",
    "spacegroup_sym",
    "crystal_system",
    "point_group",
    "theoretical",
    "B_GPa", 
    "G_GPa",
    "Y_GPA",
    "poisson",
    "paper_B_GPa",
    "paper_G_GPa",
]

# ONLY FEATURE COLUMNS CHOSEN
train_feature_cols   = [c for c in train_df.columns
                        if c not in NON_FEATURE_COLS]
predict_feature_cols = [c for c in predict_df.columns
                        if c not in NON_FEATURE_COLS]

common_features = [c for c in train_feature_cols
                   if c in predict_feature_cols]

print(f"Training features   : {len(train_feature_cols)}")
print(f"Prediction features : {len(predict_feature_cols)}")
print(f"Common features     : {len(common_features)}")

# MISSING VALUES ARE HANDLED WITH NAN
X_train = train_df[common_features].copy()
X_pred  = predict_df[common_features].copy()

train_means = X_train.mean()
X_train.fillna(train_means, inplace=True)
X_pred.fillna(train_means, inplace=True)

# SCALING
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_pred_scaled  = scaler.transform(X_pred)

# CONVERTED BACK TO DATAFRAMES 
X_train_scaled_df = pd.DataFrame(
    X_train_scaled,
    columns=common_features,
    index=train_df.index
)

X_pred_scaled_df = pd.DataFrame(
    X_pred_scaled,
    columns=common_features,
    index=predict_df.index
)

train_id_cols = [c for c in NON_FEATURE_COLS if c in train_df.columns]
train_final   = pd.concat(
    [train_df[train_id_cols].reset_index(drop=True),
     X_train_scaled_df.reset_index(drop=True)],
    axis=1
)


pred_id_cols = [c for c in NON_FEATURE_COLS if c in predict_df.columns]
pred_final   = pd.concat(
    [predict_df[pred_id_cols].reset_index(drop=True),
     X_pred_scaled_df.reset_index(drop=True)],
    axis=1
)

# SAVE THE NORMALIZED DATASETS 
train_final.to_csv("train_normalized.csv", index=False)
pred_final.to_csv("predict_normalized.csv", index=False)

'''# Save the scaler for later use
import joblib
joblib.dump(scaler, "scaler.pkl")
joblib.dump(train_means, "train_means.pkl")'''

print(f"\nTraining set shape   : {train_final.shape}")
print(f"Prediction set shape : {pred_final.shape}")

'''
# ── QUICK SANITY CHECK ────────────────────────────────────────────────────────
print(f"\nSanity check (should be ~0 mean and ~1 std):")
print(f"  Train mean  : {X_train_scaled_df.mean().mean():.6f}")
print(f"  Train std   : {X_train_scaled_df.std().mean():.6f}")
print(f"\nTarget variable stats (NOT normalized):")
print(train_final[["B_GPa", "G_GPa"]].describe())'''