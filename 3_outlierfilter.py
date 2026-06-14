import pandas as pd
import numpy as np

train_df = pd.read_csv("superhard_training_set.csv")
pred_df  = pd.read_csv("table_s1_screening_dataset.csv")

# REMOVING PHYSICALLY IMPOSSIBLE TARGET VALUES 
B_MAX = 600
G_MAX = 500
B_MIN = 0
G_MIN = 0

mask = (
    (train_df["B_GPa"] >= B_MIN) & (train_df["B_GPa"] <= B_MAX) &
    (train_df["G_GPa"] >= G_MIN) & (train_df["G_GPa"] <= G_MAX)
)

removed = len(train_df) - mask.sum()
train_df = train_df[mask].reset_index(drop=True)

# REMOVING EXTREME FEATURE COLUMNS 
NON_FEATURE_COLS = [
    "material_id", "formula", "formula_query", "sg_query",
    "spacegroup_num", "spacegroup_sym", "crystal_system", "point_group",
    "theoretical", "B_GPa", "G_GPa", "Y_GPA", "poisson",
    "paper_B_GPa", "paper_G_GPa",
]

feature_cols = [c for c in train_df.columns if c not in NON_FEATURE_COLS]

extreme_cols = []
for col in feature_cols:
    col_max = train_df[col].abs().max()
    if col_max > 1e6:
        extreme_cols.append(col)

#dropping the same columns from pred_df if they exist
if extreme_cols:
    train_df.drop(columns=extreme_cols, inplace=True)
    pred_extreme = [c for c in extreme_cols if c in pred_df.columns]
    pred_df.drop(columns=pred_extreme, inplace=True)

# SAVE THE DATA
train_df.to_csv("superhard_training_clean.csv", index=False)
pred_df.to_csv("table_s1_screening_clean.csv",  index=False)