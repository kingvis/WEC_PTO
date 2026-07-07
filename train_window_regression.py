
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
#ML TOOLS
from sklearn.model_selection import GroupShuffleSplit #splits train/test by run so windows from one run stay together
from sklearn.impute import SimpleImputer #fills missing values with the median
from sklearn.pipeline import Pipeline #chains steps together.
from sklearn.compose import ColumnTransformer # says which columns get preprocessing
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.dummy import DummyRegressor

# ============================================================
# WINDOW-LEVEL SEVERITY REGRESSION FOR PTO DAMPING-LOSS FAULTS
# ============================================================
# PURPOSE
# -------
# This script trains regression models on the window-level feature
# table created by extract_window_features.py.
#
# KEY SAFETY RULE
# ---------------
# We do NOT use a random row-wise train/test split.
# We use GroupShuffleSplit with runID so that all windows from the
# same simulation run stay together in either TRAIN or TEST.
# This prevents data leakage.
#
# INPUT
# -----
#   ...\Matlab\dataset_windows\window_features.csv
#
# OUTPUT
# ------
#   ...\Matlab\output_window_regression\
#       - window_regression_results.csv
#       - window_predictions.csv
#       - window_predicted_vs_actual.png
#       - feature_importance.csv (if tree model wins)
#       - linear_coefficients.csv (if linear model wins)
#
# MODELS COMPARED
# ---------------
# - DummyMean
# - LinearRegression
# - Ridge
# - RandomForest
# - GradientBoosting
# ============================================================

# ------------------------------------------------------------
# 1) Set input/output paths
# ------------------------------------------------------------
base = Path(r"C:\Users\Vissal\Downloads\New_WEC_Fault_detection\WEC-Sim\demostage\Matlab")
data_file = base / "dataset_windows" / "window_features.csv"
out_dir = base / "output_window_regression"
out_dir.mkdir(exist_ok=True)

if not data_file.exists():
    raise FileNotFoundError(f"Could not find input file: {data_file}")

# ------------------------------------------------------------
# 2) Load the window-level feature table
# ------------------------------------------------------------
df = pd.read_csv(data_file) # Read the CSV and load table into memory
print("Loaded:", data_file)
print("Shape:", df.shape)
print("Columns:", list(df.columns)) 
#This prints the file name, number of rows/columns, and column names so you can see what is inside. 

# ------------------------------------------------------------
# 3) Basic cleaning
# ------------------------------------------------------------
# Standardize fault names just in case. This makes the fault names neat and consistent, like changing " Healthy " into "healthy"
df["faultName"] = df["faultName"].astype(str).str.strip().str.lower()

# Keep only healthy + PTO damping-loss rows.
valid_faults = ["healthy", "pto_damping_loss", "ptodampingloss"]
df = df[df["faultName"].isin(valid_faults)].copy()

print("\nRows after PTO-only filtering:", len(df))
print("Unique faults:", sorted(df["faultName"].unique()))
print("Unique severities:", sorted(df["severity"].unique()))
print("Unique runIDs:", sorted(df["runID"].unique()))

# ------------------------------------------------------------
# 4) Remove accidental duplicates from all_runs file if present
# ------------------------------------------------------------
# If all_runs_5hz.csv was accidentally included during feature
# extraction, drop those rows here as a safety measure.
if "sourceFile" in df.columns:
    before = len(df)
    df = df[~df["sourceFile"].astype(str).str.lower().str.startswith("all_runs")].copy()
    removed = before - len(df)
    if removed > 0:
        print(f"\nRemoved {removed} rows coming from all_runs combined file.")

# ------------------------------------------------------------
# 5) Convert numeric columns safely,  If something cannot become a number, it becomes missing (NaN)
# ------------------------------------------------------------
# These are metadata columns, not features.
non_numeric_cols = ["sourceFile", "faultName"]

for col in df.columns:
    if col not in non_numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Drop rows missing the key labels used for training. This removes rows missing the most important labels
df = df.dropna(subset=["severity", "runID", "Hs", "Tp"]).reset_index(drop=True)

# ------------------------------------------------------------
# 6) Define target, groups, and feature columns
# ------------------------------------------------------------
y = df["severity"].astype(float) #y is the answer we want to predict: severity.
groups = df["runID"].astype(int) # groups is the run ID, used to keep windows from the same run together.

# Exclude labels and metadata from the feature matrix. do not use label columns like severity and runID as input
exclude_cols = {
    "sourceFile",
    "windowStartIdx",
    "windowEndIdx",
    "timeStart",
    "timeEnd",
    "faultName",
    "severity",
    "runID"
}

#only use the feature columns
feature_cols = [c for c in df.columns if c not in exclude_cols]
X = df[feature_cols].copy() #X becomes the list of clues; y becomes the answer.



print("\nNumber of feature columns:", len(feature_cols))
print("First 15 feature columns:")
for c in feature_cols[:15]:
    print(" -", c)

# ------------------------------------------------------------
# 7) Grouped train-test split (LEAKAGE SAFE)
# ------------------------------------------------------------
#It splits the data into:80% train. 20% test.  
# by runID group, not by random row. So a whole run goes either to training or testing, never both.

splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(splitter.split(X, y, groups=groups))
#This stores the train and test parts.
X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
y_train, y_test = y.iloc[train_idx].copy(), y.iloc[test_idx].copy()
g_train, g_test = groups.iloc[train_idx].copy(), groups.iloc[test_idx].copy()
#This shows which runIDs went into train and test
print("\nTrain runIDs:", sorted(g_train.unique()))
print("Test runIDs :", sorted(g_test.unique()))
print("Train windows:", len(X_train))
print("Test windows :", len(X_test))

# ------------------------------------------------------------
# 8) Preprocessing
# ------------------------------------------------------------
# Fill missing numeric values with the median.  Because it is a safe middle value and 
# does not get pulled too much by extreme values.
preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median"))
        ]), feature_cols)
    ]
)

# ------------------------------------------------------------
# 9) Define regression models
# ------------------------------------------------------------
models = {
    "DummyMean": DummyRegressor(strategy="mean"), #always predicts the average severity.
    "LinearRegression": LinearRegression(), #learns a straight-line formula
    "Ridge": Ridge(alpha=1.0, random_state=42),# same as linear, but with a penalty to keep coefficients smaller.
    #alpha=1.0 moderate shrinkage amount , random_state=42 makes the result repeatable.

    "RandomForest": RandomForestRegressor(  #many decision trees vote together.
        n_estimators=300,
        random_state=42,
        n_jobs=-1  #lets RandomForest use all CPU cores
    ),
    "GradientBoosting": GradientBoostingRegressor( #trees are added one by one to fix earlier mistakes
        n_estimators=300, #means 300 trees, which gives enough learning power.
        learning_rate=0.05, #means each new boosting step is small and careful
        max_depth=3, #means each tree stays small and not too complicated
        random_state=42
    )
}

# ------------------------------------------------------------
# 10) Train and evaluate all models
# ------------------------------------------------------------
results = []
trained_models = {}

for name, model in models.items():
    pipe = Pipeline([
        ("preprocess", preprocessor), #first fill missing values,
        ("model", model) #then train the model
    ])
# learning step
    pipe.fit(X_train, y_train) #The model looks at training windows and tries to connect features to severity
# testing step  
    y_pred = pipe.predict(X_test)#The model sees the test windows and guesses severity values.

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    trained_models[name] = pipe

    print(f"\n{name}")
    print(f"MAE  = {mae:.6f}")
    print(f"RMSE = {rmse:.6f}")
    print(f"R2   = {r2:.6f}")

# ------------------------------------------------------------
# 11) Save comparison table #This saves the model comparison table and sorts it so the best RMSE is first.
# ------------------------------------------------------------
results_df = pd.DataFrame(results).sort_values(by="RMSE")
#RMSE is used here as the main winner rule because lower RMSE means smaller prediction errors.
results_file = out_dir / "window_regression_results.csv"
results_df.to_csv(results_file, index=False)

print("\nSaved:", results_file)
print(results_df)

# ------------------------------------------------------------
# 12) Pick best model and save predictions
# ------------------------------------------------------------
best_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_name]
best_pred = best_model.predict(X_test)

pred_df = pd.DataFrame({
    "runID": g_test.values,
    "ActualSeverity": y_test.values,
    "PredictedSeverity": best_pred
})
#This picks the model with the smallest RMSE and predicts again using that winne
pred_file = out_dir / "window_predictions.csv"
pred_df.to_csv(pred_file, index=False)
print("Saved:", pred_file)

print(f"\nBest model based on RMSE: {best_name}")

# ------------------------------------------------------------
# 13) Plot predicted vs actual severity
# ------------------------------------------------------------
plt.figure(figsize=(7, 6)) #This draws the predicted-vs-actual graph
plt.scatter(y_test, best_pred, alpha=0.5, s=25, color="royalblue")
mn = min(y_test.min(), best_pred.min())
mx = max(y_test.max(), best_pred.max())
plt.plot([mn, mx], [mn, mx], "r--", linewidth=2)
plt.xlabel("Actual Severity")
plt.ylabel("Predicted Severity")
plt.title(f"Window-Level Predicted vs Actual ({best_name})")
plt.grid(True, alpha=0.3)
plt.tight_layout() #If points are close to the red diagonal line, the model is good.

plot_file = out_dir / "window_predicted_vs_actual.png"
plt.savefig(plot_file, dpi=300)
plt.close()
print("Saved:", plot_file)

# ------------------------------------------------------------
# 14) Save interpretation table for best model
# ------------------------------------------------------------
# If best model is linear, save coefficients.
if best_name in ["LinearRegression", "Ridge"]:
    model_obj = best_model.named_steps["model"]
    coef_df = pd.DataFrame({
        "Feature": feature_cols,
        "Coefficient": model_obj.coef_
    })
    coef_df["AbsCoefficient"] = coef_df["Coefficient"].abs()
    coef_df = coef_df.sort_values(by="AbsCoefficient", ascending=False)
#This saves the coefficient for each feature, meaning how strongly it helps or hurts the prediction
    coef_file = out_dir / "linear_coefficients.csv"
    coef_df.to_csv(coef_file, index=False)
    print("Saved:", coef_file)
    print("\nTop coefficients:")
    print(coef_df.head(15))

# If best model is tree-based, save feature importances.
elif best_name in ["RandomForest", "GradientBoosting"]:
    model_obj = best_model.named_steps["model"]
    imp_df = pd.DataFrame({
        "Feature": feature_cols,
        "Importance": model_obj.feature_importances_
    })
    imp_df = imp_df.sort_values(by="Importance", ascending=False)
#This saves feature importance values, meaning which features the tree used most
    imp_file = out_dir / "feature_importance.csv"
    imp_df.to_csv(imp_file, index=False)
    print("Saved:", imp_file)
    print("\nTop feature importances:")
    print(imp_df.head(15))

# ------------------------------------------------------------
# 15) Finish
# ------------------------------------------------------------
print("\nDone.")
print("This is the window-level, leakage-safe regression stage.")

