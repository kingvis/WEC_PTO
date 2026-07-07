
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

# ============================================================
# PTO DAMPING-LOSS SEVERITY REGRESSION USING PHYSICAL FEATURES
# ============================================================
# This script reads physical_features.csv, trains several
# regression models, compares their performance, and saves:
#   1) model comparison table
#   2) predictions from the best model
#   3) feature importance (if Random Forest is best)
#
# IMPORTANT:
# - This version is for the CURRENT file you created:
#     physical_features.csv
# - That file currently has ONE ROW PER RUN (25 rows total).
# - So a normal train/test split is acceptable for now.
# - Later, when you move to WINDOW-LEVEL data, you MUST switch
#   to GroupShuffleSplit using runID to avoid data leakage.
# ============================================================

# ------------------------------------------------------------
# 1) Set the folder that contains physical_features.csv
# ------------------------------------------------------------
# Change this path only if you move the CSV to another folder.
base = Path(r"C:\Users\Vissal\Downloads\New_WEC_Fault_detection\WEC-Sim\demostage\Matlab\dataset_windows")

# Input feature file
csv_file = base / "physical_features.csv"

# Output folder for results
output_dir = base / "output_physical_regression"
output_dir.mkdir(exist_ok=True)

# ------------------------------------------------------------
# 2) Load the feature table
# ------------------------------------------------------------
if not csv_file.exists():
    raise FileNotFoundError(f"Could not find file: {csv_file}")

df = pd.read_csv(csv_file)

print("Loaded file:", csv_file)
print("Shape:", df.shape)
print("Columns:", list(df.columns))

# ------------------------------------------------------------
# 3) Clean labels and keep only PTO-related rows
# ------------------------------------------------------------
# Healthy and PTO damping-loss runs are the only rows needed.
df["faultName"] = df["faultName"].astype(str).str.strip().str.lower()

valid_faults = ["healthy", "pto_damping_loss", "ptodampingloss"]
df = df[df["faultName"].isin(valid_faults)].copy()

print("Rows after PTO-only filtering:", len(df))
print(df[["faultName", "severity"]].head())

# ------------------------------------------------------------
# 4) Convert numeric columns safely
# ------------------------------------------------------------
# These columns are labels / identifiers and should stay as text.
non_numeric_cols = ["fileName", "faultName", "runID"]

for col in df.columns:
    if col not in non_numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# ------------------------------------------------------------
# 5) Define the regression target
# ------------------------------------------------------------
# severity is continuous: 1.0 = healthy, 0.2 = severe damping loss.
y = df["severity"].astype(float)

# ------------------------------------------------------------
# 6) Build the physical feature list automatically
# ------------------------------------------------------------
# We include sea-state descriptors (Hs, Tp) plus all physical
# statistics produced from signals such as heave, relVel,
# ptoForce, ptoPower, etc.
physical_stat_cols = [
    c for c in df.columns
    if c.endswith(("_mean", "_std", "_rms", "_pp", "_maxabs", "_specEnergy"))
]

feature_cols = ["Hs", "Tp"] + physical_stat_cols

# Optional: print feature names so you can inspect them.
print("\nFeature columns used:")
for c in feature_cols:
    print(" -", c)

X = df[feature_cols].copy()

# ------------------------------------------------------------
# 7) Train-test split
# ------------------------------------------------------------
# CURRENT STAGE: one row per run -> standard split is acceptable.
# FUTURE WINDOW-LEVEL STAGE: replace with GroupShuffleSplit(runID).
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("\nTrain size:", X_train.shape)
print("Test size :", X_test.shape)

# ------------------------------------------------------------
# 8) Preprocessing
# ------------------------------------------------------------
# Fill any missing numeric values using the median.
# This is useful if some features are missing in a few rows.
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, feature_cols)
    ]
)

# ------------------------------------------------------------
# 9) Define regression models to compare
# ------------------------------------------------------------
# DummyMean gives a no-skill baseline.
# Linear/Ridge give simple interpretable baselines.
# RandomForest and GradientBoosting capture nonlinear patterns.
models = {
    "DummyMean": DummyRegressor(strategy="mean"),
    "LinearRegression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0, random_state=42),
    "RandomForest": RandomForestRegressor(
        n_estimators=300,
        random_state=42
    ),
    "GradientBoosting": GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )
}

# ------------------------------------------------------------
# 10) Train each model and evaluate it
# ------------------------------------------------------------
results = []
trained_models = {}

for name, model in models.items():
    pipe = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", model)
    ])

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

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
    print(f"MAE  = {mae:.4f}")
    print(f"RMSE = {rmse:.4f}")
    print(f"R2   = {r2:.4f}")

# ------------------------------------------------------------
# 11) Save model comparison table
# ------------------------------------------------------------
results_df = pd.DataFrame(results).sort_values(by="RMSE")
results_file = output_dir / "severity_physical_regression_results.csv"
results_df.to_csv(results_file, index=False)

print("\nSaved:", results_file)
print(results_df)

# ------------------------------------------------------------
# 12) Pick the best model based on RMSE
# ------------------------------------------------------------
best_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_name]

print(f"\nBest model based on RMSE: {best_name}")

# ------------------------------------------------------------
# 13) Save predictions from the best model
# ------------------------------------------------------------
best_pred = best_model.predict(X_test)

pred_df = pd.DataFrame({
    "ActualSeverity": y_test.values,
    "PredictedSeverity": best_pred
})

pred_file = output_dir / "severity_physical_predictions.csv"
pred_df.to_csv(pred_file, index=False)
print("Saved:", pred_file)

# ------------------------------------------------------------
# 14) Save feature importance if Random Forest is best
# ------------------------------------------------------------
if best_name == "RandomForest":
    rf = best_model.named_steps["model"]
    importances = rf.feature_importances_

    imp_df = pd.DataFrame({
        "Feature": feature_cols,
        "Importance": importances
    }).sort_values(by="Importance", ascending=False)

    imp_file = output_dir / "rf_feature_importance.csv"
    imp_df.to_csv(imp_file, index=False)

    print("Saved:", imp_file)
    print("\nTop feature importances:")
    print(imp_df.head(15))

# ------------------------------------------------------------
# 15) Final note for your thesis workflow
# ------------------------------------------------------------
print("\nDone.")
print("This run uses RUN-LEVEL physical features.")
print("Next thesis upgrade: create WINDOW-LEVEL physical features and")
print("switch to GroupShuffleSplit using runID for leakage-safe testing.")


