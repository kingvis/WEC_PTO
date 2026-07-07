from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression

# ============================================================
# ANALYZE LINEAR REGRESSION FOR PTO SEVERITY USING
# RUN-LEVEL PHYSICAL FEATURES
# ============================================================

# ---------------------------
# 1) File and folder paths
# ---------------------------
base = Path(r"C:\Users\Vissal\Downloads\New_WEC_Fault_detection\WEC-Sim\demostage\Matlab\dataset_windows")
csv_file = base / "physical_features.csv"
output_dir = base / "output_physical_regression"
output_dir.mkdir(exist_ok=True)

# ---------------------------
# 2) Load data
# ---------------------------
if not csv_file.exists():
    raise FileNotFoundError(f"Could not find: {csv_file}")

df = pd.read_csv(csv_file)

print("Loaded:", csv_file)
print("Shape:", df.shape)

# ---------------------------
# 3) Keep only healthy + PTO damping loss
# ---------------------------
df["faultName"] = df["faultName"].astype(str).str.strip().str.lower()
valid_faults = ["healthy", "pto_damping_loss", "ptodampingloss"]
df = df[df["faultName"].isin(valid_faults)].copy()

print("Filtered rows:", len(df))

# ---------------------------
# 4) Convert numeric columns
# ---------------------------
non_numeric_cols = ["fileName", "faultName", "runID"]
for col in df.columns:
    if col not in non_numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# ---------------------------
# 5) Define target and features
# ---------------------------
y = df["severity"].astype(float)

physical_stat_cols = [
    c for c in df.columns
    if c.endswith(("_mean", "_std", "_rms", "_pp", "_maxabs", "_specEnergy"))
]

feature_cols = ["Hs", "Tp"] + physical_stat_cols
X = df[feature_cols].copy()

print("\nUsing features:")
for c in feature_cols:
    print(" -", c)

# ---------------------------
# 6) Train/test split
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------
# 7) Preprocessing
# ---------------------------
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, feature_cols)
    ]
)

# ---------------------------
# 8) Linear Regression model
# ---------------------------
model = LinearRegression()

pipe = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("model", model)
])

pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)

# ---------------------------
# 9) Metrics
# ---------------------------
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nLinear Regression Results")
print(f"MAE  = {mae:.6f}")
print(f"RMSE = {rmse:.6f}")
print(f"R2   = {r2:.6f}")

# ---------------------------
# 10) Save predictions
# ---------------------------
pred_df = pd.DataFrame({
    "ActualSeverity": y_test.values,
    "PredictedSeverity": y_pred
})

pred_file = output_dir / "linear_regression_predictions.csv"
pred_df.to_csv(pred_file, index=False)
print("Saved:", pred_file)

# ---------------------------
# 11) Extract coefficients
# ---------------------------
lr_model = pipe.named_steps["model"]
coef_df = pd.DataFrame({
    "Feature": feature_cols,
    "Coefficient": lr_model.coef_
})

coef_df["AbsCoefficient"] = coef_df["Coefficient"].abs()
coef_df = coef_df.sort_values(by="AbsCoefficient", ascending=False)

coef_file = output_dir / "linear_regression_coefficients.csv"
coef_df.to_csv(coef_file, index=False)
print("Saved:", coef_file)

print("\nTop coefficients:")
print(coef_df.head(15))

# ---------------------------
# 12) Save metrics table
# ---------------------------
metrics_df = pd.DataFrame([{
    "Model": "LinearRegression",
    "MAE": mae,
    "RMSE": rmse,
    "R2": r2
}])

metrics_file = output_dir / "linear_regression_metrics.csv"
metrics_df.to_csv(metrics_file, index=False)
print("Saved:", metrics_file)

# ---------------------------
# 13) Plot: predicted vs actual
# ---------------------------
plt.figure(figsize=(7, 6))
plt.scatter(y_test, y_pred, color="royalblue", s=70)
min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2)
plt.xlabel("Actual Severity")
plt.ylabel("Predicted Severity")
plt.title("Predicted vs Actual Severity (Linear Regression)")
plt.grid(True, alpha=0.3)
plt.tight_layout()

pred_plot_file = output_dir / "predicted_vs_actual.png"
plt.savefig(pred_plot_file, dpi=300)
plt.close()
print("Saved:", pred_plot_file)

# ---------------------------
# 14) Plot: top coefficients
# ---------------------------
top_coef = coef_df.head(15).copy()
top_coef = top_coef.sort_values(by="Coefficient")

plt.figure(figsize=(10, 7))
colors = ["crimson" if c < 0 else "seagreen" for c in top_coef["Coefficient"]]
plt.barh(top_coef["Feature"], top_coef["Coefficient"], color=colors)
plt.xlabel("Coefficient Value")
plt.ylabel("Feature")
plt.title("Top 15 Linear Regression Coefficients")
plt.grid(True, axis="x", alpha=0.3)
plt.tight_layout()

coef_plot_file = output_dir / "top15_linear_coefficients.png"
plt.savefig(coef_plot_file, dpi=300)
plt.close()
print("Saved:", coef_plot_file)

print("\nDone.")
print("Open the CSV files and PNG plots inside:")
print(output_dir)