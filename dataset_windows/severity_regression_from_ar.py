# severity_regression_from_ar.py

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

# 1. Load data
df = pd.read_csv("ar_features.csv")

# 2. Clean fault names if needed
df["faultName"] = df["faultName"].astype(str).str.strip().str.lower()

# Optional: keep only PTO-related rows
# If you want all rows, comment this line out
df = df[df["faultName"].isin(["healthy", "ptodampingloss", "pto_damping_loss"])].copy()

# 3. Define target
y = df["severity"].astype(float)

# 4. Define feature columns
feature_cols = [
    "Hs", "Tp", "bestOrder", "residualVar",
    "ar1", "ar2", "ar3", "ar4", "ar5",
    "ar6", "ar7", "ar8", "ar9", "ar10"
]

X = df[feature_cols].copy()

# 5. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Preprocessing: fill missing AR coefficients with median
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, feature_cols)
    ]
)

# 7. Models
models = {
    "DummyMean": DummyRegressor(strategy="mean"),
    "LinearRegression": LinearRegression(),
    "RandomForest": RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        random_state=42
    ),
    "GradientBoosting": GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )
}

# 8. Train and evaluate
results = []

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
    
    print(f"\n{name}")
    print(f"MAE  = {mae:.4f}")
    print(f"RMSE = {rmse:.4f}")
    print(f"R2   = {r2:.4f}")

# 9. Save results table
results_df = pd.DataFrame(results).sort_values(by="RMSE")
results_df.to_csv("severity_regression_results.csv", index=False)

print("\nSaved: severity_regression_results.csv")
print(results_df)

# 10. Train best model again for feature importance if RandomForest wins
best_name = results_df.iloc[0]["Model"]
print(f"\nBest model based on RMSE: {best_name}")

if best_name == "RandomForest":
    best_model = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=300,
            max_depth=None,
            random_state=42
        ))
    ])
    best_model.fit(X_train, y_train)
    
    rf = best_model.named_steps["model"]
    importances = rf.feature_importances_
    
    imp_df = pd.DataFrame({
        "Feature": feature_cols,
        "Importance": importances
    }).sort_values(by="Importance", ascending=False)
    
    imp_df.to_csv("rf_feature_importance.csv", index=False)
    print("\nSaved: rf_feature_importance.csv")
    print(imp_df)

# 11. Save prediction file for best-performing model
if best_name == "DummyMean":
    best_model = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", DummyRegressor(strategy="mean"))
    ])
elif best_name == "LinearRegression":
    best_model = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", LinearRegression())
    ])
elif best_name == "RandomForest":
    best_model = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=300,
            max_depth=None,
            random_state=42
        ))
    ])
else:
    best_model = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", GradientBoostingRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=3,
            random_state=42
        ))
    ])

best_model.fit(X_train, y_train)
best_pred = best_model.predict(X_test)

pred_df = pd.DataFrame({
    "ActualSeverity": y_test.values,
    "PredictedSeverity": best_pred
})

pred_df.to_csv("severity_predictions.csv", index=False)
print("\nSaved: severity_predictions.csv")