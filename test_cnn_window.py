from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

base = Path(r"C:\Users\Vissal\Downloads\New_WEC_Fault_detection\WEC-Sim\demostage\Matlab")
data_file = base / "dataset_windows" / "window_features.csv"
out_dir = base / "output_cnn_test"
out_dir.mkdir(exist_ok=True)

if not data_file.exists():
    raise FileNotFoundError(f"Missing: {data_file}")

df = pd.read_csv(data_file)
df["faultName"] = df["faultName"].astype(str).str.strip().str.lower()
df = df[df["faultName"].isin(["healthy", "pto_damping_loss", "ptodampingloss"])].copy()
if "sourceFile" in df.columns:
    df = df[~df["sourceFile"].astype(str).str.lower().str.startswith("all_runs")].copy()

for c in df.columns:
    if c not in ["sourceFile", "faultName"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
df = df.dropna(subset=["severity", "runID", "Hs", "Tp"]).reset_index(drop=True)

exclude = {"sourceFile","windowStartIdx","windowEndIdx","timeStart","timeEnd","faultName","severity","runID"}
feature_cols = [c for c in df.columns if c not in exclude]
X = df[feature_cols].copy()
y = df["severity"].astype(float).values
run = df["runID"].astype(int).values

splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
tr_idx, te_idx = next(splitter.split(X, y, groups=run))
X_train, X_test = X.iloc[tr_idx].copy(), X.iloc[te_idx].copy()
y_train, y_test = y[tr_idx], y[te_idx]
run_train, run_test = run[tr_idx], run[te_idx]

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

X_train_cnn = X_train_s[..., np.newaxis]
X_test_cnn = X_test_s[..., np.newaxis]

model = keras.Sequential([
    layers.Input(shape=(X_train_cnn.shape[1], 1)),
    layers.Conv1D(16, 3, activation='relu', padding='same'),
    layers.MaxPooling1D(2),
    layers.Dropout(0.3),
    layers.Conv1D(32, 3, activation='relu', padding='same'),
    layers.GlobalAveragePooling1D(),
    layers.Dense(16, activation='relu', kernel_regularizer=keras.regularizers.l2(1e-4)),
    layers.Dropout(0.4),
    layers.Dense(1)
])
model.compile(optimizer=keras.optimizers.Adam(1e-3), loss='mse', metrics=['mae'])
cb = [keras.callbacks.EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)]
hist = model.fit(X_train_cnn, y_train, validation_split=0.2, epochs=200, batch_size=32, callbacks=cb, verbose=1)

pred = model.predict(X_test_cnn).ravel()
mae = mean_absolute_error(y_test, pred)
rmse = np.sqrt(mean_squared_error(y_test, pred))
r2 = r2_score(y_test, pred)

pd.DataFrame([{"Model":"CNN1D","MAE":mae,"RMSE":rmse,"R2":r2,"TrainWindows":len(X_train),"TestWindows":len(X_test),"TrainRuns":len(np.unique(run_train)),"TestRuns":len(np.unique(run_test))}]).to_csv(out_dir / "cnn_results.csv", index=False)
pd.DataFrame({"runID":run_test, "ActualSeverity":y_test, "PredictedSeverity":pred}).to_csv(out_dir / "cnn_predictions.csv", index=False)

plt.figure(figsize=(7,6))
plt.scatter(y_test, pred, alpha=0.5)
mn, mx = min(y_test.min(), pred.min()), max(y_test.max(), pred.max())
plt.plot([mn,mx],[mn,mx],'r--')
plt.xlabel('Actual Severity')
plt.ylabel('Predicted Severity')
plt.title('CNN Test: Predicted vs Actual')
plt.tight_layout()
plt.savefig(out_dir / 'cnn_predicted_vs_actual.png', dpi=300)
plt.close()

pd.DataFrame({"epoch": np.arange(1, len(hist.history['loss'])+1), "loss": hist.history['loss'], "val_loss": hist.history['val_loss'], "mae": hist.history['mae'], "val_mae": hist.history['val_mae']}).to_csv(out_dir / 'cnn_history.csv', index=False)

print('done', mae, rmse, r2)
