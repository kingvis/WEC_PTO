from pathlib import Path  # Handle file paths in a cross-platform, readable way.
import pandas as pd  # Load and manipulate tabular CSV data.
import numpy as np  # Do numeric operations and array handling.
import matplotlib.pyplot as plt  # Create plots for model evaluation.

from sklearn.model_selection import GroupShuffleSplit  # Split data by runID so windows from one run stay together.
from sklearn.impute import SimpleImputer  # Replace missing values with a robust statistic.
from sklearn.preprocessing import StandardScaler  # Standardize features to zero mean and unit variance.
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # Evaluate regression quality.

import tensorflow as tf  # Deep learning framework used for the hybrid CNN.
from tensorflow import keras  # High-level model-building API.
from tensorflow.keras import layers  # Neural-network layers used to define the architecture.

# ------------------------------------------------------------
# 1) Paths
# ------------------------------------------------------------
base = Path(r"C:\Users\Vissal\Downloads\New_WEC_Fault_detection\WEC-Sim\demostage\Matlab")  # Project root folder.
data_file = base / "dataset_windows" / "pto_ar_features.csv"  # Input AR-feature table produced by MATLAB.
out_dir = base / "output_hybrid_cnn"  # Folder where model outputs will be written.
out_dir.mkdir(exist_ok=True)  # Create the output folder if it does not already exist.

if not data_file.exists():  # Stop early if the training data is missing.
    raise FileNotFoundError(f"Missing input file: {data_file}")  # Give a clear error message.

# ------------------------------------------------------------
# 2) Load data
# ------------------------------------------------------------
df = pd.read_csv(data_file)  # Read the CSV into a pandas DataFrame.

df["faultName"] = df["faultName"].astype(str).str.strip().str.lower()  # Normalize fault names for consistent filtering.

valid_faults = ["healthy", "pto_damping_loss", "ptodampingloss"]  # Keep only the fault types used in this study.
df = df[df["faultName"].isin(valid_faults)].copy()  # Drop any rows outside the selected fault set.

for c in df.columns:  # Convert all non-text columns to numeric so scaling and modeling work correctly.
    if c not in ["windowFile", "faultName", "runID"]:  # Preserve file/run identifiers as text.
        df[c] = pd.to_numeric(df[c], errors="coerce")  # Invalid numeric values become NaN.

df = df.dropna(subset=["severity", "runID", "Hs", "Tp"]).reset_index(drop=True)  # Remove rows missing required labels.

# ------------------------------------------------------------
# 3) Detect feature columns
# ------------------------------------------------------------
ar_prefixes = ["heave_", "relDisp_", "relVel_", "ptoForce_", "ptoPower_"]  # AR feature groups expected in the CSV.
ar_cols = []  # This will collect every AR coefficient column in order.

for prefix in ar_prefixes:  # Look for AR columns belonging to each signal family.
    cols = [c for c in df.columns if c.startswith(prefix) and c[len(prefix):].startswith("ar")]  # Keep only ar1, ar2, ... columns.
    cols = sorted(cols, key=lambda x: int(x.split("ar")[-1]))  # Sort columns by coefficient number.
    ar_cols.extend(cols)  # Append them in signal-family order.

if len(ar_cols) == 0:  # Fail fast if the input file does not contain AR features.
    raise ValueError("No AR feature columns found.")  # The model cannot run without AR inputs.

sea_cols = ["Hs", "Tp"]  # Sea-state variables added alongside the AR features.

X_ar = df[ar_cols].copy()  # AR feature matrix for the CNN branch.
X_sea = df[sea_cols].copy()  # Sea-state feature matrix for the dense branch.
y = df["severity"].astype(float).values  # Regression target: severity.
groups = df["runID"].astype(str).values  # Group label so windows from the same run stay together.

# ------------------------------------------------------------
# 4) Grouped split to avoid leakage
# ------------------------------------------------------------
splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)  # Reserve 20% of runs for testing.
tr_idx, te_idx = next(splitter.split(df, y, groups=groups))  # Split by runID, not by individual window.

X_ar_train, X_ar_test = X_ar.iloc[tr_idx].copy(), X_ar.iloc[te_idx].copy()  # Split AR features into train and test sets.
X_sea_train, X_sea_test = X_sea.iloc[tr_idx].copy(), X_sea.iloc[te_idx].copy()  # Split sea-state features the same way.
y_train, y_test = y[tr_idx], y[te_idx]  # Split the target values.
groups_train, groups_test = groups[tr_idx], groups[te_idx]  # Keep track of which runs are in each split.

# ------------------------------------------------------------
# 5) Impute and scale
# ------------------------------------------------------------
imputer_ar = SimpleImputer(strategy="median")  # Fill missing AR values with the median from the training set.
imputer_sea = SimpleImputer(strategy="median")  # Fill missing sea-state values with the median from the training set.

X_ar_train_i = imputer_ar.fit_transform(X_ar_train)  # Learn the AR medians from training data and impute it.
X_ar_test_i = imputer_ar.transform(X_ar_test)  # Apply the same AR imputer to the test data.

X_sea_train_i = imputer_sea.fit_transform(X_sea_train)  # Learn the sea-state medians from training data and impute it.
X_sea_test_i = imputer_sea.transform(X_sea_test)  # Apply the same sea-state imputer to the test data.

scaler_ar = StandardScaler()  # Scale AR coefficients to help the CNN train more smoothly.
scaler_sea = StandardScaler()  # Scale Hs and Tp so both inputs use comparable numeric ranges.

X_ar_train_s = scaler_ar.fit_transform(X_ar_train_i)  # Fit the AR scaler on training data and transform it.
X_ar_test_s = scaler_ar.transform(X_ar_test_i)  # Transform test AR data using the training scaler.

X_sea_train_s = scaler_sea.fit_transform(X_sea_train_i)  # Fit the sea-state scaler on training data and transform it.
X_sea_test_s = scaler_sea.transform(X_sea_test_i)  # Transform test sea-state data using the same scaler.

if np.isnan(X_ar_train_s).any() or np.isnan(X_ar_test_s).any():  # Guard against broken AR preprocessing.
    raise ValueError("NaNs remain in AR features after preprocessing.")  # Stop if any NaNs survive.
if np.isnan(X_sea_train_s).any() or np.isnan(X_sea_test_s).any():  # Guard against broken sea-state preprocessing.
    raise ValueError("NaNs remain in sea-state features after preprocessing.")  # Stop if any NaNs survive.

# ------------------------------------------------------------
# 6) Reshape AR input
# ------------------------------------------------------------
n_ar_signals = len(ar_prefixes)  # Count how many signal families are represented.
ar_order = 8  # Each signal family contributes eight AR coefficients.

expected_cols = n_ar_signals * ar_order  # Compute the total AR feature count we expect.
if X_ar_train_s.shape[1] != expected_cols:  # Verify the CSV has the exact AR layout the model expects.
    raise ValueError(f"Expected {expected_cols} AR columns, got {X_ar_train_s.shape[1]}")  # Fail loudly if not.

X_ar_train_cnn = X_ar_train_s.reshape(-1, n_ar_signals, ar_order)  # Reshape flat AR features into CNN-friendly blocks.
X_ar_test_cnn = X_ar_test_s.reshape(-1, n_ar_signals, ar_order)  # Do the same reshape for test data.

# ------------------------------------------------------------
# 7) Model
# ------------------------------------------------------------
ar_input = keras.Input(shape=(n_ar_signals, ar_order), name="ar_input")  # Input tensor for AR coefficients.
x1 = layers.Conv1D(32, 3, activation="relu", padding="same")(ar_input)  # First convolution learns local AR patterns.
x1 = layers.MaxPooling1D(2)(x1)  # Reduce sequence length and keep strongest responses.
x1 = layers.Dropout(0.2)(x1)  # Regularize to reduce overfitting.
x1 = layers.Conv1D(64, 3, activation="relu", padding="same")(x1)  # Deeper convolution extracts richer patterns.
x1 = layers.MaxPooling1D(2)(x1)  # Further downsample the feature map.
x1 = layers.Dropout(0.2)(x1)  # Regularize the second convolution block.
x1 = layers.Flatten()(x1)  # Convert the 2D feature map to a 1D vector.
x1 = layers.Dense(32, activation="relu", kernel_regularizer=keras.regularizers.l2(1e-4))(x1)  # Learn a compact AR representation.

sea_input = keras.Input(shape=(2,), name="sea_input")  # Input tensor for Hs and Tp.
x2 = layers.Dense(16, activation="relu")(sea_input)  # Learn a small nonlinear sea-state embedding.
x2 = layers.Dropout(0.1)(x2)  # Regularize the dense branch slightly.
x2 = layers.Dense(8, activation="relu")(x2)  # Compress sea-state information into a smaller vector.

merged = layers.Concatenate()([x1, x2])  # Combine AR and sea-state representations.
merged = layers.Dense(32, activation="relu")(merged)  # Learn interactions between the two branches.
merged = layers.Dropout(0.3)(merged)  # Regularize the combined representation.
merged = layers.Dense(16, activation="relu")(merged)  # Refine the merged features.
output = layers.Dense(1, name="severity")(merged)  # Final regression output: predicted severity.

model = keras.Model(inputs=[ar_input, sea_input], outputs=output)  # Build the Keras model from inputs to output.

model.compile(  # Configure training behavior.
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),  # Use Adam with a small learning rate.
    loss="mse",  # Train the model to minimize mean squared error.
    metrics=["mae"]  # Also track mean absolute error for easier interpretation.
)

# ------------------------------------------------------------
# 8) Training
# ------------------------------------------------------------
callbacks = [  # List of training helpers that stop or adjust learning automatically.
    keras.callbacks.EarlyStopping(  # Stop when validation loss stops improving.
        monitor="val_loss",  # Watch validation loss during training.
        patience=40,  # Allow some patience before stopping.
        restore_best_weights=True  # Restore the weights from the best epoch.
    ),
    keras.callbacks.ReduceLROnPlateau(  # Reduce the learning rate when progress stalls.
        monitor="val_loss",  # Use validation loss as the signal.
        factor=0.5,  # Cut the learning rate in half when triggered.
        patience=15,  # Wait this many epochs without improvement first.
        min_lr=1e-6  # Never shrink the learning rate below this floor.
    )
]

history = model.fit(  # Train the model on the grouped training data.
    [X_ar_train_cnn, X_sea_train_s],  # Provide both model inputs together.
    y_train,  # Supervise training with the severity target.
    validation_split=0.2,  # Hold out part of the training set for validation.
    epochs=500,  # Allow many epochs because early stopping will end training sooner if needed.
    batch_size=32,  # Use a moderate batch size for stable training.
    callbacks=callbacks,  # Enable early stopping and learning-rate scheduling.
    verbose=1  # Print training progress to the console.
)

# ------------------------------------------------------------
# 9) Evaluation
# ------------------------------------------------------------
pred = model.predict([X_ar_test_cnn, X_sea_test_s]).ravel()  # Predict severity values for the held-out runs.

mae = mean_absolute_error(y_test, pred)  # Average absolute prediction error.
rmse = np.sqrt(mean_squared_error(y_test, pred))  # Root-mean-square error.
r2 = r2_score(y_test, pred)  # Coefficient of determination.

results = pd.DataFrame([{  # Collect the final metrics in a one-row table.
    "Model": "PTOHybridCNN",  # Name of the model being evaluated.
    "MAE": mae,  # Save mean absolute error.
    "RMSE": rmse,  # Save root mean squared error.
    "R2": r2,  # Save R-squared.
    "TrainWindows": len(X_ar_train_s),  # Number of training windows.
    "TestWindows": len(X_ar_test_s),  # Number of testing windows.
    "TrainRuns": len(np.unique(groups_train)),  # Count of unique training runs.
    "TestRuns": len(np.unique(groups_test))  # Count of unique testing runs.
}])

results.to_csv(out_dir / "hybrid_results.csv", index=False)  # Save the summary metrics.

pred_df = pd.DataFrame({  # Build a table of actual vs predicted severity for each test window.
    "runID": groups_test,  # Keep the run identifier with each prediction.
    "ActualSeverity": y_test,  # Store the true severity.
    "PredictedSeverity": pred  # Store the model prediction.
})
pred_df.to_csv(out_dir / "hybrid_predictions.csv", index=False)  # Save the per-window predictions.

hist_df = pd.DataFrame({  # Package the training history for later plotting or analysis.
    "epoch": np.arange(1, len(history.history["loss"]) + 1),  # Epoch numbering starts at 1.
    "loss": history.history["loss"],  # Training loss per epoch.
    "val_loss": history.history["val_loss"],  # Validation loss per epoch.
    "mae": history.history["mae"],  # Training MAE per epoch.
    "val_mae": history.history["val_mae"]  # Validation MAE per epoch.
})
hist_df.to_csv(out_dir / "hybrid_history.csv", index=False)  # Save the training curve data.

# ------------------------------------------------------------
# 10) Plot
# ------------------------------------------------------------
plt.figure(figsize=(7, 6))  # Create a new figure for the scatter plot.
plt.scatter(y_test, pred, alpha=0.5, s=25)  # Plot actual vs predicted severity values.
mn = min(y_test.min(), pred.min())  # Find the lower bound for the diagonal reference line.
mx = max(y_test.max(), pred.max())  # Find the upper bound for the diagonal reference line.
plt.plot([mn, mx], [mn, mx], "r--")  # Draw the ideal y=x line.
plt.xlabel("Actual Severity")  # Label the x-axis.
plt.ylabel("Predicted Severity")  # Label the y-axis.
plt.title("PTO Hybrid CNN: Predicted vs Actual")  # Add a descriptive title.
plt.tight_layout()  # Prevent labels from overlapping the figure edges.
plt.savefig(out_dir / "hybrid_predicted_vs_actual.png", dpi=300)  # Save the plot as a high-resolution PNG.
plt.close()  # Close the figure to free memory.

# ------------------------------------------------------------
# 11) Save model
# ------------------------------------------------------------
model.save(out_dir / "hybrid_model.keras")  # Save the trained Keras model for later reuse.

print("Done")  # Print a simple completion message.
print(results)  # Show the final evaluation metrics.