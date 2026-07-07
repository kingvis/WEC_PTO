
from pathlib import Path
import pandas as pd
import numpy as np

# ============================================================
# WINDOW-LEVEL FEATURE EXTRACTION FOR PTO DAMPING-LOSS STUDY
# ============================================================
# PURPOSE
# -------
# This script converts each CLEANED time-series run CSV into many
# overlapping windows, then computes summary features for every
# window. The result is one ML-ready CSV where each row = one window.
#
# INPUT
# -----
# Folder containing cleaned/downsampled run CSV files:
#   ...\Matlab\dataset_5hz
#
# OUTPUT
# ------
# One combined feature table saved to:
#   ...\Matlab\dataset_windows\window_features.csv
#
# WHY THIS IS IMPORTANT
# ---------------------
# Your current run-level dataset has only 25 samples (one row per run).
# Windowing turns each long run into many labeled samples, which gives a
# much stronger dataset for machine learning.
#
# PIPELINE STAGE
# --------------
# WEC-Sim raw runs  ->  downsampleRuns.m  ->  dataset_5hz
# dataset_5hz       ->  THIS SCRIPT       ->  dataset_windows/window_features.csv
#
# NEXT STEP AFTER THIS
# --------------------
# Train the regression model using GroupShuffleSplit with runID, so
# windows from the same run never appear in both train and test sets.
# ============================================================

# ------------------------------------------------------------
# 1) Set folders
# ------------------------------------------------------------
base = Path(r"C:\Users\Vissal\Downloads\New_WEC_Fault_detection\WEC-Sim\demostage\Matlab")

# IMPORTANT:
# Your cleaned/downsampled files are in dataset_5hz (with underscore).
src_dir = base / "dataset_windows"

# Output folder for window-level feature table
out_dir = base / "dataset_windows"
out_dir.mkdir(exist_ok=True)

# Final output file
out_file = out_dir / "window_features.csv"

# ------------------------------------------------------------
# 2) Window settings
# ------------------------------------------------------------
# Cleaned files are at 5 Hz based on downsampleRuns.m.
# A 40-second window gives 200 samples.
# A 20-second step gives 50% overlap.
fs = 5
window_sec = 40
step_sec = 20
window_len = int(window_sec * fs)
step_len = int(step_sec * fs)

# ------------------------------------------------------------
# 3) Signal columns to use
# ------------------------------------------------------------
# Different earlier scripts used slightly different column names.
# So we define a mapping from a STANDARD internal name to possible
# CSV column name variants. The script will auto-detect whichever one
# exists in each file.
column_aliases = {
    "time": ["time_s", "time", "Time", "t", "times"],
    "surge": ["surge_m", "surgem", "surge"],
    "heave": ["heave_m", "heavem", "heave"],
    "pitch": ["pitch_rad", "pitchrad", "pitch"],
    "relDisp": ["relDisp_m", "relDispm", "relDisp"],
    "relVel": ["relVel_mps", "relVelmps", "relVel"],
    "ptoForce": ["ptoForce_N", "ptoForceN", "ptoForce"],
    "ptoPower": ["ptoPower_W", "ptoPowerW", "ptoPower"],
    "faultName": ["faultName"],
    "severity": ["severity"],
    "Hs": ["Hs"],
    "Tp": ["Tp"],
    "runID": ["runID"]
}

# Signal keys only (the actual time-series channels used for features)
signal_keys = ["surge", "heave", "pitch", "relDisp", "relVel", "ptoForce", "ptoPower"]

# ------------------------------------------------------------
# 4) Helper functions
# ------------------------------------------------------------
def find_existing_column(df, candidates):
    """Return the first matching column name from a list of aliases."""
    for c in candidates:
        if c in df.columns:
            return c
    return None


def rms(x):
    """Root-mean-square without extra toolboxes."""
    x = np.asarray(x, dtype=float)
    return float(np.sqrt(np.mean(x ** 2)))


def spec_energy(x):
    """Simple spectral-energy proxy from FFT magnitude squared."""
    x = np.asarray(x, dtype=float)
    x = x - np.mean(x)
    X = np.fft.rfft(x)
    return float(np.sum(np.abs(X) ** 2) / len(x))


def zcr(x):
    """Zero-crossing rate: useful for oscillatory signals."""
    x = np.asarray(x, dtype=float)
    s = np.sign(x)
    return float(np.mean(np.abs(np.diff(s)) > 0))


# ------------------------------------------------------------
# 5) Find input CSV files
# ------------------------------------------------------------
# Use *.csv instead of run*.csv so the script is more robust to naming.
# If needed, you can filter further later.
files = sorted(
    [f for f in src_dir.glob("*.*")
     if f.suffix.lower() in [".csv", ".xlsx", ".xls"]
     and not f.name.lower().startswith("all_runs")]
)

if not src_dir.exists():
    raise FileNotFoundError(f"Input folder does not exist: {src_dir}")

if not files:
    raise FileNotFoundError(f"No CSV files found in {src_dir}")

print(f"Found {len(files)} CSV files in: {src_dir}")

# ------------------------------------------------------------
# 6) Process each file into overlapping windows
# ------------------------------------------------------------
rows = []
processed_files = 0
skipped_files = 0

for f in files:
    print(f"\nProcessing: {f.name}")
    df = pd.read_csv(f)

    # --------------------------------------------------------
    # 6a) Resolve actual column names from aliases
    # --------------------------------------------------------
    resolved = {}
    missing_keys = []

    for key, aliases in column_aliases.items():
        col = find_existing_column(df, aliases)
        if col is None:
            missing_keys.append(key)
        else:
            resolved[key] = col

    if missing_keys:
        print(f"  Skipped: missing columns for keys {missing_keys}")
        skipped_files += 1
        continue

    # --------------------------------------------------------
    # 6b) Clean label columns
    # --------------------------------------------------------
    df = df.copy()
    df[resolved["faultName"]] = df[resolved["faultName"]].astype(str).str.strip().str.lower()

    # --------------------------------------------------------
    # 6c) Convert all signal columns to numeric
    # --------------------------------------------------------
    for key in ["time"] + signal_keys + ["severity", "Hs", "Tp", "runID"]:
        df[resolved[key]] = pd.to_numeric(df[resolved[key]], errors="coerce")

    # Drop rows with missing values in any required field
    required_actual_cols = [resolved[k] for k in ["time"] + signal_keys + ["severity", "Hs", "Tp", "runID"]]
    df = df.dropna(subset=required_actual_cols).reset_index(drop=True)

    n = len(df)
    if n < window_len:
        print(f"  Skipped: only {n} rows, smaller than one window ({window_len})")
        skipped_files += 1
        continue

    # --------------------------------------------------------
    # 6d) Slide a window through the file
    # --------------------------------------------------------
    local_count = 0

    for start in range(0, n - window_len + 1, step_len):
        end = start + window_len
        w = df.iloc[start:end].copy()

        row = {
            "sourceFile": f.name,
            "windowStartIdx": start,
            "windowEndIdx": end - 1,
            "timeStart": float(w[resolved["time"]].iloc[0]),
            "timeEnd": float(w[resolved["time"]].iloc[-1]),
            "faultName": str(w[resolved["faultName"]].iloc[0]),
            "severity": float(w[resolved["severity"]].iloc[0]),
            "Hs": float(w[resolved["Hs"]].iloc[0]),
            "Tp": float(w[resolved["Tp"]].iloc[0]),
            "runID": int(w[resolved["runID"]].iloc[0]),
        }

        # ----------------------------------------------------
        # Compute summary features for each signal in the window
        # ----------------------------------------------------
        for key in signal_keys:
            actual_col = resolved[key]
            x = w[actual_col].to_numpy(dtype=float)

            # Use the standard internal key in output names so the
            # feature table stays consistent regardless of input naming.
            row[f"{key}_mean"] = float(np.mean(x))
            row[f"{key}_std"] = float(np.std(x, ddof=1))
            row[f"{key}_rms"] = float(rms(x))
            row[f"{key}_pp"] = float(np.max(x) - np.min(x))
            row[f"{key}_maxabs"] = float(np.max(np.abs(x)))
            row[f"{key}_specEnergy"] = float(spec_energy(x))
            row[f"{key}_zcr"] = float(zcr(x))

        rows.append(row)
        local_count += 1

    print(f"  Windows created: {local_count}")
    processed_files += 1

# ------------------------------------------------------------
# 7) Save final combined window-feature table
# ------------------------------------------------------------
if not rows:
    raise RuntimeError("No window features were created. Check your input files and column names.")

window_df = pd.DataFrame(rows)
window_df = window_df.sort_values(["runID", "timeStart", "sourceFile"]).reset_index(drop=True)
window_df.to_csv(out_file, index=False)

# ------------------------------------------------------------
# 8) Print a useful summary
# ------------------------------------------------------------
print("\n============================================================")
print("Window feature extraction completed successfully")
print("============================================================")
print(f"Processed files : {processed_files}")
print(f"Skipped files   : {skipped_files}")
print(f"Total windows   : {len(window_df)}")
print(f"Output file     : {out_file}")

print("\nWindows per runID:")
print(window_df.groupby("runID").size())

print("\nFirst few rows:")
print(window_df.head())
