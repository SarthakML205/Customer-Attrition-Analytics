"""
smote_balancing.py
──────────────────
Applies SMOTE (Synthetic Minority Over-sampling Technique) to the training set
using an imbalanced-learn Pipeline that chains:

    StandardScaler  →  SMOTE

Key design decisions
────────────────────
• Pipeline-based  : All steps (scaling → resampling) are encapsulated in a
                    single imblearn.pipeline.Pipeline so the entire sequence is
                    reproducible and portable to a model-training script.

• Train-only       : SMOTE is NEVER applied to val.csv or test.csv.
                    Oversampling test/val data would leak synthetic information
                    into evaluation, producing inflated metrics.

• Scaling before SMOTE : StandardScaler is fit on the imbalanced training data
                         first. SMOTE then interpolates in the scaled feature
                         space, which gives more realistic synthetic samples
                         than interpolating in raw (un-scaled) space.

• Saves two artefacts:
    data/train_smote.csv   — balanced, scaled training set (for modelling)
    scripts/smote_pipeline.pkl  — serialised Pipeline (for inference-time scaling)

Usage
─────
    python scripts/smote_balancing.py
"""

import os
import pickle
import pandas as pd
import numpy as np
from collections import Counter

from sklearn.preprocessing import StandardScaler
from imblearn.pipeline import Pipeline           # imblearn's Pipeline supports resamplers
from imblearn.over_sampling import SMOTE

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT_DIR       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR       = os.path.join(ROOT_DIR, "data")
SCRIPTS_DIR    = os.path.join(ROOT_DIR, "scripts")

TRAIN_PATH     = os.path.join(DATA_DIR, "train.csv")
OUTPUT_PATH    = os.path.join(DATA_DIR, "train_smote.csv")
PIPELINE_PATH  = os.path.join(SCRIPTS_DIR, "smote_pipeline.pkl")

# ── Config ─────────────────────────────────────────────────────────────────────
TARGET_COL     = "Churn"
RANDOM_STATE   = 42


# ══════════════════════════════════════════════════════════════════════════════
# 1.  Load training data
# ══════════════════════════════════════════════════════════════════════════════
def load_train(path: str) -> tuple[pd.DataFrame, pd.Series]:
    """
    Load train.csv and split into features X and target y.

    Returns
    -------
    X : pd.DataFrame   Feature matrix (all columns except Churn)
    y : pd.Series      Binary target (0 = No churn, 1 = Churn)
    """
    df = pd.read_csv(path)
    X  = df.drop(columns=[TARGET_COL])
    y  = df[TARGET_COL]

    print("=" * 60)
    print("  Training data loaded")
    print("=" * 60)
    print(f"  Shape            : {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"  Class distribution BEFORE SMOTE:")
    counts = Counter(y)
    total  = len(y)
    for label, count in sorted(counts.items()):
        name = "Churn" if label == 1 else "No Churn"
        print(f"    {name} ({label}) : {count:,}  ({count/total*100:.1f} %)")

    return X, y


# ══════════════════════════════════════════════════════════════════════════════
# 2.  Build the imbalanced-learn Pipeline
# ══════════════════════════════════════════════════════════════════════════════
def build_smote_pipeline(
    sampling_strategy: str | float = "auto",
    k_neighbors: int = 5,
) -> Pipeline:
    """
    Build an imblearn Pipeline:  StandardScaler → SMOTE

    Parameters
    ----------
    sampling_strategy : "auto" (balance all classes to the majority count)
                        or a float, e.g. 0.8 = ratio of minority to majority.
    k_neighbors       : Number of nearest neighbours used by SMOTE to
                        generate synthetic samples (default = 5).

    Returns
    -------
    imblearn.pipeline.Pipeline
        The unfitted pipeline, ready for fit_resample().

    Pipeline design
    ───────────────
    StandardScaler
        • Removes mean and scales to unit variance.
        • Ensures SMOTE interpolates in a well-scaled space, preventing
          high-magnitude features (e.g. TotalCharges) from dominating the
          KNN distance metric used to choose interpolation neighbours.

    SMOTE
        • For each minority-class sample, finds k nearest minority neighbours
          and synthesises new points along the connecting line segments.
        • sampling_strategy='auto' upsamples the minority class (Churn=1)
          to match the majority class count — producing a 50/50 split.
        • random_state ensures reproducible synthetic samples.
    """
    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("smote",  SMOTE(
                sampling_strategy=sampling_strategy,
                k_neighbors=k_neighbors,
                random_state=RANDOM_STATE,
            )),
        ]
    )
    return pipeline


# ══════════════════════════════════════════════════════════════════════════════
# 3.  Fit the pipeline and resample
# ══════════════════════════════════════════════════════════════════════════════
def apply_pipeline(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Fit the pipeline on (X, y) and return the resampled arrays as DataFrames.

    How imblearn's Pipeline works
    ──────────────────────────────
    • Each step except the last must be a transformer (implements fit/transform).
    • The last step must be a resampler (implements fit_resample).
    • Calling pipeline.fit_resample(X, y) chains:
        1. scaler.fit_transform(X)    → X_scaled
        2. smote.fit_resample(X_scaled, y)  → X_resampled, y_resampled

    The scaler parameters (mean, std) are learned from the ORIGINAL imbalanced
    training data — never from synthetic samples — which is the correct approach.

    Parameters
    ----------
    pipeline : fitted imblearn Pipeline
    X        : original feature DataFrame
    y        : original target Series

    Returns
    -------
    X_res : pd.DataFrame   Scaled + SMOTE-augmented features
    y_res : pd.Series      Corresponding balanced target labels
    """
    X_res_arr, y_res_arr = pipeline.fit_resample(X, y)

    # Reconstruct DataFrame with original column names
    X_res = pd.DataFrame(X_res_arr, columns=X.columns)
    y_res = pd.Series(y_res_arr, name=TARGET_COL)

    print("\n" + "=" * 60)
    print("  Pipeline applied  (Scaler → SMOTE)")
    print("=" * 60)
    print(f"  Shape BEFORE : {X.shape[0]:,} rows × {X.shape[1]} features")
    print(f"  Shape AFTER  : {X_res.shape[0]:,} rows × {X_res.shape[1]} features")

    counts = Counter(y_res)
    total  = len(y_res)
    print(f"\n  Class distribution AFTER SMOTE:")
    for label, count in sorted(counts.items()):
        name = "Churn" if label == 1 else "No Churn"
        print(f"    {name} ({label}) : {count:,}  ({count/total*100:.1f} %)")

    # Synthetic samples added
    n_synthetic = len(y_res) - len(y)
    print(f"\n  Synthetic samples added : {n_synthetic:,}")

    return X_res, y_res


# ══════════════════════════════════════════════════════════════════════════════
# 4.  Save outputs
# ══════════════════════════════════════════════════════════════════════════════
def save_outputs(
    X_res: pd.DataFrame,
    y_res: pd.Series,
    pipeline: Pipeline,
) -> None:
    """
    Save two artefacts:

    train_smote.csv
        Balanced, scaled training DataFrame (features + target column).
        Use this directly as input for model training.

    smote_pipeline.pkl
        Serialised imblearn Pipeline containing the fitted StandardScaler
        parameters (mean / std).  Apply pipeline[0] (the scaler) to
        val.csv and test.csv at inference time:

            scaler = pipeline.named_steps["scaler"]
            X_val_scaled  = scaler.transform(X_val)
            X_test_scaled = scaler.transform(X_test)
    """
    os.makedirs(os.path.dirname(OUTPUT_PATH),  exist_ok=True)
    os.makedirs(os.path.dirname(PIPELINE_PATH), exist_ok=True)

    # Combine and save CSV
    train_balanced = pd.concat([X_res, y_res], axis=1)
    train_balanced.to_csv(OUTPUT_PATH, index=False)

    # Serialise pipeline (scaler parameters needed for val/test transformation)
    with open(PIPELINE_PATH, "wb") as f:
        pickle.dump(pipeline, f)

    print("\n" + "=" * 60)
    print("  Outputs saved")
    print("=" * 60)
    print(f"  Balanced train CSV : {OUTPUT_PATH}")
    print(f"  Pipeline (pkl)     : {PIPELINE_PATH}")
    print(f"\n  ⚠  Remember: apply only pipeline['scaler'].transform()")
    print(f"     to val.csv and test.csv — NEVER fit_resample() on them.")


# ══════════════════════════════════════════════════════════════════════════════
# 5.  Master function
# ══════════════════════════════════════════════════════════════════════════════
def run_smote_pipeline(
    train_path: str = TRAIN_PATH,
    sampling_strategy: str | float = "auto",
    k_neighbors: int = 5,
) -> tuple[pd.DataFrame, pd.Series, Pipeline]:
    """
    End-to-end SMOTE balancing pipeline.

    Steps
    ─────
    1. Load train.csv
    2. Build  imblearn Pipeline (StandardScaler → SMOTE)
    3. Fit and resample
    4. Save train_smote.csv and smote_pipeline.pkl

    Parameters
    ----------
    train_path         : Path to train.csv
    sampling_strategy  : SMOTE oversampling ratio ("auto" = full balance)
    k_neighbors        : SMOTE KNN parameter

    Returns
    -------
    X_res    : Balanced, scaled feature DataFrame
    y_res    : Balanced target Series
    pipeline : Fitted imblearn Pipeline (scaler + SMOTE)
    """
    X, y         = load_train(train_path)
    pipeline     = build_smote_pipeline(sampling_strategy, k_neighbors)
    X_res, y_res = apply_pipeline(pipeline, X, y)
    save_outputs(X_res, y_res, pipeline)

    return X_res, y_res, pipeline


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    X_balanced, y_balanced, fitted_pipeline = run_smote_pipeline()

    print("\n" + "=" * 60)
    print("  Scaler parameters (from fitted pipeline)")
    print("=" * 60)
    scaler = fitted_pipeline.named_steps["scaler"]
    scaler_info = pd.DataFrame({
        "feature" : X_balanced.columns,
        "mean"    : scaler.mean_,
        "std"     : np.sqrt(scaler.var_),
    }).head(10)
    print(scaler_info.to_string(index=False))
    print("  ... (showing first 10 features only)")

    print("\n  Done. Ready for model training.\n")
