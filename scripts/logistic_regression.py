"""
Logistic Regression — Churn Prediction
======================================
Uses GridSearchCV with L1 / L2 penalties and a range of C values.
Trains on train_smote.csv (pre-scaled, SMOTE-balanced).
Validates on val.csv (scaled with a scaler fitted on train.csv).

Checkpointing: saves GridSearchCV results after each parameter combo
so that progress survives interruptions.

Outputs
-------
  models/logistic_regression_best.pkl    — fitted best estimator
  models/logistic_regression_scaler.pkl  — StandardScaler (for inference)
  models/logistic_regression_results.csv — full CV results table
"""

import os
import sys
import json
import pickle
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, classification_report, confusion_matrix,
    accuracy_score, f1_score
)
import joblib

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR     = os.path.dirname(SCRIPT_DIR)
DATA_DIR     = os.path.join(ROOT_DIR, "data")
MODELS_DIR   = os.path.join(ROOT_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

TRAIN_SMOTE  = os.path.join(DATA_DIR, "train_smote.csv")
TRAIN_RAW    = os.path.join(DATA_DIR, "train.csv")
VAL_DATA     = os.path.join(DATA_DIR, "val.csv")

CHECKPOINT   = os.path.join(MODELS_DIR, "lr_checkpoint.pkl")
FINAL_MODEL  = os.path.join(MODELS_DIR, "logistic_regression_best.pkl")
SCALER_PATH  = os.path.join(MODELS_DIR, "logistic_regression_scaler.pkl")
RESULTS_CSV  = os.path.join(MODELS_DIR, "logistic_regression_results.csv")

TARGET = "Churn"

# ── Hyperparameter grid ────────────────────────────────────────────────────────
PARAM_GRID = {
    "C"      : [0.01, 0.1, 1, 10, 100],
    "penalty": ["l1", "l2"],
    "solver" : ["liblinear"],   # only solver that supports both l1 and l2
}

N_CV_FOLDS   = 5
SCORING      = "roc_auc"
RANDOM_STATE = 42


# ═══════════════════════════════════════════════════════════════════════════════
def load_and_prepare_data():
    """
    Returns
    -------
    X_train : pd.DataFrame   — pre-scaled SMOTE training features
    y_train : pd.Series      — SMOTE training labels
    X_val   : pd.DataFrame   — val features scaled with the train scaler
    y_val   : pd.Series      — val labels
    scaler  : StandardScaler — fitted on original train.csv (for inference)
    """
    print("─" * 60)
    print(" Loading data …")
    print("─" * 60)

    # SMOTE training set (already scaled by smote_balancing.py)
    smote_df = pd.read_csv(TRAIN_SMOTE)
    X_train  = smote_df.drop(columns=[TARGET])
    y_train  = smote_df[TARGET]
    print(f"  train_smote  : {X_train.shape[0]:,} rows × {X_train.shape[1]} features"
          f" | churn rate: {y_train.mean()*100:.1f} %")

    # Fit scaler on ORIGINAL (unscaled) train.csv — used to transform val/test
    train_raw_df    = pd.read_csv(TRAIN_RAW)
    X_train_raw     = train_raw_df.drop(columns=[TARGET])
    X_train_raw     = X_train_raw.astype(float)          # bool → float

    scaler = StandardScaler()
    scaler.fit(X_train_raw)                              # fit on train only

    # Val set — scale with the fitted scaler
    val_df  = pd.read_csv(VAL_DATA)
    X_val   = val_df.drop(columns=[TARGET]).astype(float)
    y_val   = val_df[TARGET]

    # Align columns (same order as train_smote)
    X_val   = X_val[X_train.columns]
    X_val_scaled = pd.DataFrame(
        scaler.transform(X_val),
        columns=X_train.columns
    )

    print(f"  val          : {X_val_scaled.shape[0]:,} rows × {X_val_scaled.shape[1]} features"
          f" | churn rate: {y_val.mean()*100:.1f} %")

    # Save scaler for downstream inference
    joblib.dump(scaler, SCALER_PATH)
    print(f"  Scaler saved → {SCALER_PATH}")
    print()

    return X_train, y_train, X_val_scaled, y_val, scaler


def run_grid_search(X_train, y_train):
    """
    Run GridSearchCV with checkpointing.
    If a checkpoint exists from a previous run, load and return it.
    """
    print("─" * 60)
    print(" GridSearchCV — Logistic Regression")
    print("─" * 60)

    total_combos = 1
    for v in PARAM_GRID.values():
        total_combos *= len(v)
    print(f"  Parameter grid  : {PARAM_GRID}")
    print(f"  Total combos    : {total_combos} × {N_CV_FOLDS} folds = "
          f"{total_combos * N_CV_FOLDS} fits")
    print(f"  Scoring         : {SCORING}")
    print()

    # ── Checkpoint: resume if available ───────────────────────────────────────
    if os.path.exists(CHECKPOINT):
        print(f"  [CHECKPOINT FOUND] Loading from {CHECKPOINT}")
        grid_search = joblib.load(CHECKPOINT)
        print(f"  Best params  : {grid_search.best_params_}")
        print(f"  Best CV AUC  : {grid_search.best_score_:.4f}")
        return grid_search

    # ── Fresh run ─────────────────────────────────────────────────────────────
    cv = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    base_estimator = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )

    grid_search = GridSearchCV(
        estimator=base_estimator,
        param_grid=PARAM_GRID,
        cv=cv,
        scoring=SCORING,
        refit=True,
        n_jobs=-1,
        verbose=2,
        return_train_score=True,
    )

    print("  Fitting …")
    t0 = time.time()
    grid_search.fit(X_train, y_train)
    elapsed = time.time() - t0

    # ── Save checkpoint immediately after completion ───────────────────────────
    joblib.dump(grid_search, CHECKPOINT)
    print(f"\n  [CHECKPOINT SAVED] → {CHECKPOINT}")
    print(f"  Search time  : {elapsed:.1f} s")
    print(f"  Best params  : {grid_search.best_params_}")
    print(f"  Best CV AUC  : {grid_search.best_score_:.4f}")

    return grid_search


def evaluate_model(model, X_val, y_val):
    """Print a full evaluation report on the validation set."""
    print()
    print("─" * 60)
    print(" Validation Set Evaluation")
    print("─" * 60)

    y_pred      = model.predict(X_val)
    y_proba     = model.predict_proba(X_val)[:, 1]

    auc         = roc_auc_score(y_val, y_proba)
    acc         = accuracy_score(y_val, y_pred)
    f1_macro    = f1_score(y_val, y_pred, average="macro")
    f1_churn    = f1_score(y_val, y_pred, pos_label=1)

    print(f"  ROC-AUC        : {auc:.4f}")
    print(f"  Accuracy       : {acc:.4f}")
    print(f"  F1 (macro)     : {f1_macro:.4f}")
    print(f"  F1 (churn=1)   : {f1_churn:.4f}")
    print()
    print("  Classification Report:")
    print(classification_report(y_val, y_pred, target_names=["No Churn", "Churn"]))
    print("  Confusion Matrix:")
    cm = confusion_matrix(y_val, y_pred)
    print(f"    TN={cm[0,0]}  FP={cm[0,1]}")
    print(f"    FN={cm[1,0]}  TP={cm[1,1]}")

    return {"roc_auc": auc, "accuracy": acc, "f1_macro": f1_macro, "f1_churn": f1_churn}


def save_results(grid_search, metrics):
    """Save CV results table and final model."""
    # CV results table
    results_df = pd.DataFrame(grid_search.cv_results_)
    results_df = results_df.sort_values("mean_test_score", ascending=False)
    results_df.to_csv(RESULTS_CSV, index=False)
    print(f"\n  CV results saved → {RESULTS_CSV}")

    # Final model
    joblib.dump(grid_search.best_estimator_, FINAL_MODEL)
    print(f"  Final model saved → {FINAL_MODEL}")

    # Clean up checkpoint
    if os.path.exists(CHECKPOINT):
        os.remove(CHECKPOINT)
        print(f"  Checkpoint removed (training complete).")


def print_banner(title):
    width = 60
    print("\n" + "═" * width)
    print(f"  {title}")
    print("═" * width)


# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print_banner("Logistic Regression — Churn Prediction Pipeline")
    print(f"  Data dir   : {DATA_DIR}")
    print(f"  Models dir : {MODELS_DIR}")

    # 1. Load data
    X_train, y_train, X_val, y_val, scaler = load_and_prepare_data()

    # 2. Grid search
    grid_search = run_grid_search(X_train, y_train)

    # 3. Evaluate best model on validation set
    metrics = evaluate_model(grid_search.best_estimator_, X_val, y_val)

    # 4. Save everything
    print()
    print("─" * 60)
    print(" Saving Artefacts")
    print("─" * 60)
    save_results(grid_search, metrics)

    print()
    print("═" * 60)
    print("  DONE — Logistic Regression training complete.")
    print(f"  Best params : {grid_search.best_params_}")
    print(f"  Val ROC-AUC : {metrics['roc_auc']:.4f}")
    print("═" * 60)
