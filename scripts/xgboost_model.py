"""
XGBoost — Churn Prediction
===========================
Uses GridSearchCV with the learning_rate, max_depth, colsample_bytree,
and n_estimators hyperparameters.
Trains on train_smote.csv (pre-scaled, SMOTE-balanced).
Validates on val.csv (scaled with a scaler fitted on train.csv).

Grid: 2 × 2 × 2 × 2 = 16 combos × 5 folds = 80 fits

Key XGBoost concepts
--------------------
  learning_rate  — step shrinkage at each boosting round; lower = more robust
  max_depth      — shallow trees (3–5) work best for boosting (weak learners)
  colsample_bytree — random subset of features per tree; prevents over-reliance
                     on any single noisy column from the 45-feature space
  subsample      — fixed at 0.8 in base estimator (row-level regularisation)

Checkpointing: saves the filled GridSearchCV object after completion so
that re-runs load from disk and skip straight to evaluation.

Outputs
-------
  models/xgboost_best.pkl            — fitted best estimator
  models/xgboost_feature_imp.csv     — feature importance table (gain)
  models/xgboost_results.csv         — full CV results table
"""

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

try:
    from xgboost import XGBClassifier
except ImportError:
    print("XGBoost is not installed.  Run:  pip install xgboost")
    sys.exit(1)

from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, classification_report, confusion_matrix,
    accuracy_score, f1_score
)
import joblib

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR    = os.path.dirname(SCRIPT_DIR)
DATA_DIR    = os.path.join(ROOT_DIR, "data")
MODELS_DIR  = os.path.join(ROOT_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

TRAIN_SMOTE = os.path.join(DATA_DIR, "train_smote.csv")
TRAIN_RAW   = os.path.join(DATA_DIR, "train.csv")
VAL_DATA    = os.path.join(DATA_DIR, "val.csv")

CHECKPOINT      = os.path.join(MODELS_DIR, "xgb_checkpoint.pkl")
FINAL_MODEL     = os.path.join(MODELS_DIR, "xgboost_best.pkl")
RESULTS_CSV     = os.path.join(MODELS_DIR, "xgboost_results.csv")
FEATURE_IMP_CSV = os.path.join(MODELS_DIR, "xgboost_feature_imp.csv")

TARGET = "Churn"

# ── Hyperparameter grid (as specified) ────────────────────────────────────────
PARAM_GRID = {
    "learning_rate"  : [0.01, 0.1],
    "max_depth"      : [3, 5],
    "colsample_bytree": [0.8, 1.0],
    "n_estimators"   : [100, 200],
}

N_CV_FOLDS   = 5
SCORING      = "roc_auc"
RANDOM_STATE = 42


# ═══════════════════════════════════════════════════════════════════════════════
def load_and_prepare_data():
    """
    Returns
    -------
    X_train     : pd.DataFrame  — pre-scaled SMOTE training features
    y_train     : pd.Series     — SMOTE training labels
    X_val_scaled: pd.DataFrame  — val features scaled with the train scaler
    y_val       : pd.Series     — val labels
    feature_cols: list[str]     — ordered feature column names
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

    # Fit scaler on ORIGINAL (unscaled) train.csv to handle val/test consistently
    train_raw_df = pd.read_csv(TRAIN_RAW)
    X_train_raw  = train_raw_df.drop(columns=[TARGET]).astype(float)

    scaler = StandardScaler()
    scaler.fit(X_train_raw)

    # Val set — apply same scaling
    val_df   = pd.read_csv(VAL_DATA)
    X_val    = val_df.drop(columns=[TARGET]).astype(float)
    y_val    = val_df[TARGET]

    # Align columns then scale
    X_val = X_val[X_train.columns]
    X_val_scaled = pd.DataFrame(
        scaler.transform(X_val),
        columns=X_train.columns
    )

    print(f"  val          : {X_val_scaled.shape[0]:,} rows × {X_val_scaled.shape[1]} features"
          f" | churn rate: {y_val.mean()*100:.1f} %")
    print()

    return X_train, y_train, X_val_scaled, y_val, list(X_train.columns)


def run_grid_search(X_train, y_train):
    """Run GridSearchCV. If checkpoint exists, load and skip fitting."""
    print("─" * 60)
    print(" GridSearchCV — XGBoost")
    print("─" * 60)

    total_combos = 1
    for v in PARAM_GRID.values():
        total_combos *= len(v)
    print(f"  Parameter grid   : {PARAM_GRID}")
    print(f"  Total combos     : {total_combos} × {N_CV_FOLDS} folds = "
          f"{total_combos * N_CV_FOLDS} fits")
    print(f"  Scoring          : {SCORING}")
    print()

    # ── Checkpoint: resume if available ───────────────────────────────────────
    if os.path.exists(CHECKPOINT):
        print(f"  [CHECKPOINT FOUND] Loading from {CHECKPOINT}")
        grid_search = joblib.load(CHECKPOINT)
        print(f"  Best params  : {grid_search.best_params_}")
        print(f"  Best CV AUC  : {grid_search.best_score_:.4f}")
        return grid_search

    # ── Compute scale_pos_weight for class imbalance ───────────────────────────
    #    (train_smote is balanced, but we set it to 1 since SMOTE already handles it)
    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    scale_pos_weight = neg / pos if pos > 0 else 1.0
    print(f"  Class distribution  →  neg: {neg:,}  pos: {pos:,}  "
          f"scale_pos_weight: {scale_pos_weight:.2f}")
    print()

    # ── Base estimator ─────────────────────────────────────────────────────────
    #    subsample=0.8 fixed — adds row-level regularisation against the
    #    45-feature space without bloating the grid further
    base_estimator = XGBClassifier(
        objective="binary:logistic",
        eval_metric="auc",
        subsample=0.8,              # fixed row-sampling regularisation
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=0,
    )

    cv = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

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

    y_pred   = model.predict(X_val)
    y_proba  = model.predict_proba(X_val)[:, 1]

    auc      = roc_auc_score(y_val, y_proba)
    acc      = accuracy_score(y_val, y_pred)
    f1_macro = f1_score(y_val, y_pred, average="macro")
    f1_churn = f1_score(y_val, y_pred, pos_label=1)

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


def save_feature_importance(model, feature_cols):
    """Save and display top feature importances (gain-based)."""
    # XGBoost exposes importance by 'gain' (total information gained per split)
    fi_raw  = model.get_booster().get_score(importance_type="gain")
    fi      = pd.Series(fi_raw).reindex(feature_cols).fillna(0)
    fi      = fi.sort_values(ascending=False).reset_index()
    fi.columns = ["Feature", "Gain"]
    fi["Gain_pct"] = fi["Gain"] / fi["Gain"].sum() * 100
    fi["Cumulative_pct"] = fi["Gain_pct"].cumsum()
    fi.to_csv(FEATURE_IMP_CSV, index=False)

    print()
    print("─" * 60)
    print(" Top 15 Feature Importances (gain)")
    print("─" * 60)
    print(fi.head(15)[["Feature", "Gain", "Gain_pct"]].to_string(index=False))
    print(f"\n  Full table saved → {FEATURE_IMP_CSV}")


def save_results(grid_search, metrics):
    """Save CV results table and final model."""
    results_df = pd.DataFrame(grid_search.cv_results_)
    results_df = results_df.sort_values("mean_test_score", ascending=False)
    results_df.to_csv(RESULTS_CSV, index=False)
    print(f"\n  CV results saved → {RESULTS_CSV}")

    joblib.dump(grid_search.best_estimator_, FINAL_MODEL)
    print(f"  Final model saved → {FINAL_MODEL}")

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
    print_banner("XGBoost — Churn Prediction Pipeline")
    print(f"  Data dir   : {DATA_DIR}")
    print(f"  Models dir : {MODELS_DIR}")

    # 1. Load data
    X_train, y_train, X_val, y_val, feature_cols = load_and_prepare_data()

    # 2. Grid search
    grid_search = run_grid_search(X_train, y_train)

    # 3. Evaluate
    metrics = evaluate_model(grid_search.best_estimator_, X_val, y_val)

    # 4. Feature importances (gain)
    save_feature_importance(grid_search.best_estimator_, feature_cols)

    # 5. Save artefacts
    print()
    print("─" * 60)
    print(" Saving Artefacts")
    print("─" * 60)
    save_results(grid_search, metrics)

    print()
    print("═" * 60)
    print("  DONE — XGBoost training complete.")
    print(f"  Best params : {grid_search.best_params_}")
    print(f"  Val ROC-AUC : {metrics['roc_auc']:.4f}")
    print("═" * 60)
