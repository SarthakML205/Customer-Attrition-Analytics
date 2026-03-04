# Customer Attrition Analytics

> End-to-end ML pipeline that identifies telecom customers at risk of churning — flags **78.3% of actual churners** before they leave.

<!-- Badges -->

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Boosting-red)
![Streamlit](https://img.shields.io/badge/Streamlit-App-ff4b4b?logo=streamlit&logoColor=white)
![SMOTE](https://img.shields.io/badge/SMOTE-Imbalance%20Handled-green)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

<!-- TODO: Add CI badge once a GitHub Actions workflow is configured -->

<!-- TODO: Replace with live Streamlit deploy badge when published -->

---

## Table of Contents

1. [Business Problem](#business-problem)
2. [Quick Start](#quick-start)
3. [Features](#features)
4. [Screenshots / Demo](#screenshots--demo)
5. [Tech Stack](#tech-stack)
6. [Project Structure](#project-structure)
7. [Data Pipeline &amp; Preprocessing](#data-pipeline--preprocessing)
8. [Class Imbalance — SMOTE](#class-imbalance--smote)
9. [Model Training &amp; Hyperparameter Tuning](#model-training--hyperparameter-tuning)
10. [Why Model Choice Matters](#why-model-choice-matters)
11. [Evaluation Metrics Explained](#evaluation-metrics-explained)
12. [Results &amp; Champion Model](#results--champion-model)
13. [Top Churn Drivers](#top-churn-drivers)
14. [Configuration](#configuration)
15. [Troubleshooting](#troubleshooting)
16. [Contributing](#contributing)
17. [License](#license)

---

## Business Problem

Customer churn is one of the highest-cost problems in subscription businesses. In telecom, acquiring a new customer costs 5–25× more than retaining an existing one.

> **Which customers are most likely to leave in the next billing cycle — and why?**

Using 7,043 historical records with 20 raw attributes (demographics, services, contract, billing), we engineer 45 predictive features and train three classifiers. The model surfaces both a binary risk flag and a continuous probability score, enabling the retention team to **rank customers by urgency** rather than treating all at-risk customers the same.

---

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/Customer-Attrition-Analytics.git
cd Customer-Attrition-Analytics

# 2. Install dependencies (exact versions pinned)
pip install -r requirements.txt

# 3. Launch the Streamlit app (inference bundle already included)
streamlit run app.py
```

> The `models/` directory ships with pre-trained `champion_model.pkl`, `scaler.pkl`, and `feature_names.json` so the app runs immediately without retraining.

**To retrain from scratch:**

```bash
# Step 1 — Preprocessing & SMOTE
jupyter notebook data_preprocessing/data_cleaning.ipynb
python data_preprocessing/smote_balancing.py

# Step 2 — Train all three models
python scripts/logistic_regression.py
python scripts/random_forest.py
python scripts/xgboost_model.py

# Step 3 — Evaluate, generate plots, export inference bundle
jupyter notebook scripts/model_evaluation.ipynb
```

---

## Features

- **End-to-end ML pipeline** — raw CSV to deployed Streamlit app in one repository
- **Three trained classifiers** — Logistic Regression, Random Forest, XGBoost; all tuned with 5-fold `GridSearchCV`
- **SMOTE oversampling** — handles the 26% minority class without data loss or leakage
- **45 engineered features** — one-hot encoding of 10 categorical columns + tenure bucketing
- **Inference bundle** — `champion_model.pkl` + `scaler.pkl` + `feature_names.json` travel together for safe deployment
- **Interactive Streamlit app** with two tabs:
  - **Predict** — full customer input form with 5 one-click demo presets (High Churn → No Churn)
  - **Model Analytics** — live leaderboard table, ROC/PR curves, confusion matrices, feature importance, consensus churn drivers
- **Champion rationale built in** — the app explains *why* Logistic Regression was selected over tree-based models
- **Risk signal explainability** — post-prediction warnings tied to the top consensus churn drivers

---

## Screenshots / Demo

<video src="assets/demo.mp4" controls width="100%"></video>

> If the video doesn't render in your Markdown viewer, [download and watch it here](assets/demo.mp4).

<!-- TODO: Add static screenshots after first deployment. Suggested captures:
  1. Predict tab — High Churn preset filled in, result showing ~85%+ probability (red bar)
  2. Predict tab — No Churn preset, result showing <15% probability (green bar)
  3. Model Analytics tab — leaderboard table with green/gold highlights
  4. Model Analytics tab — ROC curves side-by-side chart
  5. Model Analytics tab — feature importance horizontal bar charts (all 3 models)
-->

**Live App:** `<!-- TODO: Add Streamlit Community Cloud URL after deployment -->`

---

## Tech Stack

| Area              | Technology               | Notes                                                 |
| ----------------- | ------------------------ | ----------------------------------------------------- |
| Language          | Python 3.8+              | —                                                    |
| ML Framework      | scikit-learn             | LR, RF, StandardScaler, GridSearchCV, SMOTE pipeline  |
| Gradient Boosting | XGBoost                  | `XGBClassifier` with gain-based feature importance  |
| Class Imbalance   | imbalanced-learn         | `SMOTE` applied only to training split              |
| Data              | pandas, numpy            | Feature engineering, OHE, stratified splits           |
| Serialisation     | joblib                   | Model and scaler persistence                          |
| App Framework     | Streamlit                | Two-tab app with session state presets                |
| Visualisation     | matplotlib, seaborn      | ROC/PR curves, confusion matrices, feature importance |
| Image loading     | Pillow                   | Serving saved plot PNGs in Streamlit                  |
| Dataset           | IBM Telco Customer Churn | 7,043 customers, 20 raw features, 26% churn rate      |

---

## Project Structure

```
Customer-Attrition-Analytics/
│
├── app.py                          # Streamlit app (two-tab: Predict + Analytics)
├── README.md
├── requirements.txt                # Pinned dependency versions
│
├── assets/
│   └── demo.mp4                    # App walkthrough demo video
│
├── data/
│   ├── train.csv                   # 70% split — raw, unscaled
│   ├── train_smote.csv             # SMOTE-balanced, scaled training set
│   ├── val.csv                     # 15% split — hyperparameter selection only
│   └── test.csv                    # 15% split — final held-out evaluation
│
├── data_preprocessing/
│   ├── data_cleaning.ipynb         # EDA, encoding, train/val/test split
│   ├── smote_balancing.py          # SMOTE oversampling + StandardScaler fit
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv  # Raw IBM dataset
│
├── scripts/
│   ├── logistic_regression.py      # LR — GridSearchCV over L1/L2, C
│   ├── random_forest.py            # RF — GridSearchCV over depth, estimators
│   ├── xgboost_model.py            # XGBoost — GridSearchCV over lr, depth, cols
│   └── model_evaluation.ipynb      # Leaderboard, plots, inference bundle export
│
├── models/
│   ├── champion_model.pkl          # Champion model (Logistic Regression)
│   ├── scaler.pkl                  # StandardScaler fitted on train.csv
│   ├── feature_names.json          # Exact 45-column order for safe inference
│   ├── logistic_regression_best.pkl
│   ├── random_forest_best.pkl
│   └── xgboost_best.pkl
│
└── plots/                          # Auto-generated evaluation charts
    ├── leaderboard_comparison.png
    ├── roc_pr_curves.png
    ├── confusion_matrices.png
    ├── feature_importance_all.png
    └── final_summary_dashboard.png
```

---

## Data Pipeline & Preprocessing

The raw dataset contains categorical, boolean, and numeric columns. Steps performed in `data_cleaning.ipynb`:

| Step | Action                                                                                                                   |
| ---- | ------------------------------------------------------------------------------------------------------------------------ |
| 1    | Drop `customerID` — no predictive signal                                                                              |
| 2    | Fix `TotalCharges` — re-cast string to float; drop 11 blank rows (zero-tenure)                                        |
| 3    | Binary encode Yes/No columns —`Partner`, `Dependents`, `PhoneService`, `PaperlessBilling`, `Churn` → `1/0` |
| 4    | Gender encode —`Male → 1`, `Female → 0`                                                                           |
| 5    | One-hot encode 10 categorical columns (see table below)                                                                  |
| 6    | Tenure bucketing —`tenure` → 5 `TenureGroup` bins, then OHE                                                        |
| 7    | **Total: 45 features** (9 numeric/binary + 36 OHE)                                                                 |
| 8    | Stratified 70/15/15 train/val/test split                                                                                 |

**One-hot encoded columns:**

| Column               | OHE Columns |
| -------------------- | ----------- |
| `MultipleLines`    | 3           |
| `InternetService`  | 3           |
| `OnlineSecurity`   | 3           |
| `OnlineBackup`     | 3           |
| `DeviceProtection` | 3           |
| `TechSupport`      | 3           |
| `StreamingTV`      | 3           |
| `StreamingMovies`  | 3           |
| `Contract`         | 3           |
| `PaymentMethod`    | 4           |
| `TenureGroup`      | 5           |

---

## Class Imbalance — SMOTE

### The Problem

The raw training set has a **26% churn rate** — 3 non-churners per churner. A trivial "never-churn" model achieves 74% accuracy while catching zero churners. Standard classifiers drift toward this without correction.

### The Solution

SMOTE (Synthetic Minority Oversampling Technique) is applied **only to the training set**:

1. For each churner, find its _k_-nearest neighbours in feature space.
2. Synthesise new samples by interpolating between a real sample and one of its neighbours — no verbatim duplication.
3. Oversample the minority class until the training set is balanced (50/50).

**Why not simple duplication?** Copying existing rows verbatim causes the model to memorise those exact points. SMOTE generates within-distribution variation, producing a more generalisable signal.

**Leakage guardrails:**

- `StandardScaler` is fitted on the **original** `train.csv` only — scale statistics reflect real data.
- SMOTE is applied to already-scaled data.
- Validation and test sets are scaled but **never oversampled** — they reflect real-world 26% imbalance.

Result: training set grows from ~4,900 to ~7,200 balanced rows.

---

## Model Training & Hyperparameter Tuning

All three models use **5-fold Stratified Cross-Validation** via `GridSearchCV`, scoring on **ROC-AUC**.

<details>
<summary>Logistic Regression — 50 fits</summary>

| Hyperparameter                 | Values                |
| ------------------------------ | --------------------- |
| `C` (inverse regularisation) | 0.01, 0.1, 1, 10, 100 |
| `penalty`                    | L1, L2                |
| `solver`                     | liblinear             |

</details>

<details>
<summary>Random Forest — 180 fits</summary>

| Hyperparameter        | Values           |
| --------------------- | ---------------- |
| `n_estimators`      | 100, 200, 500    |
| `max_depth`         | None, 10, 20, 30 |
| `min_samples_split` | 2, 5, 10         |

</details>

<details>
<summary>XGBoost — 80 fits</summary>

| Hyperparameter       | Values    |
| -------------------- | --------- |
| `learning_rate`    | 0.01, 0.1 |
| `max_depth`        | 3, 5      |
| `colsample_bytree` | 0.8, 1.0  |
| `n_estimators`     | 100, 200  |

</details>

All scripts use **checkpointing** — interrupted runs resume from the saved `GridSearchCV` object without refitting.

---

## Why Model Choice Matters

| Model                            | Strengths                                                                                                         | Weakness here                            |
| -------------------------------- | ----------------------------------------------------------------------------------------------------------------- | ---------------------------------------- |
| **Logistic Regression** ★ | Highest ROC-AUC (0.8408) and Recall (0.7829). Well-calibrated probabilities. Interpretable coefficients.          | Lower accuracy than tree models.         |
| Random Forest                    | Handles non-linearity. Good precision (0.580). Robust to outliers.                                                | Recall 0.555 — misses 44% of churners.  |
| XGBoost                          | Highest Accuracy (0.792) and Precision (0.616). Strong regularisation via `subsample` and `colsample_bytree`. | Recall 0.577 — misses ~42% of churners. |

**Selection logic:** ROC-AUC is the primary criterion (threshold-independent ranking quality). Recall is the secondary criterion — a missed churner (False Negative) represents a permanently lost customer worth $1,500–$3,000 in lifetime value. A wasted retention offer (False Positive) costs only a discount coupon.

---

## Evaluation Metrics Explained

All metrics computed on the **held-out test set only** — never seen during training or tuning.

| Metric                  | Formula                        | When it matters                                                                          |
| ----------------------- | ------------------------------ | ---------------------------------------------------------------------------------------- |
| **Accuracy**      | $(TP+TN)/N$                  | Completeness check only — misleading at 26% churn rate                                  |
| **Precision**     | $TP/(TP+FP)$                 | Controls wasted retention spend on false alarms                                          |
| **Recall ★**     | $TP/(TP+FN)$                 | **Primary metric** — missed churners = unrecoverable revenue loss                 |
| **F1-Score**      | $2 \cdot (P \times R)/(P+R)$ | Single balanced score when both error types cost money                                   |
| **ROC-AUC**       | Area under ROC curve           | **Primary selection metric** — ranks every customer by risk across all thresholds |
| **Avg Precision** | Area under PR curve            | Complements ROC-AUC under class imbalance (26% positive rate)                            |

> **ROC-AUC interpretation:** 0.5 = random · 0.7 = acceptable · 0.8 = good · 0.9+ = excellent

---

## Results & Champion Model

| Model                         | Accuracy         | Precision        | Recall           | F1-Score         | ROC-AUC          |
| ----------------------------- | ---------------- | ---------------- | ---------------- | ---------------- | ---------------- |
| **Logistic Regression** | 0.7531           | 0.5238           | **0.7829** | 0.6277           | **0.8408** |
| Random Forest                 | 0.7748           | 0.5799           | 0.5552           | 0.5673           | 0.8242           |
| XGBoost                       | **0.7919** | **0.6160** | 0.5765           | **0.5956** | 0.8357           |

**Champion: Logistic Regression** — highest ROC-AUC (0.8408) and highest Recall (0.7829).

The champion correctly flags **78.3% of actual churners** on the held-out test set.

---

## Top Churn Drivers

Feature importance is computed separately per model (|coefficients| for LR, Gini reduction for RF, gain for XGBoost) and combined into a consensus ranking — features in the top 10 of at least 2 of 3 models.

| Rank | Feature                            | Avg Rank | Business Interpretation                                     |
| ---- | ---------------------------------- | -------- | ----------------------------------------------------------- |
| 1    | `Contract_Month-to-month`        | 4.0      | No long-term commitment — can leave any billing cycle      |
| 2    | `InternetService_Fiber optic`    | 5.7      | Higher cost + higher expectations = higher dissatisfaction  |
| 3    | `tenure`                         | 7.3      | New customers most likely to churn; loyalty grows over time |
| 4    | `PaperlessBilling`               | 8.7      | Behavioural signal toward self-service / disengagement      |
| 5    | `OnlineSecurity_No`              | 10.3     | Unmet security needs correlate with service dissatisfaction |
| 6    | `MonthlyCharges`                 | 11.0     | Cost sensitivity — higher charges increase churn pressure  |
| 7    | `TotalCharges`                   | 12.0     | Proxy for tenure — long-paying customers are more stable   |
| 8    | `PaymentMethod_Electronic check` | 13.0     | Manual friction; correlated with disengagement              |
| 9    | `TechSupport_No`                 | 13.3     | Unresolved technical issues drive cancellations             |
| 10   | `StreamingMovies_Yes`            | 14.0     | Add-on users who still churn are price-sensitive            |
| 11   | `TenureGroup_0-12 months`        | 15.0     | First 12 months is the critical loyalty-building window     |

**Highest-risk profile:** Fiber optic + Month-to-month contract + no Online Security + no Tech Support + Electronic check.

---

## Configuration

No environment variables are required to run the app. All paths are resolved relative to the repository root using `os.path.abspath(__file__)`.

**Inference bundle** (required to run the Streamlit app):

| File           | Path                          | Purpose                                                          |
| -------------- | ----------------------------- | ---------------------------------------------------------------- |
| Champion model | `models/champion_model.pkl` | Serialised Logistic Regression                                   |
| Scaler         | `models/scaler.pkl`         | StandardScaler fitted on `train.csv`                           |
| Feature map    | `models/feature_names.json` | Exact 45-column order; order mismatch = silent wrong predictions |

If any of these files are missing, re-run `scripts/model_evaluation.ipynb` Section 6 to regenerate them.

---

## Troubleshooting

**1. `FileNotFoundError` on `champion_model.pkl` / `scaler.pkl` / `feature_names.json`**
The inference bundle has not been generated. Run `scripts/model_evaluation.ipynb` through to Section 6, or run all training scripts first.

**2. `ModuleNotFoundError` on import**
Install all pinned dependencies from the requirements file:

```bash
pip install -r requirements.txt
```

**3. Plot images not showing in the Analytics tab**
The `plots/` directory is empty or charts were not saved. Run all cells in `scripts/model_evaluation.ipynb` — each plot cell saves a `.png` to `plots/` automatically.

**4. Streamlit app shows stale predictions after retraining**
`@st.cache_resource` caches loaded models for the session lifetime. Restart the Streamlit server (`Ctrl+C`, then `streamlit run app.py`) to reload the updated `.pkl` files.

---

## Contributing

1. Fork the repository and create a feature branch:
   ```bash
   git checkout -b feature/your-feature-name
   ```
2. Make your changes. Keep commits focused — one logical change per commit.
3. Verify the full pipeline still runs end-to-end before submitting.
4. Open a Pull Request with a clear description of what changed and why.

Please do not commit `.pkl` model files larger than 50 MB or raw data files not already in the repository.

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for full details.

You are free to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of this software, provided the original copyright notice and permission notice are included in all copies or substantial portions of the software.

---

*Dataset: IBM Sample Data — Telco Customer Churn. 7,043 customers · 20 raw features · 26% churn rate.*
