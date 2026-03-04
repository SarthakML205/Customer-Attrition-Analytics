"""
Customer Churn Prediction — Streamlit App
==========================================
Two-tab layout:
  Tab 1 — Predict       : Customer input form + live prediction
  Tab 2 — Model Analytics: Leaderboard, champion rationale, evaluation charts,
                            feature importance, top churn drivers

Run:
    streamlit run app.py
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT_DIR   = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(ROOT_DIR, "models")
DATA_DIR   = os.path.join(ROOT_DIR, "data")
PLOTS_DIR  = os.path.join(ROOT_DIR, "plots")

PALETTE = {
    "Logistic Regression": "#457b9d",
    "Random Forest":       "#2a9d8f",
    "XGBoost":             "#e63946",
}

# ── Load inference bundle ─────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading inference bundle…")
def load_bundle():
    model  = joblib.load(os.path.join(MODELS_DIR, "champion_model.pkl"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    with open(os.path.join(MODELS_DIR, "feature_names.json")) as f:
        features = json.load(f)
    return model, scaler, features


# ── Load all three models + test data for analytics ──────────────────────────
@st.cache_resource(show_spinner="Loading analytics data…")
def load_analytics():
    lr  = joblib.load(os.path.join(MODELS_DIR, "logistic_regression_best.pkl"))
    rf  = joblib.load(os.path.join(MODELS_DIR, "random_forest_best.pkl"))
    xgb = joblib.load(os.path.join(MODELS_DIR, "xgboost_best.pkl"))
    sc  = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))

    test_raw    = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    X_test_raw  = test_raw.drop(columns=["Churn"]).astype(float)
    y_test      = test_raw["Churn"]
    feat_cols   = list(X_test_raw.columns)
    X_scaled    = pd.DataFrame(sc.transform(X_test_raw), columns=feat_cols)

    registry = {
        "Logistic Regression": lr,
        "Random Forest":       rf,
        "XGBoost":             xgb,
    }
    return registry, X_scaled, X_test_raw, y_test, feat_cols


model, scaler, FEATURE_COLS = load_bundle()
registry, X_test_scaled, X_test_raw, y_test, feat_cols = load_analytics()


# ═══════════════════════════════════════════════════════════════════════════════
# Helper functions
# ═══════════════════════════════════════════════════════════════════════════════

def tenure_group(t: int) -> str:
    if   t <= 12: return "0-12 months"
    elif t <= 24: return "13-24 months"
    elif t <= 48: return "25-48 months"
    elif t <= 60: return "49-60 months"
    else:          return "61-72 months"


def build_feature_row(inputs: dict) -> pd.DataFrame:
    row = {col: 0.0 for col in FEATURE_COLS}
    row["gender"]           = inputs["gender"]
    row["SeniorCitizen"]    = inputs["SeniorCitizen"]
    row["Partner"]          = inputs["Partner"]
    row["Dependents"]       = inputs["Dependents"]
    row["tenure"]           = inputs["tenure"]
    row["PhoneService"]     = inputs["PhoneService"]
    row["PaperlessBilling"] = inputs["PaperlessBilling"]
    row["MonthlyCharges"]   = inputs["MonthlyCharges"]
    row["TotalCharges"]     = inputs["TotalCharges"]

    for ohe_col, key in [
        ("MultipleLines",    "MultipleLines"),
        ("InternetService",  "InternetService"),
        ("OnlineSecurity",   "OnlineSecurity"),
        ("OnlineBackup",     "OnlineBackup"),
        ("DeviceProtection", "DeviceProtection"),
        ("TechSupport",      "TechSupport"),
        ("StreamingTV",      "StreamingTV"),
        ("StreamingMovies",  "StreamingMovies"),
        ("Contract",         "Contract"),
        ("PaymentMethod",    "PaymentMethod"),
    ]:
        k = f"{ohe_col}_{inputs[key]}"
        if k in row:
            row[k] = 1.0

    tg = f"TenureGroup_{tenure_group(inputs['tenure'])}"
    if tg in row:
        row[tg] = 1.0

    return pd.DataFrame([row], columns=FEATURE_COLS)


def run_predict(df: pd.DataFrame):
    X_scaled = scaler.transform(df.astype(float))
    pred     = model.predict(X_scaled)[0]
    proba    = model.predict_proba(X_scaled)[0, 1]
    return int(pred), float(proba)


@st.cache_data(show_spinner=False)
def compute_leaderboard():
    records = []
    for name, m in registry.items():
        y_pred  = m.predict(X_test_scaled)
        y_proba = m.predict_proba(X_test_scaled)[:, 1]
        records.append({
            "Model":         name,
            "Accuracy":      accuracy_score(y_test, y_pred),
            "Precision":     precision_score(y_test, y_pred, zero_division=0),
            "Recall":        recall_score(y_test, y_pred),
            "F1-Score":      f1_score(y_test, y_pred),
            "ROC-AUC":       roc_auc_score(y_test, y_proba),
            "Avg Precision": average_precision_score(y_test, y_proba),
        })
    df = pd.DataFrame(records).set_index("Model")
    return df


def load_plot(filename: str):
    path = os.path.join(PLOTS_DIR, filename)
    if os.path.exists(path):
        return Image.open(path)
    return None


# ═══════════════════════════════════════════════════════════════════════════════
# Header
# ═══════════════════════════════════════════════════════════════════════════════
st.title("Customer Churn Analytics")
st.caption(
    "IBM Telco dataset · 7,043 customers · 45 engineered features · "
    "Champion: Logistic Regression (ROC-AUC = 0.8408)"
)
st.divider()

tab_predict, tab_analytics = st.tabs(["Predict Customer Churn", "Model Analytics & Leaderboard"])


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — PREDICT
# ═══════════════════════════════════════════════════════════════════════════════

# ── Demo presets (UI string values, not encoded) ──────────────────────────────
PRESETS = {
    "High Churn": {
        "gender": "Male", "SeniorCitizen": "Yes", "Partner": "No", "Dependents": "No",
        "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
        "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 95.0, "TotalCharges": 190.0,
    },
    "Moderate Churn": {
        "gender": "Female", "SeniorCitizen": "No", "Partner": "No", "Dependents": "No",
        "tenure": 14, "PhoneService": "Yes", "MultipleLines": "Yes",
        "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "Yes",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
        "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Mailed check", "MonthlyCharges": 75.0, "TotalCharges": 1050.0,
    },
    "Neutral": {
        "gender": "Male", "SeniorCitizen": "No", "Partner": "Yes", "Dependents": "No",
        "tenure": 24, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
        "StreamingMovies": "No", "Contract": "One year", "PaperlessBilling": "Yes",
        "PaymentMethod": "Credit card (automatic)", "MonthlyCharges": 55.0, "TotalCharges": 1320.0,
    },
    "Low Churn": {
        "gender": "Female", "SeniorCitizen": "No", "Partner": "Yes", "Dependents": "Yes",
        "tenure": 36, "PhoneService": "Yes", "MultipleLines": "Yes",
        "InternetService": "DSL", "OnlineSecurity": "Yes", "OnlineBackup": "Yes",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
        "StreamingMovies": "No", "Contract": "One year", "PaperlessBilling": "No",
        "PaymentMethod": "Bank transfer (automatic)", "MonthlyCharges": 50.0, "TotalCharges": 1800.0,
    },
    "No Churn": {
        "gender": "Male", "SeniorCitizen": "No", "Partner": "Yes", "Dependents": "Yes",
        "tenure": 60, "PhoneService": "Yes", "MultipleLines": "Yes",
        "InternetService": "DSL", "OnlineSecurity": "Yes", "OnlineBackup": "Yes",
        "DeviceProtection": "Yes", "TechSupport": "Yes", "StreamingTV": "No",
        "StreamingMovies": "No", "Contract": "Two year", "PaperlessBilling": "No",
        "PaymentMethod": "Bank transfer (automatic)", "MonthlyCharges": 45.0, "TotalCharges": 2700.0,
    },
}

PRESET_COLORS = {
    "High Churn":     "#e63946",
    "Moderate Churn": "#f4a261",
    "Neutral":        "#457b9d",
    "Low Churn":      "#2a9d8f",
    "No Churn":       "#2d6a4f",
}

# ── Session state init ────────────────────────────────────────────────────────
if "ov" not in st.session_state:
    st.session_state["ov"] = {}

with tab_predict:
    st.subheader("Customer Profile")

    # ── Quick-fill preset buttons ─────────────────────────────────────────────
    st.markdown("**Quick-fill demo scenario:**")
    btn_cols = st.columns(len(PRESETS))
    for col, (label, preset) in zip(btn_cols, PRESETS.items()):
        if col.button(label, key=f"preset_{label}", use_container_width=True):
            st.session_state["ov"] = preset.copy()
            st.rerun()

    # Active preset badge
    if st.session_state["ov"]:
        active = next(
            (k for k, v in PRESETS.items() if v == st.session_state["ov"]), "Custom"
        )
        c = PRESET_COLORS.get(active, "#6c757d")
        st.markdown(
            f'<span style="background:{c};color:white;padding:2px 10px;'
            f'border-radius:12px;font-size:12px;font-weight:600">'
            f'Active: {active}</span>',
            unsafe_allow_html=True,
        )

    st.markdown(
        "<small style='color:grey'>You can adjust any field below after selecting a scenario.</small>",
        unsafe_allow_html=True,
    )
    st.divider()

    # ── Helper: get override value or fallback ────────────────────────────────
    ov = st.session_state["ov"]

    def ov_sel(options, key, default):
        val = ov.get(key, default)
        return options.index(val) if val in options else options.index(default)

    def ov_num(key, default):
        return float(ov.get(key, default))

    def ov_slider(key, default):
        return int(ov.get(key, default))

    inputs = {}

    # ── Section A: Demographics ───────────────────────────────────────────────
    with st.expander("Demographics", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        inputs["gender"]        = 1 if c1.selectbox("Gender",        ["Male", "Female"],  index=ov_sel(["Male", "Female"],  "gender",        "Male")) == "Male" else 0
        inputs["SeniorCitizen"] = 1 if c2.selectbox("Senior Citizen", ["No", "Yes"],       index=ov_sel(["No", "Yes"],       "SeniorCitizen", "No"))   == "Yes" else 0
        inputs["Partner"]       = 1 if c3.selectbox("Partner",        ["No", "Yes"],       index=ov_sel(["No", "Yes"],       "Partner",       "No"))   == "Yes" else 0
        inputs["Dependents"]    = 1 if c4.selectbox("Dependents",     ["No", "Yes"],       index=ov_sel(["No", "Yes"],       "Dependents",    "No"))   == "Yes" else 0

    # ── Section B: Services ───────────────────────────────────────────────────
    with st.expander("Service Details", expanded=True):
        c1, c2, c3, c4, c5 = st.columns(5)
        _ps_opts  = ["Yes", "No"]
        _ml_opts  = ["No", "Yes", "No phone service"]
        _int_opts = ["Fiber optic", "DSL", "No"]
        _svc_opts = ["No", "Yes", "No internet service"]

        inputs["PhoneService"]    = 1 if c1.selectbox("Phone Service",   _ps_opts,  index=ov_sel(_ps_opts,  "PhoneService",    "Yes")) == "Yes" else 0
        inputs["MultipleLines"]   = c2.selectbox("Multiple Lines",   _ml_opts,  index=ov_sel(_ml_opts,  "MultipleLines",   "No"))
        inputs["InternetService"] = c3.selectbox("Internet Service", _int_opts, index=ov_sel(_int_opts, "InternetService", "Fiber optic"))
        inputs["OnlineSecurity"]  = c4.selectbox("Online Security",  _svc_opts, index=ov_sel(_svc_opts, "OnlineSecurity",  "No"))
        inputs["OnlineBackup"]    = c5.selectbox("Online Backup",    _svc_opts, index=ov_sel(_svc_opts, "OnlineBackup",    "No"))

        c6, c7, c8, c9 = st.columns(4)
        inputs["DeviceProtection"] = c6.selectbox("Device Protection", _svc_opts, index=ov_sel(_svc_opts, "DeviceProtection", "No"))
        inputs["TechSupport"]      = c7.selectbox("Tech Support",      _svc_opts, index=ov_sel(_svc_opts, "TechSupport",      "No"))
        inputs["StreamingTV"]      = c8.selectbox("Streaming TV",      _svc_opts, index=ov_sel(_svc_opts, "StreamingTV",      "No"))
        inputs["StreamingMovies"]  = c9.selectbox("Streaming Movies",  _svc_opts, index=ov_sel(_svc_opts, "StreamingMovies",  "No"))

    # ── Section C: Contract & Billing ────────────────────────────────────────
    with st.expander("Contract & Billing", expanded=True):
        _ct_opts = ["Month-to-month", "One year", "Two year"]
        _pb_opts = ["Yes", "No"]
        _pm_opts = ["Electronic check", "Mailed check",
                    "Bank transfer (automatic)", "Credit card (automatic)"]

        c1, c2, c3 = st.columns(3)
        inputs["Contract"]         = c1.selectbox("Contract Type",    _ct_opts, index=ov_sel(_ct_opts, "Contract",         "Month-to-month"))
        inputs["PaperlessBilling"] = 1 if c2.selectbox("Paperless Billing", _pb_opts, index=ov_sel(_pb_opts, "PaperlessBilling", "Yes")) == "Yes" else 0
        inputs["PaymentMethod"]    = c3.selectbox("Payment Method",   _pm_opts, index=ov_sel(_pm_opts, "PaymentMethod",    "Electronic check"))

        c4, c5, c6 = st.columns(3)
        inputs["tenure"]         = c4.slider("Tenure (months)", min_value=1, max_value=72, value=ov_slider("tenure", 12))
        inputs["MonthlyCharges"] = c5.number_input(
            "Monthly Charges ($)", min_value=0.0, max_value=200.0,
            value=ov_num("MonthlyCharges", 65.0), step=0.5, format="%.2f"
        )
        inputs["TotalCharges"]   = c6.number_input(
            "Total Charges ($)", min_value=0.0, max_value=10000.0,
            value=ov_num("TotalCharges", float(12 * 65.0)),
            step=1.0, format="%.2f"
        )
        c4.caption(f"Tenure group: **{tenure_group(inputs['tenure'])}**")

    st.divider()

    # ── Predict button ────────────────────────────────────────────────────────
    if st.button("Predict Churn Risk", type="primary", use_container_width=True):
        feature_df        = build_feature_row(inputs)
        prediction, proba = run_predict(feature_df)
        score_pct         = proba * 100

        st.subheader("Prediction Result")
        col_label, col_metric, col_bar = st.columns([1, 1, 2])

        with col_label:
            if prediction == 1:
                st.error("**High Risk of Churn**", icon="⚠️")
            else:
                st.success("**Low Risk of Churn**", icon="✅")

        with col_metric:
            st.metric(
                label="Churn Probability",
                value=f"{score_pct:.1f}%",
                delta=f"{'Above' if proba >= 0.5 else 'Below'} 50% threshold",
                delta_color="inverse",
            )

        with col_bar:
            bar_color = "#e63946" if proba >= 0.7 else ("#f4a261" if proba >= 0.4 else "#2a9d8f")
            st.markdown(
                f"""
                <div style="margin-top:6px">
                    <div style="background:#e9ecef;border-radius:8px;height:30px;width:100%;">
                        <div style="background:{bar_color};width:{score_pct:.1f}%;
                                    height:30px;border-radius:8px;"></div>
                    </div>
                    <p style="text-align:center;margin-top:5px;font-weight:600;font-size:14px;">
                        {score_pct:.1f}% probability of churning
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # ── Risk signals ──────────────────────────────────────────────────────
        st.subheader("Key Risk Signals Detected")
        risk_flags = []
        if inputs["Contract"] == "Month-to-month":
            risk_flags.append("Month-to-month contract — highest churn risk contract type (#1 churn driver)")
        if inputs["InternetService"] == "Fiber optic":
            risk_flags.append("Fiber optic internet — associated with elevated churn rates (#2 churn driver)")
        if inputs["tenure"] <= 12:
            risk_flags.append(f"Short tenure ({inputs['tenure']} months) — new customers churn most (#3 churn driver)")
        if inputs["OnlineSecurity"] == "No" and inputs["InternetService"] != "No":
            risk_flags.append("No Online Security — linked to higher dissatisfaction")
        if inputs["TechSupport"] == "No" and inputs["InternetService"] != "No":
            risk_flags.append("No Tech Support — unresolved issues increase churn likelihood")
        if inputs["PaymentMethod"] == "Electronic check":
            risk_flags.append("Electronic check payment — correlates with higher churn rate")
        if inputs["PaperlessBilling"] == 1:
            risk_flags.append("Paperless billing — slight positive churn correlation")
        if inputs["MonthlyCharges"] > 80:
            risk_flags.append(f"High monthly charges (${inputs['MonthlyCharges']:.2f}) — cost-sensitivity risk")

        if risk_flags:
            for flag in risk_flags:
                st.warning(flag, icon="⚠️")
        else:
            st.info("No major risk signals detected for this customer profile.", icon="ℹ️")

        with st.expander("View full 45-column feature vector"):
            st.dataframe(feature_df, use_container_width=True)

    st.divider()
    st.caption(
        "Champion model: Logistic Regression · ROC-AUC 0.8408 · Recall 0.7829 · "
        "Trained on SMOTE-balanced IBM Telco data · 45 features"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — MODEL ANALYTICS
# ═══════════════════════════════════════════════════════════════════════════════
with tab_analytics:

    leaderboard = compute_leaderboard()
    champion    = leaderboard["ROC-AUC"].idxmax()

    # ── 2-A: Header KPIs ──────────────────────────────────────────────────────
    st.subheader("Champion Model Summary")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Champion",      "Logistic Reg.")
    k2.metric("ROC-AUC",       f"{leaderboard.loc[champion, 'ROC-AUC']:.4f}")
    k3.metric("Recall ★",      f"{leaderboard.loc[champion, 'Recall']:.4f}", help="Primary business metric — churners caught")
    k4.metric("F1-Score",      f"{leaderboard.loc[champion, 'F1-Score']:.4f}")
    k5.metric("Avg Precision", f"{leaderboard.loc[champion, 'Avg Precision']:.4f}")

    st.divider()

    # ── 2-B: Leaderboard table ────────────────────────────────────────────────
    st.subheader("Model Leaderboard — Held-Out Test Set")
    st.caption(
        "Metrics computed on the held-out test set (never seen during training or tuning). "
        "Green = best value per column. Champion selected by highest ROC-AUC."
    )

    display_cols = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "Avg Precision"]

    def style_leaderboard(df):
        styled = df[display_cols].style.format("{:.4f}")
        for col in display_cols:
            best_val = df[col].max()
            styled = styled.applymap(
                lambda v, bv=best_val: "background-color: #d4edda; font-weight: bold" if abs(v - bv) < 1e-9 else "",
                subset=[col]
            )
        # Gold highlight for champion row
        styled = styled.apply(
            lambda row: [
                "background-color: #fff3cd" if row.name == champion else ""
                for _ in row
            ],
            axis=1
        )
        return styled

    st.dataframe(style_leaderboard(leaderboard), use_container_width=True)

    # ── 2-C: Why the champion was chosen ─────────────────────────────────────
    with st.expander("Why Logistic Regression was chosen as champion", expanded=True):
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(
                """
**Selection criteria (in priority order)**

| Rank | Metric | Reason |
|------|--------|--------|
| 1 | **ROC-AUC** | Threshold-independent — ranks all customers by churn risk probability. Higher AUC = better-ordered risk list for the retention team. |
| 2 | **Recall** | Each missed churner (False Negative) is a permanently lost customer. Logistic Regression catches **78.3%** of actual churners vs 55.5% for Random Forest. |
| 3 | **F1-Score** | Balances precision and recall when both matter. |

**Metric definitions**

- **Accuracy** — fraction of all predictions correct. *Misleading* for imbalanced data (26% churn rate); a trivial "never-churn" model scores 74%.
- **Precision** — of all customers flagged as churners, how many actually left. High precision = fewer wasted retention offers.
- **Recall** — of all customers who actually left, how many were caught. **The north-star metric for churn.**
- **F1-Score** — harmonic mean of precision and recall.
- **ROC-AUC** — area under the ROC curve across all thresholds (0.5 = random, 1.0 = perfect).
- **Avg Precision** — area under the Precision-Recall curve; important with class imbalance.
                """
            )
        with col_b:
            st.markdown(
                f"""
**Model comparison rationale**

| Model | Strength | Weakness in this context |
|-------|----------|--------------------------|
| **Logistic Regression** ★ | Highest ROC-AUC (0.8408) and Recall (0.7829). Well-calibrated probabilities. | Lower accuracy than tree models. |
| Random Forest | Robust, handles non-linearity. Good Precision (0.580). | Recall only 0.555 — misses 44% of churners. |
| XGBoost | Highest Accuracy (0.792) and Precision (0.616). | Recall 0.577 — still misses ~42% of churners. |

> **Business rule applied:** Catching a churner who was mislabelled as safe (False Negative) costs the business an entire customer lifetime value (~$1,500–$3,000). Sending a retention offer to someone who wouldn't have left (False Positive) costs only a discount coupon. Maximising Recall with strong AUC is the correct optimisation target.

**Champion: {champion}** — ROC-AUC {leaderboard.loc[champion, "ROC-AUC"]:.4f} · Recall {leaderboard.loc[champion, "Recall"]:.4f}
                """
            )

    st.divider()

    # ── 2-D: Evaluation charts ────────────────────────────────────────────────
    st.subheader("Evaluation Charts")

    chart_row1_l, chart_row1_r = st.columns(2)

    with chart_row1_l:
        st.markdown("**Model Leaderboard — All Metrics (Bar Chart)**")
        img = load_plot("leaderboard_comparison.png")
        if img:
            st.image(img, use_container_width=True)
        else:
            st.warning("Plot not found. Re-run model_evaluation.ipynb to generate.")

    with chart_row1_r:
        st.markdown("**ROC Curves & Precision-Recall Curves**")
        img = load_plot("roc_pr_curves.png")
        if img:
            st.image(img, use_container_width=True)
        else:
            st.warning("Plot not found. Re-run model_evaluation.ipynb to generate.")

    st.markdown("**Confusion Matrices — All Models (Test Set)**")
    st.caption(
        "Red border = False Negatives (missed churners). "
        "The champion model minimises this cell. "
        "Each FN = a customer lost with no intervention attempted."
    )
    img = load_plot("confusion_matrices.png")
    if img:
        st.image(img, use_container_width=True)
    else:
        st.warning("Plot not found. Re-run model_evaluation.ipynb to generate.")

    st.divider()

    # ── 2-E: Feature importance ───────────────────────────────────────────────
    st.subheader("Feature Importance — Top 15 Churn Drivers")
    st.caption(
        "LR uses |coefficient| magnitude. Random Forest uses Gini impurity reduction. "
        "XGBoost uses gain per split. Features appearing in the top 10 of ≥ 2 models are consensus drivers."
    )
    img = load_plot("feature_importance_all.png")
    if img:
        st.image(img, use_container_width=True)
    else:
        st.warning("Plot not found. Re-run model_evaluation.ipynb to generate.")

    # ── 2-F: Top consensus churn drivers ─────────────────────────────────────
    st.subheader("Top Consensus Churn Drivers")
    st.caption("Features that rank in the top 10 of at least 2 out of 3 models, sorted by average rank.")

    consensus_data = {
        "Feature":                       ["Contract_Month-to-month", "InternetService_Fiber optic", "tenure",
                                          "PaperlessBilling", "OnlineSecurity_No", "MonthlyCharges",
                                          "TotalCharges", "PaymentMethod_Electronic check", "TechSupport_No",
                                          "StreamingMovies_Yes", "TenureGroup_0-12 months"],
        "LR Rank":                       [7,  4,  2, 11, 23,  1,  3, 26, 30,  8, 31],
        "RF Rank":                       [4, 11,  2,  8,  5,  3,  1,  7,  6, 26,  9],
        "XGB Rank":                      [1,  2, 18,  7,  3, 29, 32,  6,  4,  8,  5],
        "Avg Rank":                      [4.0, 5.7, 7.3, 8.7, 10.3, 11.0, 12.0, 13.0, 13.3, 14.0, 15.0],
        "Business Interpretation":       [
            "No long-term commitment — can leave any billing cycle",
            "Higher cost + higher expectations = higher dissatisfaction",
            "New customers most likely to churn; loyalty grows over time",
            "Slight behavioural signal toward self-service / disengagement",
            "Unmet security needs correlate with service dissatisfaction",
            "Cost sensitivity — higher charges increase churn pressure",
            "Proxy for tenure — long-paying customers are more stable",
            "Manual payment friction; correlated with disengagement",
            "Unresolved technical issues drive service cancellation",
            "Add-on users who still churn are price-sensitive",
            "First 12 months is the critical loyalty-building window",
        ],
    }
    consensus_df = pd.DataFrame(consensus_data)
    st.dataframe(consensus_df, use_container_width=True, hide_index=True)

    st.divider()

    # ── 2-G: Final summary dashboard ─────────────────────────────────────────
    st.subheader("Final Summary Dashboard")
    img = load_plot("final_summary_dashboard.png")
    if img:
        st.image(img, use_container_width=True)
    else:
        st.warning("Plot not found. Re-run model_evaluation.ipynb to generate.")

    st.caption(
        "All charts generated from scripts/model_evaluation.ipynb. "
        "Refresh by re-running that notebook and restarting this app."
    )
