import streamlit as st

st.set_page_config(page_title="About This Project")

# ── Sidebar Navigation ─────────────────────────────────────────
st.sidebar.title("Navigation Menu")
# Streamlit auto-generates IDs based on the header text: 
# Lowercase, spaces become hyphens, special characters (like &) are removed.
st.sidebar.markdown("""
- [Project Overview](#project-overview)
- [Technologies Used](#technologies-used)
- [Dataset Information](#dataset-information)
- [Models Compared](#models-compared)
- [Dashboard Pages](#dashboard-pages)
- [How It Works](#how-it-works)
- [Business Use Case](#business-use-case)
""")

# ── Project Overview ──────────────────────────────────────────
st.header("Project Overview")
st.write("""
This is an end-to-end **Customer Churn Prediction** application built to help businesses
identify patterns associated with customer churn. By analyzing customer demographics,
service subscriptions, and billing patterns, the app produces an uncalibrated risk score
for individual customers and a separate rule-based demo segmentation.

**Key Objectives:**
- Produce an uncalibrated churn risk score for individual customers
- Identify the top drivers of customer churn
- Segment customers into Low / Medium / High risk groups
- Compare multiple ML models across key performance metrics
- Present unvalidated follow-up options for further testing
""")

st.markdown("---")

# ── Technologies Used ─────────────────────────────────────────
st.header("Technologies Used")

col1, col2 = st.columns(2)

with col1:
    st.subheader("ML Frameworks")
    st.write("""
    - **scikit-learn** — `OneHotEncoder`, `ColumnTransformer`, `Pipeline`, evaluation metrics, and Logistic Regression
    - **XGBoost** — Gradient-boosted tree ensemble with `scale_pos_weight` to handle class imbalance
    - **LightGBM** — Lightweight gradient boosting with fast training and built-in class weighting
    """)

with col2:
    st.subheader("Visualization & UI")
    st.write("""
    - **Streamlit** — Interactive web framework for the dashboard UI and deployment
    - **Plotly Express & Graph Objects** — Interactive charts including gauge meters, bar charts, pie charts, heatmaps, and ROC curves
    - **Matplotlib & Seaborn** — (available for static plots if needed)
    """)

st.subheader("Data Processing & Utilities")
st.write("""
- **pandas** — Data loading, cleaning, feature engineering, and aggregation
- **NumPy** — Numerical operations and array handling
- **scikit-learn preprocessing** — One-hot encoding for nominal categories and standardization for numerical features
- **scikit-learn metrics** — Accuracy, Precision, Recall, F1 Score, ROC-AUC evaluation
""")

st.markdown("---")

# ── Dataset Information ───────────────────────────────────────
st.header("Dataset Information")

st.subheader("Source")
st.write("""
The model is trained on the **Telco Customer Churn** dataset, a widely-used benchmark
dataset for churn prediction tasks.

- **Original Source:** IBM Sample Data Products
- **Distribution:** Available on [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Records:** 7,043 unique customers
- **Target Variable:** `Churn` (Yes / No) — whether the customer left within the last month
""")

st.subheader("Feature Categories")
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**Demographics**")
    st.write("""
    - Gender
    - Senior Citizen
    - Partner
    - Dependents
    """)

with col2:
    st.markdown("**Services**")
    st.write("""
    - Phone Service
    - Multiple Lines
    - Internet Service (DSL / Fiber / None)
    - Online Security
    - Online Backup
    - Device Protection
    - Tech Support
    - Streaming TV
    - Streaming Movies
    """)

with col3:
    st.markdown("**Billing & Tenure**")
    st.write("""
    - Tenure (months)
    - Contract Type (Month-to-month / 1-year / 2-year)
    - Paperless Billing
    - Payment Method
    - Monthly Charges
    - Total Charges
    """)

st.subheader("Engineered Features")
st.write("""
To improve model performance, the following features were created from the raw data:

| Feature | Description |
|---------|-------------|
| `TenureGroup` | Tenure bucketed into 4 categories (0–12, 13–24, 25–48, 49+ months) |
| `SpendingCategory` | Monthly charges segmented into Low / Medium / High / Very High |
| `AvgMonthlySpend` | Total charges divided by tenure (effective monthly spend) |
| `NumServices` | Count of active services subscribed (0–9) |
| `HasInternet` | Binary indicator for internet service subscription |
| `HasMultipleLines` | Binary indicator for multiple phone lines |
""")

st.markdown("---")

# ── Models ────────────────────────────────────────────────────
st.header("Models Compared")
st.write("""
Four classification models are trained and evaluated on the same stratified
80/20 split. The calculator uses **Logistic Regression** as a fixed,
interpretable demo model; the held-out test set is used for reporting rather
than automatic model selection.

| Model | Type | Key Strengths |
|-------|------|---------------|
| **Logistic Regression** | Linear classifier | Interpretable coefficients; provides direct feature-level insight |
| **Random Forest** | Bagged tree ensemble (200 trees) | Robust to noise; handles non-linear relationships; `class_weight="balanced"` |
| **XGBoost** | Gradient-boosted trees (200 rounds) | High predictive power; `scale_pos_weight` for imbalance handling |
| **LightGBM** | Gradient-boosted trees (200 rounds) | Fast training on the shared one-hot feature matrix; `class_weight="balanced"` |
""")

st.markdown("---")

# ── Dashboard Features ────────────────────────────────────────
st.header("Dashboard Pages")

st.markdown("""
| Page | Description |
|------|-------------|
| **Overview & KPIs** | High-level churn rate, revenue metrics, churn distribution by contract, tenure group, and spending category |
| **Churn Risk Score** | Interactive form that returns an uncalibrated 0–100 score using illustrative 30/50 bands |
| **Feature Importance** | Displays the top 15 most influential features driving churn, plus churn rate breakdowns by key categorical drivers |
| **Customer Risk Segmentation** | Segments all customers into High / Medium / Low risk tiers using a rule-based scoring system, with heatmap analysis |
| **Model Performance** | Side-by-side comparison of all four models across Accuracy, Precision, Recall, F1 Score, and ROC-AUC, including interactive ROC curves |
""")

st.markdown("---")

# ── How It Works ──────────────────────────────────────────────
st.header("How It Works")

st.subheader("1. Data Preprocessing")
st.write("""
- Missing values in `TotalCharges` are filled with 0 (new customers with no billing history)
- `customerID` is dropped (unique identifier, not predictive)
- `SeniorCitizen` is mapped from `{0, 1}` to `{"No", "Yes"}`
- Nominal categories use `OneHotEncoder(handle_unknown="ignore")`
- A fitted `ColumnTransformer` standardizes numerical features and passes binary features through
- Each model owns its preprocessing and estimator in one scikit-learn `Pipeline`
""")

st.subheader("2. Model Training")
st.write("""
- Data is split 80/20 with stratification to preserve the churn ratio in both sets
- All four models are trained on the same training set
- Class imbalance (~73% stay, ~27% churn) is handled via:
  - `class_weight="balanced"` for Logistic Regression, Random Forest, and LightGBM
  - `scale_pos_weight` for XGBoost (computed as ratio of negative to positive samples)
""")

st.subheader("3. Model Reporting")
st.write("""
- Each model generates scores and class predictions on the test set
- ROC-AUC, recall, F1, precision, and accuracy are reported for comparison
- Logistic Regression is the fixed calculator model because it is interpretable and achieved strong recall in this experiment
""")

st.subheader("4. Prediction Pipeline")
st.write("""
When a user submits customer details in the **Churn Risk Score** page:
1. Raw inputs are collected from the form
2. Engineered features (`AvgMonthlySpend`, `NumServices`, `HasInternet`, `HasMultipleLines`) are computed
3. The fitted Pipeline one-hot encodes categories and standardizes numerical values
4. Logistic Regression outputs an uncalibrated score displayed from 0 to 100
5. The 30/50 demo bands and follow-up options are illustrative, not validated decisions
""")

st.markdown("---")

# ── Business Use Case ─────────────────────────────────────────
st.header("Business Use Case")
st.write("""
This portfolio prototype shows how an analyst can explore churn patterns and
compare candidate classification models. It can support hypothesis generation,
but it is not a live customer decision or monitoring system.

The dashboard can be used to:
- Explore customer groups associated with observed churn
- Compare four model families on one held-out split
- Inspect model associations without claiming causal drivers
- Frame retention ideas for controlled testing
""")
