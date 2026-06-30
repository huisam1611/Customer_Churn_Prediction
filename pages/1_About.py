# Inside pages/1_About.py
import streamlit as st

st.set_page_config(page_title="About This Project")

# ── Sidebar Navigation ─────────────────────────────────────────
st.sidebar.title("Navigation Menu")
st.sidebar.markdown("""
- [Project Overview](#project-overview)
- [Technologies Used](#technologies-used)
- [Dataset Information](#dataset-information)
- [Models Compared](#models-compared)
- [Dashboard Pages](#dashboard-pages)
- [How It Works](#how-it-works)
- [Business Use Case](#business-use-case)
""", unsafe_allow_html=True)

# ── Project Overview ──────────────────────────────────────────
st.markdown('<div id="project-overview"></div>', unsafe_allow_html=True)
st.header("Project Overview")
st.write("""
This is an end-to-end **Customer Churn Prediction** application built to help businesses
identify customers who are at risk of leaving. By analyzing customer demographics,
service subscriptions, and billing patterns, the app predicts churn probability for
individual customers and segments them into risk tiers.

**Key Objectives:**
- Predict churn probability for individual customers
- Identify the top drivers of customer churn
- Segment customers into Low / Medium / High risk groups
- Compare multiple ML models across key performance metrics
- Provide actionable retention recommendations
""")

st.markdown("---")

# ── Technologies Used ─────────────────────────────────────────
st.markdown('<div id="technologies-used"></div>', unsafe_allow_html=True)
st.header("Machine Learning & Technologies Used")

col1, col2 = st.columns(2)

with col1:
    st.subheader("ML Frameworks")
    st.write("""
    - **scikit-learn** — Data preprocessing (`LabelEncoder`, `StandardScaler`), model evaluation metrics, and the Logistic Regression classifier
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
- **scikit-learn preprocessing** — `LabelEncoder` for categorical features, `StandardScaler` for numerical feature normalization
- **scikit-learn metrics** — Accuracy, Precision, Recall, F1 Score, ROC-AUC evaluation
""")

st.markdown("---")

# ── Dataset Information ───────────────────────────────────────
st.markdown('<div id="dataset-information"></div>', unsafe_allow_html=True)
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
st.markdown('<div id="models-compared"></div>', unsafe_allow_html=True)
st.header("Models Compared")
st.write("""
Four classification models are trained and evaluated on the same train/test split
(80/20, stratified). The **best model** is selected automatically based on
ROC-AUC score on the test set.

| Model | Type | Key Strengths |
|-------|------|---------------|
| **Logistic Regression** | Linear classifier | Interpretable coefficients; provides direct feature-level insight |
| **Random Forest** | Bagged tree ensemble (200 trees) | Robust to noise; handles non-linear relationships; `class_weight="balanced"` |
| **XGBoost** | Gradient-boosted trees (200 rounds) | High predictive power; `scale_pos_weight` for imbalance handling |
| **LightGBM** | Gradient-boosted trees (200 rounds) | Fast training; efficient with categorical features; `class_weight="balanced"` |
""")

st.markdown("---")

# ── Dashboard Features ────────────────────────────────────────
st.markdown('<div id="dashboard-pages"></div>', unsafe_allow_html=True)
st.header("Dashboard Pages")

st.markdown("""
| Page | Description |
|------|-------------|
| **Overview & KPIs** | High-level churn rate, revenue metrics, churn distribution by contract, tenure group, and spending category |
| **Churn Probability Calculator** | Interactive form to input customer attributes and get a real-time churn risk prediction with a gauge visualization |
| **Feature Importance** | Displays the top 15 most influential features driving churn, plus churn rate breakdowns by key categorical drivers |
| **Customer Risk Segmentation** | Segments all customers into High / Medium / Low risk tiers using a rule-based scoring system, with heatmap analysis |
| **Model Performance** | Side-by-side comparison of all four models across Accuracy, Precision, Recall, F1 Score, and ROC-AUC, including interactive ROC curves |
""")

st.markdown("---")

# ── How It Works ──────────────────────────────────────────────
st.markdown('<div id="how-it-works"></div>', unsafe_allow_html=True)
st.header("How It Works")

st.subheader("1. Data Preprocessing")
st.write("""
- Missing values in `TotalCharges` are filled with 0 (new customers with no billing history)
- `customerID` is dropped (unique identifier, not predictive)
- `SeniorCitizen` is mapped from `{0, 1}` to `{"No", "Yes"}`
- Categorical features are label-encoded for model compatibility
- Numerical features (`tenure`, `MonthlyCharges`, `TotalCharges`, `AvgMonthlySpend`, `NumServices`) are standardized using `StandardScaler`
""")

st.subheader("2. Model Training")
st.write("""
- Data is split 80/20 with stratification to preserve the churn ratio in both sets
- All four models are trained on the same training set
- Class imbalance (~73% stay, ~27% churn) is handled via:
  - `class_weight="balanced"` for Logistic Regression, Random Forest, and LightGBM
  - `scale_pos_weight` for XGBoost (computed as ratio of negative to positive samples)
""")

st.subheader("3. Model Selection")
st.write("""
- Each model generates churn probability predictions on the test set
- **ROC-AUC** (Area Under the Receiver Operating Characteristic Curve) is used as the selection metric
- The model with the highest ROC-AUC becomes the **best model** and is used for individual predictions in the calculator
""")

st.subheader("4. Prediction Pipeline")
st.write("""
When a user submits customer details in the **Churn Probability Calculator**:
1. Raw inputs are collected from the form
2. Engineered features (`AvgMonthlySpend`, `NumServices`, `HasInternet`, `HasMultipleLines`) are computed
3. Categorical values are encoded using the fitted `LabelEncoder`s
4. Numerical values are standardized using the fitted `StandardScaler`
5. The best model outputs a churn probability (0–100%)
6. Results are displayed on a color-coded gauge with risk-based recommendations
""")

st.markdown("---")

# ── Business Use Case ─────────────────────────────────────────
st.markdown('<div id="business-use-case"></div>', unsafe_allow_html=True)
st.header("Business Use Case")
st.write("""
Customer churn (attrition) is one of the biggest challenges for subscription-based
businesses like telecom providers. Research shows that **acquiring a new customer
can cost 5–25× more than retaining an existing one**.

This dashboard enables business teams to:
- **Proactively identify** at-risk customers before they leave
- **Prioritize retention efforts** on high-value, high-risk segments
- **Understand churn drivers** to inform product and pricing decisions
- **Simulate retention scenarios** by exploring how different customer profiles affect churn risk
- **Track model performance** to ensure predictions remain reliable over time
""")

