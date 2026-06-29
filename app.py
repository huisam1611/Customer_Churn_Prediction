"""
Customer Churn Prediction — Streamlit Dashboard
================================================
Interactive dashboard for exploring churn predictions, feature importance,
customer risk segmentation, and KPI metrics.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings

warnings.filterwarnings("ignore")

# ── Page configuration ──────────────────────────────────────────
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Caching: load & prep data once ──────────────────────────────
@st.cache_data
def load_data():
    url = (
        "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
        "master/data/Telco-Customer-Churn.csv"
    )
    df = pd.read_csv(url)

    # Clean
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0)
    df.drop(columns=["customerID"], inplace=True)
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    # Feature engineering
    df["TenureGroup"] = pd.cut(
        df["tenure"],
        bins=[0, 12, 24, 48, 100],
        labels=["0-12 months", "13-24 months", "25-48 months", "49+ months"],
    )
    df["SpendingCategory"] = pd.cut(
        df["MonthlyCharges"],
        bins=[0, 35, 70, 100, 200],
        labels=["Low (<$35)", "Medium ($35-70)", "High ($70-100)", "Very High (>$100)"],
    )
    df["AvgMonthlySpend"] = df["TotalCharges"] / (df["tenure"] + 1)

    service_cols = [
        "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
        "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    ]

    def count_services(row):
        count = 0
        for col in service_cols:
            val = row[col]
            if val not in ["No", "No internet service", "No phone service"]:
                count += 1
        return count

    df["NumServices"] = df.apply(count_services, axis=1)
    df["HasInternet"] = df["InternetService"].apply(lambda x: 0 if x == "No" else 1)
    df["HasMultipleLines"] = df["MultipleLines"].apply(
        lambda x: 0 if x in ["No", "No phone service"] else 1
    )

    return df


@st.cache_resource
def train_models(_df):
    """Train and return the best model + preprocessing artifacts."""
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    import xgboost as xgb
    import lightgbm as lgb

    model_df = _df.copy()
    model_df.drop(columns=["TenureGroup", "SpendingCategory"], inplace=True)

    # Encode categoricals
    cat_cols = model_df.select_dtypes(include="object").columns.tolist()
    label_encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        model_df[col] = le.fit_transform(model_df[col])
        label_encoders[col] = le

    X = model_df.drop(columns=["Churn"])
    y = model_df["Churn"]
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    num_features = ["tenure", "MonthlyCharges", "TotalCharges", "AvgMonthlySpend", "NumServices"]
    X_train[num_features] = scaler.fit_transform(X_train[num_features])
    X_test[num_features] = scaler.transform(X_test[num_features])

    # Train all models
    models = {}

    lr = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
    lr.fit(X_train, y_train)
    models["Logistic Regression"] = lr

    rf = RandomForestClassifier(
        n_estimators=200, max_depth=12, min_samples_split=20,
        min_samples_leaf=10, class_weight="balanced", random_state=42, n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    models["Random Forest"] = rf

    scale_pos = (y_train == 0).sum() / (y_train == 1).sum()
    xgb_m = xgb.XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=scale_pos, random_state=42, eval_metric="logloss",
    )
    xgb_m.fit(X_train, y_train)
    models["XGBoost"] = xgb_m

    lgb_m = lgb.LGBMClassifier(
        n_estimators=200, max_depth=8, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        class_weight="balanced", random_state=42, verbose=-1,
    )
    lgb_m.fit(X_train, y_train)
    models["LightGBM"] = lgb_m

    # Select best model by ROC-AUC on test set
    from sklearn.metrics import roc_auc_score

    best_model = None
    best_name = ""
    best_auc = 0
    for name, model in models.items():
        proba = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, proba)
        if auc > best_auc:
            best_auc = auc
            best_model = model
            best_name = name

    return {
        "model": best_model,
        "model_name": best_name,
        "scaler": scaler,
        "encoders": label_encoders,
        "feature_names": feature_names,
        "X_test": X_test,
        "y_test": y_test,
        "num_features": num_features,
        "models": models,
    }


# ── Load everything ─────────────────────────────────────────────
df = load_data()
artifacts = train_models(df)

best_model = artifacts["model"]
best_name = artifacts["model_name"]
scaler = artifacts["scaler"]
encoders = artifacts["encoders"]
feature_names = artifacts["feature_names"]
X_test = artifacts["X_test"]
y_test = artifacts["y_test"]
num_features = artifacts["num_features"]
models = artifacts["models"]

# ── Sidebar navigation ──────────────────────────────────────────
st.sidebar.title("📊 Churn Prediction Dashboard")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigate to:",
    [
        "📋 Overview & KPIs",
        "🔮 Churn Probability Calculator",
        "📈 Feature Importance",
        "👥 Customer Risk Segmentation",
        "📊 Model Performance",
    ],
)

# ── Utility: make a single prediction ───────────────────────────
def predict_single(input_dict):
    """Return churn probability from a dict of raw customer values."""
    row = pd.DataFrame([input_dict])

    # Engineer features before encoding
    row["AvgMonthlySpend"] = row["TotalCharges"] / (row["tenure"] + 1)

    def count_services(r):
        service_cols = [
            "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
            "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
        ]
        c = 0
        for col in service_cols:
            v = r[col]
            if v not in ["No", "No internet service", "No phone service"]:
                c += 1
        return c

    row["NumServices"] = row.apply(count_services, axis=1).values[0]
    row["HasInternet"] = 0 if row["InternetService"].values[0] == "No" else 1
    row["HasMultipleLines"] = (
        0 if row["MultipleLines"].values[0] in ["No", "No phone service"] else 1
    )

    # Encode categoricals
    for col, le in encoders.items():
        if col in row.columns:
            row[col] = le.transform(row[col])

    # Ensure correct column order
    row = row[feature_names]

    # Scale numericals
    row[num_features] = scaler.transform(row[num_features])

    proba = best_model.predict_proba(row)[:, 1][0]
    return proba


# ==================================================================
#  PAGE 1: Overview & KPIs
# ==================================================================
if page == "📋 Overview & KPIs":
    st.title("📋 Customer Churn — Overview & KPIs")
    st.markdown("---")

    # KPI row
    total_customers = len(df)
    churn_rate = df["Churn"].mean()
    monthly_revenue = df["MonthlyCharges"].sum()
    avg_monthly = df["MonthlyCharges"].mean()
    at_risk_count = int(
        total_customers
        * (
            (df["Contract"] == "Month-to-month") & (df["tenure"] < 12) & (df["MonthlyCharges"] > 70)
        ).mean()
    )
    revenue_at_risk = at_risk_count * avg_monthly * 12

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Customers", f"{total_customers:,}")
    col2.metric("Churn Rate", f"{churn_rate:.1%}")
    col3.metric("Monthly Revenue", f"${monthly_revenue:,.0f}")
    col4.metric("High-Risk Customers", f"{at_risk_count:,}")

    col1, col2, col3 = st.columns(3)
    col1.metric("Avg. Monthly Charge", f"${avg_monthly:.2f}")
    col2.metric("Annual Revenue at Risk", f"${revenue_at_risk:,.0f}")
    col3.metric("Best Model", best_name)

    st.markdown("---")

    # Churn distribution & contract analysis
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Churn Distribution")
        fig = px.pie(
            names=["Stayed", "Churned"],
            values=df["Churn"].value_counts().values,
            color_discrete_sequence=["#66b3ff", "#ff6b6b"],
            hole=0.4,
        )
        fig.update_traces(textinfo="label+percent")
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.subheader("Churn by Contract Type")
        contract_churn = (
            df.groupby("Contract")["Churn"]
            .mean()
            .reset_index()
        )
        contract_churn["Churn %"] = contract_churn["Churn"] * 100
        fig = px.bar(
            contract_churn,
            x="Contract",
            y="Churn %",
            color="Contract",
            text=contract_churn["Churn %"].apply(lambda x: f"{x:.1f}%"),
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # Additional EDA
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Churn by Tenure Group")
        tenure_churn = df.groupby("TenureGroup")["Churn"].mean().reset_index()
        tenure_churn["Churn %"] = tenure_churn["Churn"] * 100
        fig = px.line(
            tenure_churn, x="TenureGroup", y="Churn %",
            markers=True, line_shape="spline",
            color_discrete_sequence=["#e74c3c"],
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Churn by Spending Category")
        spend_churn = df.groupby("SpendingCategory")["Churn"].mean().reset_index()
        spend_churn["Churn %"] = spend_churn["Churn"] * 100
        fig = px.bar(
            spend_churn, x="SpendingCategory", y="Churn %",
            color="SpendingCategory",
            text=spend_churn["Churn %"].apply(lambda x: f"{x:.1f}%"),
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, use_container_width=True)

# ==================================================================
#  PAGE 2: Churn Probability Calculator
# ==================================================================
elif page == "🔮 Churn Probability Calculator":
    st.title("🔮 Churn Probability Calculator")
    st.markdown("Enter customer attributes to predict churn probability.")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Demographics")
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior Citizen", ["No", "Yes"])
        partner = st.selectbox("Partner", ["No", "Yes"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])
        tenure = st.slider("Tenure (months)", 0, 72, 12)

    with col2:
        st.subheader("Services")
        phone = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["No", "Yes", "No phone service"],
            disabled=(phone == "No"),
        )
        internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox(
            "Online Security",
            ["No", "Yes", "No internet service"],
            disabled=(internet == "No"),
        )
        online_backup = st.selectbox(
            "Online Backup",
            ["No", "Yes", "No internet service"],
            disabled=(internet == "No"),
        )
        device_protection = st.selectbox(
            "Device Protection",
            ["No", "Yes", "No internet service"],
            disabled=(internet == "No"),
        )

    with col3:
        st.subheader("Billing")
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment = st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        )
        monthly = st.number_input("Monthly Charges ($)", 0.0, 200.0, 65.0, 0.01)
        total = st.number_input("Total Charges ($)", 0.0, 10000.0, 1200.0, 0.01)

    # Additional services
    st.subheader("Additional Services")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        tech_support = st.selectbox(
            "Tech Support", ["No", "Yes", "No internet service"],
            disabled=(internet == "No"),
        )
    with c2:
        streaming_tv = st.selectbox(
            "Streaming TV", ["No", "Yes", "No internet service"],
            disabled=(internet == "No"),
        )
    with c3:
        streaming_movies = st.selectbox(
            "Streaming Movies", ["No", "Yes", "No internet service"],
            disabled=(internet == "No"),
        )

    # Predict button
    st.markdown("---")
    if st.button("🔍 Predict Churn Probability", type="primary", use_container_width=True):
        input_data = {
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple_lines,
            "InternetService": internet,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
        }

        proba = predict_single(input_data)

        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            # Gauge chart
            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number+delta",
                    value=proba * 100,
                    title={"text": "Churn Risk"},
                    delta={"reference": churn_rate * 100},
                    number={"suffix": "%", "font": {"size": 40}},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "darkred" if proba > 0.5 else "gold" if proba > 0.3 else "green"},
                        "steps": [
                            {"range": [0, 30], "color": "#66b3ff"},
                            {"range": [30, 50], "color": "#ffd700"},
                            {"range": [50, 100], "color": "#ff6b6b"},
                        ],
                        "threshold": {
                            "line": {"color": "red", "width": 4},
                            "thickness": 0.75,
                            "value": proba * 100,
                        },
                    },
                )
            )
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)

            if proba > 0.5:
                st.error(f"⚠️ High Risk — Churn probability: {proba:.1%}")
                st.markdown("**Recommended Actions:**")
                st.markdown("- Offer annual contract discount")
                st.markdown("- Provide loyalty incentive")
                st.markdown("- Schedule retention call")
            elif proba > 0.3:
                st.warning(f"⚡ Medium Risk — Churn probability: {proba:.1%}")
                st.markdown("**Recommended Actions:**")
                st.markdown("- Send personalized offers")
                st.markdown("- Bundle additional services")
                st.markdown("- Monitor engagement")
            else:
                st.success(f"✅ Low Risk — Churn probability: {proba:.1%}")
                st.markdown("Customer appears satisfied. Continue regular engagement.")

# ==================================================================
#  PAGE 3: Feature Importance
# ==================================================================
elif page == "📈 Feature Importance":
    st.title("📈 Feature Importance — Top Churn Drivers")
    st.markdown("Understanding which factors most strongly influence churn.")

    # Model selector
    model_choice = st.selectbox("Select model for feature importance:", list(models.keys()))

    selected_model = models[model_choice]

    if hasattr(selected_model, "feature_importances_"):
        importances = selected_model.feature_importances_
    else:
        # Logistic regression — use absolute coefficients
        importances = np.abs(selected_model.coef_[0])

    feat_imp = (
        pd.DataFrame({"Feature": feature_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .head(15)
    )

    col1, col2 = st.columns([3, 2])

    with col1:
        fig = px.bar(
            feat_imp,
            x="Importance",
            y="Feature",
            orientation="h",
            text=feat_imp["Importance"].apply(lambda x: f"{x:.4f}"),
            color="Importance",
            color_continuous_scale="Reds",
        )
        fig.update_layout(
            yaxis=dict(autorange="reversed"),
            title=f"Top 15 Feature Importances — {model_choice}",
            height=550,
        )
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Key Insights")
        st.markdown("""
        **Top Drivers:**
        1. **Contract Type** — Month-to-month customers churn much more
        2. **Tenure** — First 12 months are highest risk
        3. **Monthly Charges** — Higher spend → higher churn risk
        4. **Total Charges** — Lifetime value indicator
        5. **Internet Service** — Fiber optic users churn more

        **Business Levers:**
        - Convert month-to-month → annual contracts
        - Invest in onboarding experience
        - Tiered pricing for value-sensitive segments
        - Bundle services to increase stickiness
        """)

    st.markdown("---")
    st.subheader("Churn Drivers by Category")

    # Categorical churn rates
    cat_cols_plot = ["Contract", "InternetService", "PaymentMethod", "TenureGroup", "SpendingCategory"]

    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=[f"Churn Rate by {c}" for c in cat_cols_plot],
        vertical_spacing=0.12,
    )

    for i, col in enumerate(cat_cols_plot):
        row = i // 2 + 1
        col_pos = i % 2 + 1
        rates = df.groupby(col)["Churn"].mean().sort_values(ascending=False)
        fig.add_trace(
            go.Bar(x=rates.index, y=rates.values, name=col, text=[f"{v:.1%}" for v in rates.values]),
            row=row, col=col_pos,
        )

    fig.update_layout(height=700, show_trendline=False, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

# ==================================================================
#  PAGE 4: Customer Risk Segmentation
# ==================================================================
elif page == "👥 Customer Risk Segmentation":
    st.title("👥 Customer Risk Segmentation")
    st.markdown("Analyze customer segments and identify high-risk groups.")

    # Risk scoring for all customers
    @st.cache_data
    def compute_risk_scores(_df):
        rdf = _df.copy()
        # Score: 1 point per high-risk factor
        rdf["RiskScore"] = 0
        rdf.loc[rdf["Contract"] == "Month-to-month", "RiskScore"] += 2
        rdf.loc[rdf["tenure"] < 12, "RiskScore"] += 2
        rdf.loc[rdf["MonthlyCharges"] > 70, "RiskScore"] += 1
        rdf.loc[rdf["InternetService"] == "Fiber optic", "RiskScore"] += 1
        rdf.loc[rdf["PaymentMethod"] == "Electronic check", "RiskScore"] += 1
        rdf.loc[rdf["NumServices"] < 3, "RiskScore"] += 1
        rdf.loc[rdf["OnlineSecurity"] == "No", "RiskScore"] += 1
        rdf.loc[rdf["TechSupport"] == "No", "RiskScore"] += 1

        def segment(score):
            if score >= 6:
                return "High Risk"
            elif score >= 3:
                return "Medium Risk"
            else:
                return "Low Risk"

        rdf["RiskSegment"] = rdf["RiskScore"].apply(segment)
        return rdf

    risk_df = compute_risk_scores(df)

    # Risk distribution
    col1, col2, col3 = st.columns(3)

    risk_counts = risk_df["RiskSegment"].value_counts()
    high_risk = risk_counts.get("High Risk", 0)
    medium_risk = risk_counts.get("Medium Risk", 0)
    low_risk = risk_counts.get("Low Risk", 0)

    col1.metric("🔴 High Risk", f"{high_risk:,}", f"{high_risk / len(risk_df):.1%}")
    col2.metric("🟡 Medium Risk", f"{medium_risk:,}", f"{medium_risk / len(risk_df):.1%}")
    col3.metric("🟢 Low Risk", f"{low_risk:,}", f"{low_risk / len(risk_df):.1%}")

    st.markdown("---")

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Risk Segment Distribution")
        seg_churn = risk_df.groupby("RiskSegment")["Churn"].mean().reset_index()
        fig = px.pie(
            risk_counts.reset_index(),
            names="RiskSegment",
            values="count",
            color="RiskSegment",
            color_discrete_map={
                "High Risk": "#ff6b6b",
                "Medium Risk": "#ffd700",
                "Low Risk": "#66b3ff",
            },
            hole=0.4,
        )
        fig.update_traces(textinfo="label+percent+value")
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.subheader("Actual Churn Rate by Risk Segment")
        fig = px.bar(
            seg_churn,
            x="RiskSegment",
            y="Churn",
            color="RiskSegment",
            text=seg_churn["Churn"].apply(lambda x: f"{x:.1%}"),
            color_discrete_map={
                "High Risk": "#ff6b6b",
                "Medium Risk": "#ffd700",
                "Low Risk": "#66b3ff",
            },
        )
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("High-Risk Customer Profile")

    high_risk_df = risk_df[risk_df["RiskSegment"] == "High Risk"]

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Avg. Tenure", f"{high_risk_df['tenure'].mean():.1f} months")
    with col2:
        st.metric("Avg. Monthly Charges", f"${high_risk_df['MonthlyCharges'].mean():.2f}")
    with col3:
        st.metric("Month-to-Month", f"{(high_risk_df['Contract'] == 'Month-to-month').mean():.0%}")
    with col4:
        st.metric("Electronic Check", f"{(high_risk_df['PaymentMethod'] == 'Electronic check').mean():.0%}")

    st.markdown("---")

    # Risk vs Contract / Tenure heatmap
    st.subheader("Churn Rate Heatmap: Contract × Tenure Group")
    heatmap_data = risk_df.pivot_table(
        values="Churn", index="TenureGroup", columns="Contract", aggfunc="mean"
    )
    # Sort index
    order = ["0-12 months", "13-24 months", "25-48 months", "49+ months"]
    heatmap_data = heatmap_data.reindex([o for o in order if o in heatmap_data.index])

    fig = px.imshow(
        heatmap_data * 100,
        text_auto=".1f",
        aspect="auto",
        color_continuous_scale="Reds",
        title="Churn Rate (%) by Contract Type and Tenure Group",
    )
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

# ==================================================================
#  PAGE 5: Model Performance
# ==================================================================
elif page == "📊 Model Performance":
    st.title("📊 Model Performance Comparison")
    st.markdown("Comparing all four models across multiple evaluation metrics.")

    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
        roc_curve,
    )

    # Evaluate all models
    results = []
    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        results.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision": precision_score(y_test, y_pred),
                "Recall": recall_score(y_test, y_pred),
                "F1 Score": f1_score(y_test, y_pred),
                "ROC-AUC": roc_auc_score(y_test, y_proba),
            }
        )

    results_df = pd.DataFrame(results).set_index("Model")

    # Metrics bar chart
    st.subheader("Metrics Comparison")
    metrics = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]

    fig = go.Figure()
    colors = ["#e74c3c", "#2ecc71", "#3498db", "#9b59b6"]
    for (model_name, row), color in zip(results_df.iterrows(), colors):
        fig.add_trace(
            go.Bar(
                name=model_name,
                x=metrics,
                y=[row[m] for m in metrics],
                text=[f"{row[m]:.4f}" for m in metrics],
                textposition="outside",
                marker_color=color,
            )
        )

    fig.update_layout(
        barmode="group",
        height=500,
        yaxis=dict(range=[0, 1.05], title="Score"),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Table
    st.subheader("Detailed Metrics Table")
    styled = results_df.style.background_gradient(cmap="Greens", axis=0).format("{:.4f}")

    # Find best for each metric
    st.dataframe(results_df.style.background_gradient(cmap="Greens", axis=0).format("{:.4f}"))

    # ROC Curves
    st.subheader("ROC Curves")
    fig = go.Figure()
    for name, model, color in zip(
        [r["Model"] for r in results],
        models.values(),
        colors,
    ):
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc_val = roc_auc_score(y_test, y_proba)
        fig.add_trace(
            go.Scatter(
                x=fpr, y=tpr,
                mode="lines",
                name=f"{name} (AUC={auc_val:.4f})",
                line=dict(width=2.5, color=color),
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[0, 1], y=[0, 1],
            mode="lines",
            name="Random (AUC=0.5)",
            line=dict(dash="dash", color="gray", width=1),
        )
    )

    fig.update_layout(
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        height=500,
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1.05]),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Best model
    st.markdown("---")
    best_row = results_df.loc[best_name]
    st.success(
        f"🏆 **Best Model: {best_name}** — "
        f"ROC-AUC: {best_row['ROC-AUC']:.4f}, "
        f"F1 Score: {best_row['F1 Score']:.4f}"
    )

# ── Footer ───────────────────────────────────────────────────────
st.sidebar.markdown("---")
st.sidebar.markdown("""
**About This Dashboard**

Built with Streamlit, scikit-learn,
XGBoost, and LightGBM.

Data: Telco Customer Churn (Kaggle)

---
*© 2026 Customer Churn Prediction Project*
""")
