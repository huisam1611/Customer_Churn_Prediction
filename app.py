from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from churn_model import predict_risk_score, prepare_data, train_models


st.set_page_config(
    page_title="Customer Churn Risk Score",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_data():
    local_path = Path(__file__).parent / "dataset" / "Telco-Customer-Churn.csv"
    source = local_path if local_path.exists() else (
        "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
        "master/data/Telco-Customer-Churn.csv"
    )
    return prepare_data(pd.read_csv(source))


@st.cache_resource
def load_artifacts(prepared_df):
    return train_models(prepared_df)


df = load_data()
artifacts = load_artifacts(df)
fixed_model_name = artifacts["model_name"]
models = artifacts["models"]
feature_names = artifacts["feature_names"]
X_test = artifacts["X_test"]
y_test = artifacts["y_test"]
churn_rate = df["Churn"].mean()


st.sidebar.title("Churn Prediction Dashboard")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigate to:",
    [
        "Overview & KPIs",
        "Churn Risk Score",
        "Feature Importance",
        "Customer Risk Segmentation",
        "Model Performance",
    ],
)


if page == "Overview & KPIs":
    st.title("Customer Churn — Overview & KPIs")

    total_customers = len(df)
    monthly_revenue = df["MonthlyCharges"].sum()
    avg_monthly = df["MonthlyCharges"].mean()
    at_risk_count = int(
        total_customers
        * (
            (df["Contract"] == "Month-to-month")
            & (df["tenure"] < 12)
            & (df["MonthlyCharges"] > 70)
        ).mean()
    )
    revenue_at_risk = at_risk_count * avg_monthly * 12

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Customers", f"{total_customers:,}")
    col2.metric("Observed Churn Rate", f"{churn_rate:.1%}")
    col3.metric("Monthly Revenue", f"${monthly_revenue:,.0f}")
    col4.metric("Rule-based Demo High Risk", f"{at_risk_count:,}")

    col1, col2, col3 = st.columns(3)
    col1.metric("Avg. Monthly Charge", f"${avg_monthly:.2f}")
    col2.metric("Illustrative Revenue at Risk", f"${revenue_at_risk:,.0f}")
    col3.metric("Fixed Calculator Model", fixed_model_name)

    st.markdown("---")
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
        st.plotly_chart(fig, width="stretch")

    with col_right:
        st.subheader("Churn by Contract Type")
        contract_churn = df.groupby("Contract", observed=False)["Churn"].mean().reset_index()
        contract_churn["Churn %"] = contract_churn["Churn"] * 100
        fig = px.bar(
            contract_churn,
            x="Contract",
            y="Churn %",
            color="Contract",
            text=contract_churn["Churn %"].map(lambda value: f"{value:.1f}%"),
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, width="stretch")

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Churn by Tenure Group")
        tenure_churn = df.groupby("TenureGroup", observed=False)["Churn"].mean().reset_index()
        tenure_churn["Churn %"] = tenure_churn["Churn"] * 100
        fig = px.line(
            tenure_churn,
            x="TenureGroup",
            y="Churn %",
            markers=True,
            line_shape="spline",
            color_discrete_sequence=["#e74c3c"],
        )
        st.plotly_chart(fig, width="stretch")
    with col2:
        st.subheader("Churn by Spending Category")
        spend_churn = df.groupby("SpendingCategory", observed=False)["Churn"].mean().reset_index()
        spend_churn["Churn %"] = spend_churn["Churn"] * 100
        fig = px.bar(
            spend_churn,
            x="SpendingCategory",
            y="Churn %",
            color="SpendingCategory",
            text=spend_churn["Churn %"].map(lambda value: f"{value:.1f}%"),
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, width="stretch")


elif page == "Churn Risk Score":
    st.title("Churn Risk Score")
    st.markdown(
        "Enter customer attributes to calculate an uncalibrated model score from 0 to 100. "
        "The 30/50 bands are illustrative demo thresholds, not validated decision cutoffs."
    )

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
            disabled=phone == "No",
        )
        internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox(
            "Online Security",
            ["No", "Yes", "No internet service"],
            disabled=internet == "No",
        )
        online_backup = st.selectbox(
            "Online Backup",
            ["No", "Yes", "No internet service"],
            disabled=internet == "No",
        )
        device_protection = st.selectbox(
            "Device Protection",
            ["No", "Yes", "No internet service"],
            disabled=internet == "No",
        )

    with col3:
        st.subheader("Billing")
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly = st.number_input("Monthly Charges ($)", 0.0, 200.0, 65.0, 0.01)
        total = st.number_input("Total Charges ($)", 0.0, 10000.0, 1200.0, 0.01)

    st.subheader("Additional Services")
    c1, c2, c3 = st.columns(3)
    with c1:
        tech_support = st.selectbox(
            "Tech Support",
            ["No", "Yes", "No internet service"],
            disabled=internet == "No",
        )
    with c2:
        streaming_tv = st.selectbox(
            "Streaming TV",
            ["No", "Yes", "No internet service"],
            disabled=internet == "No",
        )
    with c3:
        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["No", "Yes", "No internet service"],
            disabled=internet == "No",
        )

    st.markdown("---")
    if st.button("Calculate Churn Risk Score", type="primary", width="stretch"):
        if tenure == 0 and total > 0:
            st.error("Total Charges must be $0 when tenure is 0 months.")
            st.stop()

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
        risk_score = predict_risk_score(input_data, artifacts)
        score_100 = risk_score * 100

        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=score_100,
                    title={"text": "Churn Risk Score"},
                    number={"suffix": "/100", "font": {"size": 40}},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {
                            "color": "darkred"
                            if risk_score > 0.5
                            else "gold"
                            if risk_score > 0.3
                            else "green"
                        },
                        "steps": [
                            {"range": [0, 30], "color": "#66b3ff"},
                            {"range": [30, 50], "color": "#ffd700"},
                            {"range": [50, 100], "color": "#ff6b6b"},
                        ],
                    },
                )
            )
            fig.update_layout(height=350)
            st.plotly_chart(fig, width="stretch")
            st.caption(
                "Uncalibrated score. Thresholds 30 and 50 are demo bands only and have not been validated."
            )

            if risk_score > 0.5:
                st.error(f"High Risk — Churn Risk Score: {score_100:.0f}/100")
                st.markdown("**Unvalidated follow-up options:**")
                st.markdown("- Discuss annual-contract pricing options")
                st.markdown("- Review service value and billing experience")
                st.markdown("- Offer a voluntary retention conversation")
            elif risk_score > 0.3:
                st.warning(f"Medium Risk — Churn Risk Score: {score_100:.0f}/100")
                st.markdown("**Unvalidated follow-up options:**")
                st.markdown("- Explore relevant service bundles")
                st.markdown("- Share account education or support resources")
                st.markdown("- Monitor future engagement signals")
            else:
                st.success(f"Low Risk — Churn Risk Score: {score_100:.0f}/100")
                st.markdown(
                    "This low demo score is not a validated outcome; use normal, respectful "
                    "account follow-up."
                )


elif page == "Feature Importance":
    st.title("Feature Importance — Churn Drivers")
    st.markdown(
        "Importance is shown after each model's fitted preprocessing pipeline; it is not a causal effect."
    )
    model_choice = st.selectbox("Select model for feature importance:", list(models.keys()))
    selected_model = models[model_choice]
    preprocessor = selected_model.named_steps["preprocessor"]
    estimator = selected_model.named_steps["model"]
    selected_names = list(preprocessor.get_feature_names_out())
    if hasattr(estimator, "feature_importances_"):
        importances = estimator.feature_importances_
    else:
        importances = np.abs(estimator.coef_[0])

    feat_imp = (
        pd.DataFrame({"Feature": selected_names, "Importance": importances})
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
            text=feat_imp["Importance"].map(lambda value: f"{value:.4f}"),
            color="Importance",
            color_continuous_scale="Reds",
        )
        fig.update_layout(
            yaxis={"autorange": "reversed"},
            title=f"Top 15 Transformed Features — {model_choice}",
            height=550,
        )
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, width="stretch")
    with col2:
        st.subheader("Context")
        st.markdown(
            "The bars describe model-level coefficients or tree importances after one-hot encoding. "
            "They should not be read as causal drivers or intervention guarantees."
        )

    st.markdown("---")
    st.subheader("Observed Churn by Category")
    cat_cols_plot = [
        "Contract",
        "InternetService",
        "PaymentMethod",
        "TenureGroup",
        "SpendingCategory",
    ]
    fig = make_subplots(
        rows=3,
        cols=2,
        subplot_titles=[f"Observed Churn by {column}" for column in cat_cols_plot],
        vertical_spacing=0.12,
    )
    for i, column in enumerate(cat_cols_plot):
        row = i // 2 + 1
        col_pos = i % 2 + 1
        rates = df.groupby(column, observed=False)["Churn"].mean().sort_values(ascending=False)
        fig.add_trace(
            go.Bar(
                x=rates.index.astype(str),
                y=rates.values,
                name=column,
                text=[f"{value:.1%}" for value in rates.values],
            ),
            row=row,
            col=col_pos,
        )
    fig.update_layout(height=700, showlegend=False)
    st.plotly_chart(fig, width="stretch")


elif page == "Customer Risk Segmentation":
    st.title("Customer Risk Segmentation")
    st.markdown(
        "This is an independent rule-based demo segmentation, separate from the model score and not validated."
    )

    @st.cache_data
    def compute_risk_segments(_df):
        rdf = _df.copy()
        rdf["RiskScore"] = 0
        rdf.loc[rdf["Contract"] == "Month-to-month", "RiskScore"] += 2
        rdf.loc[rdf["tenure"] < 12, "RiskScore"] += 2
        rdf.loc[rdf["MonthlyCharges"] > 70, "RiskScore"] += 1
        rdf.loc[rdf["InternetService"] == "Fiber optic", "RiskScore"] += 1
        rdf.loc[rdf["PaymentMethod"] == "Electronic check", "RiskScore"] += 1
        rdf.loc[rdf["NumServices"] < 3, "RiskScore"] += 1
        rdf.loc[rdf["OnlineSecurity"] == "No", "RiskScore"] += 1
        rdf.loc[rdf["TechSupport"] == "No", "RiskScore"] += 1
        rdf["RiskSegment"] = pd.cut(
            rdf["RiskScore"],
            bins=[-np.inf, 2, 5, np.inf],
            labels=["Low Risk", "Medium Risk", "High Risk"],
        )
        return rdf

    risk_df = compute_risk_segments(df)
    risk_counts = risk_df["RiskSegment"].value_counts().reindex(
        ["High Risk", "Medium Risk", "Low Risk"], fill_value=0
    )
    col1, col2, col3 = st.columns(3)
    col1.metric("High Risk (demo)", f"{risk_counts['High Risk']:,}")
    col2.metric("Medium Risk (demo)", f"{risk_counts['Medium Risk']:,}")
    col3.metric("Low Risk (demo)", f"{risk_counts['Low Risk']:,}")

    st.markdown("---")
    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Demo Segment Distribution")
        segment_counts = risk_counts.rename_axis("RiskSegment").reset_index(name="count")
        fig = px.pie(
            segment_counts,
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
        st.plotly_chart(fig, width="stretch")
    with col_right:
        st.subheader("Observed Churn by Demo Segment")
        segment_churn = (
            risk_df.groupby("RiskSegment", observed=False)["Churn"]
            .mean()
            .reindex(["High Risk", "Medium Risk", "Low Risk"])
            .reset_index()
        )
        fig = px.bar(
            segment_churn,
            x="RiskSegment",
            y="Churn",
            color="RiskSegment",
            text=segment_churn["Churn"].map(lambda value: f"{value:.1%}"),
            color_discrete_map={
                "High Risk": "#ff6b6b",
                "Medium Risk": "#ffd700",
                "Low Risk": "#66b3ff",
            },
        )
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, width="stretch")

    st.markdown("---")
    st.subheader("High-Risk Demo Profile")
    high_risk_df = risk_df[risk_df["RiskSegment"] == "High Risk"]
    if high_risk_df.empty:
        st.info("No customers fall into the illustrative high-risk band.")
    else:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Avg. Tenure", f"{high_risk_df['tenure'].mean():.1f} months")
        col2.metric("Avg. Monthly Charges", f"${high_risk_df['MonthlyCharges'].mean():.2f}")
        col3.metric(
            "Month-to-Month",
            f"{(high_risk_df['Contract'] == 'Month-to-month').mean():.0%}",
        )
        col4.metric(
            "Electronic Check",
            f"{(high_risk_df['PaymentMethod'] == 'Electronic check').mean():.0%}",
        )

    st.markdown("---")
    st.subheader("Observed Churn: Contract × Tenure Group")
    heatmap_data = risk_df.pivot_table(
        values="Churn",
        index="TenureGroup",
        columns="Contract",
        aggfunc="mean",
        observed=False,
    )
    order = ["0-12 months", "13-24 months", "25-48 months", "49+ months"]
    heatmap_data = heatmap_data.reindex([value for value in order if value in heatmap_data.index])
    fig = px.imshow(
        heatmap_data * 100,
        text_auto=".1f",
        aspect="auto",
        color_continuous_scale="Reds",
        title="Observed Churn Rate (%)",
    )
    fig.update_layout(height=400)
    st.plotly_chart(fig, width="stretch")


elif page == "Model Performance":
    st.title("Model Performance Comparison")
    st.markdown(
        "All four pipelines use the same raw held-out test rows. Metrics describe this single split; "
        "they do not select the calculator model."
    )

    results = []
    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        results.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision": precision_score(y_test, y_pred, zero_division=0),
                "Recall": recall_score(y_test, y_pred, zero_division=0),
                "F1 Score": f1_score(y_test, y_pred, zero_division=0),
                "ROC-AUC": roc_auc_score(y_test, y_proba),
            }
        )
    results_df = pd.DataFrame(results).set_index("Model")

    st.subheader("Metrics Comparison")
    metrics = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
    fig = go.Figure()
    colors = ["#e74c3c", "#2ecc71", "#3498db", "#9b59b6"]
    for (model_name, row), color in zip(results_df.iterrows(), colors):
        fig.add_trace(
            go.Bar(
                name=model_name,
                x=metrics,
                y=[row[metric] for metric in metrics],
                text=[f"{row[metric]:.4f}" for metric in metrics],
                textposition="outside",
                marker_color=color,
            )
        )
    fig.update_layout(
        barmode="group",
        height=500,
        yaxis={"range": [0, 1.05], "title": "Score"},
    )
    st.plotly_chart(fig, width="stretch")
    st.subheader("Detailed Metrics Table")
    st.dataframe(results_df.style.background_gradient(cmap="Greens", axis=0).format("{:.4f}"))

    st.subheader("ROC Curves")
    fig = go.Figure()
    for (name, model), color in zip(models.items(), colors):
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc_value = roc_auc_score(y_test, y_proba)
        fig.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"{name} (AUC={auc_value:.4f})",
                line={"width": 2.5, "color": color},
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random (AUC=0.5)",
            line={"dash": "dash", "color": "gray", "width": 1},
        )
    )
    fig.update_layout(
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        height=500,
        xaxis={"range": [0, 1]},
        yaxis={"range": [0, 1.05]},
    )
    st.plotly_chart(fig, width="stretch")

    st.markdown("---")
    st.info(
        f"Fixed Calculator Model: {fixed_model_name}. It is fixed for interpretability and "
        "is not selected by test-set performance."
    )


st.sidebar.markdown("---")
st.sidebar.caption("Demo prototype — risk scores are uncalibrated and not validated for decisions.")
