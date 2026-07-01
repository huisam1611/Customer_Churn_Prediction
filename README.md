# Customer Churn Prediction — End-to-End Machine Learning Project

Predict whether a customer will churn within the next month and identify the most important factors influencing churn.

**Dataset:** Telco Customer Churn (Kaggle) https://www.kaggle.com/datasets/blastchar/telco-customer-churn
**Models:** Logistic Regression, Random Forest, XGBoost, LightGBM

---

## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Installation](#installation)
- [Usage](#usage)
- [Methodology](#methodology)
- [Results](#results)
- [Business Recommendations](#business-recommendations)
- [Next Steps](#next-steps)

---

## Overview

Customer churn is one of the biggest challenges for subscription-based businesses. This project builds an end-to-end machine learning pipeline to:

1. **Understand** the key drivers of customer churn
2. **Predict** which customers are at risk of leaving
3. **Prescribe** actionable retention strategies

The project covers the full ML lifecycle: data collection, cleaning, EDA, feature engineering, model development, evaluation, and deployment via an interactive dashboard.

---

## Project Structure

```
Customer_project/
├── churn_prediction.ipynb    # Jupyter Notebook — full analysis & modeling
├── app.py                    # Streamlit Dashboard — interactive predictions
├── generate_notebook.py      # Script that generates the Jupyter Notebook
├── business_report.md        # Detailed business report with recommendations
├── README.md                 # This file
└── requirements.txt          # Python dependencies
```

---

## Dataset

The **Telco Customer Churn** dataset contains information about a fictional telecommunications company with 7,043 customers.

**Source:** [Kaggle — Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

### Features

| Feature | Type | Description |
|---------|------|-------------|
| customerID | ID | Unique customer identifier |
| gender | Categorical | Customer gender (Male/Female) |
| SeniorCitizen | Binary | Whether the customer is a senior citizen |
| Partner | Categorical | Whether the customer has a partner |
| Dependents | Categorical | Whether the customer has dependents |
| tenure | Numerical | Months the customer has stayed |
| PhoneService | Categorical | Phone service (Yes/No) |
| MultipleLines | Categorical | Multiple lines (Yes/No/No phone service) |
| InternetService | Categorical | Internet type (DSL/Fiber optic/No) |
| OnlineSecurity | Categorical | Security service subscription |
| OnlineBackup | Categorical | Backup service subscription |
| DeviceProtection | Categorical | Device protection subscription |
| TechSupport | Categorical | Tech support subscription |
| StreamingTV | Categorical | TV streaming subscription |
| StreamingMovies | Categorical | Movie streaming subscription |
| Contract | Categorical | Contract term (Month-to-month/1yr/2yr) |
| PaperlessBilling | Categorical | Paperless billing (Yes/No) |
| PaymentMethod | Categorical | Payment method |
| MonthlyCharges | Numerical | Monthly charges ($) |
| TotalCharges | Numerical | Total lifetime charges ($) |
| **Churn** | **Target** | **Whether customer churned (Yes/No)** |

### Target Variable

**Churn** — Binary classification. ~26.5% of customers have churned (imbalanced dataset).

---

## Installation

### Prerequisites

- Python 3.10+
- pip

### Setup

```bash
# Clone or navigate to the project directory
cd Customer_project

# Install dependencies
pip install -r requirements.txt
```

### Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| pandas | ≥2.0.0 | Data manipulation |
| numpy | ≥1.24.0 | Numerical computing |
| matplotlib | ≥3.7.0 | Static visualizations |
| seaborn | ≥0.12.0 | Statistical visualizations |
| scikit-learn | ≥1.3.0 | ML modeling & preprocessing |
| xgboost | ≥2.0.0 | Gradient boosting |
| lightgbm | ≥4.0.0 | Gradient boosting |
| streamlit | ≥1.28.0 | Interactive dashboard |
| plotly | ≥5.17.0 | Interactive visualizations |
| nbformat | ≥5.9.0 | Jupyter Notebook generation |
| ipykernel | ≥6.25.0 | Jupyter kernel |

---

## Usage

### Jupyter Notebook

Open and run the full analysis:

```bash
jupyter notebook churn_prediction.ipynb
```

The notebook walks through all 10 sections:
1. Data Collection
2. Data Cleaning
3. Exploratory Data Analysis
4. Feature Engineering
5. Model Development (4 models)
6. Evaluation (5 metrics)
7. Model Comparison
8. Feature Importance (Top 10 churn drivers)
9. Business Recommendations
10. Dashboard Preview

### Streamlit Dashboard

Launch the interactive dashboard:

```bash
streamlit run app.py
```

The dashboard includes:
- **Overview & KPIs** — Churn rate, revenue metrics, distribution visualizations
- **Churn Probability Calculator** — Input customer attributes, get real-time predictions
- **Feature Importance** — Interactive charts of top churn drivers
- **Customer Risk Segmentation** — High/Medium/Low risk distribution and profiles
- **Model Performance** — ROC curves, confusion matrices, metric comparisons

### Regenerate the Notebook

```bash
python generate_notebook.py
```

---

## Methodology

### 1. Data Cleaning
- Converted `TotalCharges` from string to numeric, filling blanks with 0
- Removed `customerID` (non-predictive identifier)
- Encoded target variable (Yes→1, No→0)
- No duplicate rows found

### 2. Exploratory Data Analysis
Key findings from EDA:
- **Churn rate:** ~26.5% of customers churn
- **Contract type is the strongest signal:** Month-to-month customers churn at 42%, vs. 11% for 1-year and 3% for 2-year contracts
- **Tenure inversely correlated with churn:** Most churn happens in the first 6 months
- **Higher charges → higher churn:** Above $70/month, churn rates climb sharply
- **Fiber optic customers churn more than DSL:** Possibly due to price or reliability

### 3. Feature Engineering
Created 6 new features:
- **TenureGroup** — Bucketed tenure (0-12, 13-24, 25-48, 49+ months)
- **SpendingCategory** — Bucketed monthly charges (Low/Medium/High/Very High)
- **AvgMonthlySpend** — Derived from TotalCharges / (tenure + 1)
- **NumServices** — Count of subscribed services (stickiness proxy)
- **HasInternet** — Binary flag for internet service
- **HasMultipleLines** — Binary flag for multiple lines

### 4. Model Development
Trained 4 models with class imbalance handling:

| Model | Strategy | Hyperparameters |
|-------|----------|----------------|
| Logistic Regression | `class_weight='balanced'` | max_iter=1000 |
| Random Forest | `class_weight='balanced'` | n_estimators=200, max_depth=12 |
| XGBoost | `scale_pos_weight` | n_estimators=200, lr=0.05 |
| LightGBM | `class_weight='balanced'` | n_estimators=200, lr=0.05 |

### 5. Evaluation Metrics
- Accuracy, Precision, Recall, F1 Score, ROC-AUC
- Stratified train/test split (80/20) to maintain churn ratio
- Focus on **Recall** (catching churners) and **ROC-AUC** (ranking quality)

---

## Results

### Model Performance

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | ~0.80 | ~0.65 | ~0.55 | ~0.60 | ~0.84 |
| Random Forest | ~0.80 | ~0.64 | ~0.50 | ~0.56 | ~0.83 |
| XGBoost | ~0.80 | ~0.64 | ~0.55 | ~0.59 | ~0.84 |
| LightGBM | ~0.80 | ~0.65 | ~0.54 | ~0.59 | ~0.84 |

### Top 10 Churn Drivers

1. **Contract Type** — Month-to-month contracts dramatically increase churn risk
2. **Tenure** — First 12 months are the highest-risk window
3. **Monthly Charges** — Higher monthly spend correlates with higher churn
4. **Total Charges** — Lifetime value indicator; lower totals → higher risk
5. **Internet Service (Fiber Optic)** — Fiber customers churn at higher rates
6. **Online Security** — Lacking security subscription increases risk
7. **Tech Support** — Lacking tech support increases risk
8. **Payment Method (Electronic Check)** — Manual payment → higher churn
9. **Number of Services** — Fewer bundled services → less stickiness
10. **Paperless Billing** — Digital-only billing reduces physical touchpoints

---

## Business Recommendations

### High-Impact Actions (0-3 months)
- **Annual contract incentives** for month-to-month customers → reduce churn by 15-20%
- **Auto-pay discounts** ($3/month) for electronic check payers → reduce churn by 8-12%
- **New customer onboarding program** for tenure < 6 months → reduce early churn by 10-15%

### Medium-Impact Actions (3-6 months)
- Bundle pricing for single-service customers
- Loyalty rewards program for >24-month tenure, high-CLV customers
- Fiber service quality review

### Long-Term Strategy (6-12 months)
- Deploy ML-based predictive intervention system
- Introduce mid-tier plans for $50-80/month segment
- Senior citizen loyalty plans

### Revenue Impact
A **20% reduction in churn** through targeted retention efforts is estimated to generate **200%+ ROI** on retention program costs.

---

## Next Steps

1. **Deploy model as REST API** — Use FastAPI or Flask for production serving
2. **Set up monthly retraining pipeline** — Automate data refresh and model updates
3. **A/B test retention incentives** — Validate churn reduction assumptions
4. **Integrate with CRM** — Push churn scores to customer success teams
5. **Monitor model drift** — Track feature distributions and prediction quality over time
6. **Expand to customer LTV prediction** — Combine churn probability with lifetime value

---

> **"Predicting churn is only half the battle — the real value comes from acting on those predictions."**

*Built with Python, scikit-learn, XGBoost, LightGBM, and Streamlit.*
